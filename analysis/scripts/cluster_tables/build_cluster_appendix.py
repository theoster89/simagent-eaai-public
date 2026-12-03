"""Build labelled cluster tables (Excel) and appendix cluster plots.

Part A of the semantic-repeatability paper artifacts. For each product
(juicer, gripper) and each entity stage (scenarios, end-to-end requirements)
this script:

  * pools every confirmatory generated entity across the three model arms and
    all trials (requirements are pooled within each frozen scenario family),
  * runs the study's emergent clustering (hierarchical agglomerative, AVERAGE
    linkage, cosine distance) at the product's frozen similarity threshold,
  * computes each cluster's medoid (the member minimising summed cosine
    distance to the other members),
  * writes one formatted .xlsx workbook per product (sheets "Scenario
    clusters", "Requirement clusters", "Legend"), and
  * writes labelled 2-D PCA (NumPy SVD) cluster plots (SVG + PDF + 300-DPI PNG).

Cluster letter labels are assigned once, in memory, and used for BOTH the Excel
workbook and the figures, so they always match exactly.

Security / repo rules: every path is a static repository artifact derived from
fixed constants (no user/request input); the SQLite databases are opened
read-only; no eval/exec/dynamic import is used.
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# --- Locate the study package (read-only import for shared data formats) ------
REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = REPO_ROOT / "experiments" / "juicer_repeatability"
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from analyze import average_link_clusters, cosine_matrix  # noqa: E402
from common import EMBEDDING_MODEL, experiment_paths, read_json, read_jsonl  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import openpyxl  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

# --- Static study configuration ----------------------------------------------
CONFIRMATORY_ARMS = ("gpt-4o_t0", "gpt-5.5_xhigh", "gpt-5.6-sol_xhigh")
ARM_LABELS = {
    "gpt-4o_t0": "GPT-4o (T=0)",
    "gpt-5.5_xhigh": "GPT-5.5 (xhigh)",
    "gpt-5.6-sol_xhigh": "GPT-5.6 Sol (xhigh)",
}
FAMILIES = ("M01", "M02", "M03", "M04")

PRODUCTS: dict[str, dict[str, Any]] = {
    "juicer": {
        "experiment_id": "juicer_repeatability_v2",
        "scenario_threshold": 0.877206135,
        "requirement_threshold": 0.874759345,
        "title": "JUICER",
    },
    "gripper": {
        "experiment_id": "gripper_repeatability_v3",
        "scenario_threshold": 0.85015178,
        "requirement_threshold": 0.87878219,
        "title": "GRIPPER",
    },
}

OUTPUT_TABLES = REPO_ROOT / "paper" / "cluster_tables"
OUTPUT_FIGURES = REPO_ROOT / "paper" / "figures" / "cluster_appendix"
FIGURE_FORMATS = ("svg", "pdf", "png")

# Colour palette for cluster header fills (openpyxl ARGB, no leading '#').
HEADER_FILLS = [
    "FFF2CC", "D9E1F2", "E2EFDA", "FCE4D6", "EAD1DC", "DDEBF7",
    "FFE699", "BDD7EE", "C6E0B4", "F8CBAD", "D5A6BD", "9DC3E6",
]
FAMILY_FILL = "1F4E78"  # dark blue for family section rows (white text)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def column_label(index: int) -> str:
    """0 -> 'A', 25 -> 'Z', 26 -> 'AA' (spreadsheet-style)."""
    if index < 0:
        raise ValueError("label index must be non-negative")
    result = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(ord("A") + remainder) + result
    return result


def open_readonly(database: Path) -> sqlite3.Connection:
    return sqlite3.connect(
        f"file:{database.as_posix()}?mode=ro&immutable=1", uri=True
    )


def load_vectors(
    connection: sqlite3.Connection,
    entity_type: str,
    entity_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """Return {entity_id: {"vector": np.ndarray, "text": canonical_text}}."""
    result: dict[str, dict[str, Any]] = {}
    unique_ids = sorted(set(entity_ids))
    for offset in range(0, len(unique_ids), 400):
        chunk = unique_ids[offset : offset + 400]
        placeholders = ",".join("?" for _ in chunk)
        rows = connection.execute(
            f"""
            SELECT entity_id, model, canonical_text, vector_json
            FROM embeddings
            WHERE entity_type = ? AND entity_id IN ({placeholders})
            """,
            (entity_type, *chunk),
        ).fetchall()
        for entity_id, model, text, vector_json in rows:
            if model != EMBEDDING_MODEL:
                raise ValueError(
                    f"{entity_id}: unexpected embedding model {model!r}"
                )
            result[str(entity_id)] = {
                "vector": np.asarray(json.loads(vector_json), dtype=np.float64),
                "text": str(text),
            }
    missing = [item for item in unique_ids if item not in result]
    if missing:
        raise ValueError(
            f"{entity_type}: missing {len(missing)} embeddings, e.g. {missing[:3]}"
        )
    return result


def medoid_position(member_positions: list[int], similarities: np.ndarray) -> int:
    """Return the cluster member that minimises summed cosine distance.

    Summed distance to the other members is (n-1) - sum(cosine); minimising it
    is equivalent to maximising the summed cosine similarity within the block.
    Ties break on the smallest matrix position for determinism.
    """
    block = similarities[np.ix_(member_positions, member_positions)]
    summed_similarity = block.sum(axis=1)
    best = float(np.max(summed_similarity))
    for local_index, value in enumerate(summed_similarity):
        if np.isclose(float(value), best):
            return member_positions[local_index]
    return member_positions[int(np.argmax(summed_similarity))]


def pca_2d(vectors: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """2-D PCA projection via NumPy SVD (no scikit-learn dependency)."""
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    # full_matrices=False keeps the economy SVD; Vt rows are principal axes.
    _, singular_values, right_vectors = np.linalg.svd(
        centered, full_matrices=False
    )
    coordinates = centered @ right_vectors[:2].T
    variance = singular_values**2
    total = float(variance.sum()) or 1.0
    explained = (
        float(variance[0] / total) if variance.size > 0 else 0.0,
        float(variance[1] / total) if variance.size > 1 else 0.0,
    )
    return coordinates, explained


def cluster_entity_set(
    entities: list[dict[str, Any]],
    vectors: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Cluster one pooled entity set and return labelled cluster records.

    ``entities`` and ``vectors`` are aligned by position. Returns a dict with
    per-cluster records (label, medoid, members sorted by cosine similarity to
    the medoid, descending) plus per-point 2-D PCA coordinates and the
    point->cluster-label assignment used by the figures.
    """
    similarities = cosine_matrix(vectors)
    clusters = average_link_clusters(
        similarities, similarity_threshold=float(threshold)
    )
    coordinates, explained = pca_2d(vectors)

    # Order clusters by size (desc), then by smallest medoid text for stability,
    # so the largest / most-repeated concept becomes cluster "A".
    prepared = []
    for member_positions in clusters:
        medoid_pos = medoid_position(member_positions, similarities)
        prepared.append((member_positions, medoid_pos))
    prepared.sort(
        key=lambda item: (-len(item[0]), entities[item[1]]["entity_id"])
    )

    records: list[dict[str, Any]] = []
    point_label = [""] * len(entities)
    for cluster_index, (member_positions, medoid_pos) in enumerate(prepared):
        label = column_label(cluster_index)
        members = []
        for position in member_positions:
            members.append(
                {
                    "entity_id": entities[position]["entity_id"],
                    "arm": entities[position]["arm"],
                    "trial": entities[position]["trial"],
                    "text": entities[position]["text"],
                    "cosine_to_medoid": float(similarities[position, medoid_pos]),
                    "is_medoid": position == medoid_pos,
                    "coord": [
                        float(coordinates[position, 0]),
                        float(coordinates[position, 1]),
                    ],
                }
            )
            point_label[position] = label
        members.sort(
            key=lambda row: (not row["is_medoid"], -row["cosine_to_medoid"])
        )
        arm_mix = Counter(member["arm"] for member in members)
        records.append(
            {
                "label": label,
                "size": len(members),
                "arm_mix": {arm: arm_mix.get(arm, 0) for arm in CONFIRMATORY_ARMS},
                "medoid": {
                    "entity_id": entities[medoid_pos]["entity_id"],
                    "arm": entities[medoid_pos]["arm"],
                    "trial": entities[medoid_pos]["trial"],
                    "text": entities[medoid_pos]["text"],
                    "coord": [
                        float(coordinates[medoid_pos, 0]),
                        float(coordinates[medoid_pos, 1]),
                    ],
                },
                "members": members,
            }
        )
    return {
        "records": records,
        "coordinates": coordinates,
        "explained_variance": explained,
        "point_label": point_label,
    }


def load_scenario_entities(
    connection: sqlite3.Connection, paths: Any
) -> tuple[list[dict[str, Any]], np.ndarray]:
    assignments = read_jsonl(
        paths.clusters / "scenario_assignments_confirmatory.jsonl"
    )
    selected = [
        row for row in assignments if str(row["config_id"]) in CONFIRMATORY_ARMS
    ]
    entity_ids = [str(row["scenario_entity_id"]) for row in selected]
    vectors = load_vectors(connection, "scenario", entity_ids)
    selected.sort(key=lambda row: str(row["scenario_entity_id"]))
    entities = [
        {
            "entity_id": str(row["scenario_entity_id"]),
            "arm": str(row["config_id"]),
            "trial": str(row["perturbation_id"]),
            "text": vectors[str(row["scenario_entity_id"])]["text"],
        }
        for row in selected
    ]
    matrix = np.asarray(
        [vectors[entity["entity_id"]]["vector"] for entity in entities]
    )
    return entities, matrix


def load_requirement_entities(
    connection: sqlite3.Connection, paths: Any
) -> dict[str, tuple[list[dict[str, Any]], np.ndarray]]:
    assignments = read_jsonl(
        paths.clusters
        / "requirement_assignments_requirements-end-to-end_confirmatory.jsonl"
    )
    selected = [
        row for row in assignments if str(row["config_id"]) in CONFIRMATORY_ARMS
    ]
    entity_ids = [str(row["requirement_entity_id"]) for row in selected]
    vectors = load_vectors(connection, "requirements-end-to-end", entity_ids)

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_family[str(row["scenario_medoid_id"])].append(row)

    result: dict[str, tuple[list[dict[str, Any]], np.ndarray]] = {}
    for family, rows in by_family.items():
        rows.sort(key=lambda row: str(row["requirement_entity_id"]))
        entities = [
            {
                "entity_id": str(row["requirement_entity_id"]),
                "arm": str(row["config_id"]),
                "trial": str(row["perturbation_id"]),
                "text": vectors[str(row["requirement_entity_id"])]["text"],
            }
            for row in rows
        ]
        matrix = np.asarray(
            [vectors[entity["entity_id"]]["vector"] for entity in entities]
        )
        result[family] = (entities, matrix)
    return result


def family_categories(paths: Any) -> dict[str, str]:
    medoids = read_json(paths.clusters / "pilot_medoids.json")["medoids"]
    mapping = {}
    for row in medoids:
        scenario = row.get("scenario", {})
        mapping[str(row["medoid_id"])] = str(
            scenario.get("category") or row.get("category") or ""
        ).strip()
    return mapping


# --- Excel workbook -----------------------------------------------------------
COLUMN_HEADERS = [
    "Cluster / Rank",
    "Trial ID",
    "Arm / Model",
    "Cosine to medoid",
    "Canonical text (as embedded)",
]
COLUMN_WIDTHS = [20, 12, 20, 16, 140]


def style_column_header(sheet: Any, row_index: int) -> None:
    for column_index, title in enumerate(COLUMN_HEADERS, start=1):
        cell = sheet.cell(row=row_index, column=column_index, value=title)
        cell.font = Font(bold=True, size=11, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="404040")
        cell.alignment = Alignment(vertical="center", wrap_text=True)


def write_cluster_block(
    sheet: Any, row_index: int, record: dict[str, Any], fill_color: str
) -> int:
    """Write one cluster block; return the next free row index."""
    medoid = record["medoid"]
    arm_mix = ", ".join(
        f"{ARM_LABELS[arm]}:{count}"
        for arm, count in record["arm_mix"].items()
        if count
    )
    header_values = [
        f"Cluster {record['label']}  (n={record['size']}; {arm_mix})",
        medoid["trial"],
        ARM_LABELS.get(medoid["arm"], medoid["arm"]),
        "1.000  (MEDOID)",
        medoid["text"],
    ]
    header_font = Font(bold=True, size=12, name="Cambria", color="000000")
    fill = PatternFill("solid", fgColor=fill_color)
    for column_index, value in enumerate(header_values, start=1):
        cell = sheet.cell(row=row_index, column=column_index, value=value)
        cell.font = header_font
        cell.fill = fill
        cell.alignment = Alignment(
            vertical="top", wrap_text=(column_index == 5)
        )
    row_index += 1

    rank = 1
    for member in record["members"]:
        if member["is_medoid"]:
            continue  # medoid already shown in the distinguished header row
        values = [
            rank,
            member["trial"],
            ARM_LABELS.get(member["arm"], member["arm"]),
            round(member["cosine_to_medoid"], 6),
            member["text"],
        ]
        for column_index, value in enumerate(values, start=1):
            cell = sheet.cell(row=row_index, column=column_index, value=value)
            cell.alignment = Alignment(
                vertical="top", wrap_text=(column_index == 5)
            )
        rank += 1
        row_index += 1
    return row_index + 1  # blank spacer row between clusters


def write_scenario_sheet(sheet: Any, scenario: dict[str, Any]) -> None:
    for column_index, width in enumerate(COLUMN_WIDTHS, start=1):
        sheet.column_dimensions[get_column_letter(column_index)].width = width
    style_column_header(sheet, 1)
    sheet.freeze_panes = "A2"
    row_index = 2
    for cluster_index, record in enumerate(scenario["records"]):
        fill_color = HEADER_FILLS[cluster_index % len(HEADER_FILLS)]
        row_index = write_cluster_block(sheet, row_index, record, fill_color)


def write_requirement_sheet(
    sheet: Any,
    families: dict[str, dict[str, Any]],
    categories: dict[str, str],
) -> None:
    for column_index, width in enumerate(COLUMN_WIDTHS, start=1):
        sheet.column_dimensions[get_column_letter(column_index)].width = width
    style_column_header(sheet, 1)
    sheet.freeze_panes = "A2"
    row_index = 2
    for family in FAMILIES:
        if family not in families:
            continue
        clustered = families[family]
        category = categories.get(family, "")
        section = sheet.cell(
            row=row_index,
            column=1,
            value=(
                f"SCENARIO FAMILY {family}"
                + (f"  \u2014  {category}" if category else "")
                + f"  ({len(clustered['records'])} requirement clusters)"
            ),
        )
        section.font = Font(bold=True, size=13, color="FFFFFF")
        section.fill = PatternFill("solid", fgColor=FAMILY_FILL)
        section.alignment = Alignment(vertical="center")
        for column_index in range(2, len(COLUMN_HEADERS) + 1):
            filler = sheet.cell(row=row_index, column=column_index, value="")
            filler.fill = PatternFill("solid", fgColor=FAMILY_FILL)
        row_index += 1
        for cluster_index, record in enumerate(clustered["records"]):
            fill_color = HEADER_FILLS[cluster_index % len(HEADER_FILLS)]
            row_index = write_cluster_block(
                sheet, row_index, record, fill_color
            )
        row_index += 1


def write_legend_sheet(sheet: Any, meta: dict[str, Any]) -> None:
    sheet.column_dimensions["A"].width = 34
    sheet.column_dimensions["B"].width = 120
    title = sheet.cell(row=1, column=1, value=f"{meta['title']} cluster tables — notes")
    title.font = Font(bold=True, size=14)
    rows = [
        ("Product", meta["title"]),
        ("Experiment id", meta["experiment_id"]),
        ("Embedding model", EMBEDDING_MODEL),
        ("Distance", "cosine distance (1 - cosine similarity)"),
        ("Clustering type", "emergent hierarchical agglomerative clustering (HAC)"),
        ("Linkage", "AVERAGE linkage"),
        ("Scenario similarity threshold", repr(meta["scenario_threshold"])),
        ("Requirement similarity threshold", repr(meta["requirement_threshold"])),
        ("Requirement stage", "end-to-end workflow (requirements-end-to-end)"),
        ("Requirement grouping", "clustered independently within each frozen scenario family (M01-M04)"),
        (
            "Entity pooling",
            "all confirmatory entities pooled across the three model arms and all "
            "trials; each member row records its originating trial id and arm/model",
        ),
        ("Model arms", ", ".join(ARM_LABELS[arm] for arm in CONFIRMATORY_ARMS)),
        ("Trials per arm", str(meta["trials_per_arm"])),
        (
            "Medoid definition",
            "cluster member minimising summed cosine distance to the other members "
            "(shown in the distinguished header row of each cluster block)",
        ),
        (
            "Cluster label ordering",
            "letters A, B, C, ... assigned by cluster size (largest first); "
            "requirement labels restart per scenario family",
        ),
        ("Scenario clusters (pooled)", str(meta["scenario_cluster_count"])),
        (
            "Requirement clusters per family (pooled)",
            "; ".join(
                f"{family}={count}"
                for family, count in meta["requirement_cluster_counts"].items()
            ),
        ),
        ("Scenario entities", str(meta["scenario_entity_count"])),
        ("Requirement entities", str(meta["requirement_entity_count"])),
        (
            "Cross-reference",
            "cluster letters match the appendix figures in "
            "paper/figures/cluster_appendix/ exactly",
        ),
        ("Source database", meta["database"]),
        ("Generated at (UTC)", meta["generated_at"]),
        (
            "Caveat",
            "These are emergent clusters of generated entities; they are not "
            "SME-authored ground truth. Cluster granularity depends on the "
            "calibrated threshold and the embedding model.",
        ),
    ]
    for offset, (key, value) in enumerate(rows, start=3):
        key_cell = sheet.cell(row=offset, column=1, value=key)
        key_cell.font = Font(bold=True)
        key_cell.alignment = Alignment(vertical="top")
        value_cell = sheet.cell(row=offset, column=2, value=value)
        value_cell.alignment = Alignment(vertical="top", wrap_text=True)


# --- Figures ------------------------------------------------------------------
def palette(count: int) -> list[Any]:
    colours: list[Any] = []
    for name in ("tab20", "tab20b", "tab20c"):
        colours.extend(matplotlib.colormaps[name].colors)
    if count <= len(colours):
        return colours[:count]
    repeats = (count // len(colours)) + 1
    return (colours * repeats)[:count]


def draw_clusters(axis: Any, clustered: dict[str, Any]) -> None:
    coordinates = clustered["coordinates"]
    point_label = clustered["point_label"]
    records = clustered["records"]
    label_to_colour = {
        record["label"]: colour
        for record, colour in zip(records, palette(len(records)))
    }
    colours = [label_to_colour[label] for label in point_label]

    # Fix axis limits (with margin) before placing labels so the greedy
    # anti-overlap search operates in the final data coordinate system.
    x_values = coordinates[:, 0]
    y_values = coordinates[:, 1]
    x_span = float(x_values.max() - x_values.min()) or 1.0
    y_span = float(y_values.max() - y_values.min()) or 1.0
    axis.set_xlim(x_values.min() - 0.10 * x_span, x_values.max() + 0.10 * x_span)
    axis.set_ylim(y_values.min() - 0.10 * y_span, y_values.max() + 0.12 * y_span)

    axis.scatter(
        x_values, y_values, c=colours, s=13, alpha=0.5, linewidths=0.0, zorder=2
    )
    for record in records:
        medoid = record["medoid"]
        axis.scatter(
            [medoid["coord"][0]],
            [medoid["coord"][1]],
            marker="*",
            s=140,
            facecolor=label_to_colour[record["label"]],
            edgecolor="black",
            linewidths=0.7,
            zorder=4,
        )
    place_labels(axis, records, 7.0 if len(records) > 30 else 9.0)


def place_labels(axis: Any, records: list[dict[str, Any]], fontsize: float) -> None:
    """Greedily place each cluster's letter near its medoid without overlap.

    Records are already ordered largest-first, so larger clusters keep the
    position closest to their medoid; smaller clusters are nudged outward along
    a coarse spiral. A thin leader line links a displaced label to its medoid.
    Every cluster receives exactly one letter, matching the Excel workbook.
    """
    x_low, x_high = axis.get_xlim()
    y_low, y_high = axis.get_ylim()
    min_dx = 0.030 * (x_high - x_low)
    min_dy = 0.030 * (y_high - y_low)
    placed: list[tuple[float, float]] = []
    for record in records:
        medoid_x, medoid_y = record["medoid"]["coord"]
        label_x, label_y = medoid_x, medoid_y
        for radius_step in range(0, 9):
            angles = [0.0] if radius_step == 0 else [k * 45.0 for k in range(8)]
            positioned = False
            for angle in angles:
                candidate_x = (
                    medoid_x + math.cos(math.radians(angle)) * radius_step * min_dx
                )
                candidate_y = (
                    medoid_y + math.sin(math.radians(angle)) * radius_step * min_dy
                )
                if all(
                    abs(candidate_x - px) >= min_dx or abs(candidate_y - py) >= min_dy
                    for px, py in placed
                ):
                    label_x, label_y = candidate_x, candidate_y
                    positioned = True
                    break
            if positioned:
                break
        placed.append((label_x, label_y))
        if abs(label_x - medoid_x) > 1e-9 or abs(label_y - medoid_y) > 1e-9:
            axis.plot(
                [medoid_x, label_x],
                [medoid_y, label_y],
                color="0.65",
                linewidth=0.4,
                zorder=3,
            )
        axis.annotate(
            record["label"],
            (label_x, label_y),
            fontsize=fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6,
            bbox=dict(
                boxstyle="round,pad=0.1",
                facecolor="white",
                edgecolor="none",
                alpha=0.78,
            ),
        )


def render_scenario_figure(
    product_meta: dict[str, Any], scenario: dict[str, Any]
) -> None:
    figure, axis = plt.subplots(figsize=(11.5, 9.0))
    draw_clusters(axis, scenario)
    explained = scenario["explained_variance"]
    axis.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% var)")
    axis.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% var)")
    axis.set_title(
        f"{product_meta['title']} \u2014 emergent scenario clusters (appendix)",
        fontsize=13,
        fontweight="bold",
    )
    caption = (
        f"2-D PCA (NumPy SVD) of {EMBEDDING_MODEL} embeddings; emergent HAC, "
        f"AVERAGE linkage, cosine distance; scenario threshold "
        f"t={product_meta['scenario_threshold']}. "
        f"{scenario['entity_count']} scenarios pooled across "
        f"{len(CONFIRMATORY_ARMS)} arms \u00d7 {product_meta['trials_per_arm']} "
        f"trials into {len(scenario['records'])} clusters. Stars mark medoids; "
        f"letters cross-reference the '{product_meta['title']}' workbook "
        f"'Scenario clusters' sheet."
    )
    figure.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8, wrap=True)
    figure.subplots_adjust(bottom=0.14)
    save_figure(figure, f"{product_meta['product']}_scenario_clusters")


def render_requirement_figures(
    product_meta: dict[str, Any],
    families: dict[str, dict[str, Any]],
    categories: dict[str, str],
) -> list[str]:
    """One large figure per scenario family (dense families need the room)."""
    stems: list[str] = []
    for family in FAMILIES:
        if family not in families:
            continue
        clustered = families[family]
        figure, axis = plt.subplots(figsize=(12.5, 10.5))
        draw_clusters(axis, clustered)
        explained = clustered["explained_variance"]
        category = categories.get(family, "")
        axis.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% var)")
        axis.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% var)")
        axis.set_title(
            f"{product_meta['title']} \u2014 emergent requirement clusters "
            f"\u2014 family {family}"
            + (f" ({category})" if category else "")
            + f"\n{len(clustered['records'])} clusters; "
            f"n={clustered['entity_count']} requirements pooled across "
            f"{len(CONFIRMATORY_ARMS)} arms \u00d7 "
            f"{product_meta['trials_per_arm']} trials",
            fontsize=11,
            fontweight="bold",
        )
        caption = (
            f"2-D PCA (NumPy SVD) of {EMBEDDING_MODEL} embeddings; emergent HAC, "
            f"AVERAGE linkage, cosine distance; requirement threshold "
            f"t={product_meta['requirement_threshold']}. Independent PCA of "
            f"frozen scenario family {family}. Stars mark medoids; letters "
            f"cross-reference the 'Requirement clusters' sheet, {family} section."
        )
        figure.text(
            0.5, 0.012, caption, ha="center", va="bottom", fontsize=8, wrap=True
        )
        figure.subplots_adjust(bottom=0.11)
        stem = f"{product_meta['product']}_requirement_clusters_{family}"
        save_figure(figure, stem)
        stems.append(stem)
    return stems


def save_figure(figure: Any, stem: str) -> None:
    OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)
    for extension in FIGURE_FORMATS:
        path = OUTPUT_FIGURES / f"{stem}.{extension}"
        kwargs: dict[str, Any] = {"metadata": {"Creator": Path(__file__).name}}
        if extension == "png":
            kwargs["dpi"] = 300
        figure.savefig(path, format=extension, **kwargs)
    plt.close(figure)


# --- Orchestration ------------------------------------------------------------
def build_product(product: str) -> dict[str, Any]:
    config = PRODUCTS[product]
    paths = experiment_paths(str(config["experiment_id"]))
    connection = open_readonly(paths.database)
    try:
        scenario_entities, scenario_vectors = load_scenario_entities(
            connection, paths
        )
        requirement_sets = load_requirement_entities(connection, paths)
    finally:
        connection.close()
    categories = family_categories(paths)

    scenario = cluster_entity_set(
        scenario_entities, scenario_vectors, config["scenario_threshold"]
    )
    scenario["entity_count"] = len(scenario_entities)

    families: dict[str, dict[str, Any]] = {}
    for family, (entities, vectors) in requirement_sets.items():
        clustered = cluster_entity_set(
            entities, vectors, config["requirement_threshold"]
        )
        clustered["entity_count"] = len(entities)
        families[family] = clustered

    product_meta = {
        "product": product,
        "title": config["title"],
        "experiment_id": str(config["experiment_id"]),
        "scenario_threshold": config["scenario_threshold"],
        "requirement_threshold": config["requirement_threshold"],
        "trials_per_arm": len(scenario_entities) // (len(CONFIRMATORY_ARMS) * 4),
        "database": str(paths.database.relative_to(REPO_ROOT).as_posix()),
        "generated_at": now_iso(),
        "scenario_entity_count": len(scenario_entities),
        "requirement_entity_count": sum(
            clustered["entity_count"] for clustered in families.values()
        ),
        "scenario_cluster_count": len(scenario["records"]),
        "requirement_cluster_counts": {
            family: len(families[family]["records"])
            for family in FAMILIES
            if family in families
        },
    }

    # --- workbook ---
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    write_scenario_sheet(workbook.create_sheet("Scenario clusters"), scenario)
    write_requirement_sheet(
        workbook.create_sheet("Requirement clusters"), families, categories
    )
    write_legend_sheet(workbook.create_sheet("Legend"), product_meta)
    OUTPUT_TABLES.mkdir(parents=True, exist_ok=True)
    workbook_path = OUTPUT_TABLES / f"{product}_cluster_tables.xlsx"
    workbook.save(workbook_path)

    # --- figures ---
    render_scenario_figure(product_meta, scenario)
    requirement_stems = render_requirement_figures(
        product_meta, families, categories
    )
    product_meta["figure_stems"] = [
        f"{product}_scenario_clusters",
        *requirement_stems,
    ]

    # --- manifest (provenance + verification aid) ---
    manifest = {
        **product_meta,
        "scenario_clusters": [
            {
                "label": record["label"],
                "size": record["size"],
                "arm_mix": record["arm_mix"],
                "medoid_entity_id": record["medoid"]["entity_id"],
                "medoid_trial": record["medoid"]["trial"],
                "medoid_arm": record["medoid"]["arm"],
                "medoid_text": record["medoid"]["text"],
            }
            for record in scenario["records"]
        ],
        "requirement_clusters": {
            family: [
                {
                    "label": record["label"],
                    "size": record["size"],
                    "arm_mix": record["arm_mix"],
                    "medoid_entity_id": record["medoid"]["entity_id"],
                    "medoid_trial": record["medoid"]["trial"],
                    "medoid_arm": record["medoid"]["arm"],
                    "medoid_text": record["medoid"]["text"],
                }
                for record in families[family]["records"]
            ]
            for family in FAMILIES
            if family in families
        },
    }
    manifest_path = OUTPUT_TABLES / f"{product}_cluster_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(
        f"[{product}] scenarios: {product_meta['scenario_entity_count']} entities "
        f"-> {product_meta['scenario_cluster_count']} clusters; "
        f"requirements per family: {product_meta['requirement_cluster_counts']}"
    )
    print(f"[{product}] workbook: {workbook_path}")
    print(f"[{product}] manifest: {manifest_path}")
    return product_meta


def main() -> int:
    summaries = {}
    for product in PRODUCTS:
        summaries[product] = build_product(product)
    print("\nSummary:")
    print(json.dumps(summaries, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
