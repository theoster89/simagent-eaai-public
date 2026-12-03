"""Build labelled cluster tables (Excel) and appendix cluster plots for the 2x2.

Companion to ``build_cluster_appendix.py``, for the completed JUICER
requirement-generation architecture ablation (Iteration x Evidence, 50 paired
trials P005-P054, 16 requirements per trial, 800 requirements per arm).

For each of the four arms (``loop_rag``, ``loop_norag``, ``single_rag``,
``single_norag``) and each frozen scenario family (``M01``-``M04``) this script:

  * pools that arm's 800 requirements and clusters them *within* each frozen
    scenario family at the locked juicer requirement threshold,
  * computes each cluster's medoid in full embedding space,
  * writes one formatted ``.xlsx`` workbook (one sheet per arm, plus a Legend
    and a cross-arm summary), and
  * writes 16 labelled 2-D PCA panels (SVG + PDF + 300-DPI PNG).

Cluster letter labels are assigned once, in memory, and used for the workbook,
the figures, the manifest and the point map, so they always match exactly.

Two structural differences from the juicer/gripper appendix:

  * There are no generated scenarios to cluster. The ablation feeds the four
    *frozen* scenario medoids to every arm, so there is no scenario sheet and
    no scenario PCA fit; only requirement clusters apply.
  * Clustering is per arm as well as per family, because the arms are the
    manipulated factor here rather than a pooled cohort.

Reuse rather than reimplementation
----------------------------------
Clustering, medoid selection, labelling, PCA, workbook formatting and figure
rendering all come from ``build_cluster_appendix``; cohort construction,
canonicalisation and the locked constants all come from the completed ablation
analysis module. ``build_cluster_appendix`` exposes its arm vocabulary and its
figure output directory as module constants that its own functions read at call
time, so this driver rebinds exactly three of them (``CONFIRMATORY_ARMS``,
``ARM_LABELS``, ``OUTPUT_FIGURES``) to retarget the shared writers at the 2x2
cohort and at a new figure directory. Nothing in the published juicer/gripper
artifacts is read-modify-written by this script.

Zero API calls: every embedding is read from the cache the completed analysis
built. If a canonical text were missing, this script stops and reports the
count instead of embedding anything.

Security / repo rules: every path is a static repository artifact derived from
fixed constants (no user, request or argv input reaches any file operation);
all source databases are opened read-only; the SQL is SELECT-only; no
eval/exec/pickle/dynamic import is used.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = REPO_ROOT / "paper" / "cluster_tables"
for _candidate in (REPO_ROOT, TABLE_DIR):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import build_cluster_appendix as appendix  # noqa: E402
import export_pca_point_map as pointmap  # noqa: E402

from experiments.juicer_repeatability.architecture_ablation import (  # noqa: E402
    analysis,
)
from common import EMBEDDING_MODEL, experiment_paths  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

import openpyxl  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

# --- Static configuration -----------------------------------------------------
EXPERIMENT_ID = "architecture_ablation_xhigh"
PRODUCT = "juicer"
REFERENCE_EXPERIMENT_ID = "juicer_repeatability_v2"

ARM_ORDER = analysis.ARM_ORDER
FAMILIES = analysis.MEDOID_IDS
REQUIREMENT_THRESHOLD = analysis.REQUIREMENT_THRESHOLD

# Workbook sheet names, and the in-cell arm labels. The published analysis
# labels carry a "(xhigh)" suffix; it is dropped inside the workbook because
# every cell of this 2x2 ran at gpt-5.6-sol / xhigh, and the Legend states it
# once instead of repeating it on several thousand rows.
SHEET_NAMES = {
    "loop_rag": "Loop+RAG",
    "loop_norag": "Loop+NoRAG",
    "single_rag": "Single+RAG",
    "single_norag": "Single+NoRAG",
}
ARM_DEFINITIONS = {
    "loop_rag": (
        "Loop iteration (four independent per-scenario calls) with the frozen "
        "retrieved evidence bundle in context"
    ),
    "loop_norag": (
        "Loop iteration (four independent per-scenario calls) with an explicit "
        "no-evidence sentinel instead of retrieval"
    ),
    "single_rag": (
        "Single batched call covering all four scenario compartments, with the "
        "frozen retrieved evidence bundle in context"
    ),
    "single_norag": (
        "Single batched call covering all four scenario compartments, with an "
        "explicit no-evidence sentinel instead of retrieval"
    ),
}

OUTPUT_FIGURES = REPO_ROOT / "paper" / "figures" / "cluster_appendix_ablation"
WORKBOOK_PATH = TABLE_DIR / "ablation_cluster_tables.xlsx"
MANIFEST_PATH = TABLE_DIR / "ablation_cluster_manifest.json"
POINT_MAP_PATH = (
    TABLE_DIR / "pca_point_map" / "ablation_entity_point_map.csv"
)

# PCA is fitted on the raw cached vectors, exactly as build_cluster_appendix
# does: the normalisation inside cosine_matrix does not reach pca_2d.
PCA_NORMALIZATION = "none (raw cached embedding vectors)"

CSV_COLUMNS = [
    # --- the nine leading PCA-panel fields, in the established order ---
    "product",
    "scenario_id",
    "arm",
    "trial_id",
    "text_sha256",
    "pc1",
    "pc2",
    "pca_fit_id",
    "embedding_version",
    # --- identity ---
    "experiment_id",
    "run_id",
    "phase",
    "entity_type",
    "entity_id",
    "arm_label",
    "scenario_index",
    "requirement_index",
    "parent_scenario_entity_id",
    "scenario_ancestry",
    "frozen_scenario_medoid_id",
    "frozen_scenario_category",
    # --- reference-set position, carried from the completed analysis ---
    "nearest_reference_id",
    "nearest_reference_similarity",
    "nearest_reference_matched",
    # --- emergent (baseline) partition, matching workbook and figures ---
    "source_call_id",
    "baseline_cluster_id",
    "baseline_cluster_letter",
    "baseline_medoid_entity_id",
    "is_baseline_medoid",
    "baseline_cluster_size",
    "cosine_to_baseline_medoid",
    "reviewed_family_id",
    "review_status",
    "review_version",
    # --- provenance ---
    "source_sheet",
    "source_excel_row",
    "source_excel_row_kind",
    "clustering_threshold",
    "embedding_model",
    "embedding_sha256",
    "vector_dimensions",
    "vector_norm",
    "pca_normalization",
    "pca_explained_variance_pc1",
    "pca_explained_variance_pc2",
    "canonical_text",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Databases that had to fall back to a plain read-only open (see below).
IMMUTABLE_FALLBACKS: list[str] = []


def open_source_readonly(database: Path) -> sqlite3.Connection:
    """Open a source database read-only without altering a single byte of it.

    A plain ``mode=ro`` open of a WAL-mode database still writes read marks
    into the shared-memory index (``<db>-shm``), which would count as modifying
    a file under ``Output Files/``. Adding ``immutable=1`` -- the flag
    ``build_cluster_appendix.open_readonly`` already uses -- makes SQLite skip
    the WAL and shm machinery altogether. That is only sound when the
    write-ahead log holds nothing, so the WAL is checked first and the plain
    read-only open is used (and recorded) if it is ever non-empty, because
    reading around a populated WAL would return stale data.
    """
    wal = database.with_name(database.name + "-wal")
    if wal.exists() and wal.stat().st_size > 0:
        IMMUTABLE_FALLBACKS.append(database.name)
        return sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    return sqlite3.connect(
        f"file:{database.as_posix()}?mode=ro&immutable=1", uri=True
    )


def configure_shared_builders() -> None:
    """Retarget ``build_cluster_appendix``'s configuration at the 2x2 cohort.

    ``cluster_entity_set`` reads ``CONFIRMATORY_ARMS`` to tabulate each
    cluster's arm mix, ``write_cluster_block`` reads ``ARM_LABELS`` to render
    it, and ``save_figure`` reads ``OUTPUT_FIGURES``. All three are module
    constants read at call time, so rebinding them here is how the shared
    writers are pointed at this experiment without duplicating their bodies.
    This process never writes the juicer/gripper artifacts, so the published
    appendix is unaffected.
    """
    appendix.CONFIRMATORY_ARMS = tuple(ARM_ORDER)
    appendix.ARM_LABELS = dict(SHEET_NAMES)
    appendix.OUTPUT_FIGURES = OUTPUT_FIGURES
    # The ablation module's loaders are reused verbatim; only the connection
    # helper they call is strengthened, so no source byte is touched.
    analysis.open_readonly = open_source_readonly


# --- Cohort ------------------------------------------------------------------
def load_cohort() -> tuple[list[Any], dict[str, dict[str, Any]]]:
    """The 3,200 ablation requirements plus the frozen per-trial scenarios.

    Both come from the completed analysis module, so the canonical text is
    ``canonical_requirement(requirement, medoid_id)`` (with its
    ``scenario_cluster: <medoid_id>`` prefix) and the arm/trial coverage
    assertions it already enforces apply here unchanged.
    """
    trials = analysis.load_frozen_trials()
    records = analysis.load_all_requirements()
    return records, trials


def frozen_scenario_index(
    trials: dict[str, dict[str, Any]]
) -> dict[tuple[str, int], dict[str, Any]]:
    return {
        (perturbation_id, int(scenario["scenario_index"])): scenario
        for perturbation_id, trial in trials.items()
        for scenario in trial["scenarios"]
    }


def load_cached_vectors(records: list[Any]) -> dict[str, np.ndarray]:
    """Read the completed analysis's embedding cache, read-only.

    Makes no API calls. If any canonical text is absent the caller is told the
    exact count and the run stops; a partial cohort is never clustered.
    """
    wanted = {record.text_key for record in records}
    connection = open_source_readonly(analysis.EMBEDDING_CACHE)
    try:
        rows = connection.execute(
            "SELECT text_sha256, dimensions, vector_json"
            " FROM requirement_embeddings WHERE model = ?",
            (EMBEDDING_MODEL,),
        ).fetchall()
    finally:
        connection.close()
    vectors: dict[str, np.ndarray] = {}
    for text_sha256, dimensions, vector_json in rows:
        key = str(text_sha256)
        if key not in wanted:
            continue
        vector = np.asarray(json.loads(vector_json), dtype=np.float64)
        if vector.shape[0] != int(dimensions):
            raise ValueError(f"{key}: vector length disagrees with dimensions")
        vectors[key] = vector
    missing = sorted(wanted - set(vectors))
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(wanted)} canonical texts are missing from "
            f"{analysis.EMBEDDING_CACHE.name}. Stopping without embedding "
            f"anything. First missing text_sha256: {missing[0]}"
        )
    dimensions_seen = {vector.shape[0] for vector in vectors.values()}
    if len(dimensions_seen) != 1:
        raise ValueError(f"inconsistent dimensions: {sorted(dimensions_seen)}")
    return vectors


def build_arm_family_sets(
    records: list[Any], vectors: dict[str, np.ndarray]
) -> dict[str, dict[str, tuple[list[dict[str, Any]], np.ndarray]]]:
    """Group the cohort into one independent cluster/PCA cohort per arm+family.

    Entities are ordered by (trial, scenario_index, requirement_index), which
    is the order the completed analysis clustered them in. Keeping that order
    makes the similarity matrices bit-identical to the ones behind
    ``pooled_descriptives.csv``, so the cluster counts reconcile exactly. (The
    juicer/gripper appendix orders by entity id instead; it has no published
    cluster-count artifact to reconcile against.)
    """
    grouped: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for record in records:
        grouped[(record.arm, record.medoid_id)].append(record)

    result: dict[str, dict[str, tuple[list[dict[str, Any]], np.ndarray]]] = {}
    for arm in ARM_ORDER:
        per_family: dict[str, tuple[list[dict[str, Any]], np.ndarray]] = {}
        for family in FAMILIES:
            ordered = sorted(
                grouped[(arm, family)],
                key=lambda row: (
                    row.perturbation_id,
                    row.scenario_index,
                    row.requirement_index,
                ),
            )
            if not ordered:
                raise ValueError(f"{arm}/{family}: empty cohort")
            entities = [
                {
                    # The four keys build_cluster_appendix's writers consume.
                    "entity_id": record.entity_id,
                    "arm": record.arm,
                    "trial": record.perturbation_id,
                    "text": record.canonical_text,
                    # Extra identity carried through for the point map.
                    "record": record,
                }
                for record in ordered
            ]
            matrix = np.asarray(
                [vectors[record.text_key] for record in ordered],
                dtype=np.float64,
            )
            per_family[family] = (entities, matrix)
        result[arm] = per_family
    return result


# --- Workbook: legend and cross-arm summary -----------------------------------
def write_key_value_sheet(sheet: Any, title: str, rows: list[tuple[str, str]]) -> None:
    sheet.column_dimensions["A"].width = 38
    sheet.column_dimensions["B"].width = 124
    heading = sheet.cell(row=1, column=1, value=title)
    heading.font = Font(bold=True, size=14)
    for offset, (key, value) in enumerate(rows, start=3):
        key_cell = sheet.cell(row=offset, column=1, value=key)
        key_cell.font = Font(bold=True)
        key_cell.alignment = Alignment(vertical="top", wrap_text=True)
        value_cell = sheet.cell(row=offset, column=2, value=value)
        value_cell.alignment = Alignment(vertical="top", wrap_text=True)


def legend_rows(meta: dict[str, Any]) -> list[tuple[str, str]]:
    cluster_counts = meta["cluster_counts"]
    entity_counts = meta["entity_counts"]
    rows: list[tuple[str, str]] = [
        ("Experiment id", EXPERIMENT_ID),
        ("Product", "JUICER (citrus juicer assembly)"),
        (
            "Design",
            "paired 2x2 factorial crossing Iteration (Loop vs Single) with "
            "Evidence (RAG vs NoRAG) over the 50 paired trials P005-P054; "
            "16 requirements per trial (4 scenarios x 4 requirements), so 800 "
            "requirements per arm and 3,200 in total",
        ),
        (
            "Generator (all four arms)",
            "gpt-5.6-sol, reasoning_effort=xhigh, max_output_tokens=128000; "
            "model and effort are held constant, so this ablation is not "
            "effort-confounded and the arm labels in the sheets omit '(xhigh)'",
        ),
    ]
    for arm in ARM_ORDER:
        rows.append(
            (
                f"Arm \u2014 {SHEET_NAMES[arm]} (sheet '{SHEET_NAMES[arm]}')",
                f"{ARM_DEFINITIONS[arm]}. Storage key '{arm}'. "
                f"Source: {analysis.ARM_SOURCES[arm]}",
            )
        )
    rows.extend(
        [
            ("Embedding model", EMBEDDING_MODEL),
            ("Embedding dimensions", str(meta["vector_dimensions"])),
            (
                "Embedding provenance",
                "every vector was read from the cache the completed analysis "
                "built (" + meta["embedding_cache"] + "), opened read-only; "
                "this workbook made zero embedding or generation API calls",
            ),
            ("Distance", "cosine distance (1 - cosine similarity)"),
            (
                "Clustering type",
                "emergent hierarchical agglomerative clustering (HAC), AVERAGE "
                "linkage, via experiments.juicer_repeatability.analyze."
                "average_link_clusters (the canonical study clusterer)",
            ),
            (
                "Requirement similarity threshold (locked)",
                repr(REQUIREMENT_THRESHOLD)
                + " \u2014 the juicer requirement threshold, reused unchanged; "
                "it is never recalibrated here",
            ),
            (
                "Clustering scope",
                "independently per arm and per frozen scenario family "
                "(M01-M04), so there are 16 independent cluster cohorts; "
                "cross-family and cross-arm pairs are never formed",
            ),
            (
                "Canonical text",
                "experiments.juicer_repeatability.analyze."
                "canonical_requirement(requirement, medoid_id), which prefixes "
                "'scenario_cluster: <medoid_id>'; the text shown in column E "
                "is exactly the string that was embedded",
            ),
            (
                "Frozen scenario families",
                "the ablation feeds the four frozen juicer scenario medoids to "
                "every arm, so no scenarios were generated and there is no "
                "scenario-cluster sheet. Each trial's scenario->family "
                "assignment is recovered from frozen_inputs.jsonl and is "
                "identical in all four arms. Families: "
                + "; ".join(
                    f"{family}={meta['categories'].get(family, '')}"
                    for family in FAMILIES
                ),
            ),
            (
                "Medoid definition",
                "the cluster member minimising summed cosine distance to the "
                "other members, with ties broken on the smallest matrix "
                "position. It occupies the filled, bold Cambria header row of "
                "each cluster block. Medoids are computed in full embedding "
                "space, never in PCA space",
            ),
            (
                "Member ordering",
                "within a cluster block the medoid comes first, then the other "
                "members ranked by cosine similarity to the medoid, descending",
            ),
            (
                "Cluster label ordering",
                "letters A, B, C, ... are assigned by cluster size (largest "
                "first), ties broken on the medoid's entity id. Letters restart "
                "within each arm and each scenario family. One in-memory "
                "labelling pass feeds this workbook, the figures, the manifest "
                "and the point map, so the letters match exactly everywhere",
            ),
            (
                "Entities per family (identical in every arm)",
                "; ".join(
                    f"{family}={entity_counts[ARM_ORDER[0]][family]}"
                    for family in FAMILIES
                )
                + f"; total per arm={sum(entity_counts[ARM_ORDER[0]].values())}",
            ),
        ]
    )
    for arm in ARM_ORDER:
        rows.append(
            (
                f"Clusters \u2014 {SHEET_NAMES[arm]}",
                "; ".join(
                    f"{family}={cluster_counts[arm][family]}"
                    for family in FAMILIES
                )
                + f"; total={sum(cluster_counts[arm].values())}"
                + f" over {sum(entity_counts[arm].values())} requirements",
            )
        )
    rows.extend(
        [
            (
                "Cross-arm comparison",
                "see the 'Cross-arm summary' sheet. Lower cluster counts mean "
                "greater repeatability, not better engineering content",
            ),
            (
                "Figures",
                "paper/figures/cluster_appendix_ablation/ holds one labelled "
                "2-D PCA panel per arm per family (16 panels) in SVG, PDF and "
                "300-dpi PNG. Stars mark medoids and the letters cross-"
                "reference these sheets exactly",
            ),
            (
                "Per-entity point map",
                "paper/cluster_tables/pca_point_map/"
                "ablation_entity_point_map.csv gives every requirement's PCA "
                "coordinate, cluster letter, workbook row and provenance",
            ),
            ("Manifest", "paper/cluster_tables/ablation_cluster_manifest.json"),
        ]
    )
    for key, value in meta["source_databases"].items():
        rows.append(
            (
                f"Source database \u2014 {key}",
                f"{value['path']} (opened read-only, mode=ro); "
                f"sha256 {value['sha256']}",
            )
        )
    rows.extend(
        [
            (
                "Supporting frozen inputs",
                f"{meta['frozen_inputs']['path']}; sha256 "
                f"{meta['frozen_inputs']['sha256']}",
            ),
            (
                "Reconciliation",
                meta["reconciliation_summary"],
            ),
            (
                "Determinism",
                "no stochastic step enters this build: the clustering, medoid "
                "selection, label ordering and PCA are all deterministic given "
                "the cached vectors and the fixed entity order "
                "(trial, scenario_index, requirement_index). Rerunning "
                "overwrites the same artifacts with the same content apart from "
                "the generation timestamp",
            ),
            ("Generated at (UTC)", meta["generated_at"]),
            (
                "Caveat \u2014 emergent, not ground truth",
                "These are emergent clusters of generated requirements, not "
                "SME-authored ground truth. Cluster granularity depends on the "
                "calibrated threshold and the embedding model: a different "
                "threshold or a different embedding model would split or merge "
                "these clusters differently. Nothing here measures engineering "
                "correctness, completeness or quality",
            ),
            (
                "Caveat \u2014 medoid space",
                "Medoids are computed in full embedding space (3,072 "
                "dimensions), never in PCA space, so a panel's star is the "
                "true medoid even where the 2-D projection makes another point "
                "look more central",
            ),
            (
                "Caveat \u2014 PCA normalisation",
                "The PCA is fitted on the raw cached vectors, whose norms are "
                "near but not exactly unit, while the clustering runs on the "
                "L2-normalised vectors produced inside cosine_matrix. Panel "
                "geometry and clustering geometry therefore differ very "
                "slightly. Observed vector norms in this cohort span "
                f"{meta['vector_norm_summary']['min']:.6f} to "
                f"{meta['vector_norm_summary']['max']:.6f}. Each requirement "
                "family and arm is an independent PCA fit; coordinates are "
                "never merged or compared across fits",
            ),
        ]
    )
    return rows


def write_cross_arm_sheet(sheet: Any, meta: dict[str, Any]) -> None:
    cluster_counts = meta["cluster_counts"]
    entity_counts = meta["entity_counts"]
    published = meta["published_cluster_counts"]

    sheet.column_dimensions["A"].width = 34
    for index in range(2, 2 + len(ARM_ORDER)):
        sheet.column_dimensions[get_column_letter(index)].width = 18

    title = sheet.cell(
        row=1,
        column=1,
        value="Emergent requirement clusters per arm per frozen scenario family",
    )
    title.font = Font(bold=True, size=14)
    subtitle = sheet.cell(
        row=2,
        column=1,
        value=(
            f"AVERAGE-linkage HAC on cosine distance at the locked threshold "
            f"{REQUIREMENT_THRESHOLD}; {EMBEDDING_MODEL}. Lower is more "
            f"repeatable. Letters in each arm sheet are independent."
        ),
    )
    subtitle.alignment = Alignment(wrap_text=False)

    row_index = 4

    def banner(text: str) -> None:
        nonlocal row_index
        cell = sheet.cell(row=row_index, column=1, value=text)
        cell.font = Font(bold=True, size=12, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=appendix.FAMILY_FILL)
        cell.alignment = Alignment(vertical="center")
        for column in range(2, 2 + len(ARM_ORDER)):
            filler = sheet.cell(row=row_index, column=column, value="")
            filler.fill = PatternFill("solid", fgColor=appendix.FAMILY_FILL)
        row_index += 1

    def header() -> None:
        nonlocal row_index
        values = ["Scenario family", *(SHEET_NAMES[arm] for arm in ARM_ORDER)]
        for column, value in enumerate(values, start=1):
            cell = sheet.cell(row=row_index, column=column, value=value)
            cell.font = Font(bold=True, size=11, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="404040")
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        row_index += 1

    banner("CLUSTER COUNTS (K)")
    header()
    for family in FAMILIES:
        category = meta["categories"].get(family, "")
        label = f"{family}  \u2014  {category}" if category else family
        sheet.cell(row=row_index, column=1, value=label)
        for column, arm in enumerate(ARM_ORDER, start=2):
            sheet.cell(
                row=row_index, column=column, value=cluster_counts[arm][family]
            )
        row_index += 1
    total = sheet.cell(row=row_index, column=1, value="Total K (all four families)")
    total.font = Font(bold=True)
    for column, arm in enumerate(ARM_ORDER, start=2):
        cell = sheet.cell(
            row=row_index,
            column=column,
            value=sum(cluster_counts[arm].values()),
        )
        cell.font = Font(bold=True)
    row_index += 2

    banner("ENTITY COUNTS (REQUIREMENTS CLUSTERED)")
    header()
    for family in FAMILIES:
        sheet.cell(row=row_index, column=1, value=family)
        for column, arm in enumerate(ARM_ORDER, start=2):
            sheet.cell(
                row=row_index, column=column, value=entity_counts[arm][family]
            )
        row_index += 1
    total = sheet.cell(row=row_index, column=1, value="Total requirements per arm")
    total.font = Font(bold=True)
    for column, arm in enumerate(ARM_ORDER, start=2):
        cell = sheet.cell(
            row=row_index, column=column, value=sum(entity_counts[arm].values())
        )
        cell.font = Font(bold=True)
    row_index += 2

    banner("MEAN CLUSTER SIZE (REQUIREMENTS PER CLUSTER)")
    header()
    for family in FAMILIES:
        sheet.cell(row=row_index, column=1, value=family)
        for column, arm in enumerate(ARM_ORDER, start=2):
            sheet.cell(
                row=row_index,
                column=column,
                value=round(
                    entity_counts[arm][family] / cluster_counts[arm][family], 3
                ),
            )
        row_index += 1
    row_index += 1

    banner("CROSS-CHECK AGAINST THE COMPLETED ANALYSIS")
    header()
    for family in FAMILIES:
        sheet.cell(
            row=row_index,
            column=1,
            value=f"{family}: pooled_descriptives.csv clusters",
        )
        for column, arm in enumerate(ARM_ORDER, start=2):
            sheet.cell(
                row=row_index, column=column, value=published[arm][family]
            )
        row_index += 1
    agree = sheet.cell(row=row_index, column=1, value="Recomputed counts agree")
    agree.font = Font(bold=True)
    for column, arm in enumerate(ARM_ORDER, start=2):
        matches = all(
            cluster_counts[arm][family] == published[arm][family]
            for family in FAMILIES
        )
        cell = sheet.cell(
            row=row_index, column=column, value="yes" if matches else "NO"
        )
        cell.font = Font(bold=True)
    row_index += 2

    note = sheet.cell(
        row=row_index,
        column=1,
        value=(
            "These are pooled descriptive counts over each arm's 800 "
            "requirements. They are not per-trial quantities and carry no "
            "paired statistical test here; the factorial analysis lives in "
            "Output Files/Repeatability/architecture_ablation_xhigh/reports/."
        ),
    )
    note.alignment = Alignment(wrap_text=False)


# --- Figures ------------------------------------------------------------------
def render_arm_family_figure(
    arm: str, family: str, clustered: dict[str, Any], category: str
) -> str:
    """One labelled PCA panel, drawn by the shared ``draw_clusters``."""
    figure, axis = plt.subplots(figsize=(12.5, 10.5))
    appendix.draw_clusters(axis, clustered)
    explained = clustered["explained_variance"]
    axis.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% var)")
    axis.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% var)")
    axis.set_title(
        f"JUICER 2\u00d72 architecture ablation \u2014 {SHEET_NAMES[arm]} "
        f"\u2014 emergent requirement clusters \u2014 family {family}"
        + (f" ({category})" if category else "")
        + f"\n{len(clustered['records'])} clusters; "
        f"n={clustered['entity_count']} requirements pooled across 50 trials "
        f"(P005-P054)",
        fontsize=11,
        fontweight="bold",
    )
    caption = (
        f"Arm {SHEET_NAMES[arm]} ({ARM_DEFINITIONS[arm][0].lower()}"
        f"{ARM_DEFINITIONS[arm][1:]}); frozen scenario family {family}"
        + (f" ({category})" if category else "")
        + f". Emergent HAC, AVERAGE linkage, cosine distance, locked "
        f"requirement threshold t={REQUIREMENT_THRESHOLD}. "
        f"n={clustered['entity_count']} requirements \u2192 "
        f"{len(clustered['records'])} clusters. 2-D PCA (NumPy centred SVD) of "
        f"raw cached {EMBEDDING_MODEL} vectors, fitted independently for this "
        f"arm and family; explained variance "
        f"PC1={explained[0] * 100:.1f}%, PC2={explained[1] * 100:.1f}% "
        f"(cumulative {sum(explained) * 100:.1f}%). Stars mark medoids, "
        f"computed in full embedding space. Letters cross-reference the "
        f"'{SHEET_NAMES[arm]}' sheet of ablation_cluster_tables.xlsx, "
        f"{family} section."
    )
    figure.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8, wrap=True)
    figure.subplots_adjust(bottom=0.13)
    stem = f"ablation_{arm}_requirement_clusters_{family}"
    appendix.save_figure(figure, stem)
    return stem


# --- Reconciliation -----------------------------------------------------------
def reconcile(
    records: list[Any],
    cluster_counts: dict[str, dict[str, int]],
    entity_counts: dict[str, dict[str, int]],
    problems: list[str],
) -> dict[str, Any]:
    """Check the cohort and the clustering against the completed analysis."""
    assignments = json.loads(
        (analysis.REPORTS / "requirement_assignments.json").read_text(
            encoding="utf-8"
        )
    )
    cohort_keys = {(record.arm, record.entity_id) for record in records}
    published_keys = {
        (str(row["arm"]), str(row["entity_id"])) for row in assignments
    }
    missing = published_keys - cohort_keys
    unexpected = cohort_keys - published_keys
    if missing or unexpected:
        problems.append(
            f"requirement_assignments.json: {len(missing)} entities missing "
            f"from this cohort, {len(unexpected)} unexpected"
        )

    cohort_family = {
        (record.arm, record.entity_id): record.medoid_id for record in records
    }
    published_family = {
        (str(row["arm"]), str(row["entity_id"])): str(row["scenario_family"])
        for row in assignments
    }
    family_disagreements = [
        key
        for key, value in published_family.items()
        if cohort_family.get(key) != value
    ]
    if family_disagreements:
        problems.append(
            f"requirement_assignments.json: {len(family_disagreements)} "
            f"entities disagree on scenario family"
        )

    with (analysis.REPORTS / "per_trial_metrics.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        trial_rows = list(csv.DictReader(handle))
    cohort_trials = Counter(
        (record.arm, record.perturbation_id) for record in records
    )
    published_trials = {
        (str(row["arm"]), str(row["perturbation_id"])): int(
            row["requirement_count"]
        )
        for row in trial_rows
    }
    if set(cohort_trials) != set(published_trials):
        problems.append(
            "per_trial_metrics.csv: arm/trial coverage differs from this cohort"
        )
    trial_count_disagreements = sorted(
        key
        for key, count in published_trials.items()
        if cohort_trials.get(key) != count
    )
    if trial_count_disagreements:
        problems.append(
            f"per_trial_metrics.csv: {len(trial_count_disagreements)} arm/trial "
            f"cells disagree on requirement_count, e.g. "
            f"{trial_count_disagreements[:3]}"
        )

    with (analysis.REPORTS / "pooled_descriptives.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        pooled_rows = {
            str(row["arm"]): row for row in csv.DictReader(handle)
        }
    published_clusters: dict[str, dict[str, int]] = {}
    published_entities: dict[str, dict[str, int]] = {}
    for arm in ARM_ORDER:
        row = pooled_rows.get(arm)
        if row is None:
            problems.append(f"pooled_descriptives.csv: no row for arm {arm}")
            published_clusters[arm] = {family: -1 for family in FAMILIES}
            published_entities[arm] = {family: -1 for family in FAMILIES}
            continue
        published_clusters[arm] = {
            family: int(row[f"clusters_{family}"]) for family in FAMILIES
        }
        published_entities[arm] = {
            family: int(row[f"requirements_{family}"]) for family in FAMILIES
        }
        for family in FAMILIES:
            if cluster_counts[arm][family] != published_clusters[arm][family]:
                problems.append(
                    f"{arm}/{family}: recomputed {cluster_counts[arm][family]} "
                    f"clusters but pooled_descriptives.csv records "
                    f"{published_clusters[arm][family]}"
                )
            if entity_counts[arm][family] != published_entities[arm][family]:
                problems.append(
                    f"{arm}/{family}: recomputed "
                    f"{entity_counts[arm][family]} requirements but "
                    f"pooled_descriptives.csv records "
                    f"{published_entities[arm][family]}"
                )

    return {
        "requirement_assignments_json": {
            "path": (
                analysis.REPORTS / "requirement_assignments.json"
            ).relative_to(REPO_ROOT).as_posix(),
            "published_entities": len(published_keys),
            "cohort_entities": len(cohort_keys),
            "entity_sets_identical": not missing and not unexpected,
            "scenario_family_agreement": not family_disagreements,
        },
        "per_trial_metrics_csv": {
            "path": (analysis.REPORTS / "per_trial_metrics.csv")
            .relative_to(REPO_ROOT)
            .as_posix(),
            "rows": len(trial_rows),
            "arm_trial_coverage_identical": set(cohort_trials)
            == set(published_trials),
            "requirement_count_agreement": not trial_count_disagreements,
            "requirements_per_arm": {
                arm: sum(
                    count
                    for (candidate, _), count in cohort_trials.items()
                    if candidate == arm
                )
                for arm in ARM_ORDER
            },
        },
        "pooled_descriptives_csv": {
            "path": (analysis.REPORTS / "pooled_descriptives.csv")
            .relative_to(REPO_ROOT)
            .as_posix(),
            "published_cluster_counts": published_clusters,
            "published_entity_counts": published_entities,
            "cluster_counts_identical": all(
                cluster_counts[arm][family] == published_clusters[arm][family]
                for arm in ARM_ORDER
                for family in FAMILIES
            ),
            "entity_counts_identical": all(
                entity_counts[arm][family] == published_entities[arm][family]
                for arm in ARM_ORDER
                for family in FAMILIES
            ),
        },
    }


# --- Point map ----------------------------------------------------------------
def write_point_map(rows: list[dict[str, Any]]) -> None:
    POINT_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with POINT_MAP_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_COLUMNS})


# --- Orchestration ------------------------------------------------------------
def main() -> int:
    configure_shared_builders()
    problems: list[str] = []

    records, trials = load_cohort()
    scenarios = frozen_scenario_index(trials)
    vectors = load_cached_vectors(records)
    categories = appendix.family_categories(
        experiment_paths(REFERENCE_EXPERIMENT_ID)
    )
    print(
        f"cohort: {len(records)} requirements, "
        f"{len({record.text_key for record in records})} distinct canonical "
        f"texts, 0 missing from the embedding cache"
    )

    cohorts = build_arm_family_sets(records, vectors)

    # --- one labelling pass; everything downstream reads from it -------------
    clustered: dict[str, dict[str, dict[str, Any]]] = {}
    cluster_counts: dict[str, dict[str, int]] = {}
    entity_counts: dict[str, dict[str, int]] = {}
    norms_seen: list[float] = []
    for arm in ARM_ORDER:
        clustered[arm] = {}
        cluster_counts[arm] = {}
        entity_counts[arm] = {}
        for family in FAMILIES:
            entities, matrix = cohorts[arm][family]
            result = appendix.cluster_entity_set(
                entities, matrix, REQUIREMENT_THRESHOLD
            )
            result["entity_count"] = len(entities)
            if sum(record["size"] for record in result["records"]) != len(entities):
                problems.append(f"{arm}/{family}: clustering is not a partition")
            for record in result["records"]:
                arms_in_cluster = {member["arm"] for member in record["members"]}
                if arms_in_cluster != {arm}:
                    problems.append(
                        f"{arm}/{family}/{record['label']}: cluster mixes arms "
                        f"{sorted(arms_in_cluster)}"
                    )
            clustered[arm][family] = result
            cluster_counts[arm][family] = len(result["records"])
            entity_counts[arm][family] = len(entities)
            norms_seen.extend(
                float(value) for value in np.linalg.norm(matrix, axis=1)
            )
            print(
                f"[{arm}/{family}] {len(entities)} requirements -> "
                f"{len(result['records'])} clusters"
            )

    reconciliation = reconcile(records, cluster_counts, entity_counts, problems)

    vector_dimensions = int(next(iter(vectors.values())).shape[0])
    source_databases = {
        "loop_rag (historical v2 end-to-end Sol arm)": {
            "path": analysis.V2_DB.relative_to(REPO_ROOT).as_posix(),
            "sha256": pointmap.sha256_file(analysis.V2_DB),
            "selection": (
                "stage='requirement_end_to_end', config_id='gpt-5.6-sol_xhigh', "
                "perturbation_id BETWEEN 'P005' AND 'P054', status='success' "
                "(200 calls, 4 requirements each)"
            ),
        },
        "loop_norag / single_rag / single_norag (ablation)": {
            "path": analysis.ABLATION_DB.relative_to(REPO_ROOT).as_posix(),
            "sha256": pointmap.sha256_file(analysis.ABLATION_DB),
            "selection": (
                "arm='loop_no_rag' (200 calls, column normalized_json), "
                "arm='single_rag' (50 calls, 4 scenarios x 4 requirements each), "
                "arm='single_no_rag' (50 calls)"
            ),
        },
        "embedding cache": {
            "path": analysis.EMBEDDING_CACHE.relative_to(REPO_ROOT).as_posix(),
            "sha256": pointmap.sha256_file(analysis.EMBEDDING_CACHE),
            "selection": (
                "table requirement_embeddings, keyed by the SHA-256 of the "
                "canonical text, model=" + EMBEDDING_MODEL
            ),
        },
    }

    meta: dict[str, Any] = {
        "generated_at": now_iso(),
        "cluster_counts": cluster_counts,
        "entity_counts": entity_counts,
        "published_cluster_counts": reconciliation["pooled_descriptives_csv"][
            "published_cluster_counts"
        ],
        "categories": categories,
        "vector_dimensions": vector_dimensions,
        "vector_norm_summary": {
            "min": min(norms_seen),
            "max": max(norms_seen),
            "mean": sum(norms_seen) / len(norms_seen),
        },
        "embedding_cache": analysis.EMBEDDING_CACHE.relative_to(
            REPO_ROOT
        ).as_posix(),
        "source_databases": source_databases,
        "frozen_inputs": {
            "path": analysis.FROZEN_INPUTS.relative_to(REPO_ROOT).as_posix(),
            "sha256": pointmap.sha256_file(analysis.FROZEN_INPUTS),
        },
        "reconciliation_summary": (
            "cohort, per-family composition and per-arm/per-family cluster "
            "counts all reconcile exactly with the completed analysis "
            "(reports/requirement_assignments.json, per_trial_metrics.csv and "
            "pooled_descriptives.csv)"
            if not problems
            else f"{len(problems)} discrepancy(ies) detected; see the manifest"
        ),
    }

    # --- workbook ------------------------------------------------------------
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for arm in ARM_ORDER:
        appendix.write_requirement_sheet(
            workbook.create_sheet(SHEET_NAMES[arm]), clustered[arm], categories
        )
    write_key_value_sheet(
        workbook.create_sheet("Legend"),
        "JUICER 2\u00d72 architecture ablation \u2014 emergent requirement "
        "cluster tables \u2014 notes",
        legend_rows(meta),
    )
    write_cross_arm_sheet(workbook.create_sheet("Cross-arm summary"), meta)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    workbook.save(WORKBOOK_PATH)
    print(f"workbook: {WORKBOOK_PATH}")

    # --- figures -------------------------------------------------------------
    figure_stems: dict[str, dict[str, str]] = {}
    for arm in ARM_ORDER:
        figure_stems[arm] = {}
        for family in FAMILIES:
            figure_stems[arm][family] = render_arm_family_figure(
                arm, family, clustered[arm][family], categories.get(family, "")
            )
    print(
        f"figures: {len(ARM_ORDER) * len(FAMILIES)} panels x "
        f"{len(appendix.FIGURE_FORMATS)} formats -> {OUTPUT_FIGURES}"
    )

    # --- point map -----------------------------------------------------------
    # The workbook rows are read back out of the file that was just written, so
    # the recorded row numbers are an observed correspondence rather than
    # arithmetic, exactly as export_pca_point_map establishes.
    workbook_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for arm in ARM_ORDER:
        expected = [
            item
            for family in FAMILIES
            for item in pointmap.expected_row_sequence(
                clustered[arm][family]["records"]
            )
        ]
        parsed = pointmap.parse_workbook_rows(WORKBOOK_PATH, SHEET_NAMES[arm])
        mapping, join_problems = pointmap.join_workbook(
            expected, parsed, f"{WORKBOOK_PATH.name}!{SHEET_NAMES[arm]}"
        )
        problems.extend(join_problems)
        for entity_id, value in mapping.items():
            workbook_rows[(arm, entity_id)] = value

    assignment_lookup = {
        (str(row["arm"]), str(row["entity_id"])): row
        for row in json.loads(
            (analysis.REPORTS / "requirement_assignments.json").read_text(
                encoding="utf-8"
            )
        )
    }

    point_rows: list[dict[str, Any]] = []
    fits: list[dict[str, Any]] = []
    for arm in ARM_ORDER:
        for family in FAMILIES:
            entities, matrix = cohorts[arm][family]
            result = clustered[arm][family]
            scope = f"ablation_{arm}_requirement_{family}"
            fit_label = f"{EXPERIMENT_ID}/{scope}"
            ordered_ids = [entity["entity_id"] for entity in entities]
            digest = pointmap.cohort_hash(
                EXPERIMENT_ID, scope, ordered_ids, matrix, PCA_NORMALIZATION
            )
            pca_fit_id = f"{PRODUCT}:{scope}@{digest[:16]}"
            basis = pointmap.verify_fit(fit_label, result, matrix, problems)
            coordinates = np.asarray(result["coordinates"], dtype=np.float64)
            norms = np.linalg.norm(matrix, axis=1)
            explained = result["explained_variance"]

            member_by_id = {
                member["entity_id"]: (record, member)
                for record in result["records"]
                for member in record["members"]
            }
            for position, entity in enumerate(entities):
                record_obj = entity["record"]
                entity_id = entity["entity_id"]
                cluster_record, member = member_by_id[entity_id]
                if result["point_label"][position] != cluster_record["label"]:
                    problems.append(
                        f"{fit_label}: point label disagrees with the cluster "
                        f"record for {entity_id}"
                    )
                scenario = scenarios[
                    (record_obj.perturbation_id, record_obj.scenario_index)
                ]
                scenario_entity_id = str(scenario["scenario_entity_id"])
                assignment = assignment_lookup.get((arm, entity_id), {})
                row_info = workbook_rows.get((arm, entity_id), {})
                point_rows.append(
                    {
                        "product": PRODUCT,
                        "scenario_id": scenario_entity_id,
                        "arm": arm,
                        "trial_id": record_obj.perturbation_id,
                        "text_sha256": record_obj.text_key,
                        "pc1": repr(float(coordinates[position, 0])),
                        "pc2": repr(float(coordinates[position, 1])),
                        "pca_fit_id": pca_fit_id,
                        "embedding_version": EMBEDDING_MODEL,
                        "experiment_id": EXPERIMENT_ID,
                        "run_id": EXPERIMENT_ID,
                        "phase": "architecture_ablation_2x2",
                        "entity_type": "requirement_end_to_end",
                        "entity_id": entity_id,
                        "arm_label": SHEET_NAMES[arm],
                        "scenario_index": record_obj.scenario_index,
                        "requirement_index": record_obj.requirement_index,
                        "parent_scenario_entity_id": scenario_entity_id,
                        # Unlike the confirmatory appendix, the parent scenario
                        # is a frozen input shared by all four arms, not this
                        # arm's own generation ancestry.
                        "scenario_ancestry": (
                            "frozen input scenario, shared by all four arms"
                        ),
                        "frozen_scenario_medoid_id": record_obj.medoid_id,
                        "frozen_scenario_category": categories.get(
                            record_obj.medoid_id, ""
                        ),
                        "nearest_reference_id": str(
                            assignment.get("nearest_reference_id", "")
                        ),
                        "nearest_reference_similarity": (
                            repr(float(assignment["nearest_similarity"]))
                            if "nearest_similarity" in assignment
                            else ""
                        ),
                        "nearest_reference_matched": (
                            str(bool(assignment["matched"])).lower()
                            if "matched" in assignment
                            else ""
                        ),
                        "source_call_id": entity_id.rsplit(":", 1)[0],
                        "baseline_cluster_id": (
                            f"{scope}:{cluster_record['label']}"
                        ),
                        "baseline_cluster_letter": cluster_record["label"],
                        "baseline_medoid_entity_id": cluster_record["medoid"][
                            "entity_id"
                        ],
                        "is_baseline_medoid": str(
                            bool(member["is_medoid"])
                        ).lower(),
                        "baseline_cluster_size": cluster_record["size"],
                        "cosine_to_baseline_medoid": repr(
                            float(member["cosine_to_medoid"])
                        ),
                        "reviewed_family_id": "",
                        "review_status": "not_applied",
                        "review_version": "baseline_automatic_only",
                        "source_sheet": (
                            f"{WORKBOOK_PATH.name}!{SHEET_NAMES[arm]}"
                        ),
                        "source_excel_row": row_info.get("source_excel_row", ""),
                        "source_excel_row_kind": row_info.get(
                            "source_excel_row_kind", ""
                        ),
                        "clustering_threshold": repr(REQUIREMENT_THRESHOLD),
                        "embedding_model": EMBEDDING_MODEL,
                        "embedding_sha256": pointmap.sha256_vector(
                            matrix[position]
                        ),
                        "vector_dimensions": vector_dimensions,
                        "vector_norm": repr(float(norms[position])),
                        "pca_normalization": PCA_NORMALIZATION,
                        "pca_explained_variance_pc1": repr(float(explained[0])),
                        "pca_explained_variance_pc2": repr(float(explained[1])),
                        "canonical_text": record_obj.canonical_text,
                    }
                )

            fits.append(
                {
                    "pca_fit_id": pca_fit_id,
                    "arm": arm,
                    "arm_label": SHEET_NAMES[arm],
                    "scenario_family": family,
                    "scope": scope,
                    "cohort_hash_sha256": digest,
                    "entity_count": len(entities),
                    "cluster_count": len(result["records"]),
                    "explained_variance_pc1": float(explained[0]),
                    "explained_variance_pc2": float(explained[1]),
                    "independent_component_rank": basis["rank_available"],
                    "retained_axis_orthonormality_max_deviation": basis[
                        "orthonormality_deviation"
                    ],
                    "coordinate_max_abs_deviation_from_figures": basis[
                        "coordinate_deviation"
                    ],
                    "coordinate_bitwise_equal_to_figures": basis.get(
                        "coordinate_bitwise_equal", False
                    ),
                    "vector_norm_min": float(norms.min()),
                    "vector_norm_max": float(norms.max()),
                }
            )

    unjoined = [
        row["entity_id"] for row in point_rows if row["source_excel_row"] == ""
    ]
    if unjoined:
        problems.append(
            f"{len(unjoined)} entities could not be joined to a workbook row, "
            f"e.g. {unjoined[:3]}"
        )
    fit_ids = Counter(fit["pca_fit_id"] for fit in fits)
    collisions = sorted(key for key, count in fit_ids.items() if count > 1)
    if collisions:
        problems.append(f"pca_fit_id collides across fits: {collisions}")

    write_point_map(point_rows)
    print(f"point map: {POINT_MAP_PATH} ({len(point_rows)} rows)")

    # --- manifest ------------------------------------------------------------
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "product": PRODUCT,
        "title": "JUICER 2x2 architecture ablation emergent requirement clusters",
        "generated_at": meta["generated_at"],
        "generator": {
            "model": "gpt-5.6-sol",
            "reasoning_effort": "xhigh",
            "max_output_tokens": 128000,
            "held_constant_across_arms": True,
        },
        "trials": list(analysis.PERTURBATION_IDS),
        "requirements_per_trial": analysis.REQUIREMENTS_PER_TRIAL,
        "requirements_per_arm": 800,
        "arms": {
            arm: {
                "label": SHEET_NAMES[arm],
                "analysis_label": analysis.ARM_LABELS[arm],
                "definition": ARM_DEFINITIONS[arm],
                "source": analysis.ARM_SOURCES[arm],
                "sheet": SHEET_NAMES[arm],
            }
            for arm in ARM_ORDER
        },
        "scenario_families": {
            family: {
                "category": categories.get(family, ""),
                "origin": (
                    "frozen juicer scenario medoid, fed identically to all four "
                    "arms; recovered per trial from frozen_inputs.jsonl"
                ),
            }
            for family in FAMILIES
        },
        "scenario_clusters": None,
        "scenario_clusters_note": (
            "No scenario-cluster artifact exists for this experiment: the "
            "ablation generates no scenarios, it consumes the four frozen "
            "scenario medoids. Only requirement clusters apply."
        ),
        "clustering": {
            "threshold": REQUIREMENT_THRESHOLD,
            "threshold_provenance": (
                "locked juicer requirement threshold, reused unchanged; never "
                "recalibrated here"
            ),
            "algorithm": (
                "emergent hierarchical agglomerative clustering, AVERAGE "
                "linkage, cosine distance"
            ),
            "implementation": (
                "experiments.juicer_repeatability.analyze.average_link_clusters"
            ),
            "similarity": (
                "experiments.juicer_repeatability.analyze.cosine_matrix "
                "(L2-normalises before the inner product)"
            ),
            "scope": "independently per arm and per frozen scenario family",
            "medoid_definition": (
                "member minimising summed cosine distance to the other members, "
                "computed in full embedding space; ties break on the smallest "
                "matrix position"
            ),
            "label_ordering": (
                "letters assigned by cluster size (largest first), ties broken "
                "on the medoid entity id; letters restart per arm and family"
            ),
            "entity_order": (
                "trial, scenario_index, requirement_index \u2014 matching the "
                "order the completed analysis clustered in"
            ),
        },
        "embedding": {
            "model": EMBEDDING_MODEL,
            "dimensions": vector_dimensions,
            "cache": meta["embedding_cache"],
            "cache_opened": "read-only (mode=ro)",
            "api_calls_made": 0,
            "distinct_canonical_texts": len(
                {record.text_key for record in records}
            ),
            "canonical_text_function": (
                "experiments.juicer_repeatability.analyze.canonical_requirement"
                "(requirement, medoid_id)"
            ),
            "missing_from_cache": 0,
        },
        "pca": {
            "method": (
                "centred SVD, 2 retained components (numpy.linalg.svd), via "
                "build_cluster_appendix.pca_2d"
            ),
            "normalization": PCA_NORMALIZATION,
            "normalization_note": (
                "pca_2d is fed the raw cached vectors; the L2 normalisation "
                "inside cosine_matrix does not apply to it. Clustering geometry "
                "and panel geometry therefore differ very slightly."
            ),
            "vector_norm_summary": meta["vector_norm_summary"],
            "independent_fits": len(fits),
            "fit_independence": (
                "one fit per arm per family; coordinates are never merged or "
                "compared across fits"
            ),
            "fit_id_construction": (
                "<product>:<scope>@<first 16 hex of cohort hash>, where the "
                "cohort hash covers the experiment id, scope, ordered entity "
                "ids, vector dimensions, a digest of the input matrix and the "
                "normalisation choice. The experiment id and matrix digest are "
                "both required because call_key omits the product, so entity "
                "ids alone are not unique across experiments."
            ),
            "fits": fits,
        },
        "cluster_counts": cluster_counts,
        "entity_counts": entity_counts,
        "cluster_count_totals": {
            arm: sum(cluster_counts[arm].values()) for arm in ARM_ORDER
        },
        "requirement_clusters": {
            arm: {
                family: [
                    {
                        "label": record["label"],
                        "size": record["size"],
                        "medoid_entity_id": record["medoid"]["entity_id"],
                        "medoid_trial": record["medoid"]["trial"],
                        "medoid_arm": record["medoid"]["arm"],
                        "medoid_text": record["medoid"]["text"],
                    }
                    for record in clustered[arm][family]["records"]
                ]
                for family in FAMILIES
            }
            for arm in ARM_ORDER
        },
        "source_databases": source_databases,
        "read_only_policy": {
            "uri_flags": "mode=ro&immutable=1",
            "rationale": (
                "immutable=1 keeps SQLite away from the WAL and shared-memory "
                "index, so a read-only open does not even write read marks "
                "into <db>-shm. Every source byte under 'Output Files/' is "
                "left exactly as found."
            ),
            "sql": "SELECT only",
            "databases_needing_a_plain_ro_fallback": sorted(
                set(IMMUTABLE_FALLBACKS)
            ),
        },
        "frozen_inputs": meta["frozen_inputs"],
        "reconciliation": reconciliation,
        "outputs": {
            "workbook": WORKBOOK_PATH.relative_to(REPO_ROOT).as_posix(),
            "manifest": MANIFEST_PATH.relative_to(REPO_ROOT).as_posix(),
            "point_map": POINT_MAP_PATH.relative_to(REPO_ROOT).as_posix(),
            "figure_directory": OUTPUT_FIGURES.relative_to(
                REPO_ROOT
            ).as_posix(),
            "figure_formats": list(appendix.FIGURE_FORMATS),
            "figure_stems": figure_stems,
        },
        "reused_functions": {
            "clustering": (
                "experiments.juicer_repeatability.analyze.average_link_clusters"
            ),
            "similarity": (
                "experiments.juicer_repeatability.analyze.cosine_matrix"
            ),
            "canonical_text": (
                "experiments.juicer_repeatability.analyze.canonical_requirement"
            ),
            "cohort_construction": (
                "experiments.juicer_repeatability.architecture_ablation."
                "analysis.load_frozen_trials / load_all_requirements"
            ),
            "cluster_labelling_and_pca": (
                "build_cluster_appendix.cluster_entity_set / medoid_position / "
                "pca_2d / column_label"
            ),
            "workbook_formatting": (
                "build_cluster_appendix.write_requirement_sheet / "
                "write_cluster_block / style_column_header / HEADER_FILLS / "
                "FAMILY_FILL / COLUMN_HEADERS / COLUMN_WIDTHS"
            ),
            "family_categories": "build_cluster_appendix.family_categories",
            "figures": (
                "build_cluster_appendix.draw_clusters / place_labels / "
                "save_figure"
            ),
            "point_map_helpers": (
                "export_pca_point_map.cohort_hash / verify_fit / "
                "expected_row_sequence / parse_workbook_rows / join_workbook / "
                "sha256_vector / sha256_file"
            ),
        },
        "divergences_from_the_confirmatory_appendix": [
            "No 'Scenario clusters' sheet and no scenario PCA fit: the "
            "ablation consumes four frozen scenario medoids and generates no "
            "scenarios.",
            "One sheet per arm instead of one workbook per product, because "
            "the arm is the manipulated factor and clustering is therefore "
            "per arm as well as per family (16 cohorts, not 4).",
            "Entities are ordered by (trial, scenario_index, "
            "requirement_index) rather than by entity id, so the similarity "
            "matrices are bit-identical to the completed analysis and the "
            "cluster counts reconcile exactly with pooled_descriptives.csv.",
            "Arm labels in the sheets drop the '(xhigh)' suffix carried by "
            "the analysis module's labels, because every cell of this 2x2 ran "
            "at gpt-5.6-sol/xhigh and the Legend states it once.",
            "The point map records nearest_reference_id / "
            "nearest_reference_similarity (carried from the completed "
            "analysis) in place of the confirmatory map's "
            "frozen_requirement_medoid_id, and parent_scenario_entity_id is "
            "the frozen input scenario shared by all four arms rather than "
            "this arm's own generation ancestry.",
            "A 'Cross-arm summary' sheet is added so the four arms can be "
            "compared at a glance.",
        ],
        "caveats": [
            "These are emergent clusters of generated requirements, not "
            "SME-authored ground truth.",
            "Cluster granularity depends on the calibrated threshold and the "
            "embedding model.",
            "Medoids are computed in full embedding space, never in PCA space.",
            "The PCA is fitted on raw cached vectors whose norms are near but "
            "not exactly unit, so panel geometry and clustering geometry "
            "differ very slightly.",
            "Pooled cluster counts are descriptive; they are not per-trial "
            "quantities and carry no paired statistical test here.",
        ],
        "problems": problems,
        "overall": "passed" if not problems else "failed",
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"manifest: {MANIFEST_PATH}")

    print("\nCluster counts per arm per family:")
    for arm in ARM_ORDER:
        print(
            f"  {SHEET_NAMES[arm]:<14} "
            + "  ".join(
                f"{family}={cluster_counts[arm][family]:>3}"
                for family in FAMILIES
            )
            + f"   total={sum(cluster_counts[arm].values()):>3}"
            + f"   n={sum(entity_counts[arm].values())}"
        )
    print(
        "Entities per family (identical in every arm): "
        + ", ".join(
            f"{family}={entity_counts[ARM_ORDER[0]][family]}"
            for family in FAMILIES
        )
    )

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems[:25]:
            print(f"  - {problem}")
        return 1
    print("\nAll reconciliation and verification checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
