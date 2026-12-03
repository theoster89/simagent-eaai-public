"""STAGE G (adjudicate + regenerate) builder for the GRIPPER clusters.

Reference-free, ZERO API / model / embedding calls. Everything is read from
frozen on-disk artifacts:

  INITIAL / AUTOMATED partition (emergent average-linkage HAC, the 'before'):
    * paper/cluster_tables/gripper_cluster_manifest.json      (counts + medoids)
    * paper/cluster_tables/pca_point_map/gripper_entity_point_map.csv
        (per-entity baseline_cluster_id + FROZEN PCA coordinates; coordinates are
         bitwise-identical to the published appendix figures)
    * paper/cluster_tables/pca_point_map/gripper_pca_basis.json

  HUMAN-ADJUDICATED partition (the 'after', from the user's F-audit workbooks):
    * paper/figures/cluster_appendix/GPT-Astra/gripper_cluster_tables_scenarios_revised.xlsx
        sheet 'Reviewed scenarios'  -> per-scenario 'Review family ID' (G01..G15)
    * paper/figures/cluster_appendix/GPT-Astra/gripper_requirements_cluster_revised.xlsx
        sheet 'Reviewed requirements' -> per-requirement 'Proposed family ID'
        (G-M0x-Fyy), carries matching 'PC1/PC2 (original fit)'

Outputs (NEW versioned artifacts; originals are never touched) go under
    paper/figures/cluster_appendix/GPT-Astra/gripper_revised_stageG/

Produced:
  * initial_partition_archive/   -- byte-preserved 'before' baseline + SHA record
  * adjudicated_partition/       -- per-entity adjudicated assignments (CSV)
  * change_log/                  -- initial->adjudicated merges/splits/reassignments
  * stats/                       -- count-dependent statistics, before vs after
  * figures/                     -- before/after panels (SVG/PDF/PNG), ONE fixed
                                    2-D projection + IDENTICAL axis limits
  * gripper_revision_analysis.json  -- full machine-readable analysis
  * gripper_stageG_manifest.json    -- the manifest

Security / repo rules: every path is a static repository constant (no user /
request / argv input reaches a file op); workbooks and CSVs are opened
read-only; no eval/exec/dynamic import, no pickle, no network; csv/json/openpyxl
+ numpy/matplotlib only. The adjudicated partition is HUMAN-ADJUDICATED, NOT
emergent HAC, and is kept strictly distinct from the archived automated baseline.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- static paths -------------------------------------------------------------
HERE = Path(__file__).resolve().parent                       # .../GPT-Astra
REPO_ROOT = HERE.parents[3]                                   # repo root
CLUSTER_TABLES = REPO_ROOT / "paper" / "cluster_tables"
POINT_MAP = CLUSTER_TABLES / "pca_point_map" / "gripper_entity_point_map.csv"
PCA_BASIS = CLUSTER_TABLES / "pca_point_map" / "gripper_pca_basis.json"
MANIFEST = CLUSTER_TABLES / "gripper_cluster_manifest.json"

# The workbooks may live in either GPT-ASTRA folder (OneDrive has been moving
# them between these two locations). Both are static repository constants.
CANDIDATE_DIRS = (HERE, CLUSTER_TABLES / "GPT-ASTRA")
SCENARIOS_NAME = "gripper_cluster_tables_scenarios_revised.xlsx"
REQUIREMENTS_NAME = "gripper_requirements_cluster_revised.xlsx"


def resolve_workbook(name: str) -> tuple[Path | None, str]:
    """Return (path, status) for the first readable candidate.

    status is 'ok', 'locked' (exists but held by another process), or
    'missing'. A stale/locked source must never be silently used.
    """
    saw_locked = False
    for directory in CANDIDATE_DIRS:
        path = directory / name
        try:
            with path.open("rb") as handle:
                handle.read(4)
            return path, "ok"
        except FileNotFoundError:
            continue
        except PermissionError:
            saw_locked = True
            continue
        except OSError:
            saw_locked = True
            continue
    return None, ("locked" if saw_locked else "missing")

OUT = HERE / "gripper_revised_stageG"
ARCHIVE_DIR = OUT / "initial_partition_archive"
ADJ_DIR = OUT / "adjudicated_partition"
CHANGELOG_DIR = OUT / "change_log"
STATS_DIR = OUT / "stats"
FIG_DIR = OUT / "figures"

FIGURE_FORMATS = ("svg", "pdf", "png")
FAMILIES = ("M01", "M02", "M03", "M04")

ARM_LABEL_TO_CODE = {
    "GPT-4o (T=0)": "gpt-4o_t0",
    "GPT-5.5 (xhigh)": "gpt-5.5_xhigh",
    "GPT-5.6 Sol (xhigh)": "gpt-5.6-sol_xhigh",
}

NOT_INDEPENDENT_CAVEAT = (
    "calibration and adjudication do not constitute independent validation."
)
ADJUDICATED_LABEL = (
    "HUMAN-ADJUDICATED partition (Stage G of the A-H protocol); NOT emergent HAC."
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# --- load the frozen automated partition + PCA coordinates --------------------
def load_point_map() -> dict[str, list[dict[str, Any]]]:
    """Return {'scenario': [...], 'requirement': [...]} point records (gripper)."""
    scenario: list[dict[str, Any]] = []
    requirement: list[dict[str, Any]] = []
    with POINT_MAP.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["product"] != "gripper":
                continue
            record = {
                "entity_id": row["entity_id"],
                "arm": row["arm"],
                "trial_id": row["trial_id"],
                "text_sha256": row["text_sha256"],
                "pc1": float(row["pc1"]),
                "pc2": float(row["pc2"]),
                "pca_fit_id": row["pca_fit_id"],
                "baseline_cluster_id": row["baseline_cluster_id"],
                "baseline_cluster_size": int(row["baseline_cluster_size"]),
                "is_baseline_medoid": row["is_baseline_medoid"] == "true",
                "baseline_medoid_entity_id": row["baseline_medoid_entity_id"],
                "frozen_scenario_medoid_id": row["frozen_scenario_medoid_id"],
                "pca_ev_pc1": float(row["pca_explained_variance_pc1"]),
                "pca_ev_pc2": float(row["pca_explained_variance_pc2"]),
            }
            if row["entity_type"] == "scenario":
                record["baseline_letter"] = record["baseline_cluster_id"].split(":")[-1]
                scenario.append(record)
            elif row["entity_type"] == "requirement_end_to_end":
                # baseline_cluster_id like 'requirement_M01:A'
                scope = record["baseline_cluster_id"].split(":")[0]
                record["family_context"] = scope.replace("requirement_", "")
                record["baseline_letter"] = record["baseline_cluster_id"].split(":")[-1]
                requirement.append(record)
    return {"scenario": scenario, "requirement": requirement}


# --- read the human-adjudicated assignments from the workbooks ----------------
def read_sheet_rows(path: Path, sheet_name: str) -> list[list[Any]]:
    import io

    import openpyxl

    # Read the whole file into memory first: this forces OneDrive to hydrate the
    # placeholder and avoids ZipFile failing on a cloud-only reparse point.
    data = io.BytesIO(path.read_bytes())
    workbook = openpyxl.load_workbook(data, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise ValueError(f"{path.name}: missing sheet {sheet_name!r}")
        sheet = workbook[sheet_name]
        return [list(r) for r in sheet.iter_rows(values_only=True)]
    finally:
        workbook.close()


def load_scenario_adjudication(path: Path) -> dict[str, Any]:
    rows = read_sheet_rows(path, "Reviewed scenarios")
    header = [str(c) if c is not None else "" for c in rows[0]]
    col = {name: idx for idx, name in enumerate(header)}
    required = [
        "Baseline cluster", "Trial ID", "Arm / Model", "Review family ID",
        "Review family label", "Review status", "Canonical text SHA256",
        "Canonical text (unchanged)",
    ]
    for name in required:
        if name not in col:
            raise ValueError(f"scenario sheet missing column {name!r}; have {header}")

    records: list[dict[str, Any]] = []
    for r in rows[1:]:
        baseline = r[col["Baseline cluster"]]
        trial = r[col["Trial ID"]]
        if baseline is None or trial is None:
            continue
        arm_label = str(r[col["Arm / Model"]])
        records.append({
            "baseline_letter_wb": str(baseline).strip(),
            "trial_id": str(trial).strip(),
            "arm_label": arm_label,
            "arm_code": ARM_LABEL_TO_CODE.get(arm_label, arm_label),
            "family_id": str(r[col["Review family ID"]]).strip(),
            "family_label": str(r[col["Review family label"]]).strip(),
            "review_status": str(r[col["Review status"]]).strip(),
            "text_sha_wb": str(r[col["Canonical text SHA256"]]).strip(),
            "canonical_text": str(r[col["Canonical text (unchanged)"]]),
        })
    return {"records": records, "header": header}


def load_requirement_adjudication(path: Path) -> dict[str, Any]:
    rows = read_sheet_rows(path, "Reviewed requirements")
    header = [str(c) if c is not None else "" for c in rows[0]]
    col = {name: idx for idx, name in enumerate(header)}
    required = [
        "Frozen context", "Proposed family ID", "Proposed family label",
        "Trial ID", "Arm / model", "Baseline cluster ID", "PC1 (original fit)",
        "PC2 (original fit)", "PCA fit ID", "Requirement entity ID",
        "Requirement review status", "Proposed review flag",
    ]
    for name in required:
        if name not in col:
            raise ValueError(f"requirement sheet missing column {name!r}; have {header}")

    records: list[dict[str, Any]] = []
    for r in rows[1:]:
        entity_id = r[col["Requirement entity ID"]]
        family = r[col["Proposed family ID"]]
        if entity_id is None or family is None or str(family).strip() == "":
            continue
        def fnum(x: Any) -> float | None:
            try:
                return float(x)
            except (TypeError, ValueError):
                return None
        records.append({
            "entity_id": str(entity_id).strip(),
            "family_context": str(r[col["Frozen context"]]).strip(),
            "family_id": str(family).strip(),
            "family_label": str(r[col["Proposed family label"]]).strip(),
            "baseline_cluster_id_wb": str(r[col["Baseline cluster ID"]]).strip(),
            "trial_id": str(r[col["Trial ID"]]).strip(),
            "arm_label": str(r[col["Arm / model"]]).strip(),
            "pc1_wb": fnum(r[col["PC1 (original fit)"]]),
            "pc2_wb": fnum(r[col["PC2 (original fit)"]]),
            "pca_fit_id_wb": str(r[col["PCA fit ID"]]).strip(),
            "review_status": str(r[col["Requirement review status"]]).strip(),
            "flag": str(r[col["Proposed review flag"]]).strip(),
        })
    return {"records": records, "header": header}


def read_family_summary(path: Path) -> list[list[Any]]:
    return read_sheet_rows(path, "Family summary")


# --- join scenarios to the point map (for frozen PCA coords + baseline) --------
def join_scenarios(
    scenario_adj: list[dict[str, Any]], pm_scenario: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_composite: dict[tuple[str, str, str], dict[str, Any]] = {}
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pm_scenario:
        by_composite[(p["trial_id"], p["arm"], p["text_sha256"])] = p
        by_sha[p["text_sha256"]].append(p)

    joined: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    sha_from_wb_matches = 0
    sha_recomputed_matches = 0
    for rec in scenario_adj:
        key = (rec["trial_id"], rec["arm_code"], rec["text_sha_wb"])
        point = by_composite.get(key)
        if point is not None:
            sha_from_wb_matches += 1
        else:
            # fall back: recompute sha of workbook canonical text
            recomputed = sha256_text(rec["canonical_text"])
            point = by_composite.get((rec["trial_id"], rec["arm_code"], recomputed))
            if point is None and recomputed in by_sha and len(by_sha[recomputed]) == 1:
                point = by_sha[recomputed][0]
            if point is not None:
                sha_recomputed_matches += 1
        if point is None:
            unmatched.append(rec)
            continue
        joined.append({
            **rec,
            "entity_id": point["entity_id"],
            "pc1": point["pc1"],
            "pc2": point["pc2"],
            "pca_fit_id": point["pca_fit_id"],
            "baseline_letter": point["baseline_letter"],       # canonical (point map)
            "baseline_cluster_id": point["baseline_cluster_id"],
            "is_baseline_medoid": point["is_baseline_medoid"],
            "baseline_cluster_size": point["baseline_cluster_size"],
            "pca_ev_pc1": point["pca_ev_pc1"],
            "pca_ev_pc2": point["pca_ev_pc2"],
        })
    diag = {
        "adjudicated_rows": len(scenario_adj),
        "point_map_rows": len(pm_scenario),
        "joined": len(joined),
        "unmatched": len(unmatched),
        "matched_via_workbook_sha": sha_from_wb_matches,
        "matched_via_recomputed_sha": sha_recomputed_matches,
        "unmatched_examples": [
            {"trial": u["trial_id"], "arm": u["arm_code"]} for u in unmatched[:5]
        ],
    }
    return joined, diag


def join_requirements(
    req_adj: list[dict[str, Any]], pm_req: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_id = {p["entity_id"]: p for p in pm_req}
    joined: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    coord_max_dev = 0.0
    for rec in req_adj:
        point = by_id.get(rec["entity_id"])
        if point is None:
            unmatched.append(rec)
            continue
        if rec["pc1_wb"] is not None and rec["pc2_wb"] is not None:
            coord_max_dev = max(
                coord_max_dev,
                abs(rec["pc1_wb"] - point["pc1"]),
                abs(rec["pc2_wb"] - point["pc2"]),
            )
        joined.append({
            **rec,
            "pc1": point["pc1"],
            "pc2": point["pc2"],
            "pca_fit_id": point["pca_fit_id"],
            "baseline_letter": point["baseline_letter"],        # canonical
            "baseline_cluster_id": point["baseline_cluster_id"],
            "is_baseline_medoid": point["is_baseline_medoid"],
            "baseline_cluster_size": point["baseline_cluster_size"],
            "pca_ev_pc1": point["pca_ev_pc1"],
            "pca_ev_pc2": point["pca_ev_pc2"],
        })
    diag = {
        "adjudicated_rows": len(req_adj),
        "point_map_rows": len(pm_req),
        "joined": len(joined),
        "unmatched": len(unmatched),
        "workbook_vs_pointmap_coord_max_abs_dev": coord_max_dev,
        "unmatched_examples": [u["entity_id"] for u in unmatched[:5]],
    }
    return joined, diag


# --- change-log (initial -> adjudicated) --------------------------------------
def crosstab(joined: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rec in joined:
        table[rec["baseline_letter"]][rec["family_id"]] += 1
    return {b: dict(sorted(fam.items())) for b, fam in sorted(table.items())}


def change_log_from_crosstab(
    table: dict[str, dict[str, int]], family_labels: dict[str, str]
) -> dict[str, Any]:
    baseline_totals = {b: sum(fam.values()) for b, fam in table.items()}
    family_members: dict[str, dict[str, int]] = defaultdict(dict)
    for b, fam in table.items():
        for f, c in fam.items():
            family_members[f][b] = c
    family_totals = {f: sum(bs.values()) for f, bs in family_members.items()}

    # primary (plurality) family per baseline cluster
    primary_family = {
        b: sorted(fam.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for b, fam in table.items()
    }

    merges = []
    for f in sorted(family_members):
        contributing = family_members[f]
        # baselines whose PLURALITY lands in f -> the merge set forming f
        absorbed = sorted(b for b in contributing if primary_family[b] == f)
        if len(absorbed) >= 2:
            merges.append({
                "adjudicated_family": f,
                "family_label": family_labels.get(f, ""),
                "merged_baseline_clusters": absorbed,
                "n_merged_baseline_clusters": len(absorbed),
                "members_from_each": {b: contributing[b] for b in absorbed},
                "family_total_members": family_totals[f],
            })

    splits = []
    for b in sorted(table):
        fam = table[b]
        if len(fam) >= 2:
            splits.append({
                "baseline_cluster": b,
                "baseline_total_members": baseline_totals[b],
                "destination_families": fam,
                "n_destination_families": len(fam),
                "primary_family": primary_family[b],
            })

    reassignments = 0
    for b, fam in table.items():
        for f, c in fam.items():
            if f != primary_family[b]:
                reassignments += c

    one_to_one = [
        {"baseline_cluster": b, "adjudicated_family": next(iter(fam)),
         "family_label": family_labels.get(next(iter(fam)), ""), "members": baseline_totals[b]}
        for b, fam in table.items() if len(fam) == 1
    ]

    return {
        "definitions": {
            "merge": "an adjudicated family whose PLURALITY-mapped baseline clusters number >= 2",
            "split": "a baseline (emergent) cluster whose members land in >= 2 adjudicated families",
            "reassignment": "a member whose adjudicated family is NOT its baseline cluster's plurality family",
            "one_to_one": "a baseline cluster whose members all land in a single adjudicated family",
        },
        "n_baseline_clusters": len(table),
        "n_adjudicated_families": len(family_totals),
        "n_merges": len(merges),
        "n_splits": len(splits),
        "n_entity_reassignments": reassignments,
        "n_one_to_one": len(one_to_one),
        "merges": merges,
        "splits": splits,
        "one_to_one_mappings": one_to_one,
        "crosstab_baseline_to_family": table,
        "baseline_cluster_totals": baseline_totals,
        "adjudicated_family_totals": family_totals,
        "primary_family_per_baseline": primary_family,
    }


def size_stats(sizes: list[int]) -> dict[str, Any]:
    arr = np.asarray(sizes, dtype=float)
    return {
        "n_clusters": len(sizes),
        "n_entities": int(arr.sum()),
        "min_size": int(arr.min()) if sizes else 0,
        "median_size": float(np.median(arr)) if sizes else 0.0,
        "mean_size": float(arr.mean()) if sizes else 0.0,
        "max_size": int(arr.max()) if sizes else 0,
        "n_singletons": int((arr == 1).sum()),
        "entities_per_cluster": (float(arr.sum()) / len(sizes)) if sizes else 0.0,
        "clusters_per_entity": (len(sizes) / float(arr.sum())) if arr.sum() else 0.0,
    }


# --- figures (before/after, fixed projection, identical axis limits) ----------
def palette(count: int) -> list[Any]:
    colours: list[Any] = []
    for name in ("tab20", "tab20b", "tab20c"):
        colours.extend(matplotlib.colormaps[name].colors)
    if count <= len(colours):
        return colours[:count]
    repeats = (count // len(colours)) + 1
    return (colours * repeats)[:count]


def draw_panel(
    axis: Any,
    joined: list[dict[str, Any]],
    key: str,
    title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    draw_baseline_medoids: bool,
) -> int:
    coords = np.asarray([[r["pc1"], r["pc2"]] for r in joined], dtype=float)
    labels = [r[key] for r in joined]
    order = sorted(set(labels), key=lambda s: (len(s), s))
    # order by size descending so biggest cluster gets first colour
    sizes = Counter(labels)
    order = sorted(set(labels), key=lambda s: (-sizes[s], s))
    colour_of = {lab: col for lab, col in zip(order, palette(len(order)))}
    point_colours = [colour_of[lab] for lab in labels]

    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    axis.scatter(coords[:, 0], coords[:, 1], c=point_colours, s=13, alpha=0.5,
                 linewidths=0.0, zorder=2)

    if draw_baseline_medoids:
        for r in joined:
            if r.get("is_baseline_medoid"):
                axis.scatter([r["pc1"]], [r["pc2"]], marker="*", s=150,
                             facecolor=colour_of[r[key]], edgecolor="black",
                             linewidths=0.7, zorder=4)

    # label each cluster at its PCA centroid (label placement only; the 'after'
    # centroids are NOT medoids and are not presented as such)
    for lab in order:
        pts = coords[[i for i, l in enumerate(labels) if l == lab]]
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        axis.annotate(lab, (cx, cy), fontsize=6.5, fontweight="bold",
                      ha="center", va="center", zorder=6,
                      bbox=dict(boxstyle="round,pad=0.1", facecolor="white",
                                edgecolor="none", alpha=0.78))
    return len(order)


def axis_limits(joined: list[dict[str, Any]]) -> tuple[tuple[float, float], tuple[float, float]]:
    coords = np.asarray([[r["pc1"], r["pc2"]] for r in joined], dtype=float)
    x, y = coords[:, 0], coords[:, 1]
    xs = float(x.max() - x.min()) or 1.0
    ys = float(y.max() - y.min()) or 1.0
    return (
        (x.min() - 0.08 * xs, x.max() + 0.08 * xs),
        (y.min() - 0.08 * ys, y.max() + 0.12 * ys),
    )


def save_figure(figure: Any, stem: str) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in FIGURE_FORMATS:
        path = FIG_DIR / f"{stem}.{ext}"
        kwargs: dict[str, Any] = {"metadata": {"Creator": Path(__file__).name}}
        if ext == "png":
            kwargs["dpi"] = 300
        figure.savefig(path, format=ext, **kwargs)
        written.append(str(path.relative_to(REPO_ROOT).as_posix()))
    plt.close(figure)
    return written


def render_before_after(
    joined: list[dict[str, Any]],
    scope_title: str,
    stem: str,
    before_k: int,
    after_k: int,
) -> list[str]:
    xlim, ylim = axis_limits(joined)
    ev1 = joined[0]["pca_ev_pc1"] * 100.0
    ev2 = joined[0]["pca_ev_pc2"] * 100.0
    figure, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(21.0, 9.6))

    nb = draw_panel(ax_before, joined, "baseline_letter",
                    f"BEFORE - automated emergent HAC ({before_k} clusters)",
                    xlim, ylim, draw_baseline_medoids=True)
    na = draw_panel(ax_after, joined, "family_id",
                    f"AFTER - human-adjudicated ({after_k} families)",
                    xlim, ylim, draw_baseline_medoids=False)
    for ax, sub in ((ax_before, f"BEFORE - automated emergent HAC ({nb} clusters)"),
                    (ax_after, f"AFTER - human-adjudicated ({na} families)")):
        ax.set_title(sub, fontsize=12, fontweight="bold")
        ax.set_xlabel(f"PC1 ({ev1:.1f}% var)")
        ax.set_ylabel(f"PC2 ({ev2:.1f}% var)")

    figure.suptitle(
        f"GRIPPER - {scope_title}: automated emergent partition vs "
        f"human-adjudicated partition (Stage G)",
        fontsize=14, fontweight="bold",
    )
    caption = (
        f"Same {len(joined)} points, ONE fixed 2-D PCA projection (reused frozen "
        f"gripper_entity_point_map.csv coordinates; reference-free, no re-embedding), "
        f"IDENTICAL x/y limits across panels. Left colours = initial emergent "
        f"average-linkage HAC cluster; right colours = {ADJUDICATED_LABEL} "
        f"Stars (left) mark emergent baseline medoids; right-panel letters sit at "
        f"PCA centroids (label placement only, NOT medoids). "
        f"Caveat: {NOT_INDEPENDENT_CAVEAT}"
    )
    figure.text(0.5, 0.015, caption, ha="center", va="bottom", fontsize=8, wrap=True)
    figure.subplots_adjust(bottom=0.16, top=0.90, wspace=0.12)
    return save_figure(figure, stem)


# --- CSV writers --------------------------------------------------------------
def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT).as_posix())


def main() -> int:
    for directory in (OUT, ARCHIVE_DIR, ADJ_DIR, CHANGELOG_DIR, STATS_DIR, FIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    print("Loading frozen point map + automated partition ...")
    pm = load_point_map()
    manifest_initial = json.loads(MANIFEST.read_text(encoding="utf-8"))

    # Resolve the human-adjudicated workbooks (may be locked / moved by OneDrive).
    req_path, req_status = resolve_workbook(REQUIREMENTS_NAME)
    scen_path, scen_status = resolve_workbook(SCENARIOS_NAME)
    print(f"requirements workbook: {req_status} ({req_path})")
    print(f"scenarios workbook   : {scen_status} ({scen_path})")

    if req_status != "ok" or req_path is None:
        print(f"FATAL: requirements workbook not readable (status={req_status}). "
              f"Cannot build; aborting without writing partial artifacts.")
        return 2

    print("Reading human-adjudicated REQUIREMENTS workbook (read-only) ...")
    req_adj = load_requirement_adjudication(req_path)
    print("Joining requirements to frozen PCA coordinates ...")
    req_joined, req_diag = join_requirements(req_adj["records"], pm["requirement"])
    print(f"  requirements joined: {req_diag['joined']}/{req_diag['adjudicated_rows']} "
          f"(unmatched {req_diag['unmatched']}); coord max dev "
          f"{req_diag['workbook_vs_pointmap_coord_max_abs_dev']:.2e}")

    scenario_available = scen_status == "ok" and scen_path is not None
    scen_joined: list[dict[str, Any]] = []
    scen_diag: dict[str, Any] = {"status": scen_status, "resolved_path":
                                 (str(scen_path) if scen_path else None)}
    if scenario_available:
        print("Reading human-adjudicated SCENARIOS workbook (read-only) ...")
        scen_adj = load_scenario_adjudication(scen_path)
        print("Joining scenarios to frozen PCA coordinates ...")
        scen_joined, join_diag = join_scenarios(scen_adj["records"], pm["scenario"])
        scen_diag.update(join_diag)
        print(f"  scenarios joined: {scen_diag['joined']}/{scen_diag['adjudicated_rows']} "
              f"(unmatched {scen_diag['unmatched']})")
    else:
        print(f"  SCENARIOS workbook status={scen_status!r}: scenario adjudicated "
              f"artifacts/figures are BLOCKED and will be skipped.")

    # --- family labels ---
    scen_family_labels: dict[str, str] = {}
    for r in scen_joined:
        scen_family_labels.setdefault(r["family_id"], r["family_label"])
    req_family_labels: dict[str, str] = {}
    for r in req_joined:
        req_family_labels.setdefault(r["family_id"], r["family_label"])

    # ---------------- ARCHIVE the initial / automated partition ----------------
    print("Archiving initial (automated) partition ...")
    scen_initial_rows = [{
        "entity_id": p["entity_id"], "trial_id": p["trial_id"], "arm": p["arm"],
        "baseline_cluster_id": p["baseline_cluster_id"],
        "baseline_letter": p["baseline_letter"],
        "baseline_cluster_size": p["baseline_cluster_size"],
        "is_baseline_medoid": p["is_baseline_medoid"],
        "pc1": repr(p["pc1"]), "pc2": repr(p["pc2"]), "pca_fit_id": p["pca_fit_id"],
    } for p in pm["scenario"]]
    write_csv(ARCHIVE_DIR / "gripper_scenario_initial_partition.csv",
              ["entity_id", "trial_id", "arm", "baseline_cluster_id",
               "baseline_letter", "baseline_cluster_size", "is_baseline_medoid",
               "pc1", "pc2", "pca_fit_id"], scen_initial_rows)
    req_initial_rows = [{
        "entity_id": p["entity_id"], "family_context": p["family_context"],
        "trial_id": p["trial_id"], "arm": p["arm"],
        "baseline_cluster_id": p["baseline_cluster_id"],
        "baseline_letter": p["baseline_letter"],
        "baseline_cluster_size": p["baseline_cluster_size"],
        "is_baseline_medoid": p["is_baseline_medoid"],
        "pc1": repr(p["pc1"]), "pc2": repr(p["pc2"]), "pca_fit_id": p["pca_fit_id"],
    } for p in pm["requirement"]]
    write_csv(ARCHIVE_DIR / "gripper_requirement_initial_partition.csv",
              ["entity_id", "family_context", "trial_id", "arm",
               "baseline_cluster_id", "baseline_letter", "baseline_cluster_size",
               "is_baseline_medoid", "pc1", "pc2", "pca_fit_id"], req_initial_rows)

    initial_counts = {
        "source": "emergent average-linkage HAC on cosine distance (reference-free)",
        "scenario_cluster_count": manifest_initial["scenario_cluster_count"],
        "requirement_cluster_counts": manifest_initial["requirement_cluster_counts"],
        "requirement_cluster_total": sum(
            manifest_initial["requirement_cluster_counts"].values()),
        "scenario_entity_count": manifest_initial["scenario_entity_count"],
        "requirement_entity_count": manifest_initial["requirement_entity_count"],
        "note": "Byte-preserved automated baseline. Originals untouched; this is a copy.",
    }
    (ARCHIVE_DIR / "initial_partition_counts.json").write_text(
        json.dumps(initial_counts, indent=2) + "\n", encoding="utf-8")

    source_sha = {
        "gripper_cluster_manifest.json": sha256_file(MANIFEST),
        "gripper_entity_point_map.csv": sha256_file(POINT_MAP),
        "gripper_pca_basis.json": sha256_file(PCA_BASIS),
        "note": "SHA-256 of the untouched source automated-partition artifacts.",
    }
    (ARCHIVE_DIR / "SOURCE_SHA256.json").write_text(
        json.dumps(source_sha, indent=2) + "\n", encoding="utf-8")

    # ---------------- ADJUDICATED partition (versioned NEW artifact) -----------
    print("Writing adjudicated partition ...")
    if scenario_available:
        write_csv(ADJ_DIR / "gripper_scenario_adjudicated_partition.csv",
                  ["entity_id", "trial_id", "arm_code", "baseline_letter",
                   "adjudicated_family_id", "adjudicated_family_label",
                   "review_status", "pc1", "pc2", "pca_fit_id"],
                  [{"entity_id": r["entity_id"], "trial_id": r["trial_id"],
                    "arm_code": r["arm_code"], "baseline_letter": r["baseline_letter"],
                    "adjudicated_family_id": r["family_id"],
                    "adjudicated_family_label": r["family_label"],
                    "review_status": r["review_status"],
                    "pc1": repr(r["pc1"]), "pc2": repr(r["pc2"]),
                    "pca_fit_id": r["pca_fit_id"]} for r in scen_joined])
    write_csv(ADJ_DIR / "gripper_requirement_adjudicated_partition.csv",
              ["entity_id", "family_context", "trial_id", "arm_label",
               "baseline_letter", "adjudicated_family_id",
               "adjudicated_family_label", "review_status", "flag",
               "pc1", "pc2", "pca_fit_id"],
              [{"entity_id": r["entity_id"], "family_context": r["family_context"],
                "trial_id": r["trial_id"], "arm_label": r["arm_label"],
                "baseline_letter": r["baseline_letter"],
                "adjudicated_family_id": r["family_id"],
                "adjudicated_family_label": r["family_label"],
                "review_status": r["review_status"], "flag": r["flag"],
                "pc1": repr(r["pc1"]), "pc2": repr(r["pc2"]),
                "pca_fit_id": r["pca_fit_id"]} for r in req_joined])

    # ---------------- CHANGE-LOGS ----------------------------------------------
    print("Building change-logs ...")
    if scenario_available:
        scen_table = crosstab(scen_joined)
        scen_changes = change_log_from_crosstab(scen_table, scen_family_labels)
        scen_changes["family_labels"] = scen_family_labels
        (CHANGELOG_DIR / "gripper_scenario_change_log.json").write_text(
            json.dumps(scen_changes, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    else:
        scen_table = {}
        scen_changes = {
            "status": "BLOCKED",
            "reason": (
                "scenario workbook unavailable (status=" + scen_status + "); "
                "adjudicated scenario partition not built"),
            "n_baseline_clusters": manifest_initial["scenario_cluster_count"],
            "n_adjudicated_families": None, "n_merges": None, "n_splits": None,
            "n_entity_reassignments": None, "n_one_to_one": None,
        }

    # per-M0x requirement change-logs + combined
    req_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in req_joined:
        req_by_family[r["family_context"]].append(r)
    req_changes_per_family = {}
    for fam in FAMILIES:
        if fam not in req_by_family:
            continue
        table = crosstab(req_by_family[fam])
        req_changes_per_family[fam] = change_log_from_crosstab(table, req_family_labels)
    req_changes = {
        "per_scenario_family": req_changes_per_family,
        "totals": {
            "n_baseline_clusters": sum(
                c["n_baseline_clusters"] for c in req_changes_per_family.values()),
            "n_adjudicated_families": sum(
                c["n_adjudicated_families"] for c in req_changes_per_family.values()),
            "n_merges": sum(c["n_merges"] for c in req_changes_per_family.values()),
            "n_splits": sum(c["n_splits"] for c in req_changes_per_family.values()),
            "n_entity_reassignments": sum(
                c["n_entity_reassignments"] for c in req_changes_per_family.values()),
        },
        "family_labels": req_family_labels,
    }
    (CHANGELOG_DIR / "gripper_requirement_change_log.json").write_text(
        json.dumps(req_changes, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # flat CSV change-logs (baseline -> family edges)
    if scenario_available:
        scen_edges = [{"baseline_cluster": b, "adjudicated_family": f,
                       "family_label": scen_family_labels.get(f, ""), "members": c}
                      for b, fam in scen_table.items() for f, c in fam.items()]
        write_csv(CHANGELOG_DIR / "gripper_scenario_change_log.csv",
                  ["baseline_cluster", "adjudicated_family", "family_label", "members"],
                  scen_edges)
    req_edges = [{"scenario_family": fam, "baseline_cluster": b,
                  "adjudicated_family": f, "family_label": req_family_labels.get(f, ""),
                  "members": c}
                 for fam in FAMILIES if fam in req_by_family
                 for b, famd in crosstab(req_by_family[fam]).items()
                 for f, c in famd.items()]
    write_csv(CHANGELOG_DIR / "gripper_requirement_change_log.csv",
              ["scenario_family", "baseline_cluster", "adjudicated_family",
               "family_label", "members"], req_edges)

    # ---------------- STATISTICS (before vs after) -----------------------------
    print("Recomputing count-dependent statistics ...")
    scen_after_sizes = list(Counter(r["family_id"] for r in scen_joined).values())
    scen_before_sizes = [c["size"] for c in manifest_initial["scenario_clusters"]]
    req_after_sizes_by_fam = {
        fam: list(Counter(r["family_id"] for r in rows).values())
        for fam, rows in req_by_family.items()
    }
    req_before_counts = manifest_initial["requirement_cluster_counts"]

    stats = {
        "label": ADJUDICATED_LABEL,
        "caveat": NOT_INDEPENDENT_CAVEAT,
        "scenario": {
            "before_automated": {
                "K": manifest_initial["scenario_cluster_count"],
                **size_stats(scen_before_sizes),
            },
            "after_adjudicated": (
                {"K": len(scen_after_sizes), **size_stats(scen_after_sizes)}
                if scenario_available else {"status": "BLOCKED", "K": None}
            ),
            "delta_K": (
                len(scen_after_sizes) - manifest_initial["scenario_cluster_count"]
                if scenario_available else None),
            "reduction_ratio": (
                len(scen_after_sizes) / manifest_initial["scenario_cluster_count"]
                if scenario_available else None),
        },
        "requirement": {
            "before_automated": {
                "K_per_family": req_before_counts,
                "K_total": sum(req_before_counts.values()),
                "entities_per_cluster_total":
                    manifest_initial["requirement_entity_count"]
                    / sum(req_before_counts.values()),
            },
            "after_adjudicated": {
                "K_per_family": {fam: len(req_after_sizes_by_fam.get(fam, []))
                                 for fam in FAMILIES},
                "K_total": sum(len(v) for v in req_after_sizes_by_fam.values()),
            },
            "per_family": {},
            "delta_K_total": sum(len(v) for v in req_after_sizes_by_fam.values())
            - sum(req_before_counts.values()),
        },
    }
    req_entities_by_fam = {fam: len(rows) for fam, rows in req_by_family.items()}
    for fam in FAMILIES:
        before_k = req_before_counts.get(fam, 0)
        after_sizes = req_after_sizes_by_fam.get(fam, [])
        n_ent = req_entities_by_fam.get(fam, 0)
        stats["requirement"]["per_family"][fam] = {
            "before_K": before_k,
            "after_K": len(after_sizes),
            "delta_K": len(after_sizes) - before_k,
            "n_entities": n_ent,
            "before_entities_per_cluster": (n_ent / before_k) if before_k else None,
            "after_entities_per_cluster": (n_ent / len(after_sizes)) if after_sizes else None,
            "after_size_stats": size_stats(after_sizes),
        }
    (STATS_DIR / "gripper_cluster_count_stats_before_after.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    stat_rows = [
        {"scope": "scenario", "family": "(pooled)",
         "before_K": stats["scenario"]["before_automated"]["K"],
         "after_K": (len(scen_after_sizes) if scenario_available else "BLOCKED"),
         "delta_K": (stats["scenario"]["delta_K"] if scenario_available else "BLOCKED"),
         "n_entities": (sum(scen_after_sizes) if scenario_available
                        else manifest_initial["scenario_entity_count"])},
    ]
    for fam in FAMILIES:
        pf = stats["requirement"]["per_family"][fam]
        stat_rows.append({"scope": "requirement", "family": fam,
                          "before_K": pf["before_K"], "after_K": pf["after_K"],
                          "delta_K": pf["delta_K"], "n_entities": pf["n_entities"]})
    stat_rows.append({"scope": "requirement", "family": "(total)",
                      "before_K": stats["requirement"]["before_automated"]["K_total"],
                      "after_K": stats["requirement"]["after_adjudicated"]["K_total"],
                      "delta_K": stats["requirement"]["delta_K_total"],
                      "n_entities": sum(req_entities_by_fam.values())})
    write_csv(STATS_DIR / "gripper_cluster_count_stats_before_after.csv",
              ["scope", "family", "before_K", "after_K", "delta_K", "n_entities"],
              stat_rows)

    # ---------------- FIGURES (before/after) -----------------------------------
    print("Rendering before/after figures ...")
    figure_paths: list[str] = []
    if scenario_available:
        figure_paths += render_before_after(
            scen_joined, "scenario clusters",
            "gripper_scenario_clusters_revised_beforeafter",
            before_k=manifest_initial["scenario_cluster_count"],
            after_k=len(scen_after_sizes))
    for fam in FAMILIES:
        if fam not in req_by_family:
            continue
        figure_paths += render_before_after(
            req_by_family[fam], f"requirement clusters - family {fam}",
            f"gripper_requirement_clusters_{fam}_revised_beforeafter",
            before_k=req_before_counts.get(fam, 0),
            after_k=len(req_after_sizes_by_fam.get(fam, [])))

    # ---------------- analysis + manifest --------------------------------------
    analysis = {
        "generated_at": now_iso(),
        "label": ADJUDICATED_LABEL,
        "caveat": NOT_INDEPENDENT_CAVEAT,
        "join_diagnostics": {"scenario": scen_diag, "requirement": req_diag},
        "scenario_family_labels": scen_family_labels,
        "requirement_family_labels": req_family_labels,
        "scenario_change_log": scen_changes,
        "requirement_change_log": req_changes,
        "statistics": stats,
    }
    (OUT / "gripper_revision_analysis.json").write_text(
        json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "artifact": "GRIPPER cluster revision - Stage G (adjudicate + regenerate)",
        "generated_at": now_iso(),
        "protocol_stage": "G",
        "label": ADJUDICATED_LABEL,
        "not_independent_validation_caveat": NOT_INDEPENDENT_CAVEAT,
        "zero_model_calls": True,
        "input_workbooks": {
            "requirements_revised": {
                "path": rel(req_path), "status": req_status,
                "sha256": sha256_file(req_path)},
            "scenarios_revised": (
                {"path": rel(scen_path), "status": scen_status,
                 "sha256": sha256_file(scen_path)}
                if scenario_available else
                {"path": None, "status": scen_status,
                 "sha256": None,
                 "note": (
                     "BLOCKED: the task-specified scenario workbook at "
                     "paper/figures/cluster_appendix/GPT-Astra/ was not present; a "
                     "same-named file under paper/cluster_tables/GPT-ASTRA/ was open "
                     "in another process (locked) and differed in size from the "
                     "snapshot inspected earlier (337051 -> 248320 bytes). Not used.")}),
        },
        "source_automated_partition_sha256": source_sha,
        "archived_initial_partition": {
            "dir": rel(ARCHIVE_DIR),
            "scenario_csv": rel(ARCHIVE_DIR / "gripper_scenario_initial_partition.csv"),
            "requirement_csv": rel(ARCHIVE_DIR / "gripper_requirement_initial_partition.csv"),
            "counts_json": rel(ARCHIVE_DIR / "initial_partition_counts.json"),
        },
        "adjudicated_partition": {
            "scenario_csv": rel(ADJ_DIR / "gripper_scenario_adjudicated_partition.csv"),
            "requirement_csv": rel(ADJ_DIR / "gripper_requirement_adjudicated_partition.csv"),
        },
        "change_logs": {
            "scenario_json": rel(CHANGELOG_DIR / "gripper_scenario_change_log.json"),
            "scenario_csv": rel(CHANGELOG_DIR / "gripper_scenario_change_log.csv"),
            "requirement_json": rel(CHANGELOG_DIR / "gripper_requirement_change_log.json"),
            "requirement_csv": rel(CHANGELOG_DIR / "gripper_requirement_change_log.csv"),
        },
        "statistics": {
            "json": rel(STATS_DIR / "gripper_cluster_count_stats_before_after.json"),
            "csv": rel(STATS_DIR / "gripper_cluster_count_stats_before_after.csv"),
        },
        "figures": figure_paths,
        "figure_projection_note": (
            "ONE fixed 2-D PCA projection; coordinates REUSED from the frozen "
            "gripper_entity_point_map.csv (reference-free, unchanged by adjudication, "
            "no re-embedding). Identical x/y axis limits across before/after panels."
        ),
        "scenario_status": ("ok" if scenario_available else "BLOCKED_" + scen_status),
        "cluster_counts": {
            "scenario": {
                "before_automated_emergent_HAC": manifest_initial["scenario_cluster_count"],
                "after_human_adjudicated": (
                    len(scen_after_sizes) if scenario_available else None),
            },
            "requirement": {
                "before_automated_emergent_HAC": req_before_counts,
                "before_total": sum(req_before_counts.values()),
                "after_human_adjudicated": {
                    fam: len(req_after_sizes_by_fam.get(fam, [])) for fam in FAMILIES},
                "after_total": sum(len(v) for v in req_after_sizes_by_fam.values()),
            },
        },
        "adjudication_summary": {
            "scenario": {k: scen_changes[k] for k in
                         ("n_baseline_clusters", "n_adjudicated_families",
                          "n_merges", "n_splits", "n_entity_reassignments",
                          "n_one_to_one")},
            "requirement": req_changes["totals"],
        },
        "workbook_internal_review_status_note": (
            "The supplied workbooks label rows 'proposed_..._not_adjudicated' / "
            "'Not adjudicated or SME approved'. The user instructed these ARE the "
            "approved F-audit outcome to be treated as the adjudicated partition; "
            "this verbatim internal status is recorded here for transparency."
        ),
        "independent_evaluation": (
            "No held-out / untouched independent cluster-validation labels were "
            "found on disk. Independent evaluation (Stage H) is NOT available and "
            "must not be synthesized. " + NOT_INDEPENDENT_CAVEAT
        ),
        "scripts": {
            "inspector": rel(HERE / "inspect_revised_workbooks.py"),
            "builder": rel(HERE / "build_stageG_artifacts.py"),
        },
    }
    (OUT / "gripper_stageG_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(f"scenario status: {'ok' if scenario_available else 'BLOCKED_' + scen_status}")
    print(f"scenario K: {manifest_initial['scenario_cluster_count']} -> "
          f"{len(scen_after_sizes) if scenario_available else 'BLOCKED'}")
    print(f"requirement K per family (before->after):")
    for fam in FAMILIES:
        print(f"  {fam}: {req_before_counts.get(fam)} -> {len(req_after_sizes_by_fam.get(fam, []))}")
    print(f"requirement K total: {sum(req_before_counts.values())} -> "
          f"{sum(len(v) for v in req_after_sizes_by_fam.values())}")
    print(f"scenario adjudication: merges={scen_changes.get('n_merges')} "
          f"splits={scen_changes.get('n_splits')} "
          f"reassignments={scen_changes.get('n_entity_reassignments')}")
    print(f"requirement adjudication totals: {req_changes['totals']}")
    print(f"figures written: {len(figure_paths)}")
    print(f"manifest: {rel(OUT / 'gripper_stageG_manifest.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
