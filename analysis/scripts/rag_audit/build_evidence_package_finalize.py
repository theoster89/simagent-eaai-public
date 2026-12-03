# -*- coding: utf-8 -*-
"""
Phase B of the reviewer evidence-package builder (PRUNE-CHECK + INVENTORY + HASHES + ZIP).

Compliance: standard library only (os, json, hashlib, zipfile, pathlib, datetime,
stat, time). No model/API/DB access. All paths are fixed constants; no argv/stdin/env
flows into any file operation. No eval/exec/subprocess/pickle/dynamic import. Reads the
staged files, writes INVENTORY.md + FILE_HASHES.txt into the staging dir, and writes
the zip next to it. Nothing under 'Output Files/' is touched.
"""

import hashlib
import json
import os
import shutil
import stat
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RAG_AUDIT = REPO / "paper" / "rag_audit"
STAGING = RAG_AUDIT / "evidence_package"
ZIP_PATH = RAG_AUDIT / "rag_evidence_package.zip"
STAGE_SCRIPT = RAG_AUDIT / "build_evidence_package_stage.py"
FINALIZE_SCRIPT = RAG_AUDIT / "build_evidence_package_finalize.py"

INVENTORY = "INVENTORY.md"
HASHES = "FILE_HASHES.txt"

SECTION_DIRS = [
    "01_claims_index", "02_experiment_arm_definitions", "03_trial_level_results",
    "04_assignment_evidence", "05_novelty_centrality_clarification",
    "06_retrieval_lineage_provenance", "07_statistical_sensitivity_results",
    "08_threshold_uncertainty_power",
]

# Per-file one-line descriptions (relative POSIX path -> description). Files not listed
# get a filename/extension-based fallback.
DESCRIPTIONS = {
    "README.md": "Package overview, three claim families, section map, reproduction commands.",
    "DATA_DICTIONARY.md": "Definitions of every exported CSV column and JSON key, with units/ranges.",
    "FILE_HASHES.txt": "SHA-256 and byte size of every file in the package (self excluded).",
    "REPRODUCTION_COMMANDS.md": "Exact repeatability-venv commands that regenerate the canonical artifacts.",
    "REFERENCES.md": "Gelman & Stern (2006) and the scikit-learn cross-validation documentation.",
    "UNRESOLVED_QUESTIONS.md": "What is not established / still open / untestable / deliberately excluded.",
    "INVENTORY.md": "This complete file listing with per-file one-line descriptions.",
    "KEY_NUMBERS.json": "Headline numbers read from canonical artifacts at build time (full precision), each with a source pointer.",
    "01_claims_index/README.md": "How to read the claims index.",
    "01_claims_index/claims_index.md": "Claims table: claim, family, status, evidence pointer, build-time key value.",
    "01_claims_index/claims_index.csv": "Machine-readable claims index.",
    "02_experiment_arm_definitions/ARMS.md": "Precise definitions of the 2x2, C2, juicer and gripper arms.",
    "02_experiment_arm_definitions/arm_definitions.csv": "Machine-readable arm definition table.",
    "03_trial_level_results/README.md": "Guide to the unrounded trial-level CSVs.",
    "03_trial_level_results/per_trial_metrics_2x2.csv": "2x2 per-trial coverage counts (4 arms x 50 trials).",
    "03_trial_level_results/pooled_descriptives_2x2.csv": "2x2 per-arm pooled requirement/cluster/novelty descriptives.",
    "03_trial_level_results/per_trial_metrics_c2.csv": "C2 single_rag_combined per-trial coverage counts (50 trials).",
    "03_trial_level_results/per_trial_metrics_by_reference_set.csv": "2x2 per-trial counts under frozen + 3 held-out reference sets.",
    "04_assignment_evidence/README.md": "How assignments reproduce coverage and why cluster counts are reference-set independent.",
    "04_assignment_evidence/requirement_assignments_2x2.json": "Per-requirement nearest-medoid assignments for the 2x2 (3,200 records).",
    "04_assignment_evidence/requirement_assignments_c2.json": "Per-requirement nearest-medoid assignments for C2 (800 records).",
    "05_novelty_centrality_clarification/NOVELTY_OCCUPANCY_CENTRALITY.md": "Novelty=1-match rate; cluster counts reference-set independent; centrality as competing unproven mechanism.",
    "06_retrieval_lineage_provenance/README.md": "Guide to the frozen-RAG and scramble/corrected lineage evidence.",
    "06_retrieval_lineage_provenance/RAG_FROZEN_EVIDENCE_AUDIT.md": "Full frozen-RAG audit (what chunks each arm used; byte-identical groups).",
    "06_retrieval_lineage_provenance/rag_audit_report.json": "Machine-readable frozen-RAG audit (counts, lineage SHA-256 groups, no text drift).",
    "06_retrieval_lineage_provenance/RAG_EVIDENCE_BY_PRODUCT.md": "Per-product (juicer/gripper) retrieval evidence summary.",
    "06_retrieval_lineage_provenance/rag_evidence_by_product.json": "Machine-readable per-product retrieval rollups.",
    "06_retrieval_lineage_provenance/frozen_rag_artifacts.csv": "One row per frozen snapshot: role, SHA-256, bytes, counts.",
    "06_retrieval_lineage_provenance/rag_bundle_category_check.csv": "Declared vs query-inferred bundle category (scramble diagnostic).",
    "06_retrieval_lineage_provenance/rag_chunk_occurrences.csv": "Every retrieved chunk occurrence (2,665 rows) with tier/rank/cosine.",
    "06_retrieval_lineage_provenance/rag_document_rollup.csv": "Per-document occurrence and similarity rollup.",
    "06_retrieval_lineage_provenance/rag_unique_chunks.csv": "The 294 distinct frozen chunks with identity and SHA-256.",
    "06_retrieval_lineage_provenance/RETRIEVAL_REPRODUCTION_CEILINGS.md": "Why retrieval cannot be reproduced bit-exactly; documented drift.",
    "06_retrieval_lineage_provenance/corpus_fidelity/CORPUS_FIDELITY.md": "Corpus-fidelity verification (294/294 exact) against the originally-queried corpus.",
    "06_retrieval_lineage_provenance/corpus_fidelity/CORPUS_FIDELITY_simagent_copy.md": "Corpus-fidelity verification against the duplicate corpus copy.",
    "06_retrieval_lineage_provenance/corpus_fidelity/corpus_fidelity_report.json": "Machine-readable corpus-fidelity report (original path).",
    "06_retrieval_lineage_provenance/corpus_fidelity/corpus_fidelity_report_simagent_copy.json": "Machine-readable corpus-fidelity report (duplicate copy).",
    "06_retrieval_lineage_provenance/corpus_fidelity/chunk_fidelity.csv": "Per-chunk fidelity verdicts (original path).",
    "06_retrieval_lineage_provenance/corpus_fidelity/chunk_fidelity_simagent_copy.csv": "Per-chunk fidelity verdicts (duplicate copy).",
    "06_retrieval_lineage_provenance/scramble_lineage/label_correction_audit.json": "Max-effort label-correction audit (0 files changed; per-occurrence verdicts).",
    "07_statistical_sensitivity_results/README.md": "Guide to reference sensitivity, family decomposition, C2, revalidation, SME branch.",
    "07_statistical_sensitivity_results/reference_sensitivity/REFERENCE_SENSITIVITY.md": "Full reference-set sensitivity analysis (frozen vs 3 held-out).",
    "07_statistical_sensitivity_results/reference_sensitivity/reference_sensitivity_results.json": "Machine-readable reference-set sensitivity results.",
    "07_statistical_sensitivity_results/reference_sensitivity/coverage_by_reference_set.csv": "Q1 coverage per reference set and holdout.",
    "07_statistical_sensitivity_results/reference_sensitivity/factorial_by_reference_set.csv": "Q2 2x2 factorial effects per reference set.",
    "07_statistical_sensitivity_results/reference_sensitivity/family_decomposition.csv": "Q3 per-family (M01 control) decomposition of the RAG/Loop effects.",
    "07_statistical_sensitivity_results/reference_sensitivity/alternative_medoids_alt_v005_v009.json": "Held-out alternative reference set (variants V005-V009).",
    "07_statistical_sensitivity_results/reference_sensitivity/alternative_medoids_alt_v010_v014.json": "Held-out alternative reference set (variants V010-V014).",
    "07_statistical_sensitivity_results/reference_sensitivity/alternative_medoids_alt_v050_v054.json": "Held-out alternative reference set (variants V050-V054).",
    "07_statistical_sensitivity_results/architecture_ablation_2x2/ARCHITECTURE_ABLATION_RESULTS.md": "The 2x2 factorial results narrative (effects, CIs, sign-flip p).",
    "07_statistical_sensitivity_results/architecture_ablation_2x2/revalidation.json": "2x2 revalidation from frozen records (new_model_calls = 0).",
    "07_statistical_sensitivity_results/c2_no_loop_edge/C2_NO_LOOP_EDGE.md": "C2 no-loop-edge analysis narrative.",
    "07_statistical_sensitivity_results/c2_no_loop_edge/c2_no_loop_edge_results.json": "C2 contrasts vs the four arms; grounding provenance; not a 2x2 cell.",
    "07_statistical_sensitivity_results/c2_no_loop_edge/revalidation_c2.json": "C2 revalidation / citation provenance.",
    "07_statistical_sensitivity_results/c2_no_loop_edge/call_ledger.json": "C2 call accounting.",
    "07_statistical_sensitivity_results/c2_no_loop_edge/shared_evidence_manifest.json": "C2 shared-evidence batch manifest.",
    "07_statistical_sensitivity_results/c2_no_loop_edge/snapshots/assembly_graph.json": "Frozen C2 assembly graph snapshot.",
    "07_statistical_sensitivity_results/c2_no_loop_edge/snapshots/frozen_inputs.jsonl": "Frozen C2 per-trial inputs.",
    "07_statistical_sensitivity_results/c2_no_loop_edge/snapshots/c1_ri_rag_bundles.json": "C1 requirement RAG bundles (for the C1->C2 contrast).",
    "07_statistical_sensitivity_results/c2_no_loop_edge/snapshots/c2_shared_chunk_batch.json": "The single shared evidence batch supplied to C2.",
    "07_statistical_sensitivity_results/c2_no_loop_edge/snapshots/c2_combined_query_set.json": "C2 combined query set.",
    "07_statistical_sensitivity_results/sme_accuracy_branch/SME_ACCURACY_CONCLUSION.md": "SME inter-rater conclusion: NOT concludable.",
    "07_statistical_sensitivity_results/sme_accuracy_branch/supersession_ledger.json": "Record of the superseded (archived, not deleted) Sept-2026 SME1 validation.",
    "07_statistical_sensitivity_results/sme_accuracy_branch/three_rater_alpha.json": "Three-rater Krippendorff alpha: NOT COMPUTABLE (empty three-rater subset).",
    "07_statistical_sensitivity_results/sme_accuracy_branch/blind_id_overlap.json": "Rater membership and co-scored overlap counts (sme1_vs_sme3 = 0).",
    "07_statistical_sensitivity_results/sme_accuracy_branch/pairwise_agreement.csv": "Pairwise quadratic-weighted kappa per criterion (pseudonymous).",
    "07_statistical_sensitivity_results/sme_accuracy_branch/completion_audit.csv": "Per-rater per-criterion completion audit (pseudonymous).",
    "07_statistical_sensitivity_results/sme_accuracy_branch/superseded_20261001_README.md": "Notice for the superseded SME1 archive.",
    "08_threshold_uncertainty_power/THRESHOLDS_AND_POWER.md": "Thresholds, cosine/margin definitions, power/precision, significance-vs-artifact framing, post-hoc marking.",
    "08_threshold_uncertainty_power/threshold_power_key_numbers.json": "Build-time key numbers for Section 8 (identical to KEY_NUMBERS.json).",
    "08_threshold_uncertainty_power/power_precision_cost.json": "Power, precision, equivalence (TOST), collinearity, cost model; methodological warnings.",
    "08_threshold_uncertainty_power/POWER_AND_PRECISION.md": "Power/precision/cost narrative for the 2x2.",
    "08_threshold_uncertainty_power/factorial_results.json": "The 2x2 factorial estimates/CIs/p-values (upstream artifact).",
    "08_threshold_uncertainty_power/repeatability_confidence_intervals.json": "Semantic-repeatability CIs per arm/stage/metric; locked thresholds; richness.",
    "08_threshold_uncertainty_power/repeatability_confidence_intervals.csv": "Machine-readable semantic-repeatability CIs.",
    "08_threshold_uncertainty_power/thresholds/juicer_requirement_threshold_calibration.json": "Juicer requirement threshold calibration (selected 0.874759345).",
    "08_threshold_uncertainty_power/thresholds/juicer_scenario_threshold_calibration.json": "Juicer scenario threshold calibration (selected 0.877206135).",
    "08_threshold_uncertainty_power/thresholds/gripper_requirement_threshold_calibration.json": "Gripper requirement threshold calibration (selected 0.87878219).",
    "08_threshold_uncertainty_power/thresholds/gripper_scenario_threshold_calibration.json": "Gripper scenario threshold calibration (selected 0.85015178).",
    "build_scripts/build_evidence_package_stage.py": "Phase A: staging + copy + build-time number extraction (auditable).",
    "build_scripts/build_evidence_package_finalize.py": "Phase B: inventory + SHA-256 manifest + zip (this script, auditable).",
}

FALLBACK = {
    "README.md": "Section guide.",
    ".md": "Narrative/analysis document.",
    ".json": "Machine-readable analysis artifact.",
    ".csv": "Tabular data export.",
    ".jsonl": "Line-delimited JSON snapshot.",
    ".py": "Build script (auditable).",
    ".txt": "Text artifact.",
}


def _chmod_write(path):
    try:
        os.chmod(path, stat.S_IWRITE)
    except OSError:
        pass


def iter_files(exclude_names=()):
    out = []
    for root, _dirs, files in os.walk(STAGING):
        for name in files:
            if name in exclude_names:
                continue
            p = Path(root) / name
            rel = p.relative_to(STAGING).as_posix()
            out.append((rel, p))
    out.sort(key=lambda t: t[0])
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(rel: str) -> str:
    if rel in DESCRIPTIONS:
        return DESCRIPTIONS[rel]
    base = rel.rsplit("/", 1)[-1]
    if base in FALLBACK:
        return FALLBACK[base]
    ext = "." + base.rsplit(".", 1)[-1] if "." in base else ""
    return FALLBACK.get(ext, "Artifact.")


def copy_build_scripts():
    dst = STAGING / "build_scripts"
    dst.mkdir(parents=True, exist_ok=True)
    for src in (STAGE_SCRIPT, FINALIZE_SCRIPT):
        if src.exists():
            shutil.copy2(src, dst / src.name)


def generate_inventory():
    files = iter_files(exclude_names=(INVENTORY, HASHES))
    # include the two meta files explicitly so the inventory is complete
    rows = []
    for rel, p in files:
        rows.append((rel, p.stat().st_size, describe(rel)))
    rows.append((HASHES, None, describe(HASHES)))
    rows.append((INVENTORY, None, describe(INVENTORY)))
    rows.sort(key=lambda t: t[0])

    lines = ["# Inventory\n",
             f"Complete listing of the package ({len(rows)} files). Generated "
             f"{datetime.now(timezone.utc).isoformat()}. Sizes in bytes; `(build)` = "
             f"written during packaging.\n",
             "| File | Bytes | Description |", "|---|---:|---|"]
    for rel, size, desc in rows:
        size_s = "(build)" if size is None else str(size)
        lines.append(f"| `{rel}` | {size_s} | {desc.replace('|', '/')} |")
    lines.append("")
    inv = STAGING / INVENTORY
    _chmod_write(inv)
    with open(inv, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return len(rows)


def generate_hashes():
    files = iter_files(exclude_names=(HASHES,))  # includes INVENTORY.md, excludes FILE_HASHES.txt itself
    lines = [
        "# SHA-256 manifest for rag_evidence_package",
        f"# generated {datetime.now(timezone.utc).isoformat()}",
        "# format: <sha256>  <bytes>  <relative-path>   (FILE_HASHES.txt itself is excluded)",
    ]
    total_bytes = 0
    for rel, p in files:
        digest = sha256_of(p)
        size = p.stat().st_size
        total_bytes += size
        lines.append(f"{digest}  {size}  {rel}")
    hpath = STAGING / HASHES
    _chmod_write(hpath)
    with open(hpath, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return len(files), total_bytes


def make_zip():
    if ZIP_PATH.exists():
        _chmod_write(ZIP_PATH)
        for _ in range(6):
            try:
                ZIP_PATH.unlink()
                break
            except (PermissionError, OSError):
                time.sleep(1.0)
    files = iter_files()  # everything, including INVENTORY.md and FILE_HASHES.txt
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, p in files:
            zf.write(p, arcname=f"evidence_package/{rel}")
    return len(files)


def section_counts():
    counts = {}
    for rel, _p in iter_files():
        top = rel.split("/", 1)[0]
        key = top if (top in SECTION_DIRS or top == "build_scripts") else "(top-level)"
        counts[key] = counts.get(key, 0) + 1
    return counts


def main():
    assert STAGING.exists(), "staging dir missing; run the stage script first"
    copy_build_scripts()
    n_inv = generate_inventory()
    n_hash, total_bytes = generate_hashes()
    n_zip = make_zip()
    zip_sha = sha256_of(ZIP_PATH)
    zip_size = ZIP_PATH.stat().st_size

    print("=== PHASE B COMPLETE ===")
    print(f"inventory rows: {n_inv}")
    print(f"files hashed (excl FILE_HASHES.txt): {n_hash}")
    print(f"files zipped: {n_zip}")
    print(f"staging total bytes (hashed set): {total_bytes}")
    print(f"ZIP: {ZIP_PATH}")
    print(f"ZIP bytes: {zip_size}")
    print(f"ZIP sha256: {zip_sha}")
    print("--- section file counts ---")
    for k in sorted(section_counts()):
        print(f"   {k}: {section_counts()[k]}")


if __name__ == "__main__":
    main()
