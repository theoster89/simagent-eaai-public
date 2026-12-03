"""Generate a companion interpretation correction for the JUICER diagonal.

This script is offline and read-only with respect to generated outputs. It
reads fixed repository artifacts, verifies the recorded generator settings,
and writes a separate correction JSON. It never edits variability results,
assignments, embeddings, labels, scores, or experiment databases.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PROTOCOL = (
    REPO_ROOT
    / "Output Files"
    / "Repeatability"
    / "juicer_repeatability_v2"
    / "protocol.json"
)
SINGLECALL_GENERATION = (
    REPO_ROOT
    / "Output Files"
    / "Repeatability"
    / "singlecall_assessment"
    / "reports"
    / "generation.json"
)
IMMUTABLE_VARIABILITY = (
    REPO_ROOT
    / "Output Files"
    / "Repeatability"
    / "singlecall_assessment"
    / "reports"
    / "variability.json"
)
OUTPUT = (
    REPO_ROOT
    / "Output Files"
    / "Repeatability"
    / "singlecall_assessment"
    / "reports"
    / "variability_interpretation_correction.json"
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate() -> dict[str, Any]:
    protocol = read_json(WORKFLOW_PROTOCOL)
    generation = read_json(SINGLECALL_GENERATION)
    variability = read_json(IMMUTABLE_VARIABILITY)

    workflow = next(
        model for model in protocol["models"] if model["id"] == "gpt-5.6-sol_xhigh"
    )
    singlecall = generation["generation_model_config"]

    assert workflow["model"] == "gpt-5.6-sol"
    assert workflow["reasoning_effort"] == "xhigh"
    assert workflow["max_output_tokens"] == 128_000
    assert singlecall["model"] == "gpt-5.6-sol"
    assert singlecall["reasoning_effort"] == "max"
    assert singlecall["max_output_tokens"] == 128_000

    rows = variability["variability"]["requirement_end_to_end"]["rows"]
    single_row = next(row for row in rows if row["arm"] == "singlecall")
    workflow_row = next(
        row for row in rows if row["arm"] == "wf:gpt-5.6-sol_xhigh"
    )
    assert single_row["cluster_count"] == 168
    assert workflow_row["cluster_count"] == 80

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "artifact_role": (
            "companion interpretation/provenance correction; the source variability "
            "report remains unchanged"
        ),
        "supersedes_interpretation_only": "variability.json primary_pairing",
        "source_artifacts": {
            "workflow_protocol": {
                "path": str(WORKFLOW_PROTOCOL.relative_to(REPO_ROOT)).replace("\\", "/"),
                "sha256": sha256(WORKFLOW_PROTOCOL),
            },
            "singlecall_generation": {
                "path": str(SINGLECALL_GENERATION.relative_to(REPO_ROOT)).replace("\\", "/"),
                "sha256": sha256(SINGLECALL_GENERATION),
            },
            "variability": {
                "path": str(IMMUTABLE_VARIABILITY.relative_to(REPO_ROOT)).replace("\\", "/"),
                "sha256": sha256(IMMUTABLE_VARIABILITY),
            },
        },
        "arm_provenance": {
            "workflow_loop_rag": {
                "config_id": workflow["id"],
                "model": workflow["model"],
                "family": workflow["family"],
                "reasoning_effort": workflow["reasoning_effort"],
                "max_output_tokens": workflow["max_output_tokens"],
            },
            "singlecall_no_rag": {
                "config_id": singlecall["id"],
                "model": singlecall["model"],
                "reasoning_effort": singlecall["reasoning_effort"],
                "max_output_tokens": singlecall["max_output_tokens"],
            },
        },
        "interpretation": {
            "correct_statement": (
                "same base model; composite contrast confounded by reasoning effort "
                "and simultaneous loop/RAG changes"
            ),
            "causal_scope": (
                "descriptive composite/deployed-system contrast only; direction of "
                "reasoning-effort confound unknown"
            ),
            "cannot_isolate": [
                "iteration/loop effect",
                "RAG effect",
                "architecture effect",
                "reasoning-effort effect",
                "factor interactions",
            ],
        },
        "descriptive_results_retained": {
            "workflow_loop_rag_xhigh_clusters": workflow_row["cluster_count"],
            "singlecall_no_rag_max_clusters": single_row["cluster_count"],
            "requirements_per_condition": 800,
            "cluster_count_ratio_single_to_workflow": 2.1,
            "citable_wording": (
                "Observed 80 versus 168 clusters under Loop+RAG+xhigh and "
                "Single+NoRAG+max composite conditions."
            ),
        },
        "sme_astra_treatment": {
            "historical_labels_and_scores": (
                "valid for the actual historical outputs; retain unchanged"
            ),
            "strict_all_max_factorial": "not validated by the historical labels/scores",
            "new_loop_rag_max_requirement": (
                "collect a blind human bridge subset before transferring human anchors"
            ),
        },
        "correction_document": "paper/DIAGONAL_COMPARISON_EFFORT_CONFOUND.md",
    }


def main() -> int:
    payload = generate()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
