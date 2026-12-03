"""Appendix G: trace every field shown in the stage excerpts to the shipped example records.

Appendix G prints shortened excerpts of real stage outputs for the gripper. Their sources ship
under ``examples/gripper/``:
  * Stages 2-3 (frozen study): ``frozen_study_P005_gpt-5.6-sol_xhigh/02_scenarios.json`` and
    ``03_requirements_SC_001.json``, the trial P005 / gpt-5.6-sol_xhigh calls of
    ``gripper_repeatability_v3``;
  * Stages 4-5 (frozen-study requirement SC_001_REQ_001): ``.../downstream_SC_001_REQ_001/``,
    the simulation-classifier call and the configuration-A planner call;
  * Stages 1 and 6-8 (demonstrator): ``demonstrator_2026-06-12/``, the node outputs of one
    end-to-end add-in run.
Each printed field value must occur in the corresponding record. Values the manuscript shortens
(lines ending mid-word) are checked as prefixes of the stored value.
Security note (workspace Secure-Python rule 1): repo-relative constant paths only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
REPO = ROOT.parent
EXAMPLES = REPO / "examples" / "gripper"
FROZEN = EXAMPLES / "frozen_study_P005_gpt-5.6-sol_xhigh"
DOWNSTREAM = FROZEN / "downstream_SC_001_REQ_001"
DEMO = EXAMPLES / "demonstrator_2026-06-12"
OUTPUT_JSON = ROOT / "data" / "appendix_g_excerpts_regenerated.json"

REQ = "SC_001_REQ_001"
STAGE_1_LINES = ("**Assembly Name** 4-Bar Motorized Robotic Gripper Assembly", "**Industry** Electronics",
                 "---INSTRUCTION FOR simulation_expert_4---", "---END INSTRUCTION---", "**Confidence: 0.92**")
STAGE_2 = {"scenario_name": "An operator uses the gripper to place circuit-board modules throughout a pro",
           "scenario_description": "At an electronics assembly cell, an operator loads a tray of circuit-"}
STAGE_3 = {"requirement": "The gripper assembly shall withstand and transfer combined gripping reactions,",
           "failure_mode": "Yielding or fracture of a finger or linkage", "source_nature": "inferred",
           "source": "ISO-12100.pdf", "source_location": "ISO-12100.pdf Chunk #71, ISO 12100:2010 Annex B.3"}
STAGE_4 = {"is_simulatable": "yes", "physics_types": ["kinematics", "statics", "structural_dynamics", "rigid_body_contacts"],
           "analysis_types": ("quasi-static", "implicit dynamics", "nonlinear contact", "rigid body conta"),
           "supported_analysis_type": "no", "modeling_assumption": ""}
STAGE_5 = {"inferred_decision_quantity": "Pose- and cycle-resolved envelopes of fingertip pressure; pin,",
           "missing_capability": "structural_dynamics through implicit dynamics",
           "affected_output": "Time-domain dynamic amplification, transient stress and alignment peak",
           "preferred_option_id": "W1",
           "choose_when": "Select when synchronized motion, force or pressure measurements and modal",
           "combination_or_envelope_strategy": "Use the synchronized cycle timing to combine grip, pa",
           "condition": "The synchronized interface-load or pressure histories required by S3 are",
           "escalate_to": "W2"}
STAGE_6 = {"analysis_types": ["linear static", "modal"], "name": "nodal_force", "category": "mechanical_loads_constraints",
           "components_affected": ["Left Gripper Finger", "Right Gripper Finger"], "units": "N",
           "value": "", "source_nature": "", "inference_rationale": "", "sources": [], "source_location": []}
STAGE_7 = {"ambient_temperature": {"value": "298", "units": "K", "source_nature": "inferred",
                                   "sources": ["IEC-62368-1.pdf"], "source_location": ["IEC-62368-1 chunk_171"]},
           "nodal_force": {"value": "0.5 N", "units": "N", "source_nature": "llm_knowledge",
                           "sources": [], "source_location": []}}
STAGE_8 = {"req_id": "SC_001_REQ_002", "component": "Left Gripper Finger", "material": "Aluminum", "behavior": "elastic",
           "model": "linear isotropic elasticity", "parameters": {"E": "", "nu": "", "rho": "", "alpha": ""}}
FENCED_JSON = re.compile(r"```json\s*(.*?)```", re.DOTALL)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fenced_objects(text: str) -> list[Any]:
    blocks = FENCED_JSON.findall(text)
    return [json.loads(block) for block in blocks] if blocks else [json.loads(text)]


def demonstrator_items(path: Path) -> list[dict[str, Any]]:
    """Demonstrator stage outputs are lists whose items are objects or agent responses kept as
    strings with a markdown ``json`` fence; return the decoded objects."""
    items: list[dict[str, Any]] = []
    for item in load_json(path):
        items.extend([item] if isinstance(item, dict) else fenced_objects(item))
    return items


def first(items: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    return next((item for item in items if predicate(item)), {})


class Checker:
    def __init__(self) -> None:
        self.checks = 0
        self.failures: list[str] = []
        self.report: dict[str, Any] = {}

    def expect(self, stage: str, label: str, ok: bool, got: Any) -> None:
        self.checks += 1
        self.report.setdefault(stage, {})[label] = got
        if not ok:
            self.failures.append(f"{stage} {label}: stored={got!r}")

    def equal(self, stage: str, label: str, got: Any, want: Any) -> None:
        self.expect(stage, label, got == want, got)

    def prefix(self, stage: str, label: str, got: Any, want: str) -> None:
        self.expect(stage, label, isinstance(got, str) and got.startswith(want), got)


def main() -> None:
    c = Checker()

    classifier_text = (DEMO / "01_product_classifier.txt").read_text(encoding="utf-8")
    for line in STAGE_1_LINES:
        c.expect("Stage 1", line, line in classifier_text, line in classifier_text)

    scenario = first(load_json(FROZEN / "02_scenarios.json")["scenarios"], lambda s: s.get("sc_id") == "SC_001")
    requirement = first(load_json(FROZEN / "03_requirements_SC_001.json")["requirements"], lambda r: r.get("req_id") == REQ)
    c.prefix("Stage 2", "scenario_name (scenario record)", scenario.get("scenario"), STAGE_2["scenario_name"])
    c.prefix("Stage 2", "scenario_name (child back-link)", requirement.get("scenario_name"), STAGE_2["scenario_name"])
    c.prefix("Stage 2", "scenario_description", scenario.get("scenario_description"), STAGE_2["scenario_description"])
    c.equal("Stage 2", "child category", requirement.get("category"), "Structural")
    c.equal("Stage 2", "child priority", requirement.get("priority"), 2)

    c.prefix("Stage 3", "requirement", requirement.get("requirement"), STAGE_3["requirement"])
    c.expect("Stage 3", "failure_modes", STAGE_3["failure_mode"] in requirement.get("failure_modes", []), requirement.get("failure_modes"))
    c.equal("Stage 3", "source_nature", requirement.get("source_nature"), STAGE_3["source_nature"])
    c.expect("Stage 3", "source", STAGE_3["source"] in requirement.get("source", []), requirement.get("source"))
    c.expect("Stage 3", "source_location", STAGE_3["source_location"] in requirement.get("source_location", []),
             requirement.get("source_location"))
    c.equal("Stage 3", "scenario_id", requirement.get("scenario_id"), "SC_001")

    classifier = load_json(DOWNSTREAM / "04_simulation_classifier.json")["output"]
    c.equal("Stage 4", "scenario_id", classifier.get("scenario_id"), "SC_001")
    c.equal("Stage 4", "req_id", classifier.get("req_id"), REQ)
    for key in ("is_simulatable", "physics_types", "supported_analysis_type", "modeling_assumption"):
        c.equal("Stage 4", key, classifier.get(key), STAGE_4[key])
    analyses = classifier.get("analysis_types", [])
    shown = STAGE_4["analysis_types"]
    c.expect("Stage 4", "analysis_types", list(analyses[:3]) == list(shown[:3]) and len(analyses) > 3
             and analyses[3].startswith(shown[3]), analyses)

    planner_record = load_json(DOWNSTREAM / "05_alternative_planner_config_A.json")
    planner = planner_record["output"]
    c.equal("Stage 5", "configuration", planner_record.get("arm"), "A")
    c.equal("Stage 5", "req_id", planner.get("req_id"), REQ)
    c.prefix("Stage 5", "inferred_decision_quantity", planner.get("inferred_decision_quantity"), STAGE_5["inferred_decision_quantity"])
    gap = first(planner.get("capability_gaps", []), lambda g: g.get("missing_capability") == STAGE_5["missing_capability"])
    c.equal("Stage 5", "missing_capability", gap.get("missing_capability"), STAGE_5["missing_capability"])
    c.prefix("Stage 5", "affected_output", gap.get("affected_output"), STAGE_5["affected_output"])
    c.equal("Stage 5", "preferred_option_id", planner.get("preferred_option_id"), STAGE_5["preferred_option_id"])
    option = first(planner.get("recommended_workflows", []), lambda w: w.get("option_id") == STAGE_5["preferred_option_id"])
    c.prefix("Stage 5", "W1 choose_when", option.get("choose_when"), STAGE_5["choose_when"])
    c.prefix("Stage 5", "W1 combination_or_envelope_strategy", option.get("combination_or_envelope_strategy"),
             STAGE_5["combination_or_envelope_strategy"])
    trigger = first(option.get("escalation_triggers", []), lambda t: str(t.get("condition", "")).startswith(STAGE_5["condition"]))
    c.prefix("Stage 5", "W1 escalation condition", trigger.get("condition"), STAGE_5["condition"])
    c.equal("Stage 5", "W1 escalate_to", trigger.get("escalate_to"), STAGE_5["escalate_to"])

    conditions = first(demonstrator_items(DEMO / "06_simulation_conditions.json"), lambda r: r.get("req_id") == REQ)
    c.equal("Stage 6", "analysis_types", conditions.get("analysis_types"), STAGE_6["analysis_types"])
    parameter = first(conditions.get("environmental_parameters", []), lambda p: p.get("name") == STAGE_6["name"])
    c.equal("Stage 6", "req_id (parameter)", parameter.get("req_id"), REQ)
    for key in ("name", "category", "components_affected", "units", "value", "source_nature", "inference_rationale",
                "sources", "source_location"):
        c.equal("Stage 6", key, parameter.get(key), STAGE_6[key])

    values = demonstrator_items(DEMO / "07_condition_values.json")
    for name, fields in STAGE_7.items():
        record = first(values, lambda r, n=name: r.get("req_id") == REQ and r.get("name") == n)
        for key, want in fields.items():
            c.equal("Stage 7", f"{name}/{key}", record.get(key), want)

    blocks = fenced_objects((DEMO / "08_constitutive_models.txt").read_text(encoding="utf-8"))
    material = first(blocks, lambda b: b.get("req_id") == STAGE_8["req_id"])
    c.equal("Stage 8", "req_id", material.get("req_id"), STAGE_8["req_id"])
    model = first(material.get("constitutive_models", []), lambda m: m.get("component") == STAGE_8["component"])
    for key in ("component", "material", "behavior", "model", "parameters"):
        c.equal("Stage 8", key, model.get(key), STAGE_8[key])

    for stage, fields in c.report.items():
        print(f"  {stage}: {len(fields)} field(s) checked")
    OUTPUT_JSON.write_text(json.dumps(c.report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nAppendix G excerpts vs shipped example records: {c.checks - len(c.failures)}/{c.checks} "
          f"[{'PASS' if not c.failures else 'FAIL'}]")
    for failure in c.failures:
        print(f"    {failure}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
