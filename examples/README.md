# Example records

Real stage outputs of the Simulation Preparation Workflow, copied from the study records.
Nothing here was written or edited by hand: each file is the model output as stored, and every
folder has a `MANIFEST.json` giving the source record, its SHA-256, the stage, and the run
metadata. They are here to show what each stage emits; the reported statistics are computed
from the records under `analysis/data/` (see [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md)).

Standards are cited by document name and chunk locator only (for example
`ISO-12100.pdf Chunk #71`). No standards text is reproduced.

## Contents

| Folder | What it is | Stages |
| --- | --- | --- |
| `juicer/frozen_study_P005_gpt-5.6-sol_xhigh/` | One end-to-end trial of the frozen juicer study (`juicer_repeatability_v2`, trial P005, GPT-5.6 Sol at `reasoning_effort=xhigh`): one scenario call and four requirement calls, 4 scenarios and 16 requirements | 2-3 |
| `gripper/frozen_study_P005_gpt-5.6-sol_xhigh/` | The same trial slot of the frozen gripper study (`gripper_repeatability_v3`): 4 scenarios and 16 requirements | 2-3 |
| `gripper/frozen_study_P005_gpt-5.6-sol_xhigh/downstream_SC_001_REQ_001/` | Simulation-classifier output and two alternative-planner outputs (configuration A, per-scenario prompt with RAG; configuration B_min, minimal prompt) for requirement `SC_001_REQ_001` of that trial | 4-5 |
| `gripper/demonstrator_2026-06-12/` | Every node output of one end-to-end demonstrator run of the add-in on the gripper assembly (5 scenarios, 15 requirements, parameter identification, value resolution and constitutive models) | 1-4, 6-8 |

Stage numbers follow Appendix G of the manuscript: 1 product classifier, 2 use-case scenario
identifier, 3 requirement identifier, 4 simulation classifier, 5 alternative analysis planner,
6 simulation condition identifier, 7 simulation condition value extractor, 8 constitutive
relation identifier, 9 data aggregation (a collection step with no model output).

## Relation to the manuscript

- **Appendix G** prints shortened excerpts of these files. Stages 2-5 come from the gripper
  frozen-study trial and its downstream folder; stages 1 and 6-8 come from the demonstrator run.
  `analysis/scripts/compute/appendix_g_excerpts.py` checks that every field value printed in
  Appendix G occurs in these records (60 fields).
- The frozen-study trials are part of the confirmatory records analysed in Sections 4.1-4.3.
  Every scenario and requirement in them has a row in
  `analysis/data/cluster_tables/pca_point_map/<product>_entity_point_map.csv`
  (`trial_id = P005`, `arm = gpt-5.6-sol_xhigh`; join on `source_call_id`), which carries the
  embedding-space coordinates and nearest-reference similarities used in the analysis.
- The demonstrator run is not one of the frozen-study trials, but the gripper study was seeded
  from it. Its stage 2 output is identical to the scenario output in
  `checkpoint_Standard_Scenario_Identifier_20260612_114632.json`, one of the frozen source
  checkpoints pinned by SHA-256 in `analysis/data/repeatability/gripper_repeatability_v3/protocol.json`
  (`source_files`). The study then compared models across paired, semantically equivalent input
  perturbations, with the retrieved evidence frozen from that run (`source_scope` in the same
  protocol).

## Format notes

- **Frozen-study scenario call.** The raw scenario output names its fields `sc_id` and
  `scenario`. The requirement records repeat the parent as `scenario_id`, `scenario_name` and
  `scenario_description`, which is the combined representation shown in Appendix G.
- **Downstream folder.** Each file is one parsed call record re-indented for reading. The manifest
  gives the SHA-256 of the original JSONL line. `provenance.contains_secrets` is `false` in every
  record. These calls ran on 23 September 2026 as the smoke test of a separate planner ablation;
  that ablation is not reported in the manuscript.
- **Demonstrator outputs** are kept as emitted. The product classifier emits headed text, and the
  scenario and constitutive-model stages wrap their JSON in prose or a markdown fence, so those
  three files are `.txt`. In the stage 4, 6 and 7 files, a list item is either an object or an
  agent response stored as a string inside a markdown `json` fence; strip the fence before
  parsing such an item.
- `priority` is an integer from 1 (highest) to 5. Values resolved in stage 7 are strings (`"298"`,
  `"0.5 N"`) and need interpretation and validation before they become solver input.
- `source_nature`, `source` and `source_location` are agent-reported provenance. They do not by
  themselves confirm that the cited passage supports the claim.
