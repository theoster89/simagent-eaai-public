# Reproducibility

This file maps every table, figure, equation and reported number in the submitted manuscript
(*An Agentic Artificial Intelligence Workflow for Traceable Engineering Simulation Planning and
Preparation*, version of 3 December 2026) to the script and data in this repository that
reproduce it. It also lists what cannot be reproduced from the deposit, and why.

## Replay and rerun

- **Replay** (supported): recompute the reported statistics from the stored study records. No
  model, embedding or network calls are made, and the result is deterministic. Everything
  marked *Recomputed* below can be replayed.
- **Rerun** (not supported as a replay): regenerate the scenarios, requirements, embeddings,
  retrievals or assessor ratings. This needs the workflow and the experiment harnesses (not
  distributed), provider access to the same model snapshots, the copyrighted standards corpus,
  and the undistributed frozen inputs. It would be a new experiment, not a reproduction.

## Running the replay

Python 3.12 with the pinned packages in `analysis/requirements.txt` (numpy, scipy; matplotlib and
pillow for the figures).

```bash
python -m venv .venv-analysis
# Windows: .venv-analysis\Scripts\activate    macOS/Linux: source .venv-analysis/bin/activate
pip install -r analysis/requirements.txt
cd analysis/scripts/compute
python run_all.py
```

`run_all.py` runs 15 checking scripts in about one minute. Each script recomputes its values,
compares them with the numbers printed in the manuscript (and with the stored study results
where they exist), and prints a `PASS`/`FAIL` line. It also writes a `*_regenerated.*` file next
to its inputs. A summary of all steps is printed at the end.

`repeatability_confidence_intervals.py` (supplementary confidence intervals, 15-20 minutes, not
quoted in the manuscript) is not part of `run_all.py`; run it on its own.

### Figures

Four renderers run from the deposit and rebuild the figure files under `analysis/figures/`
(SVG, PDF and PNG; only the SVGs are shipped):

```bash
cd analysis/scripts
python generate_fixed_juicer_figures.py
python generate_gripper_cross_product_figures.py
python generate_accuracy_comparison_figures.py
python generate_ablation_accuracy_figures.py
```

The juicer and cross-product renderers check their headline counts against the records before
drawing. The rendered files show the same data as the typeset figures, but layout and styling
may differ.
`generate_reliability_figures.py` does not run from the deposit: it needs item-level SME rating
files that are not distributed, and its figures are not in the manuscript.

### Scripts that document provenance only

The remaining scripts under `analysis/scripts/` show how the shipped exports were built from
the private study tree: `cluster_tables/`, `rag_audit/`, `stageG/`,
`generate_diagonal_effort_correction.py` and `generate_reliability_figures.py`. They read
`Output Files/`, SQLite call and embedding stores, reviewed-family workbooks or the study's
experiment harnesses (`experiments/`), none of which are distributed, so they do not run here.
Where a compute script's docstring names an `experiments/` module, that module is the study
harness the computation was ported from; the compute script itself is self-contained.

## Status labels

| Label | Meaning |
| --- | --- |
| **Recomputed** | Recalculated from shipped per-trial, per-item or per-pair records and checked against the printed value |
| **Stored record** | The item-level inputs are not distributed. The value is read from the stored study record (protocol, lock file or aggregate export) that carries it, and checked against the printed value |
| **Traced** | Text printed in the manuscript is matched to a shipped record |
| **Family** | Depends on the reviewed-family coding, which was done outside the scope of this deposit. Not reproducible from it |
| **Not data** | Schematic, screenshot, definition or editorial text |
| **Not checked** | The value is in, or computed from, a shipped file, but no script compares it with the printed value |

Paths below are relative to `analysis/data/repeatability/` unless they start with `analysis/`
or `examples/`.

## Tables

| Table | Content | Status | Script (`analysis/scripts/compute/`) | Inputs |
| --- | --- | --- | --- | --- |
| 1 | Model identifiers, settings, token caps | Stored record | `stored_value_checks.py` | `juicer_repeatability_v2/protocol.json`, `gripper_repeatability_v3/protocol.json` |
| 2 | Similarity thresholds, pairs, F1 | Recomputed | `threshold_calibration.py` | `juicer_repeatability_v1/{scenario,requirement}_threshold_calibration.json`, `gripper_repeatability_v3/{scenario,requirement}_threshold_calibration.json` |
| 3 | Measure definitions | Not data | | |
| 4 | Factorial configurations and call counts | Stored record | `stored_value_checks.py` | `architecture_ablation_xhigh/protocol.json` |
| 5 | Automatic HAC cluster counts, Chao1, Good-Turing | Recomputed | `hac_clustering.py`, `cluster_richness.py` | `<experiment>/clusters/hac_distance_blocks.npz`, `<experiment>/clusters/*_assignments.jsonl`, `<experiment>/reports/*_confirmatory_statistics.json` |
| 6 | Aligned entities, occupancy, reach, one-to-one coverage, off-reference % | Recomputed | `reference_alignment_tables.py` (means from the per-trial counts), `reference_matching.py` (per-trial counts from the stored similarities) | `singlecall_assessment/reports/bipartite_coverage_trials.csv` and `bipartite_coverage.json` (juicer), `gripper_repeatability_v3/reports/bipartite_coverage_trials.csv` and `bipartite_coverage.json` |
| 7 | Factorial outcomes | Recomputed, except the reviewed-family column (Family) | `reference_alignment_tables.py` (alignment, coverage), `requirement_full_scores.py` (full technical-validity ratings) | `requirement_ablation/per_trial_metrics_2x2.csv`, `architecture_ablation_accuracy/reports/` |
| 8 | Assessor scores, single-call vs workflow | Recomputed | `assessor_accuracy.py` | `singlecall_assessment/reports/judge_assess_*.jsonl`, `singlecall_assessment/reports/accuracy.json` |
| A1 | Scenario off-reference trials and exact four-reference coverage | Recomputed | `off_reference_tests.py` | `<experiment>/reports/scenario_confirmatory_statistics.json` |
| A2 | Holm-adjusted exact McNemar tests | Recomputed | `off_reference_tests.py` | as Table A1 |
| B1 | Frozen retrieval chunks by product and stage | Recomputed | `retrieval_audit.py` | `analysis/data/rag_audit/rag_chunk_occurrences.csv`, `analysis/data/rag_audit/frozen_rag_artifacts.csv` |
| C1-C4 | Reference scenarios and requirements | Traced (texts, cluster sizes); Not data (editorial assessments) | | `analysis/data/exports/isolated_reference_recompute/00_reference_sets/<product>/pilot_medoids.json`, `pilot_requirement_medoids.json` |
| D1 | Metric definitions | Not data | | |
| D2 | SME-assessor agreement | Stored record (aggregate export; counts rebuilt from the stored fractions) | `stored_value_checks.py` | `analysis/data/reliability/reliability_astra_sme3_requirements.csv` |
| D3 | Full-score requirement ratings | Recomputed | `requirement_full_scores.py` | `architecture_ablation_accuracy/reports/` |
| E1-E4 | Threshold-calibration confusion matrices | Recomputed | `threshold_calibration.py` | as Table 2 |
| G1 | Workflow stage descriptions | Not data | | |
| Terminology | Definitions | Not data | | |

## Figures

| Figure | Content | Status | Script | Shipped render (`analysis/figures/`) |
| --- | --- | --- | --- | --- |
| 1, 2 | Workflow and retrieval schematics | Not data | | |
| 3 | Reviewed families | Family | | |
| 4a, 5a | Scenario PCA maps | Coordinates shipped; variance retained is a Stored record | `stored_value_checks.py` (variance) | coordinates in `analysis/data/cluster_tables/pca_point_map/<product>_entity_point_map.csv` (`pc1`, `pc2`) |
| 4b, 5b | Family views | Family | | |
| 6 | Juicer end-to-end one-to-one coverage by arm, including single-call | Recomputed | `reference_alignment_tables.py`, `reference_matching.py` | `fixed_juicer/fig04_complementary_coverage.svg` |
| 7 | End-to-end vs isolated off-reference and coverage, 95% intervals | Recomputed | `fig7_isolation_reference.py` | `cross_product/cross_fig04_isolation_collapse.svg` |
| 8 | End-to-end entity alignment | Recomputed | `reference_alignment_tables.py` | `cross_product/cross_fig03_e2e_entity_match.svg` |
| 9 | Cluster counts across thresholds | Recomputed | `threshold_sensitivity.py` | `cross_product/cross_fig06_threshold_sensitivity.svg` |
| 10 | Family membership | Family | | |
| 11a | Factorial alignment and coverage | Recomputed | `reference_alignment_tables.py` | none shipped |
| 11b | Factorial effects with intervals and sign-flip p-values | Recomputed | `factorial_effects.py` | none shipped |
| 11c | Effects under alternative reference sets | Recomputed (contrasts); Stored record (per-trial matching against the alternative sets) | `reference_sensitivity.py` | none shipped |
| 12 | Assessor trial-level scores | Recomputed | `assessor_accuracy.py` | `accuracy_comparison/accuracy_fig01_trial_level.svg` |
| 13 | Assessor per-criterion means | Recomputed | `assessor_accuracy.py` | `accuracy_comparison/accuracy_fig02_per_criterion.svg` |
| A1 | Linkage sensitivity | Recomputed | `threshold_sensitivity.py` | `fixed_juicer/fig06_linkage_sensitivity.svg` |
| A2 | Normalised cluster inflation | Recomputed | `hac_clustering.py` | `cross_product/cross_fig02_normalized_cluster_inflation.svg` |
| A3 | Cross-product rank replication | Recomputed | `threshold_sensitivity.py` | `cross_product/cross_fig05_rank_replication.svg` |
| F1 | Add-in screenshot | Not data | | |

## Equations (Appendix D)

| Equation | Definition | Status and implementation |
| --- | --- | --- |
| D.1 | Cosine similarity | All similarities in the records come from `text-embedding-3-large` vectors, which are not distributed. The entity-reference similarities of every Table 6 and Fig. 6 trial ship in `bipartite_coverage.json` (`similarity_matrices`), and within-block distances (1 - D.1) ship in `<experiment>/clusters/hac_distance_blocks.npz` |
| D.2-D.7 | Admissible pairs, alignment, off-reference fraction, occupancy, reach, maximum-cardinality one-to-one matching | Recomputed: `reference_matching.py` rebuilds S, O, H and M from the stored similarities and the calibrated thresholds for all 1,250 Table 6 and Fig. 6 trial rows, and matches every row of `bipartite_coverage_trials.csv`. The per-trial counts behind Table 7, Fig. 11 and the alternative reference sets are Stored records, because their similarities are not distributed |
| D.8-D.10 | Count and fraction bounds | D.8 is checked on all 1,250 trial rows by `reference_alignment_tables.py`. D.9 and D.10 follow from D.8 by dividing by m and n |
| D.11 | Off-reference trial indicator | Recomputed: `off_reference_tests.py`, from the per-trial outcomes in `*_confirmatory_statistics.json` |
| D.12-D.13 | Trial means and pooled alignment | Recomputed: `reference_alignment_tables.py` |
| D.14 | Average-link HAC, cut at 1 - tau | Recomputed: `hac_clustering.py` (scipy average linkage on the shipped distance blocks) |
| D.15-D.17 | Frequency counts, simplified bias-corrected Chao1, Good-Turing | Recomputed: `cluster_richness.py` |
| D.18-D.21 | Factorial cell means, main effects, interaction | Recomputed: `factorial_effects.py` |
| D.22 | Paired single-call minus workflow differences | Recomputed: `assessor_accuracy.py` |
| D.23-D.24 | Exact and within-one agreement, MAE, bias | Stored record: `stored_value_checks.py`. The 53 item-level rating pairs are not distributed |

## Numbers in the text

| Location | Values | Status | Script |
| --- | --- | --- | --- |
| Abstract | 91.8% and 93.7% normalised assessor scores | Recomputed | `assessor_accuracy.py` (Table 8) |
| Abstract | 90.9% and 85.6% full technical validity; 57.3-58.3% full simulatability | Recomputed | `requirement_full_scores.py` |
| Abstract | 27.3-60.0% reduction in reviewed requirement families | Family | |
| Section 2.3 | Query model GPT-4o, five queries per database, `text-embedding-3-large` | Stored record (settings extracted from the evaluated configurations, whose hashes the protocols pin; the configurations are not distributed) | `stored_value_checks.py` (`analysis/data/retrieval_settings.json`) |
| Section 2.3 | Similarity bands | Not checked | `analysis/data/retrieval_settings.json` |
| Section 3.2.1 | Gripper two-SME agreement 91.38% and 99.17%; Cohen's kappa 0.796 and 0.975 | Stored record (the original two-SME label sheets are not distributed; in the shipped lock file the four `*_adjudications_toward_*` keys use `SME_A` and `SME_B` in place of the SMEs' initials) | `stored_value_checks.py` (`gripper_repeatability_v3/confirmatory_lock.json`) |
| Section 3.4 | Assessor GPT-6-ASTRA, effort max, settings | Stored record | `stored_value_checks.py` (`singlecall_assessment/reports/accuracy.json`) |
| Section 4.1 | Scenario off-reference rates, Cochran's Q, McNemar | Recomputed | `off_reference_tests.py` |
| Section 4.1 | Scenario family statements | Family | |
| Section 4.2 | Isolated-minus-end-to-end gains (1.96-7.62), isolated means (9.04-11.40), gap narrowing (70%, 67%) | Recomputed | `reference_alignment_tables.py`, `reference_matching.py` |
| Section 4.2 | Requirement family counts | Family | |
| Section 4.3 | Chunk counts, maximum similarity, gripper median similarity, scenario-stage candidates | Recomputed | `retrieval_audit.py` |
| Section 4.3 | Juicer median similarity | Not checked | `retrieval_audit.py` (reported, not compared) |
| Section 4.4 | Technical-validity counts out of 800; SME agreement percentages | Recomputed; Stored record | `requirement_full_scores.py`; `stored_value_checks.py` |
| Section 5.4, Figs. 4-5 | PC1 + PC2 variance 56.49% (juicer), 43.38% (gripper) | Stored record (the PCA fit needs the raw embeddings) | `stored_value_checks.py` (`analysis/data/cluster_tables/pca_point_map/<product>_pca_basis.json`) |
| Appendix A.2 | Clustering sensitivity, Fig. 7 intervals, factorial effects, reference-set sensitivity | Recomputed | `threshold_sensitivity.py`, `fig7_isolation_reference.py`, `factorial_effects.py`, `reference_sensitivity.py` |
| Appendix D.1 | Embedding dimension 3,072 | Stored record | `stored_value_checks.py` |
| Appendix D.2.1 | Parent scenarios assigned to the nearest reference (1 of 600 juicer, 5 of 600 gripper) | Recomputed (each scenario's lifecycle reference from the scenario compatibility masks, its assigned family from its requirements' blocks in `bipartite_coverage.json`, parent links from `<product>_entity_point_map.csv`) | `reference_matching.py` |
| Appendix G | Stage excerpts (60 field values) | Traced | `appendix_g_excerpts.py` (records in `examples/gripper/`) |

## Worked example: gripper coverage from 1.42 to 9.04 of 16

Section 4.2 and Table 6 report that GPT-4o's gripper requirements cover a mean of 1.42 of the 16
frozen reference requirements one-to-one when generated end to end, and 9.04 when generated for
fixed (isolated) frozen scenarios. Every step from the generated texts to those two means can be
followed in the deposit. Paths are relative to `analysis/data/`, and `repeatability/` is
abbreviated to `rep/`.

| Step | What | Where |
| --- | --- | --- |
| 1. Generated requirements | 800 per condition: 50 trials, four scenarios per trial, four requirements per scenario | End to end: `cluster_tables/pca_point_map/gripper_entity_point_map.csv`, rows with `entity_type` `requirement_end_to_end` and `arm` `gpt-4o_t0` (`entity_id`, `canonical_text`, `parent_scenario_entity_id`). Isolated: `exports/isolated_requirement_records/isolated_requirement_records_gripper.csv`, rows with `model_config_id` `gpt-4o_t0` (`requirement_entity_id`, `requirement_text`, `frozen_scenario_id`) |
| 2. Frozen references | 16 requirements, four for each frozen scenario family M01-M04 | `exports/isolated_reference_recompute/00_reference_sets/gripper_v3/pilot_requirement_medoids.json` (`requirement_medoid_id`, `scenario_medoid_id`, `requirement`) |
| 3. Threshold | 0.87878219, the F1-optimal threshold on the labelled calibration pairs (Table 2) | `rep/gripper_repeatability_v3/requirement_threshold_calibration.json` (`selected.threshold`), recomputed by `threshold_calibration.py` |
| 4. Similarities (Eq. D.1) | For each trial, one block per family: the cosine similarity of each generated requirement to that family's four references | `rep/gripper_repeatability_v3/reports/bipartite_coverage.json`, `similarity_matrices` entries with `arm` `gpt-4o_t0` and `stage` `requirements-end-to-end` or `requirements-isolated` (`blocks`: `block_id`, `generated_entity_ids`, `reference_ids`, `similarity_matrix`) |
| 5. One-to-one matching (Eqs. D.2-D.7) | A pair is admissible when its similarity is at or above the threshold. M for a trial is the largest number of admissible pairs in which no requirement or reference is used twice | `reference_matching.py` (scipy `maximum_bipartite_matching`), checked against `threshold_maximum_cardinality_count` in `rep/gripper_repeatability_v3/reports/bipartite_coverage_trials.csv` |
| 6. Means | 71 pairs over 50 end-to-end trials = 1.42; 452 pairs over 50 isolated trials = 9.04 | printed by `reference_matching.py`; Table 6 checked by `reference_alignment_tables.py` |

An isolated requirement is compared with the references of the frozen scenario it was generated
for. An end-to-end requirement is compared with the references of the family its parent scenario
was assigned to: the lifecycle-compatible reference, or for 5 of the 600 gripper scenarios the
nearest reference (Appendix D.2.1). The `block_id` of each block records which family was used.

The same files and script give every other coverage value in Table 6, Fig. 6 and Section 4.2,
for both products and all arms. The texts of the juicer single-call requirements in Fig. 6 are in
`exports/singlecall_requirement_records/singlecall_requirement_records_juicer.csv`, with the
exact text that was embedded (`canonical_text`) and the family each was compared under. The one input the deposit cannot regenerate is step 4: the
similarities come from `text-embedding-3-large` vectors, which are not distributed. A reader with
API access can embed the shipped texts from steps 1 and 2 and compare. Small numerical
differences from the stored values are possible, and they matter most for pairs near the
threshold.

## Rounding

Most tables round half away from zero (e.g. 44.125
becomes 44.13). Table 8 and Fig. 13 show Python's three-decimal formatting of the stored
fractions, so 1.6275 is printed as 1.627. The scripts check each value under the convention
used where it is printed.

## Not reproducible from this deposit

| Item | Why |
| --- | --- |
| Regenerating any scenario, requirement, planner, classifier or assessor output | Requires provider access to the same model snapshots. GPT-5.6 Sol was called through the undated alias `gpt-5.6-sol`, and the retrieval query generator through the alias `gpt-4o`. Aliases and snapshots can change or be withdrawn, and reasoning-model outputs are not deterministic |
| Retrieval | The standards corpus is copyrighted and not redistributed. Retrieval records keep metadata, character counts and SHA-256 hashes, but not chunk text. A substitute corpus will not reproduce the frozen retrievals |
| Embeddings and anything computed directly from them: the similarities themselves (Eq. D.1), the PCA fit, the threshold-calibration similarities, and the construction of the alternative reference sets | Raw `text-embedding-3-large` vectors are not distributed. Their derived quantities are: entity-reference similarities for the Table 6 and Fig. 6 trials (from which the matching is rebuilt), within-block distances, per-trial matching counts, PCA coordinates and variance, calibration similarities and labels, and per-trial metrics against the alternative sets |
| Reviewed families: Figs. 3, 4b, 5b and 10, the family column of Table 7, the family statements in Sections 4.1-4.3 and 5, and the 27.3-60.0% figure in the abstract | The coding was done by a reviewer outside the scope of this deposit |
| Item-level SME ratings (Table D2, Eqs. D.23-D.24) and the original two-SME calibration label sheets (Section 3.2.1 kappa) | Not distributed; only the aggregate exports and the stored kappa ship |
| Figs. 1, 2 and F1; Appendix C editorial assessments | Not data |

## Provenance

### Models

| Role | Identifier | Settings | Source record |
| --- | --- | --- | --- |
| Comparison model | `gpt-4o-2024-11-20` | temperature 0, 16,384 output tokens | `juicer_repeatability_v2/protocol.json`, `gripper_repeatability_v3/protocol.json` |
| Comparison model | `gpt-5.5-2026-04-23` | reasoning effort xhigh, 128,000 output tokens | same |
| Comparison and factorial model | `gpt-5.6-sol` (undated alias; listed as N/A in Table 1) | reasoning effort xhigh, 128,000 output tokens | same; `architecture_ablation_xhigh/protocol.json` |
| Historical single-call baseline | `gpt-5.6-sol` | reasoning effort max, 128,000 output tokens | `singlecall_assessment/reports/generation_settings.json` |
| Automated assessor | `gpt-6-astra` | reasoning effort max, 128,000 output tokens, `store=false`, batch size 4 | `singlecall_assessment/reports/accuracy.json` |
| Retrieval query generation | `gpt-4o` (alias) | five queries per database | `analysis/data/retrieval_settings.json` |
| Embeddings (retrieval, matching, clustering) | `text-embedding-3-large` | 3,072 dimensions | protocols; `analysis/data/cluster_tables/pca_point_map/<product>_pca_basis.json` |

### Run dates and frozen inputs

| Study | Date | Record |
| --- | --- | --- |
| Juicer frozen source snapshot (scenario and requirement checkpoints) | 2 September 2026 | `source_files` in `juicer_repeatability_v2/protocol.json` |
| Gripper frozen source snapshot (its scenario stage is the demonstrator run in `examples/gripper/demonstrator_2026-06-12/`) | 12 June 2026 | `source_files` in `gripper_repeatability_v3/protocol.json` |
| Juicer threshold-calibration pilot protocol | 15 September 2026 | `juicer_repeatability_v1/protocol.json` |
| Juicer confirmatory protocol | 18 September 2026 | `juicer_repeatability_v2/protocol.json` |
| Gripper confirmatory protocol | 21 September 2026 | `gripper_repeatability_v3/protocol.json` |
| Simulation-classifier and planner calls used in Appendix G | 23 September 2026 | `examples/gripper/frozen_study_P005_gpt-5.6-sol_xhigh/downstream_SC_001_REQ_001/MANIFEST.json` |
| SME-assessor agreement export (Table D2), from the September 2026 assessment | 4 October 2026 | Table D2 note; `analysis/data/reliability/` |

Each protocol pins its inputs by SHA-256: the perturbation set (`perturbations_sha256`), the
frozen snapshots (`snapshot_hashes`: prompt templates, information variables, source graph, the
scenario-stage retrieval snapshot and the requirement reference bundles), and the source
workflow configuration and checkpoints (`source_files`). The prompt templates, configurations
and checkpoints themselves are not distributed; `analysis/data/retrieval_settings.json` and
`singlecall_assessment/reports/generation_settings.json` carry the settings extracted from them,
with the SHA-256 of each source file.

### Fixed analysis settings

| Setting | Value | Where |
| --- | --- | --- |
| Matching thresholds (full precision) | juicer scenario 0.877206135, requirement 0.874759345; gripper scenario 0.85015178, requirement 0.87878219 | calibration JSON files; `threshold_calibration.py` |
| Fig. 7 bootstrap | 10,000 resamples of 50 trial blocks, seed 20261003 | `fig7_isolation_reference.py` |
| Factorial intervals and tests | 10,000 bootstrap draws, seed 24092026; sign-flip test exact when at most 20 contrasts are nonzero, otherwise 100,000 Monte Carlo draws (seed 24092026, add-one p-values) | `factorial_effects.py` |
| Assessor bootstrap | 10,000 resamples; 46 streams `numpy.random.default_rng([20261004, k])`, k taken in a fixed order | `assessor_accuracy.py` |
| Supplementary confidence intervals | 10,000 resamples, seed 20260925 | `repeatability_confidence_intervals.py` |
| Multiplicity | Holm across the three model pairs within each product | `off_reference_tests.py` |
