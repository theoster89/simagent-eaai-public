# Fixed JUICER figure methods and data audit

Audit date: 2026-09-24  
Scope: `paper/figures/fixed_juicer`, its generator, manifests, all SVG/PDF/PNG outputs, current JUICER v2 and single-call artifacts, frozen embeddings, and the implementation code named in the audit request.

## Executive result

- **Data correctness: PASS.** Every plotted value in fig01–fig06 was independently reproduced without importing the plotting functions. The registered requirement counts **84/73/80/168**, scenario counts **5/5/6**, and end-to-end/isolated counts **84/73/80 versus 30/27/23** all match raw assignments and a fresh read-only HAC computation over frozen embeddings.
- **Artifact integrity: PASS.** All **18** expected files exist. Every figure and source byte size/SHA-256 matches `FIGURE_MANIFEST.json`. The six PNGs carry approximately 300 dpi metadata (`299.9994 × 299.9994`), and every SVG text/numeric annotation matches its source value.
- **Publication readiness: FAIL (moderate issue in fig04 only).** Fig04's values are correct, but its common y-axis says “Reference-relative coverage (%)” while the first metric divides matched entities by **800** and the other three divide mean covered references by **16**. The footnote discloses the denominators, but the axis/title still imply directly interchangeable coverage percentages.
- A clearly labelled, non-overwriting fig04 candidate is in `paper/figures/fixed_juicer/corrected_candidate/`. It changes only the title, y-axis wording, and denominator warning; the plotted data are unchanged.
- The remaining figures pass with interpretation caveats, principally absent uncertainty, threshold/linkage dependence, pilot medoids not being ground truth, and fig03 not being an ablation.

No paid calls were made. No experiment data or original figures were changed.

## Audit method

The audit used a separate read-only recomputation rather than calling `paper/generate_fixed_juicer_figures.py`.

1. Loaded raw scenario and requirement assignment artifacts.
2. Read frozen `text-embedding-3-large` vectors from the JUICER v2 and single-call SQLite caches in read-only immutable mode.
3. Reimplemented cosine normalization and SciPy hierarchical clustering directly:
   - scenario average-link HAC at `0.877206135`;
   - requirement family-aware average- and complete-link HAC at `0.874759345`;
   - the five-point requirement threshold sweep.
4. Recomputed trial novelty, exact four-scenario coverage, and Clopper-Pearson intervals from assignment rows.
5. Recomputed fig04 metrics from stored trial-level similarity matrices, including an independent threshold maximum-cardinality assignment.
6. Recomputed the requirement threshold calibration from the 60 labelled CSV pairs.
7. Parsed every SVG `<text>` element and compared labels/annotations to source values.
8. Checked the manifest's source/output byte sizes and SHA-256 hashes and inspected each rendered PNG.

The independent results are serialized in `FIGURE_DATA_AUDIT.json`.

## Metric definitions and verified algorithms

### Scenario and requirement cluster counts

For vectors \(x_i\), cosine similarity is

`cos(i,j) = (x_i · x_j) / (||x_i|| ||x_j||)`,

with cosine distance `d(i,j) = 1 - cos(i,j)`.

Average-link HAC uses the mean pairwise distance between two candidate clusters. Cutting at distance `1 - t` is equivalent to requiring the mean cross-cluster cosine similarity to meet the threshold. Scenario entities are clustered per arm. Requirements are clustered **separately inside each frozen scenario-medoid family M01–M04**, and the four family counts are summed.

At fixed sample size, representation, hierarchy, threshold, and linkage:

- lower cluster count means less semantic fragmentation/more repeatability;
- higher count means more semantic fragmentation/less repeatability.

It does **not** mean higher or lower engineering quality. Counts cannot be compared naively when `n`, threshold, embedding, hierarchy, or linkage differ.

### Trial novelty and exact scenario coverage

For trial \(j\):

`novel_j = I(any entity's maximum compatible-medoid cosine < threshold)`.

The plotted novelty rate is `sum(novel_j) / 50`. A trial has exact four-scenario coverage only if it contains four scenarios, none is below threshold, and M01–M04 are each occupied exactly once.

Exact 95% Clopper-Pearson intervals were independently reproduced using beta quantiles. They are available in the source but are not drawn in fig01.

### Complementary requirement metrics

- **Entity threshold support:** matched generated entities / 800.
- **Threshold-graph reference reach:** in each trial, connect every generated requirement to every same-family medoid at or above threshold; count unique reference nodes with degree at least one; average and divide by 16.
- **Nearest-reference occupancy:** in each trial, assign every requirement to its nearest same-family medoid; count distinct medoid IDs with an above-threshold nearest score; average and divide by 16.
- **Strict one-to-one metric plotted in fig04:** maximize the number of above-threshold one-to-one pairs within each scenario family, with total similarity only as a tie-break; sum family counts, average, and divide by 16.

The requested “Hungarian one-to-one” formula describes the **historical maximum-total-similarity assignment followed by thresholding**. That historical measure is not the strict metric plotted in fig04: it can miss feasible above-threshold pairs. The corrected strict metric optimizes thresholded cardinality first. The historical analysis undercounted 164 feasible pairs in 150 trial/arm/stage rows and is retained only as provenance.

### End-to-end and isolated scopes

- **End-to-end:** requirements are generated downstream of each arm's generated scenarios; those scenarios are assigned to frozen families before family-aware requirement clustering.
- **Isolated:** requirements are generated from fixed serialized variants of the pilot scenario medoids.

The scopes have the same 800 requirements per arm and use the same requirement embedding, threshold, family hierarchy, and linkage. They nevertheless differ in generation context, so the contrast is descriptive rather than a single-component causal intervention.

### Threshold and linkage sensitivity

The requirement threshold was calibrated on 60 labelled pairs by maximizing same-concept F1, then precision, then threshold. Independent recalculation selected `0.874759345` with:

- TP 21, FP 2, FN 3, TN 34;
- F1 `0.893617`;
- precision `0.913043`;
- recall `0.875`.

Fig05 sweeps `t ± {0.00, 0.01, 0.02}` around this value. Increasing the cosine threshold makes merges harder and therefore raises cluster counts.

Complete linkage uses the worst (maximum) cross-cluster distance, while average linkage uses the mean. At the same cut, complete linkage is more restrictive here and therefore produces more clusters.

## Cross-cutting validation

### Counts and sample contracts

- Scenario workflow entities: 200 per arm; counts reproduce as **5/5/6**.
- End-to-end requirements: 800 per workflow arm; counts reproduce as **84/73/80**.
- Isolated requirements: 800 per workflow arm; counts reproduce as **30/27/23**.
- Single-call requirements: 800; count reproduces as **168**.
- All requirement arms contain 50 trials × 16 requirements.
- Frozen requirement reference set: 16 medoids, four in each M01–M04 family.

### Source status and contamination

- Scenario, end-to-end, and isolated statistics are all `phase: confirmatory` with the expected stage.
- `coverage_metrics_summary.json` is `status: complete`.
- `bipartite_coverage.json` is JUICER-only for plotted rows and states `no_api_or_embedding_calls: true`.
- `clustering_sensitivity.json` is `complete_except_paid_small_embedding_check`; all displayed primary, threshold, and linkage checks are complete. The optional paid alternative-embedding check is pending and was not used.
- Every loaded vector used by this audit reports `text-embedding-3-large`; no stub hashed-BOW embeddings entered.
- The single-call generation report states `dry_run: false`.
- No accuracy or gripper values entered any figure.
- No cross-product comparative values entered any figure. The cross-product report is read only by the generator to validate historical Hungarian-correction provenance.
- Source and output hashes match the current manifest; no hash evidence of stale replacement was found.
- Binary requirement trial novelty is saturated at 50/50 trials for every workflow arm in both the end-to-end and isolated reports. It cannot distinguish those arms; fig04 appropriately uses entity- and reference-level measures instead.

## Per-figure audit

## fig01 — Scenario variability and coverage — PASS

### What was plotted

Panel A, observed scenario clusters:

- GPT-4o workflow: **5**
- GPT-5.5 workflow: **5**
- GPT-5.6 Sol workflow: **6**

Panel B, exact four-scenario coverage / at least one off-reference scenario:

- GPT-4o workflow: **2% / 98%**
- GPT-5.5 workflow: **92% / 8%**
- GPT-5.6 Sol workflow: **96% / 4%**
- GPT-5.6 Sol single call: **66% / 32%**

### Exact trace

Panel A:

- File: `Output Files/Repeatability/juicer_repeatability_v2/reports/scenario_confirmatory_statistics.json`
- Paths: `$.richness[?config_id=ARM].observed_clusters`

Panel B:

- File: `Output Files/Repeatability/singlecall_assessment/reports/variability.json`
- Paths: `$.variability.scenario.rows[?arm=ARM].exact_coverage_rate` and `.novelty_rate`
- Workflow values also cross-check `scenario_confirmatory_statistics.json $.per_configuration[?config_id=ARM]`.

### Independent recomputation

Fresh HAC over the 200 raw scenario vectors per workflow arm reproduced 5/5/6. Raw trial grouping reproduced:

- GPT-4o: 1/50 exact, 49/50 novel;
- GPT-5.5: 46/50 exact, 4/50 novel;
- GPT-5.6 Sol: 48/50 exact, 2/50 novel;
- single call: 33/50 exact, 16/50 novel.

The novelty Clopper-Pearson 95% intervals reproduced as:

- GPT-4o: `[0.893530, 0.999494]`
- GPT-5.5: `[0.022228, 0.192343]`
- GPT-5.6 Sol: `[0.004881, 0.137138]`
- single call: `[0.195204, 0.466994]`

The intervals are not displayed.

### Interpretation

Scenario richness is similar across workflow arms at this threshold. GPT-4o outputs are often semantically outside the four frozen pilot medoids; GPT-5.5 and GPT-5.6 Sol mostly occupy them exactly. The single-call scenarios are shared workflow inputs, not a separately generated scenario arm.

Strengths:

- equal workflow-arm sample size;
- locked threshold and frozen references;
- exact trial-level definitions;
- visible warning that off-reference does not imply inaccuracy.

Limitations/threats:

- no uncertainty bars despite binomial trial outcomes;
- cluster counts depend on `n`, embedding, threshold, and linkage;
- exact and novelty bars are not guaranteed to sum to 100% because non-novel duplicate/omission trials can occur.

Cannot conclude:

- that an off-reference scenario is wrong, unsafe, or lower quality;
- an overall model-quality ranking;
- single-call scenario-generation variability.

Caption/title/axes: accurate. Publication text should add `n=50` trials, 200 scenarios per workflow arm, thresholds, and “point estimates; exact 95% CIs not shown.”

## fig02 — Requirement clusters by context — PASS

### What was plotted

End-to-end / isolated observed requirement clusters:

- GPT-4o: **84 / 30**
- GPT-5.5: **73 / 27**
- GPT-5.6 Sol: **80 / 23**

Dashed contextual line: **16** frozen pilot-derived requirement medoids.

### Exact trace

- End-to-end: `.../requirements-end-to-end_confirmatory_statistics.json $.richness[?config_id=ARM].observed_clusters`
- Isolated: `.../requirements-isolated_confirmatory_statistics.json $.richness[?config_id=ARM].observed_clusters`
- Reference line: `.../coverage_metrics_summary.json $.reference_requirement_count`

### Independent recomputation

Unique raw cluster IDs and fresh family-aware HAC over raw frozen vectors both reproduced all six bars. Every bar uses 800 requirements; all use `text-embedding-3-large`, threshold `0.874759345`, average linkage, and the M01–M04 family hierarchy.

### Interpretation

End-to-end generation has substantially more semantic fragmentation than isolated requirement generation. Because sample sizes are equal, this is not a simple `n` artifact. It remains conditional on the generation scopes and clustering choices.

Strengths:

- matched `n=800` across all bars;
- same representation, threshold, linkage, and family partition;
- the plot correctly says the 16-medoid line is contextual, not a target.

Limitations/threats:

- scope changes the generation context rather than one isolated mechanism;
- cluster counts remain threshold/linkage dependent;
- pilot-derived medoids are not ground truth.

Cannot conclude:

- end-to-end requirements are worse;
- one workflow component caused the difference;
- 16 clusters is optimal or required.

Caption/title/axes: accurate. Add family-aware HAC, `n=800` per bar, exact threshold, and that isolated generation uses fixed serialized pilot-scenario variants.

## fig03 — Workflow Sol versus single call — PASS

### What was plotted

- Loop+RAG, GPT-5.6 Sol xhigh: **80** clusters
- Single+NoRAG, GPT-5.6 Sol max: **168** clusters

### Exact trace

- `Output Files/Repeatability/singlecall_assessment/reports/clustering_sensitivity.json`
- `$.primary_method.cluster_counts.gpt-5.6-sol_xhigh`
- `$.primary_method.cluster_counts.singlecall`

Condition mapping:

- workflow xhigh: `juicer_repeatability_v2/protocol.json $.models[?id='gpt-5.6-sol_xhigh']`;
- single-call max: `singlecall_assessment/reports/generation.json $.generation_model_config`.

### Independent recomputation

Fresh family-aware HAC over 800 raw vectors in each condition reproduced 80 and 168. The ratio is `168 / 80 = 2.1`.

### Interpretation

The deployed single-call composite is more semantically fragmented than the deployed workflow composite at the locked threshold.

Strengths:

- same base model name;
- equal 800-entity sample size;
- a prominent warning explicitly says the contrast is descriptive.

Limitations/threats:

- loop, RAG, architecture, and reasoning effort all change together;
- xhigh versus max is an uncontrolled effort difference;
- the contrast is diagonal, not a full factorial ablation;
- no inferential uncertainty is displayed.

Cannot conclude:

- a causal loop effect;
- a causal RAG effect;
- a causal reasoning-effort effect;
- component interactions.

Caption/title/axes: accurate only when the current “composite contrast” wording is retained.

## fig04 — Complementary requirement coverage — FAIL (moderate presentation error)

### What was plotted

Percent values are shown below at full precision; SVG annotations round to one decimal.

GPT-4o workflow:

- entity support: **42.625%** (`341/800`);
- graph reference reach: **42.5%** (`mean 6.80/16`);
- nearest occupancy: **42.5%** (`mean 6.80/16`);
- strict maximum-cardinality: **42.5%** (`mean 6.80/16`).

GPT-5.5 workflow:

- **57.0%, 57.0%, 57.0%, 57.0%**;
- matched entities `456/800`; each reference metric has mean `9.12/16`.

GPT-5.6 Sol workflow:

- entity support: **44.5%** (`356/800`);
- graph reach: **44.375%** (`7.10/16`);
- nearest occupancy: **44.125%** (`7.06/16`);
- strict maximum-cardinality: **44.125%** (`7.06/16`).

Single call:

- entity support: **20.625%** (`165/800`);
- graph reach: **21.25%** (`3.40/16`);
- nearest occupancy: **20.625%** (`3.30/16`);
- strict maximum-cardinality: **20.625%** (`3.30/16`).

### Exact trace

All plotted values come from:

`Output Files/Repeatability/singlecall_assessment/reports/bipartite_coverage.json`

filtered to:

- `product == "juicer"`
- `stage == "requirements-end-to-end"`
- `compatibility_mode == "constrained"`
- the four plotted arms.

Fields:

- `generated_node_support_fraction_per_trial.mean`
- `reference_node_coverage_count_per_trial.mean / 16`
- `nearest_reference_occupancy_count_per_trial.mean / 16`
- `threshold_maximum_cardinality_count_per_trial.mean / 16`

`coverage_metrics_summary.json $.arm_summary[*]` is a consistency cross-check. The plotting function loads it but obtains the four bar heights from the bipartite report.

### Independent recomputation

All 200 trial matrices were re-thresholded and independently aggregated. Support, graph reach, nearest occupancy, and maximum-cardinality matching reproduce exactly. The valid envelope holds:

`nearest occupancy ≤ maximum cardinality ≤ graph reach`

and maximum cardinality is no greater than generated-node support.

### Objective error and candidate

The original y-axis says **“Reference-relative coverage (%)”**, but:

- entity support divides by 800 generated entities;
- the remaining metrics divide mean covered references by 16.

These are complementary operational measures, not interchangeable estimates of one coverage percentage. A footnote alone does not fully repair the axis/title implication.

The corrected candidate is:

- `corrected_candidate/fig04_complementary_coverage_corrected_candidate.svg`
- `corrected_candidate/fig04_complementary_coverage_corrected_candidate.pdf`
- `corrected_candidate/fig04_complementary_coverage_corrected_candidate.png`

It preserves all data and changes:

- title to “Complementary requirement support and coverage metrics”;
- y-axis to “Metric percentage (%)”;
- note to explicitly state both denominators and non-interchangeability.

### Interpretation

GPT-5.5 is most aligned with and broadest over this pilot-derived reference set; single call is least aligned. Small separations among graph reach, occupancy, and strict one-to-one indicate ambiguity/assignment effects for Sol and single call. None of these metrics measures factual or engineering correctness.

Strengths:

- exact no-call matrix recomputation;
- optimistic, operational, and strict concepts are separated;
- the strict metric correctly uses threshold maximum-cardinality rather than the historical max-similarity-first objective.

Limitations/threats:

- mixed denominators on one axis;
- no trial-level uncertainty;
- graph reach can be inflated by broad outputs or correlated medoids;
- pilot medoids are operational references, not normative truth.

Cannot conclude:

- accuracy, completeness, safety, relevance, or quality;
- that off-reference requirements are wrong;
- that differences between metric types are uncertainty intervals.

Caption/title/axes: the caption is substantively accurate, but the original title/axis are not publication-ready. Use the corrected candidate or split entity support from reference occupancy/reach.

## fig05 — Threshold sensitivity — PASS

### What was plotted

Thresholds:

`[0.854759345, 0.864759345, 0.874759345, 0.884759345, 0.894759345]`

Counts in the same order:

- GPT-4o: **[61, 73, 84, 94, 106]**
- GPT-5.5: **[54, 61, 73, 94, 131]**
- GPT-5.6 Sol: **[48, 67, 80, 108, 149]**
- single call: **[109, 133, 168, 223, 293]**

Vertical line: exact locked threshold **0.874759345**, displayed as `0.875`.

### Exact trace

- `clustering_sensitivity.json $.checks.threshold_sweep.results[*].threshold`
- `clustering_sensitivity.json $.checks.threshold_sweep.results[*].average_linkage_cluster_counts`
- `clustering_sensitivity.json $.primary_method.threshold`
- calibration cross-check: `juicer_repeatability_v1/requirement_threshold_calibration.json $.selected.threshold`

### Independent recomputation

Fresh family-aware average-link HAC over frozen raw vectors reproduced all 20 line points. Independent calibration from 60 labelled pairs reproduced the selected threshold and confusion counts.

### Interpretation

All counts rise as the threshold becomes stricter. Single call remains the most fragmented arm across the sweep. The relative workflow ordering changes: Sol has the fewest clusters at the low end, but GPT-4o has the fewest at the high end. Therefore small workflow rank claims are threshold-sensitive.

Strengths:

- symmetric, prespecified sweep around the calibrated value;
- every point reproduced from raw vectors;
- threshold dependence is visible rather than hidden.

Limitations/threats:

- only five thresholds;
- calibration-label and calibration-sample uncertainty are not propagated;
- the paid alternative-embedding check remains pending.
- the line-chart y-axis begins above zero; this is reasonable for showing slopes but visually enlarges absolute arm differences.

Cannot conclude:

- causal effects;
- a threshold-free model ranking;
- robustness to another embedding model.

Caption/title/axes: accurate. State the exact threshold `0.874759345` in caption/method text because the legend rounds it. Retain the count units and consider a zero baseline if absolute arm differences, rather than sensitivity slopes, are the intended emphasis.

## fig06 — Average versus complete linkage — PASS

### What was plotted

Average / complete linkage:

- GPT-4o: **84 / 120**
- GPT-5.5: **73 / 145**
- GPT-5.6 Sol: **80 / 160**
- single call: **168 / 267**

### Exact trace

- `clustering_sensitivity.json $.checks.linkage_sensitivity.average_cluster_counts`
- `clustering_sensitivity.json $.checks.linkage_sensitivity.complete_cluster_counts`
- threshold: `$.checks.linkage_sensitivity.threshold`

### Independent recomputation

Fresh family-aware average- and complete-link HAC reproduced all eight bars at `0.874759345`.

### Interpretation

Complete linkage creates more clusters because every cross-pair must satisfy the cut, whereas average linkage considers the mean cross-pair distance. The large increases demonstrate that absolute richness is materially linkage-sensitive. Fixed-medoid coverage does not change because that coverage is computed directly against references, not from free-cluster labels.

Strengths:

- same vectors, families, threshold, and sample sizes;
- clean one-factor sensitivity comparison;
- coverage/noncoverage distinction is correctly stated.

Limitations/threats:

- only two linkage rules are shown;
- no partition-agreement metric is displayed;
- these are deterministic dataset summaries, not inferential estimates.

Cannot conclude:

- one linkage is objectively correct;
- complete-link clusters are more accurate;
- reference coverage changes with linkage.

Caption/title/axes: accurate. Add `n=800` per arm, family-aware clustering, and exact threshold.

## Artifact and hash verification

All nine manifest sources match their recorded byte sizes and SHA-256 values:

- scenario statistics: `d3f0102c4ef007580fd752bdd3079c1852041e4a5b800562e37d1362042b6826`
- end-to-end statistics: `b1bda61598960b7614cdb8b5b580012b7966170c1df6f7a079ac7ae3aae8a339`
- isolated statistics: `779788414134ee592991f29dcaf4f880b02126621c9be16dc8fc308066c7e7cd`
- variability: `4e1acc2d75a48bcf10ad9260e169053f3e23e136ede82015d8be3bbfa592c623`
- coverage summary: `32d057f326c874abc09588f8f7dce9cc32685fd6c3545851451a2fc0094fe691`
- bipartite coverage: `431ac0c9b3d4eaf377671b2567648745742609e1fe73bc4c4d8b376e3c5f71db`
- clustering sensitivity: `2aca293dd297ece2b3ee8840a9d1813b48f522e329e4853890ceea87058e2c16`
- requirement calibration: `4b5f0bec30caac9dffa8844e2b927e3fd57982afccc9db9b465fe9067be4a074`
- cross-product correction audit: `0941200fce666a79e8335e19386c695eb64f1161e6b110a23283e30e17ca9292`

All 18 original figure hashes match `FIGURE_MANIFEST.json`; exact per-file values remain in that manifest and are confirmed in `FIGURE_DATA_AUDIT.json`.

PNG checks:

- fig01: `2706×1148`, approximately 300 dpi
- fig02: `1927×1213`, approximately 300 dpi
- fig03: `1532×1194`, approximately 300 dpi
- fig04: `2801×1266`, approximately 300 dpi
- fig05: `1950×1267`, approximately 300 dpi
- fig06: `2113×1227`, approximately 300 dpi

## Recommended paper method text

“We embedded generated scenarios and requirements with `text-embedding-3-large`. Scenarios were clustered per arm by average-link hierarchical agglomerative clustering at the independently calibrated cosine-similarity threshold 0.877206135. Requirements were clustered separately within each of four frozen scenario-medoid families and family counts were summed, using average linkage at threshold 0.874759345. Each workflow arm contributed 50 trials, 200 scenarios, and 800 end-to-end requirements; each isolated arm contributed 800 requirements; the single-call requirement arm contributed 800 requirements. Cluster counts are descriptive measures of semantic fragmentation conditional on sample size, embedding, threshold, hierarchy, and linkage.”

“Reference-relative analyses used four frozen scenario medoids and 16 frozen pilot-derived requirement medoids (four per scenario family). Trial novelty was the indicator that any entity's nearest compatible medoid score was below threshold. Exact scenario coverage required one above-threshold occupant of each scenario reference with no duplicates or omissions. Requirement entity support divided matched entities by 800. Graph reach, nearest-reference occupancy, and threshold maximum-cardinality one-to-one coverage were computed per trial and expressed as mean covered references divided by 16. The references are not SME-authored ground truth; off-reference does not imply inaccuracy.”

## Recommended captions

**fig01.** “Scenario repeatability across workflow arms. (A) Observed average-link clusters among 200 scenarios per arm at `t=0.877206135`. (B) Point estimates over 50 trials for exact four-reference coverage and at least one off-reference scenario; exact Clopper-Pearson intervals are not shown. Single-call scenarios are shared inputs rather than a separate generation arm. Off-reference is relative to frozen pilot medoids and does not imply inaccuracy.”

**fig02.** “Observed family-aware average-link requirement clusters at `t=0.874759345` for 800 requirements per arm and scope. End-to-end requirements are conditioned on generated workflow scenarios; isolated requirements use fixed serialized pilot-scenario variants. The dashed 16-medoid line is contextual, not a target or ground truth.”

**fig03.** “Observed 80 versus 168 family-aware requirement clusters (`n=800` each, `t=0.874759345`) under Loop+RAG+xhigh and Single+NoRAG+max composite conditions. The arms share the GPT-5.6 Sol base model name but differ simultaneously in architecture, loop/RAG treatment, and reasoning effort; no causal component is isolated.”

**fig04.** “Complementary requirement support and reference-coverage metrics over 50 trials per arm at `t=0.874759345`. Entity support is matched entities/800; graph reach, nearest-reference occupancy, and strict threshold maximum-cardinality one-to-one coverage are mean covered references/16. These percentages have different denominators and are not interchangeable. References are pilot-derived medoids; off-reference does not imply inaccuracy, incompleteness, or low quality.”

**fig05.** “Family-aware average-link requirement cluster counts (`n=800` per arm) over the prespecified threshold sweep. The dashed line is the locked expert-pair calibration threshold `0.874759345`. Curves are descriptive sensitivity checks; workflow-arm ordering changes across the sweep.”

**fig06.** “Family-aware requirement cluster counts (`n=800` per arm) under average and complete linkage at the locked threshold `0.874759345`. Complete linkage is more restrictive and yields more clusters. Linkage changes free-cluster granularity, not fixed-medoid coverage.”

## Final disposition

- fig01: **PASS**, add uncertainty/method details.
- fig02: **PASS**, add scope and clustering details.
- fig03: **PASS**, retain strong noncausal language.
- fig04: **FAIL** for original publication presentation; data **PASS**; use the corrected candidate or separate denominators into panels.
- fig05: **PASS**, report the exact threshold and embedding-model limitation.
- fig06: **PASS**, add exact method/sample details.
- Overall data audit: **PASS**.
- Overall publication-ready set as originally rendered: **FAIL** until fig04's mixed-denominator axis/title is corrected.
