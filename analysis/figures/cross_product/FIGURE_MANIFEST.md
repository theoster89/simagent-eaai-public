# Juicer–gripper cross-product publication figure manifest

Generated offline from the closed source allowlist below. No paid calls are made.

## Figures

### cross_fig01: Product-stratified cluster counts

Files: `figures/cross_product/cross_fig01_stratified_cluster_counts.svg`, `figures/cross_product/cross_fig01_stratified_cluster_counts.pdf`, `figures/cross_product/cross_fig01_stratified_cluster_counts.png`

Metric definition: Observed average-linkage clusters are shown separately for each product and stage at that product's calibrated threshold; n=50 trials and 200/800 entities per model-stage.

Sources:
- `data/repeatability/cross_product_analysis/juicer_gripper_primary_metrics.csv`
- `data/repeatability/juicer_repeatability_v2/reports/scenario_confirmatory_statistics.json`
- `data/repeatability/juicer_repeatability_v2/reports/requirements-end-to-end_confirmatory_statistics.json`
- `data/repeatability/juicer_repeatability_v2/reports/requirements-isolated_confirmatory_statistics.json`
- `data/repeatability/gripper_repeatability_v3/reports/scenario_confirmatory_statistics.json`
- `data/repeatability/gripper_repeatability_v3/reports/requirements-end-to-end_confirmatory_statistics.json`
- `data/repeatability/gripper_repeatability_v3/reports/requirements-isolated_confirmatory_statistics.json`

Suggested caption: Scenario, end-to-end requirement, and isolated requirement cluster counts by product and model. Product-specific calibrated thresholds are used and raw counts are not pooled.

Caveats:
- Primary results use product-specific calibrated thresholds: juicer scenario/requirement 0.877206135/0.874759345 and gripper 0.85015178/0.87878219.
- Model cluster-count ranking does not fully generalize across products; isolation collapse and end-to-end entity-match ordering do.

### cross_fig02: Normalized cross-product cluster inflation

Files: `figures/cross_product/cross_fig02_normalized_cluster_inflation.svg`, `figures/cross_product/cross_fig02_normalized_cluster_inflation.pdf`, `figures/cross_product/cross_fig02_normalized_cluster_inflation.png`

Metric definition: Normalized excess = (observed clusters − reference count) / reference count, with 4 scenario and 16 requirement references.

Sources:
- `data/repeatability/cross_product_analysis/juicer_gripper_primary_metrics.csv`
- `data/repeatability/cross_product_analysis/juicer_gripper_cross_product_analysis.json`

Suggested caption: Normalized cluster inflation by product, stage, and model at product-specific calibrated thresholds. Model cluster ranking does not fully generalize across products.

Caveats:
- Primary results use product-specific calibrated thresholds: juicer scenario/requirement 0.877206135/0.874759345 and gripper 0.85015178/0.87878219.
- Model cluster-count ranking does not fully generalize across products; isolation collapse and end-to-end entity-match ordering do.
- Only two non-random products and three models are observed; interaction and rank comparisons are descriptive.

### cross_fig03: Replicated end-to-end entity-match ordering

Files: `figures/cross_product/cross_fig03_e2e_entity_match.svg`, `figures/cross_product/cross_fig03_e2e_entity_match.pdf`, `figures/cross_product/cross_fig03_e2e_entity_match.png`

Metric definition: Entity match fraction = 1 − entity novelty fraction: the share of 800 requirements whose nearest compatible frozen medoid meets the product's calibrated threshold.

Sources:
- `data/repeatability/cross_product_analysis/juicer_gripper_primary_metrics.csv`
- `data/repeatability/cross_product_analysis/juicer_gripper_cross_product_analysis.json`
- `data/repeatability/cross_product_analysis/bipartite_coverage_primary_summary.csv`

Suggested caption: End-to-end requirement entity match at product-specific calibrated thresholds. The ordering GPT-5.5 > GPT-5.6 Sol > GPT-4o replicates across juicer and gripper.

Caveats:
- Primary results use product-specific calibrated thresholds: juicer scenario/requirement 0.877206135/0.874759345 and gripper 0.85015178/0.87878219.
- Reference alignment is not an accuracy judgment.

### cross_fig04: Isolation collapse across six cells

Files: `figures/cross_product/cross_fig04_isolation_collapse.svg`, `figures/cross_product/cross_fig04_isolation_collapse.pdf`, `figures/cross_product/cross_fig04_isolation_collapse.png`

Metric definition: Isolation collapse is the absolute percentage-point reduction in entity novelty from end-to-end to isolated requirement generation.

Sources:
- `data/repeatability/cross_product_analysis/juicer_gripper_primary_metrics.csv`
- `data/repeatability/cross_product_analysis/juicer_gripper_cross_product_analysis.json`

Suggested caption: Entity novelty declines under isolated input in all six product×model cells at product-specific calibrated thresholds; collapse magnitude is product- and model-dependent.

Caveats:
- Primary results use product-specific calibrated thresholds: juicer scenario/requirement 0.877206135/0.874759345 and gripper 0.85015178/0.87878219.
- Only two non-random products and three models are observed; interaction and rank comparisons are descriptive.

### cross_fig05: Descriptive model-rank replication

Files: `figures/cross_product/cross_fig05_rank_replication.svg`, `figures/cross_product/cross_fig05_rank_replication.pdf`, `figures/cross_product/cross_fig05_rank_replication.png`

Metric definition: Spearman rho compares the three fixed model ranks between products for end-to-end cluster count and entity match.

Sources:
- `data/repeatability/cross_product_analysis/juicer_gripper_cross_product_analysis.json`

Suggested caption: Descriptive cross-product rank agreement: end-to-end cluster count rho=0.5 versus entity-match rho=1.0 (n_models=3). Model cluster ranking does not fully generalize.

Caveats:
- Model cluster-count ranking does not fully generalize across products; isolation collapse and end-to-end entity-match ordering do.
- Only two non-random products and three models are observed; interaction and rank comparisons are descriptive.

### cross_fig06: Shared-threshold sensitivity

Files: `figures/cross_product/cross_fig06_threshold_sensitivity.svg`, `figures/cross_product/cross_fig06_threshold_sensitivity.pdf`, `figures/cross_product/cross_fig06_threshold_sensitivity.png`

Metric definition: Cluster inflation ratio = observed/reference over completed common-threshold and product-threshold grids, stratified by product, stage, and model.

Sources:
- `data/repeatability/cross_product_analysis/juicer_gripper_threshold_sensitivity.csv`
- `data/repeatability/cross_product_analysis/juicer_gripper_primary_metrics.csv`
- `data/repeatability/cross_product_analysis/juicer_gripper_cross_product_analysis.json`

Suggested caption: Sensitivity-only shared-threshold curves. Dashed lines mark each panel product's calibrated threshold and dotted lines the other product's threshold; primary inference remains product-specific.

Caveats:
- Primary results use product-specific calibrated thresholds: juicer scenario/requirement 0.877206135/0.874759345 and gripper 0.85015178/0.87878219.
- Common numeric thresholds do not make product embedding distributions directly equivalent.

## Family caveats

- Primary results use product-specific calibrated thresholds: juicer scenario/requirement 0.877206135/0.874759345 and gripper 0.85015178/0.87878219.
- Model cluster-count ranking does not fully generalize across products; isolation collapse and end-to-end entity-match ordering do.
- Only two non-random products and three models are observed; interaction and rank comparisons are descriptive.
- Reference alignment is not an accuracy judgment.

## Validation

The JSON manifest records exact source/output byte sizes and SHA-256 digests. The exporter fails closed on headline-count, threshold, assignment-parity, coverage-envelope, or source-status mismatch.
