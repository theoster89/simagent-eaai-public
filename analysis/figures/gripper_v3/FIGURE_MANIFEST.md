# Gripper-v3 publication figure manifest

Generated offline from the closed source allowlist below. No paid calls are made.

## Figures

### gripper_fig01: Gripper scenario clusters and reference alignment

Files: `figures/gripper_v3/gripper_fig01_scenario_variability.svg`, `figures/gripper_v3/gripper_fig01_scenario_variability.pdf`, `figures/gripper_v3/gripper_fig01_scenario_variability.png`

Metric definition: Observed average-linkage clusters at the calibrated gripper scenario threshold; trial novelty indicates at least one off-reference scenario, and exact coverage indicates all four frozen scenario references are represented.

Sources:
- `data/repeatability/gripper_repeatability_v3/reports/scenario_confirmatory_statistics.json`

Suggested caption: Gripper-v3 scenario cluster richness and reference-relative novelty/exact coverage by model at the product-specific calibrated threshold (t=0.85015178).

Caveats:
- Off-reference does not mean inaccurate or low quality.
- The four references are frozen pilot medoids.

### gripper_fig02: Gripper end-to-end versus isolated requirement clusters

Files: `figures/gripper_v3/gripper_fig02_requirement_clusters.svg`, `figures/gripper_v3/gripper_fig02_requirement_clusters.pdf`, `figures/gripper_v3/gripper_fig02_requirement_clusters.png`

Metric definition: Observed average-linkage requirement clusters among 800 requirements/model/scope at the calibrated gripper requirement threshold, with 16 frozen medoids shown as context.

Sources:
- `data/repeatability/gripper_repeatability_v3/reports/requirements-end-to-end_confirmatory_statistics.json`
- `data/repeatability/gripper_repeatability_v3/reports/requirements-isolated_confirmatory_statistics.json`

Suggested caption: Gripper-v3 requirement cluster counts under end-to-end and isolated generation at the product-specific calibrated threshold (t=0.87878219; reference=16).

Caveats:
- Cluster count depends on threshold and sample size.
- The 16 pilot medoids are not a normative target.

### gripper_fig03: Gripper entity novelty and isolation collapse

Files: `figures/gripper_v3/gripper_fig03_isolation_collapse.svg`, `figures/gripper_v3/gripper_fig03_isolation_collapse.pdf`, `figures/gripper_v3/gripper_fig03_isolation_collapse.png`

Metric definition: Entity novelty is the fraction of 800 generated requirements whose nearest compatible frozen medoid is below the calibrated requirement threshold.

Sources:
- `data/repeatability/gripper_repeatability_v3/reports/gripper_requirement_coverage.json`

Suggested caption: Gripper-v3 entity novelty decreases from end-to-end to isolated generation for every model at the product-specific calibrated threshold, demonstrating isolation collapse.

Caveats:
- Entities are nested within trials; fractions are descriptive.
- Novelty is reference-relative, not accuracy.

### gripper_fig04: Complementary gripper requirement support and coverage

Files: `figures/gripper_v3/gripper_fig04_complementary_coverage.svg`, `figures/gripper_v3/gripper_fig04_complementary_coverage.pdf`, `figures/gripper_v3/gripper_fig04_complementary_coverage.png`

Metric definition: Entity support is the matched generated-entity fraction out of 800 total requirements; nearest occupancy is mean distinct covered medoids/16; exact one-to-one is mean threshold maximum-cardinality coverage/16. Entity support and the two reference metrics use different denominators and are read separately.

Sources:
- `data/repeatability/gripper_repeatability_v3/reports/gripper_requirement_coverage.json`
- `data/repeatability/cross_product_analysis/bipartite_coverage_primary_summary.csv`

Suggested caption: Three complementary gripper-v3 requirement metrics by model and scope at the product-specific calibrated threshold, each read against its own denominator: entity support is matched generated entities/800 total requirements, while nearest occupancy and exact one-to-one are mean references covered per trial/16 reference medoids. These are complementary operational measures, not interchangeable estimates of one quantity; exact one-to-one uses threshold maximum-cardinality.

Caveats:
- Coverage references are pilot-generated medoids.
- Entity support uses the 800-requirement denominator while nearest occupancy and exact one-to-one use the 16-medoid denominator, so bars are not comparable across metric families.
- Historical maximum-similarity-then-threshold Hungarian values are excluded because they can undercount feasible pairs.

## Family caveats

- All results use the gripper-specific calibrated thresholds.
- Pilot medoids are reference controls, not SME-authored ground truth.
- No standalone complete-linkage/ARI/NMI gripper report exists; those figures are intentionally omitted.

## Validation

The JSON manifest records exact source/output byte sizes and SHA-256 digests. The exporter fails closed on headline-count, threshold, assignment-parity, coverage-envelope, or source-status mismatch.
