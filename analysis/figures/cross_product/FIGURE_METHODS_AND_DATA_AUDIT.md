# Cross-product figure methods and data audit

Audit date: 2026-09-24  
Scope: only `cross_fig01` through `cross_fig06` in `paper/figures/cross_product`

## Verdict

- **Data: PASS.** Every plotted count, fraction, difference, rank correlation, and threshold-sensitivity point was independently recomputed from the declared cross-product CSV/JSON files and checked against the juicer/gripper confirmatory reports where those reports contain the underlying quantity.
- **Presentation: PASS.** The figures remain product-stratified, identify product-specific thresholds, distinguish the two normalization formulas, bound the rank claims to the observed products, and do not make causal or accuracy claims.
- **Artifact integrity: PASS.** All 18 expected SVG/PDF/PNG files exist and match the manifest byte sizes and SHA-256 hashes.
- No partial audit output existed before this retry. No API, source data, figure, or manifest was modified. No candidate figure was needed because no figure-labeling error was found.

Two low-severity source-metadata defects are documented below. Neither changes a plotted value or the PASS verdicts.

## Independent method

The audit did not treat exporter assertions as proof. It:

1. Loaded each of the six juicer/gripper confirmatory statistics reports and checked top-level `phase`, `stage`, and `threshold`.
2. Checked `per_configuration[config_id].trial_count`, `richness[config_id].sample_size`, and `richness[config_id].observed_clusters` for every product × stage × model cell.
3. Recomputed derived metrics from counts or fractions, then compared them with the stored cross-product fields.
4. Independently assigned model ranks and recomputed Spearman correlations.
5. Checked every one of the 126 threshold-sensitivity rows against its formula and the duplicate JSON representation.
6. Recomputed all output and source hashes and inspected the SVG, PDF, and PNG structures.
7. Visually inspected the six PNG renderings and checked the corresponding SVG annotation text.

The fixed model order used throughout is GPT-4o (`gpt-4o_t0`), GPT-5.5 (`gpt-5.5_xhigh`), and GPT-5.6 Sol (`gpt-5.6-sol_xhigh`).

## Design, sample size, and mapping

All six reports are marked `phase="confirmatory"`. Every model-stage has 50 trials. Scenario reports contain 200 entities per model (50 × 4), and both requirement stages contain 800 entities per model (50 × 16). No unequal-n cell was found.

Thresholds match the product and stage in both the reports and primary CSV:

- Juicer: scenario `0.877206135`; end-to-end and isolated requirements `0.874759345`.
- Gripper: scenario `0.85015178`; end-to-end and isolated requirements `0.87878219`.

Stage/model mapping is exact. The 18 report cluster counts equal the corresponding `scenario_clusters`, `e2e_requirement_clusters`, and `isolated_requirement_clusters` values in `juicer_gripper_primary_metrics.csv`.

Reference denominators are 4 for scenario panels and 16 for requirement panels. They are contextual frozen medoid counts, not normative targets.

## Figure audits

### cross_fig01 — product-stratified cluster counts

**Data: PASS. Presentation: PASS.**

Exact field trace:

- Confirmatory reports: `richness[].config_id`, `richness[].observed_clusters`, `richness[].sample_size`, `per_configuration[].trial_count`, top-level `phase`, `stage`, and `threshold`.
- Primary CSV: `product`, `model`, `scenario_clusters`, `e2e_requirement_clusters`, `isolated_requirement_clusters`, `scenario_threshold`, and `requirement_threshold`.

Recomputed bar values in fixed model order:

- Juicer scenario: `[5, 5, 6]`
- Juicer end-to-end: `[84, 73, 80]`
- Juicer isolated: `[30, 27, 23]`
- Gripper scenario: `[6, 8, 8]`
- Gripper end-to-end: `[129, 95, 90]`
- Gripper isolated: `[32, 27, 31]`

All 18 bars match the reports and CSV. The panels keep products and stages separate; no raw count is pooled across product-specific thresholds. Dashed reference lines are correctly placed at 4 or 16.

### cross_fig02 — normalized cluster inflation

**Data: PASS. Presentation: PASS.**

Formula:

`normalized excess = (observed clusters - reference count) / reference count`

This figure correctly uses excess/reference, not the observed/reference ratio used by figure 6. Exact source fields are the three cluster-count fields plus `scenario_excess_per_reference`, `e2e_excess_per_reference`, and `isolated_excess_per_reference`; `cross_analysis.flat_rows[]` provides a duplicate cross-check.

Recomputed values in fixed model order:

- Juicer scenario: `[0.25, 0.25, 0.50]`
- Juicer end-to-end: `[4.25, 3.5625, 4.00]`
- Juicer isolated: `[0.875, 0.6875, 0.4375]`
- Gripper scenario: `[0.50, 1.00, 1.00]`
- Gripper end-to-end: `[7.0625, 4.9375, 4.625]`
- Gripper isolated: `[1.00, 0.6875, 0.9375]`

All 18 stored values equal the independent calculations. Product rows remain separate and the annotation states that product-specific calibrated thresholds are used.

### cross_fig03 — end-to-end entity match

**Data: PASS. Presentation: PASS.**

Formula:

`entity match fraction = 1 - e2e_entity_novel_fraction`

Exact field trace:

- `juicer_gripper_primary_metrics.csv`: `e2e_entity_novel_fraction`
- `bipartite_coverage_primary_summary.csv`: `support_fraction_mean` for `stage=requirements-end-to-end` and `compatibility_mode=constrained`
- `cross_analysis.rank_agreement[metric=requirements-end-to-end_entity_match_fraction]`

Recomputed match percentages:

- Juicer: GPT-4o `42.625%`, GPT-5.5 `57.0%`, GPT-5.6 Sol `44.5%`
- Gripper: GPT-4o `8.875%`, GPT-5.5 `49.5%`, GPT-5.6 Sol `48.375%`

The rendered one-decimal labels (`42.6`, `57.0`, `44.5`, `8.9`, `49.5`, `48.4`) are correctly rounded. Every match fraction equals the independently stored bipartite `support_fraction_mean`.

The observed ordering GPT-5.5 > GPT-5.6 Sol > GPT-4o is true in both audited products. The on-figure note limits the statement to “both products” and explicitly says match is reference alignment, not accuracy.

### cross_fig04 — isolation collapse

**Data: PASS. Presentation: PASS.**

Formula:

`absolute collapse = e2e_entity_novel_fraction - isolated_entity_novel_fraction`

Exact source fields are `e2e_entity_novel_fraction`, `isolated_entity_novel_fraction`, and `isolation_novelty_absolute_drop` in the primary CSV and `cross_analysis.flat_rows[]`.

Recomputed endpoints and drops:

- Juicer GPT-4o: `0.57375 → 0.32750`, drop `0.24625` (`24.6 pp` rendered)
- Juicer GPT-5.5: `0.43000 → 0.30500`, drop `0.12500` (`12.5 pp`)
- Juicer GPT-5.6 Sol: `0.55500 → 0.25875`, drop `0.29625` (`29.6 pp`)
- Gripper GPT-4o: `0.91125 → 0.41750`, drop `0.49375` (`49.4 pp`)
- Gripper GPT-5.5: `0.50500 → 0.27875`, drop `0.22625` (`22.6 pp`)
- Gripper GPT-5.6 Sol: `0.51625 → 0.30500`, drop `0.21125` (`21.1 pp`)

All 12 endpoints and six labels are correct. Every one of the six cells declines, while the note appropriately says magnitudes remain product- and model-dependent.

### cross_fig05 — descriptive rank replication

**Data: PASS. Presentation: PASS.**

The inputs were reconstructed from `cross_analysis.flat_rows[]`, ranked independently in fixed model order, and compared with `cross_analysis.rank_agreement[]`.

End-to-end cluster count:

- Juicer values `[84, 73, 80]` have ascending ranks `[3, 1, 2]`.
- Gripper values `[129, 95, 90]` have ascending ranks `[3, 2, 1]`.
- Recomputed Spearman `rho = 0.5`.

End-to-end entity match:

- Juicer values `[0.42625, 0.57, 0.445]` have ascending ranks `[1, 3, 2]`.
- Gripper values `[0.08875, 0.495, 0.48375]` have ascending ranks `[1, 3, 2]`.
- Recomputed Spearman `rho = 1.0`.

Both rendered values are correct. The figure states `n_models=3`, says “Descriptive only,” and explicitly says the cluster-count ranking does not fully generalize. No inferential p-value is plotted. With only three fixed models and two non-random products, `rho=1` is a compact description of these six observations, not evidence of universal rank stability.

### cross_fig06 — shared-threshold sensitivity

**Data: PASS. Presentation: PASS.**

Formula:

`cluster inflation ratio = cluster_count / reference_count`

This is intentionally one greater than figure 2's normalized excess when the same count and denominator are used. For all 126 rows:

- `excess_clusters = cluster_count - reference_count`
- `cluster_inflation_ratio = cluster_count / reference_count`
- The CSV row exactly matches the corresponding `cross_analysis.threshold_sensitivity[]` record.

Each of the six panels has 21 points: seven thresholds × three models. Scenario panels use reference 4 and thresholds `0.84`, `0.85015178`, `0.86`, `0.87`, `0.877206135`, `0.88`, and `0.89`. Requirement panels use reference 16 and thresholds `0.85`, `0.86`, `0.87`, `0.874759345`, `0.87878219`, `0.88`, and `0.89`.

The dashed lines are the panel product's calibrated threshold and the dotted lines are the other product's threshold. The title and footer correctly identify the curves as sensitivity-only and keep primary inference product-specific.

## Export and manifest verification

The expected six figures × three formats produce 18 files; all 18 are present.

- All 18 actual byte sizes and SHA-256 digests match `FIGURE_MANIFEST.json`.
- All 11 source byte sizes and SHA-256 digests match the source records in the manifest.
- PNG metadata reports `299.9994 × 299.9994 dpi`, which correctly rounds to the declared 300 dpi.
- Pixel dimensions range from `2009 × 1299` to `2947 × 2195`.
- Each PDF has a valid `%PDF-` header, `%%EOF`, one page, embedded font objects, and zero `/Subtype /Image` raster image objects.
- Each SVG parses successfully, has zero `<image>` elements, and retains annotations as native `<text>` elements. Text-element counts are 97, 85, 21, 26, 15, and 94 for figures 1–6.
- Titles, numeric labels, rank labels, threshold notes, caveats, and footers were found in the SVG text.

The vector-integrity checks therefore pass for both SVG and PDF.

## Source-scope and contamination check

The plotted data source paths contain no dry-run, stale-version, incomplete 2×2, accuracy, SME-scoring, or juicer-v1 source. The six cluster reports are all confirmatory and map to the current juicer-v2 and gripper-v3 products.

The manifest's exclusion strings mention dry-run, 2×2, and accuracy data only to state that they are excluded; they are not plotted data.

## Strengths

- Primary counts are product-stratified and backed by equal-n confirmatory reports.
- Product-specific thresholding is explicit in the figures and captions.
- The two similar-looking normalization formulas are correctly separated.
- End-to-end match has an independent bipartite-support cross-check.
- Isolation collapse is shown for every cell rather than as a pooled average.
- Rank agreement is labeled descriptive and reports the unusually small `n_models=3`.
- Shared-threshold curves are correctly confined to sensitivity analysis.
- SVG and PDF exports remain vector-native, and PNG resolution is publication-grade.

## Limitations

- Two non-random products cannot establish cross-product generality.
- Three fixed models make rank correlations extremely coarse; one rank reversal changes rho materially.
- Products use different pilot medoids, corpora, similarity distributions, and independently calibrated thresholds.
- Requirement entities are nested within trials; plotted entity fractions are descriptive, not independent trial-level estimates.
- Frozen references are pilot-derived controls rather than SME-authored ground truth.
- Threshold sensitivity shows dependence on the cut point but cannot make product embedding spaces equivalent.
- Cluster count remains sample-size and threshold dependent even though n is equal here.

## Prohibited conclusions

- Do not pool the raw juicer and gripper cluster counts into one primary effect.
- Do not claim that a shared numeric threshold makes the products directly comparable.
- Do not interpret reference match, low novelty, or low cluster inflation as engineering accuracy, quality, or completeness.
- Do not infer a causal effect of model, product, or isolated input from these descriptive plots.
- Do not generalize the observed model ordering beyond these products and models.
- Do not treat `rho=1` with `n_models=3` as inferential proof of stable ranking.
- Do not use these figures to report the excluded human-SME accuracy or incomplete 2×2 architecture analyses.

## Non-blocking metadata findings

1. `Output Files/Repeatability/cross_product_analysis/figure_source_manifest.json` still says that cross-product figures “remain source-only,” although the figure exports now exist. This file is hashed by the publication manifest but is not used to calculate any plotted value.
2. The `requirement_e2e_cluster_count` rank record in `juicer_gripper_cross_product_analysis.json` contains a generic interpretation note saying ties are present. The actual plotted vectors `[84,73,80]` and `[129,95,90]` contain no ties. The erroneous note is not rendered, and rho remains `0.5`.

These should be cleaned up when source metadata is next regenerated, but they do not require a replacement figure or change either PASS verdict.
