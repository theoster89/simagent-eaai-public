# Reference set selection provenance

## JUICER (juicer_repeatability_v2)
The 16 frozen requirement medoids (and the 4 scenario medoids M01-M04) were
derived from the **v1 pilot** `requirements-isolated` output (scramble-era
pilot, variants V000-V004) by average-linkage clustering with medoid selection,
then copied **byte-for-byte** into v2 (which has no pilot phase of its own; v2
confirmatory variants are P005-P054 / V005-V054). The locked requirement
threshold 0.874759345 is likewise scramble-era in provenance and is held fixed
(deliberately not recalibrated, to avoid confounding two changes at once).

Because the reference set and the sample it scores would otherwise share the
pilot variants, the robustness analysis in `04_reference_sensitivity/` re-derives
alternative reference sets strictly from **held-out** confirmatory variants and
scores each only on the complementary variants.

## GRIPPER (gripper_repeatability_v3)
Analogous: scenario medoids M01-M04 and 16 requirement medoids (M01-M04 x 4)
with the product-specific locked thresholds (scenario 0.85015178, requirement
0.87878219).

## Status
The frozen 16 (per product) remain the primary reference set. Everything in
`04_reference_sensitivity/` is a separately labelled robustness analysis, never a
replacement baseline. The v1 pilot directory (`juicer_repeatability_v1/`) is
retained in the repository for full audit of the derivation; it is referenced
here as provenance rather than shipped, since the frozen medoids it produced are
included verbatim in `00_reference_sets/`.
