# Corrected fig04 candidate

This directory is intentionally separate from the original fixed figures.
No original figure was overwritten.

Objective issue corrected: the original fig04 labels a common axis
“Reference-relative coverage (%)”, although entity support uses matched
entities/800 and the other metrics use mean covered references/16.

The candidate preserves every plotted value and changes only:

- title: “Complementary requirement support and coverage metrics”;
- y-axis: “Metric percentage (%)”;
- note: explicitly names both denominators and says the measures are not
  interchangeable.

Files:

- `fig04_complementary_coverage_corrected_candidate.svg`
- `fig04_complementary_coverage_corrected_candidate.pdf`
- `fig04_complementary_coverage_corrected_candidate.png` (300 dpi)

See `../FIGURE_METHODS_AND_DATA_AUDIT.md` and `../FIGURE_DATA_AUDIT.json`
for the complete finding, source trace, and hashes.
