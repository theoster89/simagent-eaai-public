# Reported 2x2 factorial records

Despite the folder name, these records come from the reported factorial run
`architecture_ablation_xhigh` (GPT-5.6 Sol, `reasoning_effort=xhigh`), not from
the earlier all-`max` design `requirement_ablation_v1`.

- `per_trial_metrics_2x2.csv` is byte-identical to
  `Output Files/Repeatability/architecture_ablation_xhigh/reports/per_trial_metrics.csv`
  (SHA-256 `5efbfb7a4f88dd7066ca6aaa5af7b7858ac450a25e67aecbd2b6e89caea8311f`).
- The stored main effects, interaction, sign-flip p-values and bootstrap intervals are in
  `../factorial/factorial_results.json`.
- `factorial_results_regenerated.json` is written by
  `analysis/scripts/compute/factorial_effects.py`, which recomputes those values from the CSV
  and compares them with the stored file.

The folder keeps its name because the compute scripts read it at this path.
