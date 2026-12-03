# Assessor-based accuracy - stats table

_Status: FINAL. Assessor: gpt-6-astra (effort=max), September 2026 stored run. CIs: bootstrap (means/diffs, 10,000 resamples) and Wilson (proportions). Paired = per trial P005-P054._

_Score uses 6 retained requirement + 4 scenario criteria. Excluded (RAG-confounded, not in score): `grounding_consistency, applicable_standards_appropriateness`._

## Trial-level accuracy (0-1, retained criteria)

| Metric | Single-call (95% CI) | Agentic (95% CI) | Paired diff (SC-agentic) | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|
| Overall | 0.918 [0.915, 0.922] | 0.937 [0.934, 0.939] | -0.018 | [-0.022, -0.015] | <0.001 |
| Scenario | 0.880 [0.877, 0.883] | 0.887 [0.881, 0.893] | -0.007 | [-0.012, -0.002] | 0.021 |
| Requirement | 0.928 [0.924, 0.932] | 0.949 [0.946, 0.952] | -0.021 | [-0.026, -0.016] | <0.001 |

## Per-criterion mean score (0-2, entity-level)

| Criterion | Type | In score | Single-call (95% CI) | Agentic (95% CI) | Diff | 95% CI | CI excl. 0 |
|---|---|---|---|---|---|---|---|
| technical validity | requirement | yes | 1.627 [1.594, 1.661] | 1.891 [1.869, 1.913] | -0.264 | [-0.304, -0.224] | yes |
| relevance to parent scenario | requirement | yes | 2.000 [2.000, 2.000] | 2.000 [2.000, 2.000] | 0.000 | [0.000, 0.000] | no |
| category correctness | requirement | yes | 1.978 [1.966, 1.988] | 1.985 [1.976, 1.992] | -0.008 | [-0.021, 0.006] | no |
| failure mode plausibility | requirement | yes | 1.974 [1.962, 1.984] | 1.974 [1.962, 1.984] | 0.000 | [-0.016, 0.015] | no |
| priority sanity | requirement | yes | 1.961 [1.948, 1.974] | 1.960 [1.946, 1.972] | 0.001 | [-0.018, 0.020] | no |
| simulatability | requirement | yes | 1.595 [1.561, 1.630] | 1.580 [1.546, 1.614] | 0.015 | [-0.032, 0.064] | no |
| grounding consistency | requirement | **excl.** | 1.000 [1.000, 1.000] | 0.896 [0.873, 0.919] | 0.104 | [0.081, 0.127] | yes |
| applicable standards appropriateness | requirement | **excl.** | 1.640 [1.606, 1.674] | 0.876 [0.838, 0.914] | 0.764 | [0.714, 0.815] | yes |
| plausibility | scenario | yes | 2.000 [2.000, 2.000] | 1.995 [1.985, 2.000] | 0.005 | [0.000, 0.015] | no |
| product specificity | scenario | yes | 2.000 [2.000, 2.000] | 2.000 [2.000, 2.000] | 0.000 | [0.000, 0.000] | no |
| non hallucination | scenario | yes | 1.040 [1.010, 1.070] | 1.100 [1.060, 1.145] | -0.060 | [-0.115, -0.010] | yes |
| lifecycle clarity | scenario | yes | 2.000 [2.000, 2.000] | 2.000 [2.000, 2.000] | 0.000 | [0.000, 0.000] | no |

## RAG-confounded diagnostic: fabricated-standard rate (NOT in score)

- Single-call: 0.028 (Wilson [0.018, 0.041])
- Agentic: 0.840 (Wilson [0.813, 0.864])
- Difference: -0.812 (95% CI [-0.840, -0.785])

_Caveat: This comparison is only as reliable as the GPT-6-Astra assessor. Layers 1-2 (SME inter-rater consistency and SME-vs-assessor agreement) show weak, underpowered human agreement, so the assessor is not validated as a human stand-in on any criterion; treat these arm differences as assessor-internal and interpret them alongside the Layer 1-2 reliability findings._
