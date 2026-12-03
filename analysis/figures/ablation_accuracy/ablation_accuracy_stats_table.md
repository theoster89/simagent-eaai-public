# Assessor-based accuracy (2x2 + C2 ablation) - stats table

_Status: FINAL. Assessor: gpt-6-astra (effort=max). CIs: bootstrap (per-arm means, 10,000 resamples), block bootstrap + paired sign-flip (factorial / C2), Wilson (proportions). n=50 trials/arm, P005-P054._

_Score uses 6 retained requirement + 4 scenario criteria. Excluded (RAG-confounded, not in score): `grounding_consistency, applicable_standards_appropriateness`._

## Per-arm accuracy (0-1, retained criteria)

| Arm | Requirement acc (95% CI) | Scenario acc | Overall acc |
|---|---|---|---|
| Loop+RAG (A) | 0.949 [0.946, 0.952] | 0.887 | 0.937 |
| Loop+NoRAG (B) | 0.953 [0.949, 0.956] | 0.879 | 0.938 |
| Single+RAG (C) | 0.951 [0.947, 0.954] | 0.891 | 0.939 |
| Single+NoRAG (D) | 0.948 [0.944, 0.951] | 0.881 | 0.934 |
| C2 no-loop-edge | 0.949 [0.946, 0.952] | 0.892 | 0.938 |

## Paired 2x2 factorial on requirement accuracy (0-1)

| Effect | Estimate | 95% CI | p (sign-flip) | CI excl. 0 |
|---|---|---|---|---|
| Iteration (Loop - Single) | 0.002 | [-0.001, 0.004] | 0.174 | no |
| RAG (RAG - NoRAG) | -0.000 | [-0.004, 0.003] | 0.838 | no |
| Interaction (A-B)-(C-D) | -0.006 | [-0.013, -0.000] | 0.047 | yes |

## C2 (no-loop-edge) vs each cell (requirement accuracy)

Positive = C2 higher.

| Comparator | Diff (C2 - cell) | 95% CI | p (sign-flip) | CI excl. 0 |
|---|---|---|---|---|
| Loop+RAG (A) | -0.000 | [-0.005, 0.004] | 0.963 | no |
| Loop+NoRAG (B) | -0.004 | [-0.008, 0.001] | 0.114 | no |
| Single+RAG (C) | -0.002 | [-0.006, 0.002] | 0.485 | no |
| Single+NoRAG (D) | 0.001 | [-0.004, 0.006] | 0.651 | no |

## RAG-confounded diagnostic: fabricated-standard rate (NOT in score)

- Loop+RAG (A): 0.840 (Wilson [0.813, 0.864], n=800)
- Loop+NoRAG (B): 0.718 (Wilson [0.685, 0.748], n=800)
- Single+RAG (C): 0.864 (Wilson [0.838, 0.886], n=800)
- Single+NoRAG (D): 0.769 (Wilson [0.738, 0.797], n=800)
- C2 no-loop-edge: 0.924 (Wilson [0.903, 0.940], n=800)

_Caveat: ASSESSOR-INTERNAL. The GPT-6-Astra assessor is NOT validated as a human stand-in on any criterion (Layers 1-2: SME inter-rater and SME-vs-assessor agreement are weak and underpowered; reference-standard kappa floors are not met). These arm differences describe the assessor's own scoring and must be read alongside the Layer 1-2 reliability findings, not as human-validated quality._
