# Layer 1-2 reliability - stats table (single-call accuracy branch, FINAL)

_Quadratic-weighted Cohen $\kappa$ (pairwise) and three-rater ordinal Krippendorff $\alpha$; 95% bootstrap CIs (10,000 replicates). Co-scored cells only; nothing imputed. Reference-standard floor: $\kappa\ge0.60$ with CI low $\ge0.40$ at $n\ge20$._

## 1. Inter-SME pairwise agreement (SME2 vs SME3 - the only non-trivial overlap)

| Criterion | Type | n | $\kappa$ | 95% CI | status |
|---|---|---|---|---|---|
| technical validity | requirement | 41 | 0.053 | [-0.127, 0.291] | defined, powered |
| relevance to parent scenario | requirement | 41 | -0.096 | [-0.344, 0.134] | defined, powered |
| category correctness | requirement | 41 | 0.226 | [-0.070, 0.556] | defined, powered |
| failure mode plausibility | requirement | 41 | 0.232 | [-0.101, 0.532] | defined, powered |
| simulatability | requirement | 41 | 0.141 | [-0.241, 0.484] | defined, powered |
| plausibility | scenario | 11 | 0.000 | [0.000, 0.000] | degenerate (rater_b_constant) |
| product specificity | scenario | 11 | 0.000 | [0.000, 0.000] | degenerate (rater_b_constant) |
| lifecycle clarity | scenario | 11 | 0.436 | [0.000, 0.673] | defined, underpowered |

(SME1 pairs omitted here - n<=6 and mostly degenerate; see `pairwise_agreement.csv` for all three pairs.)

## 2. Three-rater ordinal Krippendorff alpha - COMPUTABLE BUT UNDERPOWERED FOR EVERY CRITERION — FINAL

| Criterion | Type | n (all 3) | $\alpha$ (ordinal) | 95% CI | verdict |
|---|---|---|---|---|---|
| technical validity | requirement | 5 | -0.167 | [-0.400, 0.000] | COMPUTED |
| relevance to parent scenario | requirement | 5 | -0.296 | [-0.400, -0.250] | COMPUTED |
| category correctness | requirement | 5 | 0.000 | [-0.167, 0.000] | COMPUTED |
| failure mode plausibility | requirement | 5 | 0.243 | [-0.167, 0.457] | COMPUTED |
| simulatability | requirement | 5 | 0.132 | [-0.309, 0.720] | COMPUTED |
| plausibility | scenario | 2 | n/a | n/a | UNDEFINED |
| product specificity | scenario | 2 | n/a | n/a | UNDEFINED |
| lifecycle clarity | scenario | 2 | n/a | n/a | UNDEFINED |

_5 of 8 criteria yield a coefficient; the largest three-rater subset is n=5, against a minimum of 20 for the estimate to carry inferential weight. 0 criteria reach that minimum. Labelling is closed, so these sample sizes are final._

## 3. Assessor (GPT-6-Astra) vs human - per criterion

| Criterion | Astra vs SME2 $\kappa$ (n) | Astra vs SME3 $\kappa$ (n) | verdict |
|---|---|---|---|
| technical validity | -0.026 (60) | 0.063 (53) | NOT VALIDATED (final) |
| relevance to parent scenario | 0.000 (60) | 0.000 (53) | NOT VALIDATED (final) |
| category correctness | 0.055 (60) | 0.205 (53) | NOT VALIDATED (final) |
| failure mode plausibility | -0.094 (60) | -0.047 (53) | NOT VALIDATED (final) |
| simulatability | 0.186 (60) | 0.444 (53) | NOT VALIDATED (final) |
| plausibility | 0.000 (15) | n/a (14) | NOT VALIDATED (final) |
| product specificity | 0.000 (15) | n/a (14) | NOT VALIDATED (final) |
| lifecycle clarity | 0.000 (15) | 0.000 (14) | NOT VALIDATED (final) |

**Final verdict:** the GPT-6-Astra assessor is validated on **0 of 8** criteria (none). Human agreement never reaches the reference-standard floor, so no criterion qualifies the assessor as a human stand-in.
