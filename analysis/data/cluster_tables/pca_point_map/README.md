# PCA point map for the cluster-appendix panels

Addresses audit findings **A01** and **A28**. `build_cluster_appendix.py` computes
each entity's 2-D PCA coordinate inside `cluster_entity_set` and discards it when the
workbook and manifest are written, so the appendix figures could not be joined back to
entity identities. `export_pca_point_map.py` re-runs that same data flow (by importing
it, not reimplementing it) and captures the coordinates before the loss.

Regenerate with:

```powershell
.\.venv-repeatability\Scripts\python.exe paper\cluster_tables\export_pca_point_map.py
```

## Files

| File | Contents |
|---|---|
| `entity_point_map.csv` | All 6,000 points, both products |
| `juicer_entity_point_map.csv` | 600 scenarios + 2,400 requirements |
| `gripper_entity_point_map.csv` | 600 scenarios + 2,400 requirements |
| `<product>_pca_basis.json` | One basis record per fit (see below) |
| `export_report.json` | Acceptance checks and reconciliation results |

## Independent coordinate systems

There are **ten** fits, five per product, and they must never be merged or compared:
scenario PCA is pooled per product (one fit), and requirement PCA is fitted separately
within each frozen M-context (four fits). Each row carries the `pca_fit_id` of the fit
its `pc1`/`pc2` belong to.

`pca_fit_id` is `<product>:<scope>@<first 16 hex of cohort hash>`. The cohort hash
covers the experiment ID, scope, ordered entity IDs, vector dimensions, a digest of the
input matrix itself, and the normalisation choice. The experiment ID and matrix digest
are both required: `call_key` is a hash of
(stage, scope, config_id, perturbation_id, parent_id) and **omits the product**, so the
juicer and gripper cohorts occupy identical entity-ID slots and an ID-only hash collides
across products.

## Join keys

Always join on **`(product, entity_type, entity_id)`**. For the reason above,
`entity_id` alone is not unique across products; `export_report.json` records this as
`entity_id_unique_without_product: false`.

`source_sheet` and `source_excel_row` give the exact row in the supplied split
workbooks. The mapping is an observed correspondence, not arithmetic: each sheet is
parsed structurally and every row is required to match its entity on canonical text,
row kind (cluster-header medoid vs. ranked member) and trial ID. This is the exact join
the audit requires to resolve the remaining 175 gripper and 46 juicer colour-to-coordinate
ambiguities.

## Field semantics worth stating explicitly

- **`scenario_id`** is the scenario the point belongs to: for scenario rows it is the
  row's own `entity_id`; for requirement rows it is the **parent** scenario entity ID.
- **`parent_scenario_entity_id`** is read from `calls.parent_id` in the experiment
  database, so it is actual generation ancestry rather than wording or row proximity.
- **`frozen_scenario_medoid_id`** / **`frozen_requirement_medoid_id`** are the historical
  M01–M04 / `M0x_RM0y` reference context. They are never overwritten with a reviewed
  family.
- **`baseline_cluster_id`** is the emergent automatic partition (`<scope>:<letter>`) whose
  letters match the appendix figures and workbook blocks.
- **`reviewed_family_id`** is deliberately empty and `review_status` is `not_applied`:
  this is the baseline automatic partition only. Any reviewed overlay (G/J families)
  belongs in a separate, separately versioned file.

## Verified properties

All checks in `export_report.json` pass:

- Coordinates are **bitwise identical** to the published figure basis for all ten fits
  (`coordinate_max_abs_deviation_from_published` is exactly `0.0`), so before/after label
  comparisons share the same coordinates.
- Retained axes are orthonormal to ~1e-15; every fit has far more than two independent
  components, so PC2 is interpretable everywhere.
- Complete cohort coverage, reconciled as ID multisets against the confirmatory
  assignment files; unique composite and `(pca_fit_id, entity_id)` keys; globally unique
  fit and cohort hashes; finite coordinates.
- Emergent cluster labels, sizes and medoid entity IDs match the published
  `<product>_cluster_manifest.json` exactly.
- Observed M-context allocations are juicer 604/600/596/600 and gripper 600/612/588/600,
  independently reproducing the audit's stated figures.

## Caveat recorded by this export (A28)

The PCA is fitted on the **raw cached embedding vectors**; the normalisation inside
`cosine_matrix` does not apply to it. Those vectors are near-unit-norm but not exactly
unit-norm — observed norms span roughly 0.99957 to 1.00072. Clustering (cosine, on
normalised vectors) and the PCA panel geometry therefore differ very slightly. The
deviation is ~0.07% at most and does not change any cluster membership, but the panels
should be described as a projection of the raw cached vectors. Each fit records its own
`pca_normalization` and `vector_norm_summary`, and every row carries its own
`vector_norm`.

Medoids are computed in full embedding space, never in PCA space.
