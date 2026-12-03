# Isolated / reference recompute bundle

Self-contained inputs to **independently recompute** the reference-grounded
coverage metrics for the requirement-repeatability study (JUICER
`juicer_repeatability_v2`, GRIPPER `gripper_repeatability_v3`, plus the JUICER
single-call baseline). This bundle supplies the two items missing from
`isolated_requirement_records/`: the **frozen requirement reference set** and the
**complete generated->reference similarity matrix**.

Embedding model: `text-embedding-3-large`. All analyses are **zero-API** and
deterministic. Files: 52; uncompressed total: 20,335,587 bytes.
Every file's SHA-256 is in `MANIFEST.json`.

## Locked thresholds (cosine)
- JUICER: scenario 0.877206135, requirement 0.874759345
- GRIPPER: scenario 0.85015178, requirement 0.87878219

Thresholds are product/stage-specific and held fixed. Authoritative copies are
inside each `02_similarity_matrices/*_bipartite_coverage.json` ("thresholds").

## Layout
- `00_reference_sets/` - frozen scenario medoids (M01-M04) and the 16 frozen
  requirement medoids (M01-M04 x 4) per product. These are the reference nodes.
- `01_assignments/` - per-entity nearest-medoid assignments (fields
  `requirement_medoid_id`, `novel_candidate`, `config_id`, `perturbation_id`,
  `scenario_medoid_id`), for scenario, requirements-end-to-end and
  requirements-isolated, for both products and the single-call baseline.
- `02_similarity_matrices/` - the complete generated->reference cosine matrices.
  Each trial block carries `similarity_matrix`, `compatibility_matrix`,
  `generated_entity_ids`, `reference_ids`. This is the sufficient statistic for
  every graph/one-to-one metric below (no embeddings required to recompute).
- `03_computed_metrics/` - the study's own computed outputs, for cross-check.
- `04_reference_sensitivity/` - the revised reference-relative analysis: three
  held-out alternative reference sets (`alt_v005_v009`, `alt_v010_v014`,
  `alt_v050_v054`), per-reference-set coverage/factorial/family CSVs, and the
  full results JSON. See its `REFERENCE_SENSITIVITY.md`.
- `05_code/` - reference-implementation Python (algorithm definitions).
- `06_methods/` - coverage methods notes and the Hungarian one-to-one correction.
- `METHODS_REFERENCE_PROVENANCE.md` - how the reference set was selected.

## Recompute recipe (per metric)
All three families recompute from `00_reference_sets/` + `02_similarity_matrices/`
(+ `01_assignments/` for the nearest-medoid-induced metric). Apply the locked
threshold to each trial's `similarity_matrix`:
- **Threshold-graph reach** = number of reference columns with >=1 above-threshold
  edge (within the `compatibility_matrix` mask). Reference impl:
  `05_code/.../bipartite_coverage.py` (`reference_node_coverage_count`).
- **One-to-one coverage** = maximum-cardinality above-threshold matching
  (primary), plus the historical maximum-similarity Hungarian-then-threshold
  count. Reference impl: same file + `one_to_one_coverage.py`.
- **Reference-relative coverage** (covered / omitted / duplicate-surplus / novel
  per reference) from `01_assignments/` + `00_reference_sets/`. Reference impl:
  `reference_coverage.py`.
- **Revised reference-relative sensitivity** = re-rank arms under the three
  alternative reference sets. Materialized in `04_reference_sensitivity/`;
  reference impl: `reference_sensitivity.py`.

## Note on raw embeddings
Raw per-entity `text-embedding-3-large` vectors (~740 MB across the two
`experiment.sqlite3` DBs + 47 MB single-call cache) are **not** included: the
materialized similarity matrices already encode every pairwise cosine the metrics
need. Request the vectors (or the DBs) if byte-level matrix re-derivation from
vectors is required.
