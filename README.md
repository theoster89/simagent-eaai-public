# Simulation Preparation Workflow: study records and analysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25376850.svg)](https://doi.org/10.5281/zenodo.25376850)

Study records and analysis scripts for reviewing the evaluation reported in the manuscript

> Theodosios Stergiou, Adrian Humphry, Mehran Ebrahimi and Nigel Morris.
> *An Agentic Artificial Intelligence Workflow for Traceable Engineering Simulation Planning and
> Preparation.* Autodesk Research. Manuscript submitted to *Engineering Applications of
> Artificial Intelligence*.

The Simulation Preparation Workflow is an agentic, retrieval-augmented workflow that turns
mechanical-assembly context into reviewable simulation-planning records: use-case scenarios,
requirements, simulation-eligibility and solver-support decisions, alternative analysis plans,
simulation conditions with resolved values, and constitutive-model specifications.

This repository supports review of the manuscript's analyses. It contains the study records
and the scripts that recompute the reported tables, figures and statistics from them. It does
not contain the workflow's implementation, prompts or configurations, the Fusion add-in, or the
harnesses that ran the experiments; the analyses need only their outputs, which are included.

## Reproducing the results in the manuscript

Every reported statistic that does not depend on the reviewed-family coding can be recomputed
from the records in this repository, without any model or API calls:

```bash
python -m venv .venv-analysis
# Windows: .venv-analysis\Scripts\activate    macOS/Linux: source .venv-analysis/bin/activate
pip install -r analysis/requirements.txt
cd analysis/scripts/compute
python run_all.py
```

`run_all.py` runs 15 checking scripts (about one minute). Each one recomputes its tables,
figures or in-text values, compares them with the numbers printed in the manuscript, and prints
`PASS` or `FAIL`.

[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) maps each table, figure, equation and in-text number to
its script and input files. It also gives the model identifiers, run dates, seeds and pinned
input hashes, and walks through one headline result, the gripper one-to-one coverage change
from 1.42 to 9.04 of 16 references, from the generated texts to the reported means.

### What cannot be reproduced from this repository

- **Regenerating outputs.** New scenarios, requirements, classifier, planner or assessor outputs
  need the workflow and experiment harnesses, which are not included, and provider access to the
  same model snapshots. GPT-5.6 Sol was called through an undated alias, and reasoning-model
  outputs are not deterministic, so a rerun is a new experiment rather than a reproduction.
- **Retrieval.** The standards corpus is copyrighted and is not distributed. Retrieval records
  keep document names, chunk locators, similarity scores, character counts and SHA-256 hashes,
  but not passage text.
- **Embeddings.** Raw `text-embedding-3-large` vectors are not distributed. The quantities
  derived from them are: entity-reference similarities, within-block distances, PCA coordinates
  and variance, and calibration similarities. Statistics built on these are recomputed, and the
  entity-reference matching is rebuilt from the stored similarities. The similarities and the
  PCA fit themselves cannot be re-derived.
- **Reviewed families.** Figures 3, 4b, 5b and 10, the family column of Table 7, the family
  statements in Sections 4.1-4.3 and 5, and the 27.3-60.0% reduction quoted in the abstract
  depend on reviewer coding done outside the scope of this repository.
- **Item-level human ratings.** The 53 SME-assessor rating pairs behind Table D2 and the original
  two-SME calibration label sheets are not distributed. The aggregates and the stored kappa
  values are, and they are checked.
- **Non-data items.** Figures 1, 2 and F1 and the editorial assessments in Appendix C are not data.

## Repository layout

| Path | Contents |
| --- | --- |
| `analysis/scripts/compute/` | The replay scripts behind every reported statistic, and `run_all.py` |
| `analysis/scripts/` | Figure renderers. Four run from this repository; the others document how the shipped exports were built from the private study tree |
| `analysis/data/` | Study records: protocols, generated scenario and requirement texts, per-trial and per-item outcomes, clustering inputs and partitions, entity-reference similarities and coverage records, assessor ratings, retrieval audit tables and settings, reference sets, PCA coordinates |
| `analysis/figures/` | Rendered figures (SVG) and statistics tables |
| `examples/` | Real stage outputs for the juicer and gripper, including the sources of the Appendix G excerpts ([`examples/README.md`](examples/README.md)) |

## Workflow stages

The records in `examples/` and the excerpts in Appendix G of the manuscript come from these
stages:

1. **Product classifier**: reads the assembly context and writes instructions for the next stage.
2. **Use-case scenario identifier**: generates lifecycle scenarios.
3. **Requirement identifier**: derives qualitative requirements for each scenario, with failure
   modes and reported sources.
4. **Simulation classifier**: decides whether each requirement is simulation-eligible and whether
   the available tools support the required analyses.
5. **Alternative analysis planner**: for eligible requirements without tool support, proposes
   alternative analysis routes with their assumptions, fidelity losses and escalation conditions.
6. **Simulation condition identifier**: names the conditions and parameters to resolve.
7. **Simulation condition value extractor**: resolves each value and labels its origin (exact,
   inferred or LLM knowledge).
8. **Constitutive relation identifier**: selects material behaviour and model per component and
   lists the material parameters still needed.
9. **Data aggregation**: collects the requirement-linked records for engineering review.

The workflow does not build a mesh or solver deck, run a solver, or calibrate material values.
Its output is a structured specification for an engineer to review.

## Data availability

Version 1.0.0 of this repository, the version analysed in the manuscript, is archived on Zenodo
with DOI [10.5281/zenodo.25376850](https://doi.org/10.5281/zenodo.25376850). The concept DOI
[10.5281/zenodo.25376849](https://doi.org/10.5281/zenodo.25376849) always resolves to the latest
version.

The study records needed to recompute the reported statistics are in `analysis/data/`, and real
stage outputs are in `examples/`. The retrieval settings of the evaluated configurations (query
model, queries per database, embedding model and similarity bands) are in
`analysis/data/retrieval_settings.json`. Not distributed: the workflow implementation, prompts
and configurations, the Fusion add-in and the experiment harnesses; the copyrighted standards
corpus and the vector stores built from it; raw embeddings; the private frozen inputs and call
caches (perturbation requests, prompt snapshots with embedded corpus text, SQLite stores);
item-level SME ratings; and the reviewed-family coding workbooks. Every standard is cited by name
and passage locator only.

## License and citation

Apache License 2.0; see [`LICENSE`](LICENSE). Citation metadata is in
[`CITATION.cff`](CITATION.cff). Please cite this archive as:

> Stergiou, T., Humphry, A., Ebrahimi, M. and Morris, N. (2026). *Simulation Preparation
> Workflow: study records and analysis* (Version 1.0.0). Zenodo.
> https://doi.org/10.5281/zenodo.25376850
