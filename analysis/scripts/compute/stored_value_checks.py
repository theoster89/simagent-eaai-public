"""Manuscript values that are read from stored study records rather than recomputed.

These values have no shipped per-item inputs from which they could be recomputed (raw
embeddings, item-level SME ratings and the original two-SME label sheets are not
distributed), so this script checks the published numbers against the stored records that
carry them:
  * Table 1: model identifiers, inference settings and token caps (``protocol.json``);
  * Table 4 and Section 3.3.2: requirement-stage calls per configuration and the factorial
    model configuration (``architecture_ablation_xhigh/protocol.json``);
  * Section 3.4: the automated-assessor configuration (``accuracy.json``);
  * Section 3.2.1: gripper two-SME agreement and Cohen's kappa (``confirmatory_lock.json``);
  * Table D2 and Section 4.4: SME-assessor agreement aggregates
    (``reliability_astra_sme3_requirements.csv``), with each count reconstructed as the
    unique integer out of 53 consistent with the stored three-decimal fraction;
  * Figs. 4-5 and Section 5.4: variance retained by the first two scenario PCA components,
    and Appendix D.1: embedding dimensionality (``<product>_pca_basis.json``);
  * Section 2.3: retrieval query model, queries per database and embedding model
    (``retrieval_settings.json``, extracted from the evaluated workflow configurations; each
    product block must carry the configuration hash pinned in its ``protocol.json``). The
    similarity bands recorded there are written to the output but not checked.
Security note (workspace Secure-Python rule 1): repo-relative constant paths only.
"""
from __future__ import annotations

import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]  # .../analysis
DATA = ROOT / "data"
REPEATABILITY = DATA / "repeatability"
PROTOCOLS = {"juicer": REPEATABILITY / "juicer_repeatability_v2" / "protocol.json",
             "gripper": REPEATABILITY / "gripper_repeatability_v3" / "protocol.json"}
ABLATION_PROTOCOL = REPEATABILITY / "architecture_ablation_xhigh" / "protocol.json"
ASSESSOR_JSON = REPEATABILITY / "singlecall_assessment" / "reports" / "accuracy.json"
GRIPPER_LOCK = REPEATABILITY / "gripper_repeatability_v3" / "confirmatory_lock.json"
RELIABILITY_CSV = DATA / "reliability" / "reliability_astra_sme3_requirements.csv"
PCA_BASIS = {product: DATA / "cluster_tables" / "pca_point_map" / f"{product}_pca_basis.json" for product in PROTOCOLS}
RETRIEVAL_SETTINGS = DATA / "retrieval_settings.json"
OUTPUT_JSON = DATA / "stored_value_checks_regenerated.json"

# Table 1: identifier, inference setting, token cap. GPT-5.6 Sol is listed as "N/A" because the
# study called the undated alias ``gpt-5.6-sol``; no dated snapshot identifier exists.
PUBLISHED_TABLE_1 = {
    "gpt-4o_t0": ("gpt-4o-2024-11-20", ("temperature", 0.0), 16384),
    "gpt-5.5_xhigh": ("gpt-5.5-2026-04-23", ("reasoning_effort", "xhigh"), 128000),
    "gpt-5.6-sol_xhigh": ("gpt-5.6-sol", ("reasoning_effort", "xhigh"), 128000),
}
# Table 4: requirement-generation calls across 50 trials.
PUBLISHED_TABLE_4 = {"loop_rag": 200, "loop_no_rag": 200, "single_rag": 50, "single_no_rag": 50}
PUBLISHED_ABLATION_MODEL = {"model": "gpt-5.6-sol", "effort": "xhigh", "max_output_tokens": 128000}
PUBLISHED_ASSESSOR = {"model": "gpt-6-astra", "reasoning_effort": "max", "max_output_tokens": 128000, "store": False}
# Section 3.2.1: gripper pairs, agreement (%) and Cohen's kappa for scenario and requirement pairs.
PUBLISHED_AGREEMENT = {"scenario": (116, 91.38, 0.796), "requirement": (120, 99.17, 0.975)}
# Table D2: assessor marginals, SME marginals, exact n and %, within-one n and %, MAE, bias.
PUBLISHED_TABLE_D2 = {
    "technical_validity": ("0/14/39", "0/2/51", 39, 73.6, 53, 100.0, 0.264, -0.226),
    "relevance_to_parent_scenario": ("0/0/53", "2/5/46", 46, 86.8, 51, 96.2, 0.170, 0.170),
    "category_correctness": ("0/2/51", "2/14/37", 38, 71.7, 52, 98.1, 0.302, 0.302),
    "failure_mode_plausibility": ("0/3/50", "0/2/51", 48, 90.6, 53, 100.0, 0.094, -0.019),
    "simulatability": ("0/24/29", "9/13/31", 31, 58.5, 52, 98.1, 0.434, 0.132),
}
D2_PAIRS = 53
# Section 4.4: exact agreement for failure-mode plausibility and simulatability, within-one range (2 dp).
PUBLISHED_SECTION_4_4 = {"exact_failure_mode_plausibility": 90.57, "exact_simulatability": 58.49,
                         "within_one_range": (96.23, 100.00)}
# Figs. 4-5 and Section 5.4: PC1 + PC2 share of total scenario-embedding variance (%).
PUBLISHED_PCA = {"juicer": 56.49, "gripper": 43.38}
EMBEDDING = ("text-embedding-3-large", 3072)
PUBLISHED_RETRIEVAL = {"query_gen_model": "gpt-4o", "num_queries": 5}


def half_up(value: float, places: int) -> float:
    return float(Decimal(repr(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def reliability_rows() -> dict[str, dict[str, str]]:
    """The DATA block of the sectioned reliability CSV (between '## DATA' and the next '##')."""
    lines = RELIABILITY_CSV.read_text(encoding="utf-8").splitlines()
    start = lines.index("## DATA") + 1
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("##"))
    block = [line for line in lines[start:end] if line.strip()]
    return {row["criterion"]: row for row in csv.DictReader(block)}


def unique_count(fraction: float, total: int) -> int:
    candidates = [k for k in range(total + 1) if round(k / total, 3) == round(fraction, 3)]
    if len(candidates) != 1:
        raise ValueError(f"fraction {fraction} is consistent with {len(candidates)} counts out of {total}")
    return candidates[0]


class Checker:
    def __init__(self) -> None:
        self.checks = 0
        self.failures: list[str] = []
        self.report: dict[str, Any] = {}

    def expect(self, section: str, label: str, got: Any, want: Any) -> None:
        self.checks += 1
        self.report.setdefault(section, {})[label] = got
        if got != want:
            self.failures.append(f"{section} {label}: stored={got!r} published={want!r}")


def main() -> None:
    c = Checker()

    for product, path in PROTOCOLS.items():
        models = {m["id"]: m for m in load_json(path)["models"]}
        for arm, (identifier, (setting, value), cap) in PUBLISHED_TABLE_1.items():
            m = models[arm]
            c.expect("Table 1", f"{product}/{arm}/model", m["model"], identifier)
            c.expect("Table 1", f"{product}/{arm}/{setting}", m[setting], value)
            c.expect("Table 1", f"{product}/{arm}/max_output_tokens", m["max_output_tokens"], cap)
        c.expect("Section 3.2.1", f"{product}/embedding_model", load_json(path)["design"]["embedding_model"], EMBEDDING[0])
    print(f"  Table 1  identifiers, settings and token caps checked in {', '.join(PROTOCOLS)} protocols")

    ablation = load_json(ABLATION_PROTOCOL)
    for cell, calls in PUBLISHED_TABLE_4.items():
        c.expect("Table 4", f"{cell}/calls", ablation["cells"][cell]["calls"], calls)
    config = ablation["model_config"]
    c.expect("Section 3.3.2", "model", config["model"], PUBLISHED_ABLATION_MODEL["model"])
    c.expect("Section 3.3.2", "reasoning_effort", config["reasoning"]["effort"], PUBLISHED_ABLATION_MODEL["effort"])
    c.expect("Section 3.3.2", "max_output_tokens", config["max_output_tokens"], PUBLISHED_ABLATION_MODEL["max_output_tokens"])
    print("  Table 4  calls " + ", ".join(f"{cell}={ablation['cells'][cell]['calls']}" for cell in PUBLISHED_TABLE_4))

    assessor = load_json(ASSESSOR_JSON)
    for key, want in PUBLISHED_ASSESSOR.items():
        c.expect("Section 3.4", f"assessor/{key}", assessor["judge_model_config"][key], want)
    print(f"  Sec 3.4  assessor {assessor['judge_model_config']['model']} effort={assessor['judge_model_config']['reasoning_effort']} "
          f"batch_size={assessor['batch_size']}")

    lock = load_json(GRIPPER_LOCK)
    review = lock["two_sme_reliability_review"]
    for stage, (pairs, agreement, kappa) in PUBLISHED_AGREEMENT.items():
        total = lock[f"{stage}_label_counts"]["total"]
        got_agreement = 100.0 * (total - review[f"{stage}_disagreements"]) / total
        c.expect("Section 3.2.1", f"{stage}/pairs", total, pairs)
        c.expect("Section 3.2.1", f"{stage}/agreement_pct", half_up(got_agreement, 2), agreement)
        c.expect("Section 3.2.1", f"{stage}/kappa", half_up(review[f"original_{stage}_kappa"], 3), kappa)
        print(f"  Sec 3.2.1 gripper {stage:11s} {total} pairs agreement {got_agreement:.2f}% kappa {review[f'original_{stage}_kappa']:.4f}")

    rows = reliability_rows()
    exact_pct, within_pct = {}, []
    for criterion, (assessor_m, sme_m, exact_n, exact_p, within_n, within_p, mae, bias) in PUBLISHED_TABLE_D2.items():
        row = rows[criterion]
        got_exact = unique_count(float(row["exact_agreement"]), D2_PAIRS)
        got_within = unique_count(float(row["adjacent_agreement"]), D2_PAIRS)
        exact_pct[criterion] = 100.0 * got_exact / D2_PAIRS
        within_pct.append(100.0 * got_within / D2_PAIRS)
        c.expect("Table D2", f"{criterion}/n", int(row["n"]), D2_PAIRS)
        c.expect("Table D2", f"{criterion}/assessor_marginals", row["astra_marginals_0_1_2"], assessor_m)
        c.expect("Table D2", f"{criterion}/sme_marginals", row["sme3_marginals_0_1_2"], sme_m)
        c.expect("Table D2", f"{criterion}/exact_n", got_exact, exact_n)
        c.expect("Table D2", f"{criterion}/exact_pct", half_up(exact_pct[criterion], 1), exact_p)
        c.expect("Table D2", f"{criterion}/within_one_n", got_within, within_n)
        c.expect("Table D2", f"{criterion}/within_one_pct", half_up(within_pct[-1], 1), within_p)
        c.expect("Table D2", f"{criterion}/mae", float(row["mae"]), mae)
        c.expect("Table D2", f"{criterion}/bias", float(row["bias_astra_minus_sme3"]), bias)
        print(f"  Table D2 {criterion:29s} exact {got_exact}/53 within-one {got_within}/53 MAE {row['mae']} bias {row['bias_astra_minus_sme3']}")
    c.expect("Section 4.4", "exact_failure_mode_plausibility", half_up(exact_pct["failure_mode_plausibility"], 2),
             PUBLISHED_SECTION_4_4["exact_failure_mode_plausibility"])
    c.expect("Section 4.4", "exact_simulatability", half_up(exact_pct["simulatability"], 2), PUBLISHED_SECTION_4_4["exact_simulatability"])
    c.expect("Section 4.4", "within_one_range", (half_up(min(within_pct), 2), half_up(max(within_pct), 2)),
             PUBLISHED_SECTION_4_4["within_one_range"])

    for product, path in PCA_BASIS.items():
        fit = next(f for f in load_json(path)["fits"] if f["scope"] == "scenario_pooled")
        retained = 100.0 * sum(fit["explained_variance_ratio_first_ten"][:2])
        c.expect("Figs. 4-5", f"{product}/pc1_pc2_variance_pct", half_up(retained, 2), PUBLISHED_PCA[product])
        c.expect("Appendix D.1", f"{product}/vector_dimensions", fit["vector_dimensions"], EMBEDDING[1])
        print(f"  Fig 4-5  {product:7s} PC1+PC2 {retained:.3f}% of {fit['entity_count']} scenario embeddings "
              f"({fit['vector_dimensions']} dimensions)")

    settings = load_json(RETRIEVAL_SETTINGS)["products"]
    bands: dict[str, set[tuple[float, float]]] = {"high": set(), "medium": set()}
    for product, path in PROTOCOLS.items():
        block = settings[product]
        pinned = next(f for f in load_json(path)["source_files"] if f["path"] == block["source_file"])
        c.expect("Section 2.3", f"{product}/settings_source_sha256", block["source_sha256"], pinned["sha256"])
        databases = block["databases"]
        c.expect("Section 2.3", f"{product}/query_gen_models", sorted({db["query_gen_model"] for db in databases}),
                 [PUBLISHED_RETRIEVAL["query_gen_model"]])
        c.expect("Section 2.3", f"{product}/num_queries", sorted({n for db in databases for n in db["num_queries"]}),
                 [PUBLISHED_RETRIEVAL["num_queries"]])
        c.expect("Section 2.3", f"{product}/embedding_models", sorted({db["embedding_model"] for db in databases}), [EMBEDDING[0]])
        for db in databases:
            for band in db["bands"]:
                tier = "high" if "high" in band["variable_name"] else "medium" if "medium" in band["variable_name"] else None
                if tier and band.get("enabled"):
                    bands[tier].add((band["min_threshold"], band["max_threshold"]))
    c.report["Section 2.3 configured bands (not checked)"] = {tier: sorted(values) for tier, values in bands.items()}
    print(f"  Sec 2.3  query model {PUBLISHED_RETRIEVAL['query_gen_model']} x{PUBLISHED_RETRIEVAL['num_queries']} per database; "
          f"embedding {EMBEDDING[0]}")

    OUTPUT_JSON.write_text(json.dumps(c.report, indent=2, default=list) + "\n", encoding="utf-8")
    print(f"\nStored-record values (Tables 1, 4, D2; Sections 2.3, 3.2.1, 3.4, 4.4; Figs. 4-5 PCA): "
          f"{c.checks - len(c.failures)}/{c.checks} [{'PASS' if not c.failures else 'FAIL'}]")
    for failure in c.failures:
        print(f"    {failure}")
    print(f"wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
