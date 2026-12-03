#!/usr/bin/env python3
"""Layer 1-2 reliability stats table + figures (single-call SME accuracy).

Renders the human-rater reliability evidence that qualifies (or disqualifies)
the GPT-6-Astra assessor as a human stand-in:

  * Layer 1 - inter-SME agreement: quadratic-weighted Cohen kappa per criterion
    (pairwise) and three-rater ordinal Krippendorff alpha; and
  * Layer 2 - SME vs assessor agreement: quadratic-weighted kappa between the
    assessor and each SME per criterion, plus the per-criterion validation
    verdict.

Reads only the frozen analysis outputs produced by
``Output Files/.../sme_real/analysis/sme_interrater_analysis.py``:
``pairwise_agreement.csv``, ``three_rater_alpha.json``,
``judge_vs_human_agreement.csv`` and ``judge_validation.json``. Offline and
fail-closed: no API/model call, nothing recomputed (CIs are the stored bootstrap
intervals), no primary data written. Figure style matches
``generate_gripper_cross_product_figures.py`` (DejaVu Sans, SVG/PDF/PNG,
PNG @ 300 dpi).

Criteria are the eight the SMEs actually labelled (3 scenario + 5 requirement);
assessor-only criteria (e.g. grounding_consistency) are out of scope here
because no human scored them.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = (
    ROOT
    / "data/repeatability/singlecall_assessment/reports/sme_real/analysis"
)
PAIRWISE_CSV = ANALYSIS / "pairwise_agreement.csv"
ALPHA_JSON = ANALYSIS / "three_rater_alpha.json"
JUDGE_CSV = ANALYSIS / "judge_vs_human_agreement.csv"
JUDGE_VALIDATION = ANALYSIS / "judge_validation.json"

OUT_DIR = ROOT / "figures" / "reliability"
FORMATS = ("svg", "pdf", "png")

SME_SCENARIO = ("plausibility", "product_specificity", "lifecycle_clarity")
SME_REQUIREMENT = (
    "technical_validity",
    "relevance_to_parent_scenario",
    "category_correctness",
    "failure_mode_plausibility",
    "simulatability",
)
SME_CRITERIA = SME_REQUIREMENT + SME_SCENARIO  # listed top-to-bottom

KAPPA_FLOOR = 0.60       # Landis & Koch "substantial" / reference standard
TENTATIVE_FLOOR = 0.40   # "moderate"
MIN_ITEMS = 20

SOLID = "#2b6cb0"
SME2_COLOR = "#2b6cb0"
SME3_COLOR = "#dd6b20"
DEGEN = "#a0aec0"


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.bbox": "tight",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(figure: Figure, stem: str) -> list[Path]:
    paths: list[Path] = []
    for extension in FORMATS:
        path = OUT_DIR / f"{stem}.{extension}"
        kwargs: dict[str, Any] = {"metadata": {"Creator": Path(__file__).name}}
        if extension == "png":
            kwargs["dpi"] = 300
        figure.savefig(path, format=extension, **kwargs)
        paths.append(path)
    plt.close(figure)
    return paths


# ---------------------------------------------------------------------------
# Load frozen analysis outputs
# ---------------------------------------------------------------------------
def _float(v: str) -> float | None:
    v = (v or "").strip()
    if v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def load_pairwise() -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    with PAIRWISE_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            out[(row["pair"], row["criterion"])] = {
                "n": int(row["n"]),
                "kappa": _float(row["kappa_quadratic_weighted"]),
                "defined": row["defined"] == "True",
                "degeneracy_class": row["degeneracy_class"],
                "ci_low": _float(row["ci95_low"]),
                "ci_high": _float(row["ci95_high"]),
                "ci_reliable": row["ci_reliable"] == "True",
                "supports_inference": row["supports_inference"] == "True",
            }
    return out


def load_judge() -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    with JUDGE_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            out[(row["comparison"], row["criterion"])] = {
                "human": row["human"],
                "n": int(row["n"]),
                "kappa": _float(row["kappa_quadratic_weighted"]),
                "defined": row["defined"] == "True",
                "degeneracy_class": row["degeneracy_class"],
                "ci_low": _float(row["ci95_low"]),
                "ci_high": _float(row["ci95_high"]),
                "ci_reliable": row["ci_reliable"] == "True",
                "powered": row["n_meets_low_n_threshold"] == "True",
            }
    return out


def load_alpha() -> dict[str, Any]:
    with ALPHA_JSON.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_judge_validation() -> dict[str, Any]:
    with JUDGE_VALIDATION.open("r", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# Figure 1: inter-SME agreement (pairwise kappa + three-rater alpha)
# ---------------------------------------------------------------------------
def figure_interrater(pairwise: dict[tuple[str, str], dict[str, Any]], alpha: dict[str, Any]) -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    y = np.arange(len(SME_CRITERIA))[::-1]
    nice = [c.replace("_", " ") for c in SME_CRITERIA]

    # Panel A: SME2 vs SME3 pairwise quadratic-weighted kappa (the only pair with
    # non-trivial overlap). Degenerate/undefined cells drawn as open gray markers.
    ax = axes[0]
    for yi, crit in zip(y, SME_CRITERIA):
        rec = pairwise.get(("sme2_vs_sme3", crit))
        if rec is None:
            continue
        k = rec["kappa"]
        degenerate = rec["degeneracy_class"] != "none" or k is None
        xk = 0.0 if k is None else k
        if (not degenerate) and rec["ci_reliable"] and rec["ci_low"] is not None:
            ax.plot([rec["ci_low"], rec["ci_high"]], [yi, yi], color=SOLID, lw=1.5, zorder=2)
            ax.scatter([xk], [yi], color=SOLID, s=30, zorder=3)
        else:
            ax.scatter([xk], [yi], facecolors="none", edgecolors=DEGEN, s=34, zorder=3)
        ax.annotate(f"n={rec['n']}", (1.03, yi), xytext=(0, 0), textcoords="offset points",
                    va="center", fontsize=7, color="#555555", annotation_clip=False)
    for xv, style, lab in ((0.0, "-", None), (TENTATIVE_FLOOR, ":", "moderate 0.40"),
                           (KAPPA_FLOOR, "--", "substantial 0.60")):
        ax.axvline(xv, color="#444444" if xv == 0 else "#999999", lw=0.8, ls=style)
        if lab:
            ax.text(xv, len(SME_CRITERIA) - 0.4, lab, rotation=90, fontsize=6.5,
                    va="top", ha="right", color="#777777")
    ax.set_yticks(y)
    ax.set_yticklabels(nice)
    ax.set_xlim(-0.6, 1.05)
    ax.set_xlabel("Quadratic-weighted $\\kappa$ (SME2 vs SME3)")
    ax.set_title("Inter-SME agreement (pairwise)")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color=SOLID, lw=1.5, label="defined, reliable CI"),
            Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor=DEGEN,
                   color="none", label="degenerate / undefined"),
        ],
        frameon=False, loc="upper right",
    )

    # Panel B: three-rater ordinal Krippendorff alpha (computable criteria).
    axb = axes[1]
    per = alpha["per_criterion"]
    for yi, crit in zip(y, SME_CRITERIA):
        rec = per.get(crit, {})
        a = rec.get("alpha_ordinal")
        boot = rec.get("bootstrap_ordinal", {})
        n_units = rec.get("n_units_all_three_scored")
        if a is None:
            axb.scatter([0.0], [yi], facecolors="none", edgecolors=DEGEN, s=34, zorder=3)
        else:
            if boot.get("ci_reliable") and boot.get("ci95_low") is not None:
                axb.plot([boot["ci95_low"], boot["ci95_high"]], [yi, yi], color="#6b46c1",
                         lw=1.5, zorder=2)
            axb.scatter([a], [yi], color="#6b46c1", s=30, zorder=3)
        axb.annotate(f"n={n_units}", (1.03, yi), textcoords="offset points", xytext=(0, 0),
                     va="center", fontsize=7, color="#555555", annotation_clip=False)
    axb.axvline(0.0, color="#444444", lw=0.8)
    axb.axvline(0.667, color="#999999", lw=0.8, ls="--")
    axb.text(0.667, len(SME_CRITERIA) - 0.4, "alpha floor 0.667", rotation=90, fontsize=6.5,
             va="top", ha="right", color="#777777")
    axb.set_yticks(y)
    axb.set_yticklabels([])
    axb.set_xlim(-0.6, 1.05)
    axb.set_xlabel("Three-rater ordinal Krippendorff $\\alpha$")
    axb.set_title("Three-rater agreement\n(all n=2-5, below the n>=20 floor)")

    fig.suptitle(
        "Layer 1 - inter-SME reliability (single-call accuracy branch, FINAL)",
        fontsize=10.5, y=1.0,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: SME vs assessor agreement
# ---------------------------------------------------------------------------
def figure_judge_human(judge: dict[tuple[str, str], dict[str, Any]]) -> Figure:
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    y = np.arange(len(SME_CRITERIA))[::-1]
    nice = [c.replace("_", " ") for c in SME_CRITERIA]
    off = 0.17

    def plot_series(comparison: str, color: str, dy: float) -> None:
        for yi, crit in zip(y, SME_CRITERIA):
            rec = judge.get((comparison, crit))
            if rec is None:
                continue
            k = rec["kappa"]
            degenerate = rec["degeneracy_class"] != "none" or k is None
            xk = 0.0 if k is None else k
            yy = yi + dy
            if (not degenerate) and rec["ci_reliable"] and rec["ci_low"] is not None:
                ax.plot([rec["ci_low"], rec["ci_high"]], [yy, yy], color=color, lw=1.4, zorder=2)
                ax.scatter([xk], [yy], color=color, s=26, zorder=3)
            else:
                ax.scatter([xk], [yy], facecolors="none", edgecolors=color, s=30, zorder=3)

    plot_series("judge_vs_sme2", SME2_COLOR, off)
    plot_series("judge_vs_sme3", SME3_COLOR, -off)
    for xv, style, lab in ((0.0, "-", None), (TENTATIVE_FLOOR, ":", "moderate 0.40"),
                           (KAPPA_FLOOR, "--", "substantial 0.60")):
        ax.axvline(xv, color="#444444" if xv == 0 else "#999999", lw=0.8, ls=style)
        if lab:
            ax.text(xv, len(SME_CRITERIA) - 0.4, lab, rotation=90, fontsize=6.5,
                    va="top", ha="right", color="#777777")
    ax.set_yticks(y)
    ax.set_yticklabels(nice)
    ax.set_xlim(-0.9, 1.05)
    ax.set_xlabel("Quadratic-weighted $\\kappa$ (GPT-6-Astra vs SME)")
    ax.set_title("Layer 2 - assessor vs human agreement\nNOT VALIDATED on any criterion (final)")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color=SME2_COLOR, lw=1.4, label="Astra vs SME2 (n<=60)"),
            Line2D([0], [0], marker="o", color=SME3_COLOR, lw=1.4, label="Astra vs SME3 (n<=53)"),
            Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor="#777777",
                   color="none", label="degenerate / undefined"),
        ],
        frameon=False, loc="lower right",
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Stats table (Markdown + LaTeX)
# ---------------------------------------------------------------------------
def _f(v: Any, d: int = 3) -> str:
    return "n/a" if v is None else (f"{v:.{d}f}" if isinstance(v, (float, int)) and not isinstance(v, bool) else str(v))


def _ci(lo: float | None, hi: float | None, d: int = 3) -> str:
    return "n/a" if lo is None or hi is None else f"[{lo:.{d}f}, {hi:.{d}f}]"


def build_table(
    pairwise: dict[tuple[str, str], dict[str, Any]],
    alpha: dict[str, Any],
    judge: dict[tuple[str, str], dict[str, Any]],
    validation: dict[str, Any],
) -> tuple[str, str]:
    md: list[str] = [
        "# Layer 1-2 reliability - stats table (single-call accuracy branch, FINAL)",
        "",
        "_Quadratic-weighted Cohen $\\kappa$ (pairwise) and three-rater ordinal "
        "Krippendorff $\\alpha$; 95% bootstrap CIs (10,000 replicates). Co-scored cells "
        "only; nothing imputed. Reference-standard floor: $\\kappa\\ge0.60$ with CI low "
        f"$\\ge0.40$ at $n\\ge{MIN_ITEMS}$._",
        "",
        "## 1. Inter-SME pairwise agreement (SME2 vs SME3 - the only non-trivial overlap)",
        "",
        "| Criterion | Type | n | $\\kappa$ | 95% CI | status |",
        "|---|---|---|---|---|---|",
    ]
    for crit in SME_CRITERIA:
        rec = pairwise.get(("sme2_vs_sme3", crit))
        if rec is None:
            continue
        etype = "scenario" if crit in SME_SCENARIO else "requirement"
        if rec["degeneracy_class"] != "none" or rec["kappa"] is None:
            status = f"degenerate ({rec['degeneracy_class']})"
        elif rec["supports_inference"]:
            status = "defined, powered"
        else:
            status = "defined, underpowered"
        md.append(
            f"| {crit.replace('_', ' ')} | {etype} | {rec['n']} | {_f(rec['kappa'])} "
            f"| {_ci(rec['ci_low'], rec['ci_high'])} | {status} |"
        )
    md += [
        "",
        "(SME1 pairs omitted here - n<=6 and mostly degenerate; see "
        "`pairwise_agreement.csv` for all three pairs.)",
        "",
        f"## 2. Three-rater ordinal Krippendorff alpha - {alpha['overall_verdict']}",
        "",
        "| Criterion | Type | n (all 3) | $\\alpha$ (ordinal) | 95% CI | verdict |",
        "|---|---|---|---|---|---|",
    ]
    per = alpha["per_criterion"]
    for crit in SME_CRITERIA:
        rec = per.get(crit, {})
        boot = rec.get("bootstrap_ordinal", {})
        etype = "scenario" if crit in SME_SCENARIO else "requirement"
        md.append(
            f"| {crit.replace('_', ' ')} | {etype} | {rec.get('n_units_all_three_scored')} "
            f"| {_f(rec.get('alpha_ordinal'))} | {_ci(boot.get('ci95_low'), boot.get('ci95_high'))} "
            f"| {rec.get('verdict')} |"
        )
    md += [
        "",
        f"_{alpha['overall_reason']}_",
        "",
        "## 3. Assessor (GPT-6-Astra) vs human - per criterion",
        "",
        "| Criterion | Astra vs SME2 $\\kappa$ (n) | Astra vs SME3 $\\kappa$ (n) | verdict |",
        "|---|---|---|---|",
    ]
    for crit in SME_CRITERIA:
        r2 = judge.get(("judge_vs_sme2", crit))
        r3 = judge.get(("judge_vs_sme3", crit))
        verdict = validation["per_criterion"].get(crit, {}).get("verdict", "")
        c2 = f"{_f(r2['kappa'])} ({r2['n']})" if r2 else "n/a"
        c3 = f"{_f(r3['kappa'])} ({r3['n']})" if r3 else "n/a"
        md.append(f"| {crit.replace('_', ' ')} | {c2} | {c3} | {verdict} |")
    validated = validation["criteria_on_which_the_assessor_is_validated"]
    md += [
        "",
        f"**Final verdict:** the GPT-6-Astra assessor is validated on "
        f"**{len(validated)} of {len(SME_CRITERIA)}** criteria "
        f"({'none' if not validated else ', '.join(validated)}). "
        "Human agreement never reaches the reference-standard floor, so no criterion "
        "qualifies the assessor as a human stand-in.",
        "",
    ]

    # LaTeX booktabs: compact combined reliability table.
    tex: list[str] = [
        "% Layer 1-2 reliability for the single-call SME accuracy branch.",
        "% Requires \\usepackage{booktabs}. Generated by paper/generate_reliability_figures.py.",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Human-rater reliability for the single-call accuracy criteria. "
        "Inter-SME quadratic-weighted $\\kappa$ (SME2 vs SME3, the only non-trivial overlap), "
        "three-rater ordinal Krippendorff $\\alpha$, and the assessor-vs-human $\\kappa$ "
        "(GPT-6-Astra vs SME2/SME3). No criterion reaches the reference-standard floor "
        "($\\kappa\\ge0.60$), so the assessor is not validated on any criterion.}",
        "\\label{tab:reliability}",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Criterion & Type & SME2--SME3 $\\kappa$ & 3-rater $\\alpha$ & Astra--SME3 $\\kappa$ \\\\",
        "\\midrule",
    ]
    for crit in SME_CRITERIA:
        p = pairwise.get(("sme2_vs_sme3", crit))
        a = per.get(crit, {})
        j = judge.get(("judge_vs_sme3", crit))
        etype = "scen." if crit in SME_SCENARIO else "req."
        pk = _f(p["kappa"]) if p and p["kappa"] is not None else "--"
        ak = _f(a.get("alpha_ordinal")) if a.get("alpha_ordinal") is not None else "--"
        jk = _f(j["kappa"]) if j and j["kappa"] is not None else "--"
        tex.append(f"{crit.replace('_', ' ')} & {etype} & {pk} & {ak} & {jk} \\\\")
    tex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    return "\n".join(md), "\n".join(tex)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairwise = load_pairwise()
    alpha = load_alpha()
    judge = load_judge()
    validation = load_judge_validation()

    configure_style()
    written: list[Path] = []
    written += save_figure(figure_interrater(pairwise, alpha), "reliability_fig01_interrater")
    written += save_figure(figure_judge_human(judge), "reliability_fig02_judge_human")

    md, tex = build_table(pairwise, alpha, judge, validation)
    (OUT_DIR / "reliability_stats_table.md").write_text(md, encoding="utf-8")
    (OUT_DIR / "reliability_stats_table.tex").write_text(tex, encoding="utf-8")

    def out(text: str) -> None:
        print(text.encode("ascii", "backslashreplace").decode())

    for p in written:
        out(f"wrote {p.relative_to(ROOT)}")
    out(f"wrote {(OUT_DIR / 'reliability_stats_table.md').relative_to(ROOT)}")
    out(f"wrote {(OUT_DIR / 'reliability_stats_table.tex').relative_to(ROOT)}")
    out(f"assessor validated on {len(validation['criteria_on_which_the_assessor_is_validated'])} criteria")


if __name__ == "__main__":
    main()
