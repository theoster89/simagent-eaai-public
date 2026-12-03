#!/usr/bin/env python3
"""Stats table + figures for the assessor-based accuracy comparison.

Reads the frozen ``assessor_accuracy_comparison.json`` produced by
``Output Files/.../sme_real/analysis/accuracy_reporting.py`` (Step 3: assessor
accuracy, single-call vs agentic end-to-end) and renders:

  * a publication stats table (Markdown + LaTeX booktabs), and
  * two figures (trial-level accuracy + fabricated-standard rate; per-criterion
    means and a difference forest plot) with 95% CI error bars.

Offline and fail-closed: reads only the one JSON source, makes no API/model call,
and writes nothing back to primary data. Figure style matches
``generate_gripper_cross_product_figures.py`` (DejaVu Sans, SVG/PDF/PNG,
PNG @ 300 dpi). CIs are those already in the JSON (bootstrap for means/diffs,
Wilson for proportions); nothing is recomputed here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "data/repeatability/singlecall_assessment/reports/accuracy_comparison/"
    "assessor_accuracy_comparison.json"
)
OUT_DIR = ROOT / "figures" / "accuracy_comparison"
FORMATS = ("svg", "pdf", "png")

SC_KEY = "singlecall"
WF_KEY = "wf:gpt-5.6-sol_xhigh"
SC_LABEL = "Single-call"
WF_LABEL = "Agentic (sol, xhigh)"
SC_COLOR = "#2b6cb0"
WF_COLOR = "#dd6b20"

SCENARIO_CRITERIA = ("plausibility", "product_specificity", "non_hallucination", "lifecycle_clarity")
# Retained requirement criteria define the accuracy score; the two RAG-confounded
# criteria are shown greyed and labelled "(excl.)" but are not part of the score.
REQUIREMENT_CRITERIA = (
    "technical_validity",
    "relevance_to_parent_scenario",
    "category_correctness",
    "failure_mode_plausibility",
    "priority_sanity",
    "simulatability",
)
EXCLUDED_RAG_CRITERIA = ("grounding_consistency", "applicable_standards_appropriateness")
EXCLUDED_COLOR = "#b0b0b0"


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


def _yerr(mean: float, lo: float | None, hi: float | None) -> tuple[float, float]:
    if lo is None or hi is None:
        return (0.0, 0.0)
    return (max(0.0, mean - lo), max(0.0, hi - mean))


# ---------------------------------------------------------------------------
# Figure 1: trial-level accuracy + fabricated-standard rate
# ---------------------------------------------------------------------------
def figure_trial_level(data: dict[str, Any]) -> Figure:
    arms = data["arms"]
    tc = data["contrasts"]["trial_level"]
    metrics = ("overall", "scenario", "requirement")
    labels = ("Overall", "Scenario", "Requirement")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [2.1, 1.0]})

    # Panel A: trial-level accuracy grouped bars with CI error bars.
    ax = axes[0]
    x = np.arange(len(metrics))
    w = 0.38
    sc_means, sc_err_lo, sc_err_hi, wf_means, wf_err_lo, wf_err_hi = ([] for _ in range(6))
    for m in metrics:
        sc = arms[SC_KEY]["trial_level_accuracy"][m]
        wf = arms[WF_KEY]["trial_level_accuracy"][m]
        sc_means.append(sc["mean"])
        wf_means.append(wf["mean"])
        lo, hi = _yerr(sc["mean"], sc["ci95"]["low"], sc["ci95"]["high"])
        sc_err_lo.append(lo)
        sc_err_hi.append(hi)
        lo, hi = _yerr(wf["mean"], wf["ci95"]["low"], wf["ci95"]["high"])
        wf_err_lo.append(lo)
        wf_err_hi.append(hi)

    ax.bar(
        x - w / 2, sc_means, w, yerr=[sc_err_lo, sc_err_hi], capsize=3,
        color=SC_COLOR, label=SC_LABEL, error_kw={"elinewidth": 1.0},
    )
    ax.bar(
        x + w / 2, wf_means, w, yerr=[wf_err_lo, wf_err_hi], capsize=3,
        color=WF_COLOR, label=WF_LABEL, error_kw={"elinewidth": 1.0},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Assessor accuracy (0-1)")
    ax.set_ylim(0.84, 0.985)
    ax.set_title("Trial-level accuracy, retained criteria\n(50 trials/arm, paired)")
    # Significance annotation for the paired difference.
    for xi, m in zip(x, metrics):
        p = tc[m]["wilcoxon_signed_rank"].get("p_value")
        diff = tc[m]["mean_paired_diff"]
        if p is None:
            continue
        star = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else "ns"))
        top = max(sc_means[list(metrics).index(m)], wf_means[list(metrics).index(m)])
        ax.text(
            xi, top + 0.018, f"{diff:+.3f}\n{star}", ha="center", va="bottom", fontsize=7.5,
        )

    # Panel B: fabricated-standard rate with Wilson CI.
    axb = axes[1]
    fab_sc = arms[SC_KEY]["fabricated_standard_rate"]
    fab_wf = arms[WF_KEY]["fabricated_standard_rate"]
    rates = [fab_sc["rate"], fab_wf["rate"]]
    errs = [
        _yerr(fab_sc["rate"], fab_sc["wilson_ci95"]["low"], fab_sc["wilson_ci95"]["high"]),
        _yerr(fab_wf["rate"], fab_wf["wilson_ci95"]["low"], fab_wf["wilson_ci95"]["high"]),
    ]
    axb.bar(
        [0, 1], rates,
        yerr=[[e[0] for e in errs], [e[1] for e in errs]], capsize=3,
        color=[SC_COLOR, WF_COLOR], error_kw={"elinewidth": 1.0},
    )
    axb.set_xticks([0, 1])
    axb.set_xticklabels([SC_LABEL, WF_LABEL], rotation=12, ha="right")
    axb.set_ylabel("Fabricated-standard rate")
    axb.set_ylim(0, 1.0)
    axb.set_title("Fabricated standards (RAG diagnostic;\nexcluded from accuracy score)")
    for xi, r in zip([0, 1], rates):
        axb.annotate(f"{r:.3f}", (xi, r), xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.5)
    # Arm legend placed here (Panel A is full of tall bars); whitespace above the
    # tiny single-call fabricated bar keeps it clear.
    axb.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=SC_COLOR),
                 plt.Rectangle((0, 0), 1, 1, color=WF_COLOR)],
        labels=[SC_LABEL, WF_LABEL], frameon=False, loc="upper left", fontsize=7.5,
    )

    fig.suptitle(
        "Assessor-based accuracy: single-call vs agentic end-to-end (GPT-6-Astra)",
        fontsize=10.5, y=1.02,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: per-criterion means + difference forest plot
# ---------------------------------------------------------------------------
def figure_per_criterion(data: dict[str, Any]) -> Figure:
    arms = data["arms"]
    contrasts = data["contrasts"]["per_criterion"]
    # Retained requirement criteria, then excluded (RAG-confounded), then scenario.
    criteria = list(REQUIREMENT_CRITERIA) + list(EXCLUDED_RAG_CRITERIA) + list(SCENARIO_CRITERIA)
    excluded = set(EXCLUDED_RAG_CRITERIA)
    nice = [c.replace("_", " ") + (" (excl.)" if c in excluded else "") for c in criteria]
    y = np.arange(len(criteria))[::-1]  # top-to-bottom in listed order

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.4), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: per-criterion means (0-2), horizontal grouped bars with CI.
    ax = axes[0]
    h = 0.38
    for yi, crit in zip(y, criteria):
        is_excl = crit in excluded
        sc = arms[SC_KEY]["per_criterion"][crit]
        wf = arms[WF_KEY]["per_criterion"][crit]
        sc_lo, sc_hi = _yerr(sc["mean_0_2"], sc["mean_ci95"]["low"], sc["mean_ci95"]["high"])
        wf_lo, wf_hi = _yerr(wf["mean_0_2"], wf["mean_ci95"]["low"], wf["mean_ci95"]["high"])
        if is_excl:
            ax.axhspan(yi - 0.5, yi + 0.5, color="#f3f3f3", zorder=0)
        alpha = 0.45 if is_excl else 1.0
        ax.barh(yi + h / 2, sc["mean_0_2"], h, xerr=[[sc_lo], [sc_hi]], capsize=2,
                color=SC_COLOR, alpha=alpha, error_kw={"elinewidth": 0.9})
        ax.barh(yi - h / 2, wf["mean_0_2"], h, xerr=[[wf_lo], [wf_hi]], capsize=2,
                color=WF_COLOR, alpha=alpha, error_kw={"elinewidth": 0.9})
    ax.set_yticks(y)
    ax.set_yticklabels(nice)
    ax.set_xlim(0, 2.1)
    ax.set_xlabel("Mean assessor score (0-2)")
    ax.set_title("Per-criterion mean score")
    ax.axvline(2.0, color="#999999", lw=0.7, ls=":")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=SC_COLOR),
        plt.Rectangle((0, 0), 1, 1, color=WF_COLOR),
        plt.Rectangle((0, 0), 1, 1, color="#f3f3f3"),
    ]
    ax.legend(handles, [SC_LABEL, WF_LABEL, "excluded (RAG-confounded)"],
              frameon=False, loc="lower left", fontsize=7.5)

    # Panel B: difference (SC - agentic) forest plot with 95% CI.
    axf = axes[1]
    for yi, crit in zip(y, criteria):
        is_excl = crit in excluded
        c = contrasts[crit]
        diff = c["mean_diff"]
        lo = c["diff_ci95"]["low"]
        hi = c["diff_ci95"]["high"]
        cex = c["ci_excludes_zero"]
        if is_excl:
            axf.axhspan(yi - 0.5, yi + 0.5, color="#f3f3f3", zorder=0)
            color = EXCLUDED_COLOR
        else:
            color = "#2f855a" if (cex and diff > 0) else ("#c53030" if cex else "#718096")
        if lo is not None and hi is not None:
            axf.plot([lo, hi], [yi, yi], color=color, lw=1.4, zorder=2)
        axf.scatter([diff], [yi], color=color, s=22, zorder=3)
    axf.axvline(0.0, color="#333333", lw=0.9)
    axf.set_yticks(y)
    axf.set_yticklabels([])
    axf.set_xlabel("Difference in mean score (single-call - agentic)")
    axf.set_title("Contrast (95% CI)\ngreen: SC higher, red: agentic higher, grey: excluded")

    fig.suptitle(
        "Per-criterion assessor accuracy and contrasts (0-2 scale); "
        "RAG-confounded criteria excluded from the score",
        fontsize=10.0, y=1.01,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Stats table (Markdown + LaTeX)
# ---------------------------------------------------------------------------
def _f(v: Any, d: int = 3) -> str:
    return "n/a" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def _ci(c: dict[str, Any], d: int = 3) -> str:
    lo, hi = c.get("low"), c.get("high")
    return "n/a" if lo is None or hi is None else f"[{lo:.{d}f}, {hi:.{d}f}]"


def _pstr(p: float | None) -> str:
    if p is None:
        return "n/a"
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def build_table(data: dict[str, Any]) -> tuple[str, str]:
    arms = data["arms"]
    tc = data["contrasts"]["trial_level"]
    pc = data["contrasts"]["per_criterion"]
    fab = data["contrasts"]["fabricated_standard"]

    cp = data["criteria_policy"]
    md: list[str] = [
        "# Assessor-based accuracy - stats table",
        "",
        f"_Status: {data['status']}. Assessor: {data['assessor']}. "
        f"CIs: bootstrap (means/diffs, {data['ci_convention']['n_resamples']:,} resamples) "
        "and Wilson (proportions). Paired = per trial P005-P054._",
        "",
        f"_Score uses {len(cp['requirement_criteria_in_score'])} retained requirement + "
        f"{len(cp['scenario_criteria'])} scenario criteria. Excluded (RAG-confounded, not in "
        f"score): `{', '.join(cp['excluded_rag_confounded'])}`._",
        "",
        "## Trial-level accuracy (0-1, retained criteria)",
        "",
        "| Metric | Single-call (95% CI) | Agentic (95% CI) | Paired diff (SC-agentic) | 95% CI | Wilcoxon p |",
        "|---|---|---|---|---|---|",
    ]
    for m, name in (("overall", "Overall"), ("scenario", "Scenario"), ("requirement", "Requirement")):
        sc = arms[SC_KEY]["trial_level_accuracy"][m]
        wf = arms[WF_KEY]["trial_level_accuracy"][m]
        row = tc[m]
        md.append(
            f"| {name} | {_f(sc['mean'])} {_ci(sc['ci95'])} | {_f(wf['mean'])} {_ci(wf['ci95'])} "
            f"| {_f(row['mean_paired_diff'])} | {_ci(row['paired_diff_ci95'])} "
            f"| {_pstr(row['wilcoxon_signed_rank'].get('p_value'))} |"
        )
    md += [
        "",
        "## Per-criterion mean score (0-2, entity-level)",
        "",
        "| Criterion | Type | In score | Single-call (95% CI) | Agentic (95% CI) | Diff | 95% CI | CI excl. 0 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for crit in list(REQUIREMENT_CRITERIA) + list(EXCLUDED_RAG_CRITERIA) + list(SCENARIO_CRITERIA):
        sc = arms[SC_KEY]["per_criterion"][crit]
        wf = arms[WF_KEY]["per_criterion"][crit]
        c = pc[crit]
        tag = "yes" if c.get("retained", True) else "**excl.**"
        md.append(
            f"| {crit.replace('_', ' ')} | {c['entity_type']} | {tag} "
            f"| {_f(sc['mean_0_2'])} {_ci(sc['mean_ci95'])} | {_f(wf['mean_0_2'])} {_ci(wf['mean_ci95'])} "
            f"| {_f(c['mean_diff'])} | {_ci(c['diff_ci95'])} | {'yes' if c['ci_excludes_zero'] else 'no'} |"
        )
    md += [
        "",
        "## RAG-confounded diagnostic: fabricated-standard rate (NOT in score)",
        "",
        f"- Single-call: {_f(fab['singlecall_rate'])} (Wilson {_ci(fab['singlecall_wilson_ci95'])})",
        f"- Agentic: {_f(fab['agentic_rate'])} (Wilson {_ci(fab['agentic_wilson_ci95'])})",
        f"- Difference: {_f(fab['mean_diff'])} (95% CI {_ci(fab['diff_ci95'])})",
        "",
        f"_Caveat: {data['assessor_trust_caveat']}_",
        "",
    ]

    # LaTeX booktabs (trial-level + per-criterion).
    def tex_ci(c: dict[str, Any]) -> str:
        lo, hi = c.get("low"), c.get("high")
        return "--" if lo is None or hi is None else f"[{lo:.3f}, {hi:.3f}]"

    tex: list[str] = [
        "% Assessor-based accuracy: single-call vs agentic end-to-end (GPT-6-Astra).",
        "% Requires \\usepackage{booktabs}. Generated by paper/generate_accuracy_comparison_figures.py.",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Assessor-based accuracy (GPT-6-Astra) for the single-call baseline versus "
        "the agentic end-to-end workflow, scored over the six retained requirement criteria "
        "plus four scenario criteria (the RAG-confounded \\texttt{grounding\\_consistency} and "
        "\\texttt{applicable\\_standards\\_appropriateness} are excluded). Means with 95\\% "
        "bootstrap CIs; paired per-trial difference with Wilcoxon signed-rank $p$. "
        "$n=50$ trials/arm.}",
        "\\label{tab:assessor-accuracy}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Metric & Single-call & Agentic & Diff (SC$-$ag.) & 95\\% CI & Wilcoxon $p$ \\\\",
        "\\midrule",
    ]
    for m, name in (("overall", "Overall"), ("scenario", "Scenario"), ("requirement", "Requirement")):
        sc = arms[SC_KEY]["trial_level_accuracy"][m]
        wf = arms[WF_KEY]["trial_level_accuracy"][m]
        row = tc[m]
        tex.append(
            f"{name} & {_f(sc['mean'])} & {_f(wf['mean'])} & {_f(row['mean_paired_diff'])} & "
            f"{tex_ci(row['paired_diff_ci95'])} & {_pstr(row['wilcoxon_signed_rank'].get('p_value'))} \\\\"
        )
    tex += [
        "\\midrule",
        "\\multicolumn{6}{l}{\\textit{Fabricated-standard rate (lower better):} "
        f"single-call {_f(fab['singlecall_rate'])}, agentic {_f(fab['agentic_rate'])}, "
        f"diff {_f(fab['mean_diff'])}.}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    return "\n".join(md), "\n".join(tex)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with SOURCE.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    configure_style()
    written: list[Path] = []
    written += save_figure(figure_trial_level(data), "accuracy_fig01_trial_level")
    written += save_figure(figure_per_criterion(data), "accuracy_fig02_per_criterion")

    md, tex = build_table(data)
    (OUT_DIR / "accuracy_stats_table.md").write_text(md, encoding="utf-8")
    (OUT_DIR / "accuracy_stats_table.tex").write_text(tex, encoding="utf-8")

    def out(text: str) -> None:
        print(text.encode("ascii", "backslashreplace").decode())

    for p in written:
        out(f"wrote {p.relative_to(ROOT)}")
    out(f"wrote {(OUT_DIR / 'accuracy_stats_table.md').relative_to(ROOT)}")
    out(f"wrote {(OUT_DIR / 'accuracy_stats_table.tex').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
