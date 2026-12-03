#!/usr/bin/env python3
"""Figures for the 2x2 + C2 architecture-ablation assessor accuracy.

Reads the frozen ``ablation_accuracy_results.json`` produced by
``experiments/juicer_repeatability/architecture_ablation/accuracy_report.py`` and
renders:

  * fig01 - per-arm requirement accuracy (A/B/C/D/C2) with 95% CIs, plus the
    paired 2x2 factorial effects on requirement accuracy (iteration/RAG/
    interaction) with 95% CIs; and
  * fig02 - the RAG-confounded diagnostics across arms (fabricated-standard rate
    and the two excluded criteria), which are reported but NOT in the score.

Offline and fail-closed: reads only the one JSON source, makes no API/model call,
and writes nothing back to primary data. Style matches
``generate_accuracy_comparison_figures.py`` (DejaVu Sans, SVG/PDF/PNG, PNG @ 300
dpi). CIs are those already in the JSON. The assessor is NOT human-validated
(Layers 1-2); every number here is assessor-internal.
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
    / "data/repeatability/architecture_ablation_accuracy/reports/"
    "ablation_accuracy_results.json"
)
OUT_DIR = ROOT / "figures" / "ablation_accuracy"
FORMATS = ("svg", "pdf", "png")

ARMS = ("loop_rag", "loop_norag", "single_rag", "single_norag", "c2")
ARM_LABELS = {
    "loop_rag": "Loop+RAG\n(A)",
    "loop_norag": "Loop+NoRAG\n(B)",
    "single_rag": "Single+RAG\n(C)",
    "single_norag": "Single+NoRAG\n(D)",
    "c2": "C2\nno-loop-edge",
}
ARM_COLORS = {
    "loop_rag": "#dd6b20",
    "loop_norag": "#2b6cb0",
    "single_rag": "#38a169",
    "single_norag": "#805ad5",
    "c2": "#d69e2e",
}
EXCLUDED_RAG_CRITERIA = ("grounding_consistency", "applicable_standards_appropriateness")


def configure_style() -> None:
    plt.rcParams.update({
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
    })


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


def _ci_pair(ci: Any) -> tuple[float | None, float | None]:
    if isinstance(ci, dict):
        return ci.get("low"), ci.get("high")
    return (ci[0], ci[1]) if ci else (None, None)


# ---------------------------------------------------------------------------
# Figure 1: per-arm requirement accuracy + factorial effects
# ---------------------------------------------------------------------------
def figure_accuracy_and_factorial(data: dict[str, Any]) -> Figure:
    arms = data["arms"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), gridspec_kw={"width_ratios": [1.5, 1.0]})

    # Panel A: per-arm requirement accuracy with 95% CI.
    ax = axes[0]
    means, los, his, colors = [], [], [], []
    for a in ARMS:
        tl = arms[a]["trial_level_accuracy"]["requirement"]
        means.append(tl["mean"])
        lo, hi = _yerr(tl["mean"], tl["ci95"]["low"], tl["ci95"]["high"])
        los.append(lo)
        his.append(hi)
        colors.append(ARM_COLORS[a])
    x = np.arange(len(ARMS))
    ax.bar(x, means, 0.62, yerr=[los, his], capsize=3, color=colors, error_kw={"elinewidth": 1.0})
    ax.set_xticks(x)
    ax.set_xticklabels([ARM_LABELS[a] for a in ARMS])
    ax.set_ylabel("Requirement accuracy (0-1)")
    lo_lim = min(means) - max(his) - 0.02
    ax.set_ylim(max(0.0, lo_lim), 1.002)
    ax.set_title("Requirement accuracy by arm\n(retained criteria, 50 trials/arm)")
    for xi, m in zip(x, means):
        ax.annotate(f"{m:.3f}", (xi, m), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5)

    # Panel B: factorial effects (iteration/RAG/interaction) on requirement accuracy.
    axf = axes[1]
    fac = data["factorial"]["requirement_accuracy"]
    effects = ("iteration_main_effect", "rag_main_effect", "interaction")
    nice = ("Iteration\n(Loop - Single)", "RAG\n(RAG - NoRAG)", "Interaction")
    y = np.arange(len(effects))[::-1]
    for yi, name in zip(y, effects):
        e = fac[name]
        lo, hi = _ci_pair(e["ci95"])
        est = e["estimate"]
        color = "#2f855a" if (e["ci_excludes_zero"] and est > 0) else (
            "#c53030" if e["ci_excludes_zero"] else "#718096")
        if lo is not None and hi is not None:
            axf.plot([lo, hi], [yi, yi], color=color, lw=1.6, zorder=2)
        axf.scatter([est], [yi], color=color, s=30, zorder=3)
        axf.annotate(f"{est:+.3f}", (est, yi), xytext=(0, 6), textcoords="offset points",
                     ha="center", fontsize=7.5, color=color)
    axf.axvline(0.0, color="#333333", lw=0.9)
    axf.set_yticks(y)
    axf.set_yticklabels(nice)
    axf.set_xlabel("Effect on requirement accuracy (0-1)")
    axf.set_title("Paired 2x2 factorial effects\n(95% CI; green/red = CI excludes 0)")

    fig.suptitle(
        "Architecture-ablation assessor accuracy (GPT-6-Astra, effort=max) - ASSESSOR-INTERNAL",
        fontsize=10.5, y=1.03,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: RAG-confounded diagnostics across arms (NOT in the score)
# ---------------------------------------------------------------------------
def figure_rag_diagnostics(data: dict[str, Any]) -> Figure:
    arms = data["arms"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))

    # Panel A: fabricated-standard rate per arm (Wilson CI).
    ax = axes[0]
    rates, los, his, colors = [], [], [], []
    for a in ARMS:
        fab = arms[a]["fabricated_standard_rate"]
        rates.append(fab["rate"])
        lo, hi = _yerr(fab["rate"], fab["wilson_ci95"]["low"], fab["wilson_ci95"]["high"])
        los.append(lo)
        his.append(hi)
        colors.append(ARM_COLORS[a])
    x = np.arange(len(ARMS))
    ax.bar(x, rates, 0.62, yerr=[los, his], capsize=3, color=colors, error_kw={"elinewidth": 1.0})
    ax.set_xticks(x)
    ax.set_xticklabels([ARM_LABELS[a] for a in ARMS])
    ax.set_ylabel("Fabricated-standard rate")
    ax.set_ylim(0, 1.0)
    ax.set_title("Fabricated standards (RAG diagnostic)\nexcluded from the accuracy score")
    for xi, r in zip(x, rates):
        ax.annotate(f"{r:.3f}", (xi, r), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5)

    # Panel B: the two excluded criteria means (0-2) per arm, grouped.
    axb = axes[1]
    w = 0.4
    for j, crit in enumerate(EXCLUDED_RAG_CRITERIA):
        means, los2, his2 = [], [], []
        for a in ARMS:
            blk = arms[a]["per_criterion"][crit]
            means.append(blk["mean_0_2"])
            lo, hi = _yerr(blk["mean_0_2"], blk["mean_ci95"]["low"], blk["mean_ci95"]["high"])
            los2.append(lo)
            his2.append(hi)
        offset = (j - 0.5) * w
        axb.bar(x + offset, means, w, yerr=[los2, his2], capsize=2,
                label=crit.replace("_", " "), error_kw={"elinewidth": 0.9})
    axb.set_xticks(x)
    axb.set_xticklabels([ARM_LABELS[a] for a in ARMS])
    axb.set_ylabel("Mean assessor score (0-2)")
    axb.set_ylim(0, 2.1)
    axb.set_title("Excluded RAG-confounded criteria\n(reported, not scored)")
    axb.legend(frameon=False, loc="upper right", fontsize=7.5)

    fig.suptitle(
        "RAG-confounded diagnostics by arm - reported for transparency, excluded from the score",
        fontsize=10.0, y=1.02,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Publication stats tables (Markdown + LaTeX booktabs). Mirrors
# ``generate_accuracy_comparison_figures.py:build_table`` (single-call parity):
# same title/status/score-uses preamble, sectioned Markdown, and booktabs LaTeX
# with caption + label. Content is adapted to the 5-arm + factorial design.
# ---------------------------------------------------------------------------
EFFECTS = ("iteration_main_effect", "rag_main_effect", "interaction")
EFFECT_LABELS = {
    "iteration_main_effect": "Iteration (Loop - Single)",
    "rag_main_effect": "RAG (RAG - NoRAG)",
    "interaction": "Interaction (A-B)-(C-D)",
}
CELL_ARMS = ("loop_rag", "loop_norag", "single_rag", "single_norag")


def _f(v: Any, d: int = 3) -> str:
    return "n/a" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def _ci(ci: Any, d: int = 3) -> str:
    lo, hi = _ci_pair(ci)
    return "n/a" if lo is None or hi is None else f"[{lo:.{d}f}, {hi:.{d}f}]"


def _pstr(p: float | None) -> str:
    if p is None:
        return "n/a"
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def _flat(label: str) -> str:
    return label.replace("\n", " ")


def build_table(data: dict[str, Any]) -> tuple[str, str]:
    arms = data["arms"]
    fac = data["factorial"]["requirement_accuracy"]
    c2 = data["c2_contrasts"]["requirement"]
    cp = data["criteria_policy"]
    caveat = data["assessor_trust_caveat"]

    md: list[str] = [
        "# Assessor-based accuracy (2x2 + C2 ablation) - stats table",
        "",
        f"_Status: {data['status']}. Assessor: {data['assessor']}. "
        "CIs: bootstrap (per-arm means, 10,000 resamples), block bootstrap + paired sign-flip "
        "(factorial / C2), Wilson (proportions). n=50 trials/arm, P005-P054._",
        "",
        f"_Score uses {len(cp['requirement_criteria_in_score'])} retained requirement + "
        f"{len(cp['scenario_criteria'])} scenario criteria. Excluded (RAG-confounded, not in "
        f"score): `{', '.join(cp['excluded_rag_confounded'])}`._",
        "",
        "## Per-arm accuracy (0-1, retained criteria)",
        "",
        "| Arm | Requirement acc (95% CI) | Scenario acc | Overall acc |",
        "|---|---|---|---|",
    ]
    for a in ARMS:
        tl = arms[a]["trial_level_accuracy"]
        md.append(
            f"| {_flat(ARM_LABELS[a])} | {_f(tl['requirement']['mean'])} {_ci(tl['requirement']['ci95'])} "
            f"| {_f(tl['scenario']['mean'])} | {_f(tl['overall']['mean'])} |"
        )
    md += [
        "",
        "## Paired 2x2 factorial on requirement accuracy (0-1)",
        "",
        "| Effect | Estimate | 95% CI | p (sign-flip) | CI excl. 0 |",
        "|---|---|---|---|---|",
    ]
    for name in EFFECTS:
        e = fac[name]
        md.append(
            f"| {EFFECT_LABELS[name]} | {_f(e['estimate'])} | {_ci(e['ci95'])} "
            f"| {_pstr(e['p_value_sign_flip'])} | {'yes' if e['ci_excludes_zero'] else 'no'} |"
        )
    md += [
        "",
        "## C2 (no-loop-edge) vs each cell (requirement accuracy)",
        "",
        "Positive = C2 higher.",
        "",
        "| Comparator | Diff (C2 - cell) | 95% CI | p (sign-flip) | CI excl. 0 |",
        "|---|---|---|---|---|",
    ]
    for comp in CELL_ARMS:
        r = c2[comp]
        md.append(
            f"| {_flat(ARM_LABELS[comp])} | {_f(r['mean_diff'])} | {_ci(r['ci95'])} "
            f"| {_pstr(r['p_value_sign_flip'])} | {'yes' if r['ci_excludes_zero'] else 'no'} |"
        )
    md += [
        "",
        "## RAG-confounded diagnostic: fabricated-standard rate (NOT in score)",
        "",
    ]
    for a in ARMS:
        fab = arms[a]["fabricated_standard_rate"]
        md.append(
            f"- {_flat(ARM_LABELS[a])}: {_f(fab['rate'])} (Wilson {_ci(fab['wilson_ci95'])}, n={fab['n']})"
        )
    md += ["", f"_Caveat: {caveat}_", ""]

    # LaTeX booktabs: a per-arm table + a factorial table. Lines with literal LaTeX
    # braces are plain (non-f) strings so the braces are never parsed as replacement
    # fields; only brace-free data rows use f-strings.
    def texci(ci: Any) -> str:
        lo, hi = _ci_pair(ci)
        return "--" if lo is None or hi is None else f"[{lo:.3f}, {hi:.3f}]"

    arm_rows = []
    for a in ARMS:
        tl = arms[a]["trial_level_accuracy"]
        label = _flat(ARM_LABELS[a]).replace("&", "\\&")
        arm_rows.append(
            f"{label} & {tl['requirement']['mean']:.3f} & {texci(tl['requirement']['ci95'])} "
            f"& {tl['overall']['mean']:.3f} \\\\"
        )
    fab_bits = ", ".join(
        ARM_LABELS[a].split("\n")[0] + " " + _f(arms[a]["fabricated_standard_rate"]["rate"])
        for a in ARMS
    )
    fac_rows = []
    for name in EFFECTS:
        e = fac[name]
        excl = "yes" if e["ci_excludes_zero"] else "no"
        fac_rows.append(
            f"{EFFECT_LABELS[name].replace('-', '$-$')} & {e['estimate']:+.3f} & "
            f"{texci(e['ci95'])} & {_pstr(e['p_value_sign_flip'])} & {excl} \\\\"
        )

    tex: list[str] = [
        "% Assessor-based accuracy (GPT-6-Astra, effort=max): 2x2 + C2 architecture ablation.",
        "% Requires \\usepackage{booktabs}. Generated by paper/generate_ablation_accuracy_figures.py.",
        "% ASSESSOR-INTERNAL: the assessor is not human-validated on any criterion (Layers 1-2).",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Assessor-based accuracy (GPT-6-Astra, effort=max) for the 2x2 + C2 "
        "architecture ablation, scored over the six retained requirement criteria plus four "
        "scenario criteria (the RAG-confounded \\texttt{grounding\\_consistency} and "
        "\\texttt{applicable\\_standards\\_appropriateness} are excluded). Per-arm means with "
        "95\\% bootstrap CIs; $n=50$ trials/arm. ASSESSOR-INTERNAL: the assessor is not "
        "human-validated on any criterion.}",
        "\\label{tab:ablation-assessor-accuracy}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Arm & Requirement acc. & 95\\% CI & Overall acc. \\\\",
        "\\midrule",
        *arm_rows,
        "\\midrule",
        "\\multicolumn{4}{l}{\\textit{Fabricated-standard rate (RAG diagnostic, excluded):} "
        + fab_bits + ".} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Paired 2$\\times$2 factorial effects on assessor requirement accuracy "
        "(0--1) for the architecture ablation. Iteration main effect = "
        "mean(Loop)$-$mean(Single); RAG main effect = mean(RAG)$-$mean(NoRAG); interaction = "
        "(A$-$B)$-$(C$-$D). 95\\% clustered bootstrap CIs over perturbation blocks; two-sided "
        "paired sign-flip $p$; $n=50$ paired trials. ASSESSOR-INTERNAL.}",
        "\\label{tab:ablation-factorial}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Effect & Estimate & 95\\% CI & $p$ (sign-flip) & CI excl.\\ 0 \\\\",
        "\\midrule",
        *fac_rows,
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
    written += save_figure(figure_accuracy_and_factorial(data), "ablation_accuracy_fig01_arms_factorial")
    written += save_figure(figure_rag_diagnostics(data), "ablation_accuracy_fig02_rag_diagnostics")

    md, tex = build_table(data)
    md_path = OUT_DIR / "ablation_accuracy_stats_table.md"
    tex_path = OUT_DIR / "ablation_accuracy_stats_table.tex"
    md_path.write_text(md, encoding="utf-8")
    tex_path.write_text(tex, encoding="utf-8")

    def out(text: str) -> None:
        print(text.encode("ascii", "backslashreplace").decode())

    for p in written:
        out(f"wrote {p.relative_to(ROOT)}")
    out(f"wrote {md_path.relative_to(ROOT)}")
    out(f"wrote {tex_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
