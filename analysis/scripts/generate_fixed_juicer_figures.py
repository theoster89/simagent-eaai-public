#!/usr/bin/env python3
"""Generate the fixed JUICER publication figures from verified reports only.

This exporter is deliberately offline: it reads existing JSON reports and writes
SVG, PDF, and 300-dpi PNG files plus machine- and human-readable manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "figures" / "fixed_juicer"

SOURCE_PATHS = {
    "scenario_statistics": Path(
        "data/repeatability/juicer_repeatability_v2/reports/"
        "scenario_confirmatory_statistics.json"
    ),
    "requirements_e2e_statistics": Path(
        "data/repeatability/juicer_repeatability_v2/reports/"
        "requirements-end-to-end_confirmatory_statistics.json"
    ),
    "requirements_isolated_statistics": Path(
        "data/repeatability/juicer_repeatability_v2/reports/"
        "requirements-isolated_confirmatory_statistics.json"
    ),
    "coverage_summary": Path(
        "data/repeatability/singlecall_assessment/reports/"
        "coverage_metrics_summary.json"
    ),
    "bipartite_coverage": Path(
        "data/repeatability/singlecall_assessment/reports/"
        "bipartite_coverage.json"
    ),
    "cross_product_bipartite_coverage": Path(
        "data/repeatability/cross_product_analysis/"
        "bipartite_coverage_comparison.json"
    ),
    "clustering_sensitivity": Path(
        "data/repeatability/singlecall_assessment/reports/"
        "clustering_sensitivity.json"
    ),
    "variability": Path(
        "data/repeatability/singlecall_assessment/reports/variability.json"
    ),
    "requirement_calibration": Path(
        "data/repeatability/juicer_repeatability_v1/"
        "requirement_threshold_calibration.json"
    ),
}

ARMS = [
    "gpt-4o_t0",
    "gpt-5.5_xhigh",
    "gpt-5.6-sol_xhigh",
    "singlecall",
]
WORKFLOW_ARMS = ARMS[:3]
ARM_LABELS = {
    "gpt-4o_t0": "GPT-4o\n(workflow)",
    "gpt-5.5_xhigh": "GPT-5.5\n(workflow)",
    "gpt-5.6-sol_xhigh": "GPT-5.6 Sol\n(workflow)",
    "singlecall": "GPT-5.6 Sol\n(single call)",
}
COLORS = {
    "gpt-4o_t0": "#0072B2",
    "gpt-5.5_xhigh": "#E69F00",
    "gpt-5.6-sol_xhigh": "#009E73",
    "singlecall": "#CC79A7",
}
MARKERS = {
    "gpt-4o_t0": "o",
    "gpt-5.5_xhigh": "s",
    "gpt-5.6-sol_xhigh": "^",
    "singlecall": "D",
}
HATCHES = {
    "gpt-4o_t0": "",
    "gpt-5.5_xhigh": "///",
    "gpt-5.6-sol_xhigh": "\\\\\\",
    "singlecall": "xx",
}
FORMATS = ("svg", "pdf", "png")
EXPECTED_PRIMARY_COUNTS = {
    "gpt-4o_t0": 84,
    "gpt-5.5_xhigh": 73,
    "gpt-5.6-sol_xhigh": 80,
    "singlecall": 168,
}


def load_json(source_key: str) -> dict[str, Any]:
    """Load a source from the closed allowlist and require a JSON object."""
    relative_path = SOURCE_PATHS[source_key]
    path = ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Required verified source is missing: {relative_path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object in {relative_path}")
    return data


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def richness_counts(report: dict[str, Any]) -> dict[str, int]:
    return {
        row["config_id"]: int(row["observed_clusters"])
        for row in report["richness"]
    }


def configuration_rows(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["config_id"]: row for row in report["per_configuration"]}


def style() -> None:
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
            "axes.grid": False,
            "figure.dpi": 120,
            "savefig.bbox": "tight",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def add_panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.12,
        1.05,
        label,
        transform=axis.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )


def label_bars(axis: plt.Axes, bars: Any, fmt: str = "{:.0f}") -> None:
    for bar in bars:
        value = float(bar.get_height())
        axis.annotate(
            fmt.format(value),
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def save_figure(
    fig: Figure, stem: str, *, atomic_replace: bool = False
) -> list[Path]:
    paths: list[Path] = []
    for extension in FORMATS:
        path = OUTPUT_DIR / f"{stem}.{extension}"
        write_path = (
            OUTPUT_DIR / f".{stem}.tmp.{extension}"
            if atomic_replace
            else path
        )
        kwargs: dict[str, Any] = {"metadata": {"Creator": Path(__file__).name}}
        if extension == "png":
            kwargs["dpi"] = 300
        fig.savefig(write_path, format=extension, **kwargs)
        if atomic_replace:
            write_path.replace(path)
        paths.append(path)
    plt.close(fig)
    return paths


def figure_scenario_variability(
    scenario_report: dict[str, Any], variability: dict[str, Any]
) -> Figure:
    scenario_counts = richness_counts(scenario_report)
    workflow_rows = configuration_rows(scenario_report)
    variability_rows = {
        row["arm"].removeprefix("wf:"): row
        for row in variability["variability"]["scenario"]["rows"]
    }

    assert set(scenario_counts) == set(WORKFLOW_ARMS)
    for arm in WORKFLOW_ARMS:
        assert np.isclose(
            workflow_rows[arm]["exact_coverage_rate"],
            variability_rows[arm]["exact_coverage_rate"],
        )
        assert np.isclose(
            workflow_rows[arm]["novelty"]["estimate"],
            variability_rows[arm]["novelty_rate"],
        )

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    x_workflow = np.arange(len(WORKFLOW_ARMS))
    bars = axes[0].bar(
        x_workflow,
        [scenario_counts[arm] for arm in WORKFLOW_ARMS],
        color=[COLORS[arm] for arm in WORKFLOW_ARMS],
        edgecolor="black",
        linewidth=0.7,
    )
    for bar, arm in zip(bars, WORKFLOW_ARMS, strict=True):
        bar.set_hatch(HATCHES[arm])
    label_bars(axes[0], bars)
    axes[0].set_xticks(x_workflow, [ARM_LABELS[arm] for arm in WORKFLOW_ARMS])
    axes[0].set_ylabel("Observed scenario clusters (count)")
    axes[0].set_title("Scenario cluster richness")
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylim(0, max(scenario_counts.values()) + 1.5)
    axes[0].text(
        0.5,
        -0.24,
        "Single-call scenarios are shared workflow inputs,\nnot a separate scenario-generation arm.",
        transform=axes[0].transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    add_panel_label(axes[0], "A")

    x_all = np.arange(len(ARMS))
    width = 0.34
    exact = [100 * variability_rows[arm]["exact_coverage_rate"] for arm in ARMS]
    novel = [100 * variability_rows[arm]["novelty_rate"] for arm in ARMS]
    exact_bars = axes[1].bar(
        x_all - width / 2,
        exact,
        width,
        label="Exact four-scenario coverage",
        color="#56B4E9",
        edgecolor="black",
        linewidth=0.7,
    )
    novel_bars = axes[1].bar(
        x_all + width / 2,
        novel,
        width,
        label="At least one off-reference scenario",
        color="#D55E00",
        edgecolor="black",
        linewidth=0.7,
        hatch="//",
    )
    label_bars(axes[1], exact_bars, "{:.0f}%")
    label_bars(axes[1], novel_bars, "{:.0f}%")
    axes[1].set_xticks(x_all, [ARM_LABELS[arm] for arm in ARMS])
    axes[1].set_ylabel("Trials (%)")
    axes[1].set_title("Scenario exact coverage and novelty")
    axes[1].set_ylim(0, 130)
    axes[1].set_yticks(np.arange(0, 101, 20))
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=100))
    axes[1].legend(
        loc="upper right",
        ncol=1,
        frameon=False,
        fontsize=7,
        handlelength=1.4,
        handletextpad=0.5,
        labelspacing=0.3,
        borderaxespad=0.3,
    )
    axes[1].text(
        0.5,
        -0.28,
        "GPT-4o's high off-reference rate is reference-relative;\n"
        "it does not establish inaccuracy or lower quality.",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    add_panel_label(axes[1], "B")
    fig.subplots_adjust(bottom=0.29, wspace=0.32)
    return fig


def figure_requirement_contexts(
    e2e_report: dict[str, Any], isolated_report: dict[str, Any]
) -> Figure:
    e2e_counts = richness_counts(e2e_report)
    isolated_counts = richness_counts(isolated_report)
    assert set(e2e_counts) == set(WORKFLOW_ARMS)
    assert set(isolated_counts) == set(WORKFLOW_ARMS)

    x = np.arange(len(WORKFLOW_ARMS))
    width = 0.35
    fig, axis = plt.subplots(figsize=(7.4, 4.5))
    e2e_bars = axis.bar(
        x - width / 2,
        [e2e_counts[arm] for arm in WORKFLOW_ARMS],
        width,
        label="End-to-end workflow",
        color="#0072B2",
        edgecolor="black",
        linewidth=0.7,
    )
    isolated_bars = axis.bar(
        x + width / 2,
        [isolated_counts[arm] for arm in WORKFLOW_ARMS],
        width,
        label="Isolated requirement generation",
        color="#E69F00",
        edgecolor="black",
        linewidth=0.7,
        hatch="//",
    )
    label_bars(axis, e2e_bars)
    label_bars(axis, isolated_bars)
    reference_count = int(
        load_json("coverage_summary")["reference_requirement_count"]
    )
    assert reference_count == 16
    axis.axhline(
        reference_count,
        color="black",
        linestyle="--",
        linewidth=1.1,
        label=f"Frozen reference set ({reference_count})",
    )
    axis.set_xticks(x, [ARM_LABELS[arm] for arm in WORKFLOW_ARMS])
    axis.set_ylabel("Observed requirement clusters (count)")
    axis.set_title("Requirement cluster richness by generation context")
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_ylim(0, 112)
    axis.legend(frameon=False, loc="upper center", ncol=2)
    axis.text(
        0.5,
        -0.23,
        "Reference line is a pilot-derived medoid count, not a target cluster count.",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.24)
    return fig


def figure_diagonal_contrast(sensitivity: dict[str, Any]) -> Figure:
    counts = sensitivity["primary_method"]["cluster_counts"]
    selected_arms = ["gpt-5.6-sol_xhigh", "singlecall"]
    values = [counts[arm] for arm in selected_arms]

    fig, axis = plt.subplots(figsize=(5.7, 4.4))
    bars = axis.bar(
        np.arange(2),
        values,
        color=[COLORS[arm] for arm in selected_arms],
        edgecolor="black",
        linewidth=0.8,
    )
    for bar, arm in zip(bars, selected_arms, strict=True):
        bar.set_hatch(HATCHES[arm])
    label_bars(axis, bars)
    axis.set_xticks(
        np.arange(2),
        ["Loop+RAG\nSol xhigh", "Single+NoRAG\nSol max"],
    )
    axis.set_ylabel("Observed requirement clusters (count)")
    axis.set_title("Requirement clusters under composite conditions")
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_ylim(0, max(values) * 1.16)
    axis.text(
        0.5,
        -0.23,
        "Descriptive composite contrast; effort and loop/RAG differ.",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
    )
    fig.subplots_adjust(bottom=0.24)
    return fig


def figure_complementary_coverage(
    coverage: dict[str, Any], bipartite: dict[str, Any]
) -> Figure:
    rows = {row["arm"]: row for row in coverage["arm_summary"]}
    bipartite_rows = {
        row["arm"]: row
        for row in bipartite["primary_summary"]
        if row["product"] == "juicer"
        and row["stage"] == "requirements-end-to-end"
        and row["compatibility_mode"] == "constrained"
    }
    reference_count = int(coverage["reference_requirement_count"])
    assert reference_count == 16
    assert list(rows) == ARMS
    assert set(bipartite_rows) == set(ARMS)

    metric_specs = [
        (
            "Entity threshold\nsupport",
            "generated_node_support_fraction_per_trial",
        ),
        (
            "Threshold-graph\nreference reach\n(optimistic)",
            "reference_node_coverage_count_per_trial",
        ),
        (
            "Nearest-medoid\ndistinct occupancy\n(operational)",
            "nearest_reference_occupancy_count_per_trial",
        ),
        (
            "Threshold maximum-\ncardinality one-to-one\n(strict)",
            "threshold_maximum_cardinality_count_per_trial",
        ),
    ]
    values: list[list[float]] = []
    for arm in ARMS:
        arm_values: list[float] = []
        for _, key in metric_specs:
            if key == "generated_node_support_fraction_per_trial":
                arm_values.append(
                    float(bipartite_rows[arm][key]["mean"])
                )
            else:
                arm_values.append(
                    float(bipartite_rows[arm][key]["mean"]) / reference_count
                )
        values.append(arm_values)

    fig, axis = plt.subplots(figsize=(10.2, 5.0))
    x = np.arange(len(metric_specs))
    width = 0.18
    for index, arm in enumerate(ARMS):
        positions = x + (index - 1.5) * width
        bars = axis.bar(
            positions,
            100 * np.asarray(values[index]),
            width,
            label=ARM_LABELS[arm].replace("\n", " "),
            color=COLORS[arm],
            edgecolor="black",
            linewidth=0.6,
            hatch=HATCHES[arm],
        )
        label_bars(axis, bars, "{:.1f}")
    axis.set_xticks(x, [spec[0] for spec in metric_specs])
    axis.set_ylabel("Metric percentage (%)")
    axis.set_title("Complementary requirement support and coverage metrics")
    axis.set_ylim(0, 70)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    axis.legend(ncol=2, frameon=False, loc="upper right")
    axis.text(
        0.5,
        -0.24,
        "Entity support = matched generated entities /800; graph reach, nearest "
        "occupancy, and strict one-to-one = mean references covered per trial "
        f"/{reference_count}.\nThese are complementary operational measures, "
        "not interchangeable estimates of one quantity.",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.28)
    return fig


def figure_threshold_sensitivity(
    sensitivity: dict[str, Any], calibration: dict[str, Any]
) -> Figure:
    sweep = sensitivity["checks"]["threshold_sweep"]
    assert sweep["status"] == "complete"
    results = sweep["results"]
    thresholds = [float(row["threshold"]) for row in results]
    assert thresholds == sorted(thresholds)
    selected_threshold = float(calibration["selected"]["threshold"])
    assert np.isclose(selected_threshold, sensitivity["primary_method"]["threshold"])

    fig, axis = plt.subplots(figsize=(7.5, 4.7))
    for arm in ARMS:
        counts = [
            int(row["average_linkage_cluster_counts"][arm]) for row in results
        ]
        axis.plot(
            thresholds,
            counts,
            label=ARM_LABELS[arm].replace("\n", " "),
            color=COLORS[arm],
            marker=MARKERS[arm],
            markersize=5.5,
            linewidth=1.8,
        )
    axis.axvline(
        selected_threshold,
        color="black",
        linestyle="--",
        linewidth=1.1,
        label=f"Locked threshold ({selected_threshold:.3f})",
    )
    axis.set_xlabel("Cosine-similarity threshold")
    axis.set_ylabel("Average-linkage clusters (count)")
    axis.set_title("Requirement cluster-count sensitivity to threshold")
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(frameon=False, ncol=2)
    axis.text(
        0.5,
        -0.20,
        "Threshold changes cluster granularity; curves are descriptive sensitivity "
        "checks, not causal effects.",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.22)
    return fig


def figure_linkage_sensitivity(sensitivity: dict[str, Any]) -> Figure:
    linkage = sensitivity["checks"]["linkage_sensitivity"]
    assert linkage["status"] == "complete"
    average = linkage["average_cluster_counts"]
    complete = linkage["complete_cluster_counts"]

    x = np.arange(len(ARMS))
    width = 0.35
    fig, axis = plt.subplots(figsize=(8.2, 4.6))
    average_bars = axis.bar(
        x - width / 2,
        [average[arm] for arm in ARMS],
        width,
        label="Average linkage",
        color="#0072B2",
        edgecolor="black",
        linewidth=0.7,
    )
    complete_bars = axis.bar(
        x + width / 2,
        [complete[arm] for arm in ARMS],
        width,
        label="Complete linkage",
        color="#E69F00",
        edgecolor="black",
        linewidth=0.7,
        hatch="//",
    )
    label_bars(axis, average_bars)
    label_bars(axis, complete_bars)
    axis.set_xticks(x, [ARM_LABELS[arm] for arm in ARMS])
    axis.set_ylabel("Requirement clusters (count)")
    axis.set_title("Requirement cluster counts by linkage rule")
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(frameon=False)
    axis.text(
        0.5,
        -0.22,
        "Both methods use the locked threshold; linkage alters free-cluster "
        "granularity, not fixed-medoid coverage.",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.24)
    return fig


def validate_sources(reports: dict[str, dict[str, Any]]) -> None:
    scenario = reports["scenario_statistics"]
    e2e = reports["requirements_e2e_statistics"]
    isolated = reports["requirements_isolated_statistics"]
    coverage = reports["coverage_summary"]
    bipartite = reports["bipartite_coverage"]
    cross_product_bipartite = reports["cross_product_bipartite_coverage"]
    sensitivity = reports["clustering_sensitivity"]
    variability = reports["variability"]
    calibration = reports["requirement_calibration"]

    assert scenario["phase"] == "confirmatory" and scenario["stage"] == "scenario"
    assert e2e["phase"] == "confirmatory"
    assert e2e["stage"] == "requirements-end-to-end"
    assert isolated["phase"] == "confirmatory"
    assert isolated["stage"] == "requirements-isolated"
    assert coverage["study"] == "JUICER repeatability"
    assert bipartite["embedding_model"] == "text-embedding-3-large"
    assert bipartite["no_api_or_embedding_calls"] is True
    assert cross_product_bipartite["no_api_or_embedding_calls"] is True
    assert sensitivity["study"] == "JUICER repeatability clustering sensitivity"
    assert sensitivity["primary_method"]["parity"]["passed"] is True
    assert calibration["stage"] == "requirements-isolated"
    assert "variability" in variability

    primary_counts = {
        arm: int(count)
        for arm, count in sensitivity["primary_method"]["cluster_counts"].items()
    }
    assert primary_counts == EXPECTED_PRIMARY_COUNTS, (
        "Fail-closed primary-count parity error: "
        f"expected {EXPECTED_PRIMARY_COUNTS}, got {primary_counts}"
    )
    e2e_counts = richness_counts(e2e)
    assert e2e_counts == {arm: EXPECTED_PRIMARY_COUNTS[arm] for arm in WORKFLOW_ARMS}
    assert coverage["reference_requirement_count"] == 16
    assert sensitivity["entity_contract"]["requirements_per_arm"] == 800
    assert sensitivity["entity_contract"]["trials_per_arm"] == 50
    correction_audit = cross_product_bipartite["hungarian_audit"]
    assert correction_audit["correction_needed"] is True
    assert correction_audit["affected_trial_count"] == 150
    assert correction_audit["total_pair_undercount"] == 164

    locked = float(sensitivity["primary_method"]["threshold"])
    assert np.isclose(locked, coverage["locked_requirement_threshold"])
    assert np.isclose(locked, calibration["selected"]["threshold"])

    coverage_rows = {row["arm"]: row for row in coverage["arm_summary"]}
    primary_coverage = sensitivity["primary_method"]["coverage"]
    assert set(coverage_rows) == set(ARMS)
    for arm in ARMS:
        assert coverage_rows[arm]["trial_count"] == 50
        assert coverage_rows[arm]["generated_requirements"] == 800
        assert np.isclose(
            coverage_rows[arm]["entity_threshold_matching"]["matched_fraction"],
            primary_coverage[arm]["entity_match"]["matched_fraction"],
        )
    bipartite_rows = {
        row["arm"]: row
        for row in bipartite["primary_summary"]
        if row["product"] == "juicer"
        and row["stage"] == "requirements-end-to-end"
        and row["compatibility_mode"] == "constrained"
    }
    expected_strict = {
        "gpt-4o_t0": 6.80,
        "gpt-5.5_xhigh": 9.12,
        "gpt-5.6-sol_xhigh": 7.06,
        "singlecall": 3.30,
    }
    assert set(bipartite_rows) == set(expected_strict)
    for arm, expected in expected_strict.items():
        assert np.isclose(
            bipartite_rows[arm][
                "threshold_maximum_cardinality_count_per_trial"
            ]["mean"],
            expected,
        )


def build_manifest(
    figure_records: list[dict[str, Any]],
    cross_product_bipartite: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    correction_audit = cross_product_bipartite["hungarian_audit"]
    source_records = {}
    for key, relative_path in SOURCE_PATHS.items():
        full_path = ROOT / relative_path
        source_records[key] = {
            "path": relative_path.as_posix(),
            "bytes": full_path.stat().st_size,
            "sha256": sha256(full_path),
        }

    manifest = {
        "title": "Fixed JUICER publication figures",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generator": "paper/generate_fixed_juicer_figures.py",
        "scope": {
            "paid_calls": False,
            "included": [
                "JUICER repeatability",
                "single-call assessment",
                "scenario and requirement clustering",
                "reference-relative coverage",
                "threshold and linkage sensitivity",
                "cross-product correction-audit provenance",
            ],
            "excluded": [
                "accuracy",
                "gripper",
                "cross-product comparative plotting",
                "dry-run and stale reports",
            ],
        },
        "validation": {
            "status": "passed",
            "primary_counts_reproduced": EXPECTED_PRIMARY_COUNTS,
            "reference_requirement_count": 16,
            "formats": list(FORMATS),
            "png_dpi": 300,
            "hungarian_correction": {
                "historical_metric": "maximum-similarity Hungarian coverage",
                "strict_metric": (
                    "threshold maximum-cardinality one-to-one coverage"
                ),
                "affected_trial_arm_stage_rows": correction_audit[
                    "affected_trial_count"
                ],
                "total_missed_feasible_pairs": correction_audit[
                    "total_pair_undercount"
                ],
                "primary_fig04_uses_historical_metric": False,
            },
        },
        "sources": source_records,
        "figures": figure_records,
    }

    lines = [
        "# Fixed JUICER figure manifest",
        "",
        "Generated by `paper/generate_fixed_juicer_figures.py` from the closed, "
        "verified source allowlist recorded below. No paid calls are made.",
        "",
        "Validation gate: **passed**. Primary average-linkage counts reproduced "
        "exactly: GPT-4o workflow = 84, GPT-5.5 workflow = 73, GPT-5.6 Sol "
        "workflow = 80, and GPT-5.6 Sol single call = 168.",
        "",
        "Correction note: historical maximum-similarity Hungarian coverage "
        f"undercounted {correction_audit['total_pair_undercount']} feasible pairs "
        f"in {correction_audit['affected_trial_count']} trial/arm/stage rows. It "
        "is not used as strict one-to-one coverage in fig04; threshold maximum-"
        "cardinality is the strict metric.",
        "",
        "## Figures",
        "",
    ]
    for record in figure_records:
        file_list = ", ".join(
            f"`{item['path']}`" for item in record["files"]
        )
        lines.extend(
            [
                f"### {record['id']}: {record['title']}",
                "",
                f"Files: {file_list}",
                "",
                "Sources:",
                *[
                    f"- `{SOURCE_PATHS[key].as_posix()}`"
                    for key in record["source_keys"]
                ],
                "",
                f"Suggested caption: {record['suggested_caption']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Source integrity",
            "",
            "The JSON manifest records byte sizes and SHA-256 digests for every "
            "source and generated figure. The exporter fails closed on missing "
            "sources, unexpected study/stage status, threshold disagreement, "
            "coverage disagreement, or primary-count mismatch.",
            "",
            "## Scope exclusions",
            "",
            "Accuracy, gripper, cross-product comparative results, dry-run, and "
            "stale reports are not plotted. The cross-product bipartite report is "
            "read only to validate the correction audit. The single-call scenario "
            "cluster count is omitted "
            "because those scenarios are shared workflow inputs rather than a "
            "separate scenario-generation variability arm.",
            "",
        ]
    )
    return manifest, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fig04-only",
        action="store_true",
        help="Render canonical fig04 only and refresh the full-suite manifest.",
    )
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = {key: load_json(key) for key in SOURCE_PATHS}
    validate_sources(reports)
    style()

    specifications = [
        {
            "id": "fig01",
            "stem": "fig01_scenario_variability",
            "title": "Scenario clusters and reference-relative coverage",
            "source_keys": ["scenario_statistics", "variability"],
            "suggested_caption": (
                "Scenario repeatability across workflow arms (A) and trial-level "
                "exact coverage versus off-reference novelty across the three "
                "workflow arms and shared-input single-call assessment (B). "
                "GPT-4o's high off-reference rate is relative to frozen pilot "
                "medoids and does not imply inaccuracy or lower quality."
            ),
            "figure": figure_scenario_variability(
                reports["scenario_statistics"], reports["variability"]
            ),
        },
        {
            "id": "fig02",
            "stem": "fig02_requirement_clusters_by_context",
            "title": "Requirement clusters: end-to-end versus isolated",
            "source_keys": [
                "requirements_e2e_statistics",
                "requirements_isolated_statistics",
                "coverage_summary",
            ],
            "suggested_caption": (
                "Observed requirement clusters for end-to-end and isolated "
                "generation. The dashed line marks the 16 frozen pilot-derived "
                "reference medoids and is contextual, not a target."
            ),
            "figure": figure_requirement_contexts(
                reports["requirements_e2e_statistics"],
                reports["requirements_isolated_statistics"],
            ),
        },
        {
            "id": "fig03",
            "stem": "fig03_workflow_sol_vs_singlecall",
            "title": "Composite-condition requirement clusters",
            "source_keys": ["clustering_sensitivity"],
            "suggested_caption": (
                "Observed 80 versus 168 requirement clusters under "
                "Loop+RAG+xhigh and Single+NoRAG+max composite conditions. "
                "The arms share the gpt-5.6-sol base model name but differ in "
                "reasoning effort and simultaneous loop/RAG treatment; no "
                "causal component is isolated."
            ),
            "figure": figure_diagonal_contrast(reports["clustering_sensitivity"]),
        },
        {
            "id": "fig04",
            "stem": "fig04_complementary_coverage",
            "title": "Complementary requirement support and coverage metrics",
            "source_keys": [
                "coverage_summary",
                "bipartite_coverage",
            ],
            "suggested_caption": (
                "Entity threshold support, optimistic threshold-graph "
                "reference reach, operational nearest-reference occupancy, and "
                "strict threshold maximum-cardinality one-to-one coverage across "
                "four arms. Historical maximum-similarity Hungarian coverage is "
                "excluded from this primary figure and retained only as correction "
                "provenance. Entity support is matched generated entities/800; "
                "the three reference metrics are mean references covered per "
                "trial/16. These complementary operational measures are not "
                "interchangeable estimates of one quantity. "
                "References are pilot-derived medoids; off-reference does not "
                "mean inaccurate, unsafe, irrelevant, or low quality."
            ),
            "figure": figure_complementary_coverage(
                reports["coverage_summary"], reports["bipartite_coverage"]
            ),
        },
        {
            "id": "fig05",
            "stem": "fig05_threshold_sensitivity",
            "title": "Threshold sensitivity of requirement cluster counts",
            "source_keys": [
                "clustering_sensitivity",
                "requirement_calibration",
            ],
            "suggested_caption": (
                "Average-linkage requirement cluster counts over the prespecified "
                "cosine-threshold sweep. The dashed line is the locked threshold "
                "selected by the existing expert-pair calibration. Curves are "
                "descriptive sensitivity checks, not causal effects."
            ),
            "figure": figure_threshold_sensitivity(
                reports["clustering_sensitivity"],
                reports["requirement_calibration"],
            ),
        },
        {
            "id": "fig06",
            "stem": "fig06_linkage_sensitivity",
            "title": "Average- versus complete-linkage cluster counts",
            "source_keys": ["clustering_sensitivity"],
            "suggested_caption": (
                "Requirement cluster counts under average and complete linkage "
                "at the locked threshold. Linkage changes free-cluster "
                "granularity but not fixed-medoid coverage."
            ),
            "figure": figure_linkage_sensitivity(
                reports["clustering_sensitivity"]
            ),
        },
    ]

    figure_records: list[dict[str, Any]] = []
    for specification in specifications:
        figure = specification.pop("figure")
        if args.fig04_only and specification["id"] != "fig04":
            plt.close(figure)
            generated_paths = [
                OUTPUT_DIR / f"{specification['stem']}.{extension}"
                for extension in FORMATS
            ]
            assert all(path.is_file() for path in generated_paths)
        else:
            generated_paths = save_figure(
                figure,
                specification["stem"],
                atomic_replace=args.fig04_only,
            )
        files = [
            {
                "path": path.relative_to(ROOT).as_posix(),
                "format": path.suffix.removeprefix("."),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                **({"dpi": 300} if path.suffix == ".png" else {}),
            }
            for path in generated_paths
        ]
        figure_records.append({**specification, "files": files})

    manifest, markdown = build_manifest(
        figure_records, reports["cross_product_bipartite_coverage"]
    )
    json_path = OUTPUT_DIR / "FIGURE_MANIFEST.json"
    markdown_path = OUTPUT_DIR / "FIGURE_MANIFEST.md"
    json_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(markdown, encoding="utf-8")

    print(f"Validated primary counts: {EXPECTED_PRIMARY_COUNTS}")
    if args.fig04_only:
        print("Rendered canonical fig04 and refreshed full-suite manifest")
    else:
        print(f"Wrote {len(figure_records)} figures in {len(FORMATS)} formats")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
