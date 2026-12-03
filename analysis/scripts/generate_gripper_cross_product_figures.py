#!/usr/bin/env python3
"""Render completed gripper-v3 and juicer–gripper publication figures.

The exporter is offline and fail-closed. It reads only the explicit completed
report allowlist below and writes separate gripper and cross-product families.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
GRIPPER_DIR = ROOT / "figures" / "gripper_v3"
CROSS_DIR = ROOT / "figures" / "cross_product"
FORMATS = ("svg", "pdf", "png")

SOURCES = {
    "gripper_summary": Path(
        "data/repeatability/gripper_repeatability_v3/reports/"
        "gripper_quantitative_summary.json"
    ),
    "gripper_scenario": Path(
        "data/repeatability/gripper_repeatability_v3/reports/"
        "scenario_confirmatory_statistics.json"
    ),
    "gripper_e2e": Path(
        "data/repeatability/gripper_repeatability_v3/reports/"
        "requirements-end-to-end_confirmatory_statistics.json"
    ),
    "gripper_isolated": Path(
        "data/repeatability/gripper_repeatability_v3/reports/"
        "requirements-isolated_confirmatory_statistics.json"
    ),
    "gripper_coverage": Path(
        "data/repeatability/gripper_repeatability_v3/reports/"
        "gripper_requirement_coverage.json"
    ),
    "juicer_scenario": Path(
        "data/repeatability/juicer_repeatability_v2/reports/"
        "scenario_confirmatory_statistics.json"
    ),
    "juicer_e2e": Path(
        "data/repeatability/juicer_repeatability_v2/reports/"
        "requirements-end-to-end_confirmatory_statistics.json"
    ),
    "juicer_isolated": Path(
        "data/repeatability/juicer_repeatability_v2/reports/"
        "requirements-isolated_confirmatory_statistics.json"
    ),
    "cross_analysis": Path(
        "data/repeatability/cross_product_analysis/"
        "juicer_gripper_cross_product_analysis.json"
    ),
    "cross_primary": Path(
        "data/repeatability/cross_product_analysis/"
        "juicer_gripper_primary_metrics.csv"
    ),
    "cross_bipartite_primary": Path(
        "data/repeatability/cross_product_analysis/"
        "bipartite_coverage_primary_summary.csv"
    ),
    "cross_threshold_sensitivity": Path(
        "data/repeatability/cross_product_analysis/"
        "juicer_gripper_threshold_sensitivity.csv"
    ),
    "cross_source_manifest": Path(
        "data/repeatability/cross_product_analysis/"
        "figure_source_manifest.json"
    ),
}

MODELS = ["gpt-4o_t0", "gpt-5.5_xhigh", "gpt-5.6-sol_xhigh"]
MODEL_LABELS = {
    "gpt-4o_t0": "GPT-4o",
    "gpt-5.5_xhigh": "GPT-5.5",
    "gpt-5.6-sol_xhigh": "GPT-5.6 Sol",
}
COLORS = {
    "gpt-4o_t0": "#0072B2",
    "gpt-5.5_xhigh": "#E69F00",
    "gpt-5.6-sol_xhigh": "#009E73",
}
MARKERS = {
    "gpt-4o_t0": "o",
    "gpt-5.5_xhigh": "s",
    "gpt-5.6-sol_xhigh": "^",
}
HATCHES = {
    "gpt-4o_t0": "",
    "gpt-5.5_xhigh": "///",
    "gpt-5.6-sol_xhigh": "\\\\\\",
}
PRODUCTS = ["juicer", "gripper"]
STAGES = ["scenario", "requirements-end-to-end", "requirements-isolated"]
STAGE_LABELS = {
    "scenario": "Scenario",
    "requirements-end-to-end": "Requirement end-to-end",
    "requirements-isolated": "Requirement isolated",
}

EXPECTED_GRIPPER = {
    "scenario": {
        "gpt-4o_t0": 6,
        "gpt-5.5_xhigh": 8,
        "gpt-5.6-sol_xhigh": 8,
    },
    "requirements-end-to-end": {
        "gpt-4o_t0": 129,
        "gpt-5.5_xhigh": 95,
        "gpt-5.6-sol_xhigh": 90,
    },
    "requirements-isolated": {
        "gpt-4o_t0": 32,
        "gpt-5.5_xhigh": 27,
        "gpt-5.6-sol_xhigh": 31,
    },
}
EXPECTED_JUICER = {
    "scenario": {
        "gpt-4o_t0": 5,
        "gpt-5.5_xhigh": 5,
        "gpt-5.6-sol_xhigh": 6,
    },
    "requirements-end-to-end": {
        "gpt-4o_t0": 84,
        "gpt-5.5_xhigh": 73,
        "gpt-5.6-sol_xhigh": 80,
    },
    "requirements-isolated": {
        "gpt-4o_t0": 30,
        "gpt-5.5_xhigh": 27,
        "gpt-5.6-sol_xhigh": 23,
    },
}


def source_path(key: str) -> Path:
    path = ROOT / SOURCES[key]
    if not path.is_file():
        raise FileNotFoundError(f"Missing completed source: {SOURCES[key]}")
    return path


def load_json(key: str) -> dict[str, Any]:
    with source_path(key).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {SOURCES[key]}")
    return value


def load_csv(key: str) -> list[dict[str, str]]:
    with source_path(key).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def counts(report: dict[str, Any]) -> dict[str, int]:
    return {
        row["config_id"]: int(row["observed_clusters"])
        for row in report["richness"]
    }


def config_rows(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["config_id"]: row for row in report["per_configuration"]}


def coverage_rows(
    report: dict[str, Any], stage: str
) -> dict[str, dict[str, Any]]:
    return {row["model"]: row for row in report["stages"][stage]["summary"]}


def primary_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {(row["product"], row["model"]): row for row in rows}


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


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


def panel_label(axis: plt.Axes, value: str) -> None:
    axis.text(
        -0.13,
        1.05,
        value,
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
            fontsize=7.5,
        )


def save_figure(figure: Figure, output_dir: Path, stem: str) -> list[Path]:
    paths: list[Path] = []
    for extension in FORMATS:
        path = output_dir / f"{stem}.{extension}"
        kwargs: dict[str, Any] = {
            "metadata": {"Creator": Path(__file__).name}
        }
        if extension == "png":
            kwargs["dpi"] = 300
        figure.savefig(path, format=extension, **kwargs)
        paths.append(path)
    plt.close(figure)
    return paths


def gripper_scenario_figure(data: dict[str, Any]) -> Figure:
    scenario = data["gripper_scenario"]
    cluster_counts = counts(scenario)
    rows = config_rows(scenario)
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))

    bars = axes[0].bar(
        x,
        [cluster_counts[model] for model in MODELS],
        color=[COLORS[model] for model in MODELS],
        edgecolor="black",
        linewidth=0.7,
    )
    for bar, model in zip(bars, MODELS, strict=True):
        bar.set_hatch(HATCHES[model])
    label_bars(axes[0], bars)
    axes[0].axhline(4, color="black", linestyle="--", label="Frozen references (4)")
    axes[0].set_xticks(x, [MODEL_LABELS[model] for model in MODELS])
    axes[0].set_ylabel("Observed scenario clusters (count)")
    axes[0].set_title("Gripper scenario cluster richness")
    axes[0].set_ylim(0, 10)
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(frameon=False)
    panel_label(axes[0], "A")

    width = 0.34
    exact = [100 * rows[model]["exact_coverage_rate"] for model in MODELS]
    novel = [100 * rows[model]["novelty"]["estimate"] for model in MODELS]
    exact_bars = axes[1].bar(
        x - width / 2,
        exact,
        width,
        color="#56B4E9",
        edgecolor="black",
        label="Exact four-scenario coverage",
    )
    novel_bars = axes[1].bar(
        x + width / 2,
        novel,
        width,
        color="#D55E00",
        edgecolor="black",
        hatch="//",
        label="At least one off-reference scenario",
    )
    label_bars(axes[1], exact_bars, "{:.0f}%")
    label_bars(axes[1], novel_bars, "{:.0f}%")
    axes[1].set_xticks(x, [MODEL_LABELS[model] for model in MODELS])
    axes[1].set_ylabel("Trials (%)")
    axes[1].set_title("Gripper scenario reference alignment")
    axes[1].set_ylim(0, 128)
    axes[1].set_yticks(np.arange(0, 101, 20))
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=100))
    axes[1].legend(frameon=False, loc="upper center", ncol=2)
    panel_label(axes[1], "B")
    fig.text(
        0.5,
        0.01,
        "Reference-relative novelty measures alignment to frozen pilot medoids, "
        "not accuracy or quality.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.16, wspace=0.3)
    return fig


def gripper_requirement_clusters(data: dict[str, Any]) -> Figure:
    e2e = counts(data["gripper_e2e"])
    isolated = counts(data["gripper_isolated"])
    x = np.arange(len(MODELS))
    width = 0.35
    fig, axis = plt.subplots(figsize=(7.6, 4.6))
    first = axis.bar(
        x - width / 2,
        [e2e[model] for model in MODELS],
        width,
        color="#0072B2",
        edgecolor="black",
        label="End-to-end",
    )
    second = axis.bar(
        x + width / 2,
        [isolated[model] for model in MODELS],
        width,
        color="#E69F00",
        edgecolor="black",
        hatch="//",
        label="Isolated",
    )
    label_bars(axis, first)
    label_bars(axis, second)
    axis.axhline(16, color="black", linestyle="--", label="Frozen references (16)")
    axis.set_xticks(x, [MODEL_LABELS[model] for model in MODELS])
    axis.set_ylabel("Observed requirement clusters (count)")
    axis.set_title("Gripper requirement clusters by generation context")
    axis.set_ylim(0, 155)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(frameon=False, ncol=3, loc="upper center")
    fig.text(
        0.5,
        0.01,
        "The 16 pilot-derived medoids provide context; they are not a target count.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.14)
    return fig


def gripper_isolation_collapse(data: dict[str, Any]) -> Figure:
    coverage = data["gripper_coverage"]
    e2e = coverage_rows(coverage, "requirements-end-to-end")
    isolated = coverage_rows(coverage, "requirements-isolated")
    fig, axis = plt.subplots(figsize=(6.5, 4.7))
    label_offsets = {
        "gpt-4o_t0": 4,
        "gpt-5.5_xhigh": -10,
        "gpt-5.6-sol_xhigh": 6,
    }
    for model in MODELS:
        values = [
            100 * e2e[model]["novel_fraction"],
            100 * isolated[model]["novel_fraction"],
        ]
        axis.plot(
            [0, 1],
            values,
            color=COLORS[model],
            marker=MARKERS[model],
            linewidth=2,
            markersize=6,
            label=MODEL_LABELS[model],
        )
        for x, value in enumerate(values):
            axis.annotate(
                f"{value:.1f}%",
                (x, value),
                xytext=(5, label_offsets[model]),
                textcoords="offset points",
                fontsize=8,
                va="center",
            )
    axis.set_xticks([0, 1], ["End-to-end", "Isolated"])
    axis.set_ylabel("Off-reference requirement entities (%)")
    axis.set_title("Gripper isolation collapse in entity novelty")
    axis.set_ylim(0, 100)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    axis.legend(frameon=False)
    fig.text(
        0.5,
        0.01,
        "All models show lower entity novelty under isolated input; this is "
        "descriptive and reference-relative.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.15)
    return fig


def gripper_coverage_metrics(data: dict[str, Any]) -> Figure:
    rows = data["cross_bipartite_rows"]
    metrics = [
        ("Entity support", "support_fraction_mean", 1.0),
        ("Nearest occupancy", "nearest_occupancy_mean", 16.0),
        (
            "Exact one-to-one",
            "threshold_maximum_cardinality_mean",
            16.0,
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), sharey=True)
    for axis, stage, panel in zip(
        axes,
        ["requirements-end-to-end", "requirements-isolated"],
        ["A", "B"],
        strict=True,
    ):
        selected = {
            row["arm"]: row
            for row in rows
            if row["product"] == "gripper"
            and row["stage"] == stage
            and row["compatibility_mode"] == "constrained"
        }
        x = np.arange(len(metrics))
        width = 0.24
        for index, model in enumerate(MODELS):
            values = [
                100 * as_float(selected[model], key) / denominator
                for _, key, denominator in metrics
            ]
            bars = axis.bar(
                x + (index - 1) * width,
                values,
                width,
                color=COLORS[model],
                edgecolor="black",
                hatch=HATCHES[model],
                label=MODEL_LABELS[model],
            )
            label_bars(axis, bars, "{:.1f}")
        axis.set_xticks(x, [item[0] for item in metrics])
        axis.set_title(STAGE_LABELS[stage])
        axis.set_ylim(0, 82)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        panel_label(axis, panel)
    axes[0].set_ylabel("Metric percentage (%)")
    fig.suptitle("Complementary gripper requirement support and coverage metrics")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=3,
    )
    reference_count = int(
        data["gripper_coverage"]["stages"]["requirements-end-to-end"][
            "reference_requirement_count"
        ]
    )
    fig.text(
        0.5,
        0.02,
        "Entity support = matched generated entities /800 total requirements; "
        "nearest occupancy and exact one-to-one = mean references covered per "
        f"trial /{reference_count} reference medoids.\nRead each bar against its "
        "own denominator: these are complementary operational measures, not "
        "interchangeable estimates of one quantity.",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.22, top=0.78, wspace=0.16)
    return fig


def cross_cluster_counts(data: dict[str, Any]) -> Figure:
    primary = data["primary"]
    fig, axes = plt.subplots(2, 3, figsize=(11.3, 6.8))
    keys = {
        "scenario": "scenario_clusters",
        "requirements-end-to-end": "e2e_requirement_clusters",
        "requirements-isolated": "isolated_requirement_clusters",
    }
    for row_index, product in enumerate(PRODUCTS):
        for column_index, stage in enumerate(STAGES):
            axis = axes[row_index, column_index]
            values = [
                as_float(primary[(product, model)], keys[stage])
                for model in MODELS
            ]
            bars = axis.bar(
                np.arange(3),
                values,
                color=[COLORS[model] for model in MODELS],
                edgecolor="black",
            )
            for bar, model in zip(bars, MODELS, strict=True):
                bar.set_hatch(HATCHES[model])
            label_bars(axis, bars)
            reference = 4 if stage == "scenario" else 16
            axis.axhline(reference, color="black", linestyle="--", linewidth=1)
            axis.set_xticks(np.arange(3), [MODEL_LABELS[model] for model in MODELS])
            if row_index == 0:
                axis.set_title(STAGE_LABELS[stage])
            if column_index == 0:
                axis.set_ylabel(f"{product.title()}\nclusters (count)")
            axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle("Product-stratified cluster counts at calibrated thresholds")
    fig.text(
        0.5,
        0.01,
        "Dashed lines mark 4 scenario or 16 requirement references. Primary "
        "thresholds are product-specific; raw counts are not pooled.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.12, top=0.9, hspace=0.42, wspace=0.24)
    return fig


def cross_normalized_inflation(data: dict[str, Any]) -> Figure:
    primary = data["primary"]
    fig, axes = plt.subplots(2, 3, figsize=(11.3, 6.8), sharey="col")
    keys = {
        "scenario": "scenario_excess_per_reference",
        "requirements-end-to-end": "e2e_excess_per_reference",
        "requirements-isolated": "isolated_excess_per_reference",
    }
    for row_index, product in enumerate(PRODUCTS):
        for column_index, stage in enumerate(STAGES):
            axis = axes[row_index, column_index]
            values = [
                as_float(primary[(product, model)], keys[stage])
                for model in MODELS
            ]
            bars = axis.bar(
                np.arange(3),
                values,
                color=[COLORS[model] for model in MODELS],
                edgecolor="black",
            )
            for bar, model in zip(bars, MODELS, strict=True):
                bar.set_hatch(HATCHES[model])
            label_bars(axis, bars, "{:.2f}")
            axis.axhline(0, color="black", linewidth=0.8)
            axis.set_xticks(np.arange(3), [MODEL_LABELS[model] for model in MODELS])
            if row_index == 0:
                axis.set_title(STAGE_LABELS[stage])
            if column_index == 0:
                axis.set_ylabel(f"{product.title()}\nexcess/reference")
    fig.suptitle("Normalized cluster inflation across products")
    fig.text(
        0.5,
        0.01,
        "Metric = (observed clusters − reference count) / reference count. "
        "Product-specific calibrated thresholds are used.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.12, top=0.9, hspace=0.42, wspace=0.24)
    return fig


def cross_e2e_match(data: dict[str, Any]) -> Figure:
    primary = data["primary"]
    x = np.arange(len(PRODUCTS))
    width = 0.24
    fig, axis = plt.subplots(figsize=(7.2, 4.6))
    for index, model in enumerate(MODELS):
        values = [
            100
            * (1 - as_float(primary[(product, model)], "e2e_entity_novel_fraction"))
            for product in PRODUCTS
        ]
        bars = axis.bar(
            x + (index - 1) * width,
            values,
            width,
            color=COLORS[model],
            edgecolor="black",
            hatch=HATCHES[model],
            label=MODEL_LABELS[model],
        )
        label_bars(axis, bars, "{:.1f}")
    axis.set_xticks(x, [product.title() for product in PRODUCTS])
    axis.set_ylabel("Matched end-to-end requirement entities (%)")
    axis.set_title("Replicated end-to-end entity-match ordering")
    axis.set_ylim(0, 66)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    axis.legend(frameon=False)
    fig.text(
        0.5,
        0.01,
        "GPT-5.5 > GPT-5.6 Sol > GPT-4o in both products at each product's "
        "calibrated threshold; match is reference alignment, not accuracy.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.16)
    return fig


def cross_isolation_collapse(data: dict[str, Any]) -> Figure:
    primary = data["primary"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.5), sharey=True)
    for axis, product, panel in zip(axes, PRODUCTS, ["A", "B"], strict=True):
        for model in MODELS:
            row = primary[(product, model)]
            values = [
                100 * as_float(row, "e2e_entity_novel_fraction"),
                100 * as_float(row, "isolated_entity_novel_fraction"),
            ]
            axis.plot(
                [0, 1],
                values,
                color=COLORS[model],
                marker=MARKERS[model],
                linewidth=2,
                markersize=6,
                label=MODEL_LABELS[model],
            )
            axis.annotate(
                f"−{100 * as_float(row, 'isolation_novelty_absolute_drop'):.1f} pp",
                (1, values[1]),
                xytext=(5, 0),
                textcoords="offset points",
                fontsize=7.5,
                va="center",
            )
        axis.set_xticks([0, 1], ["End-to-end", "Isolated"])
        axis.set_title(product.title())
        axis.set_ylim(0, 100)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        panel_label(axis, panel)
    axes[0].set_ylabel("Off-reference requirement entities (%)")
    axes[1].legend(frameon=False)
    fig.suptitle("Isolation collapse replicates across all product×model cells")
    fig.text(
        0.5,
        0.01,
        "Every cell declines under isolated input; magnitudes remain product- "
        "and model-dependent.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.16, top=0.86, wspace=0.22)
    return fig


def cross_rank_replication(data: dict[str, Any]) -> Figure:
    ranks = {
        row["metric"]: row for row in data["cross_analysis"]["rank_agreement"]
    }
    cluster = float(ranks["requirement_e2e_cluster_count"]["spearman_rho"])
    entity = float(
        ranks["requirements-end-to-end_entity_match_fraction"]["spearman_rho"]
    )
    fig, axis = plt.subplots(figsize=(6.4, 4.5))
    bars = axis.bar(
        [0, 1],
        [cluster, entity],
        color=["#0072B2", "#E69F00"],
        edgecolor="black",
        hatch=["", "//"],
    )
    label_bars(axis, bars, "ρ={:.1f}")
    axis.set_xticks(
        [0, 1],
        ["E2E cluster-count\nmodel ranks", "E2E entity-match\nmodel ranks"],
    )
    axis.set_ylabel("Juicer–gripper Spearman rank correlation (ρ)")
    axis.set_title("Cross-product model-rank replication")
    axis.set_ylim(0, 1.15)
    axis.axhline(0, color="black", linewidth=0.8)
    fig.text(
        0.5,
        0.01,
        "Descriptive only (n_models=3): entity-match ordering replicates, while "
        "cluster-count ranking does not fully generalize.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.19)
    return fig


def cross_threshold_sensitivity(data: dict[str, Any]) -> Figure:
    sensitivity = data["threshold_rows"]
    primary = data["primary"]
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.2))
    for row_index, product in enumerate(PRODUCTS):
        for column_index, stage in enumerate(STAGES):
            axis = axes[row_index, column_index]
            selected = [
                row
                for row in sensitivity
                if row["product"] == product and row["stage"] == stage
            ]
            for model in MODELS:
                model_rows = sorted(
                    [row for row in selected if row["model"] == model],
                    key=lambda row: as_float(row, "threshold"),
                )
                axis.plot(
                    [as_float(row, "threshold") for row in model_rows],
                    [as_float(row, "cluster_inflation_ratio") for row in model_rows],
                    color=COLORS[model],
                    marker=MARKERS[model],
                    linewidth=1.5,
                    markersize=4,
                    label=MODEL_LABELS[model],
                )
            primary_key = (
                "scenario_threshold"
                if stage == "scenario"
                else "requirement_threshold"
            )
            own = as_float(primary[(product, MODELS[0])], primary_key)
            other_product = "gripper" if product == "juicer" else "juicer"
            other = as_float(primary[(other_product, MODELS[0])], primary_key)
            axis.axvline(own, color="black", linestyle="--", linewidth=1.1)
            axis.axvline(other, color="0.45", linestyle=":", linewidth=1)
            if row_index == 0:
                axis.set_title(STAGE_LABELS[stage])
            if column_index == 0:
                axis.set_ylabel(f"{product.title()}\nclusters/reference")
            if row_index == 1:
                axis.set_xlabel("Cosine threshold")
            axis.text(
                0.02,
                0.96,
                f"own primary t={own:.3f}",
                transform=axis.transAxes,
                va="top",
                fontsize=7.5,
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
        frameon=False,
    )
    fig.suptitle(
        "Shared-threshold cluster sensitivity (sensitivity-only)",
        y=0.995,
    )
    fig.text(
        0.5,
        0.01,
        "Dashed = panel product's calibrated threshold; dotted = other product's "
        "threshold. Primary results remain product-specific and stratified.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.1, top=0.87, hspace=0.36, wspace=0.25)
    return fig


def validate(data: dict[str, Any]) -> None:
    summary = data["gripper_summary"]
    assert summary["status"] == "verified"
    assert summary["integrity"]["mismatches"] == []
    assert data["cross_analysis"]["design"]["n_trials_per_product_model"] == 50
    assert data["cross_analysis"]["interaction_assessment"]["status"] == (
        "descriptive_only"
    )

    gripper_reports = {
        "scenario": data["gripper_scenario"],
        "requirements-end-to-end": data["gripper_e2e"],
        "requirements-isolated": data["gripper_isolated"],
    }
    juicer_reports = {
        "scenario": data["juicer_scenario"],
        "requirements-end-to-end": data["juicer_e2e"],
        "requirements-isolated": data["juicer_isolated"],
    }
    for stage, report in gripper_reports.items():
        assert report["phase"] == "confirmatory"
        assert report["stage"] == stage
        assert counts(report) == EXPECTED_GRIPPER[stage], (
            stage,
            counts(report),
        )
    for stage, report in juicer_reports.items():
        assert report["phase"] == "confirmatory"
        assert report["stage"] == stage
        assert counts(report) == EXPECTED_JUICER[stage], (
            stage,
            counts(report),
        )

    primary = data["primary"]
    assert set(primary) == {
        (product, model) for product in PRODUCTS for model in MODELS
    }
    count_keys = {
        "scenario": "scenario_clusters",
        "requirements-end-to-end": "e2e_requirement_clusters",
        "requirements-isolated": "isolated_requirement_clusters",
    }
    expected = {"juicer": EXPECTED_JUICER, "gripper": EXPECTED_GRIPPER}
    for product in PRODUCTS:
        for model in MODELS:
            row = primary[(product, model)]
            for stage, key in count_keys.items():
                assert int(row[key]) == expected[product][stage][model]

    coverage = data["gripper_coverage"]
    assert coverage["requirement_threshold"] == data["gripper_e2e"]["threshold"]
    for stage in ["requirements-end-to-end", "requirements-isolated"]:
        assert coverage["stages"][stage]["assignment_parity"]["passed"] is True
        rows = coverage_rows(coverage, stage)
        assert set(rows) == set(MODELS)
        assert all(rows[model]["generated_requirements"] == 800 for model in MODELS)
        assert all(rows[model]["trial_count"] == 50 for model in MODELS)

    bipartite = data["cross_bipartite_rows"]
    for stage in ["requirements-end-to-end", "requirements-isolated"]:
        selected = {
            row["arm"]: row
            for row in bipartite
            if row["product"] == "gripper"
            and row["stage"] == stage
            and row["compatibility_mode"] == "constrained"
        }
        assert set(selected) == set(MODELS)
        old_rows = coverage_rows(coverage, stage)
        for model in MODELS:
            assert np.isclose(
                as_float(selected[model], "support_fraction_mean"),
                old_rows[model]["matched_fraction"],
            )
            nearest = as_float(selected[model], "nearest_occupancy_mean")
            strict = as_float(
                selected[model], "threshold_maximum_cardinality_mean"
            )
            graph = as_float(selected[model], "graph_reference_coverage_mean")
            assert nearest <= strict + 1e-12
            assert strict <= graph + 1e-12

    source_manifest = data["cross_source_manifest"]
    assert "source-only" in source_manifest["status"]
    assert len(data["threshold_rows"]) > 0


def file_records(paths: list[Path]) -> list[dict[str, Any]]:
    return [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "format": path.suffix.removeprefix("."),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            **({"dpi": 300} if path.suffix == ".png" else {}),
        }
        for path in paths
    ]


def source_records(keys: list[str]) -> dict[str, dict[str, Any]]:
    records = {}
    for key in keys:
        path = source_path(key)
        records[key] = {
            "path": SOURCES[key].as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    return records


def write_manifest(
    output_dir: Path,
    family_title: str,
    source_keys: list[str],
    figures: list[dict[str, Any]],
    caveats: list[str],
) -> None:
    manifest = {
        "title": family_title,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generator": "paper/generate_gripper_cross_product_figures.py",
        "validation": {
            "status": "passed",
            "paid_calls": False,
            "formats": list(FORMATS),
            "png_dpi": 300,
            "svg_contains_raster_images": False,
        },
        "sources": source_records(source_keys),
        "figures": figures,
        "family_caveats": caveats,
        "excluded": [
            "incomplete 2x2 architecture results",
            "human-SME accuracy results",
            "dry-run and stale reports",
        ],
    }
    (output_dir / "FIGURE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        f"# {family_title}",
        "",
        "Generated offline from the closed source allowlist below. No paid calls "
        "are made.",
        "",
        "## Figures",
        "",
    ]
    for figure in figures:
        files = ", ".join(f"`{item['path']}`" for item in figure["files"])
        lines.extend(
            [
                f"### {figure['id']}: {figure['title']}",
                "",
                f"Files: {files}",
                "",
                f"Metric definition: {figure['metric_definition']}",
                "",
                "Sources:",
                *[
                    f"- `{SOURCES[key].as_posix()}`"
                    for key in figure["source_keys"]
                ],
                "",
                f"Suggested caption: {figure['suggested_caption']}",
                "",
                "Caveats:",
                *[f"- {item}" for item in figure["caveats"]],
                "",
            ]
        )
    lines.extend(
        [
            "## Family caveats",
            "",
            *[f"- {item}" for item in caveats],
            "",
            "## Validation",
            "",
            "The JSON manifest records exact source/output byte sizes and SHA-256 "
            "digests. The exporter fails closed on headline-count, threshold, "
            "assignment-parity, coverage-envelope, or source-status mismatch.",
            "",
        ]
    )
    (output_dir / "FIGURE_MANIFEST.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def validate_output_family(output_dir: Path, expected_figures: int) -> None:
    manifest_path = output_dir / "FIGURE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["validation"]["status"] == "passed"
    assert len(manifest["figures"]) == expected_figures
    figure_files = [
        item
        for figure in manifest["figures"]
        for item in figure["files"]
    ]
    assert len(figure_files) == expected_figures * len(FORMATS)
    for item in figure_files:
        path = ROOT / item["path"]
        assert path.is_file() and path.stat().st_size > 0
        assert path.stat().st_size == item["bytes"]
        assert sha256(path) == item["sha256"]
        if item["format"] == "pdf":
            assert path.read_bytes().startswith(b"%PDF-")
        elif item["format"] == "svg":
            text = path.read_text(encoding="utf-8")
            assert "<svg" in text and "<image" not in text
        elif item["format"] == "png":
            with Image.open(path) as image:
                dpi = image.info.get("dpi", (0, 0))
                assert round(dpi[0]) == 300 and round(dpi[1]) == 300
    for record in manifest["sources"].values():
        path = ROOT / record["path"]
        assert path.is_file()
        assert path.stat().st_size == record["bytes"]
        assert sha256(path) == record["sha256"]


def render_family(
    output_dir: Path,
    specifications: list[dict[str, Any]],
    data: dict[str, Any],
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for specification in specifications:
        factory: Callable[[dict[str, Any]], Figure] = specification.pop("factory")
        paths = save_figure(factory(data), output_dir, specification["stem"])
        records.append({**specification, "files": file_records(paths)})
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render gripper-v3 and juicer-gripper cross-product figures."
    )
    parser.add_argument(
        "--gripper-only",
        action="store_true",
        help=(
            "Render and validate only the gripper-v3 family and refresh its "
            "manifest; skip the cross-product family and its output directory."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = {
        "gripper_summary": load_json("gripper_summary"),
        "gripper_scenario": load_json("gripper_scenario"),
        "gripper_e2e": load_json("gripper_e2e"),
        "gripper_isolated": load_json("gripper_isolated"),
        "gripper_coverage": load_json("gripper_coverage"),
        "juicer_scenario": load_json("juicer_scenario"),
        "juicer_e2e": load_json("juicer_e2e"),
        "juicer_isolated": load_json("juicer_isolated"),
        "cross_analysis": load_json("cross_analysis"),
        "cross_source_manifest": load_json("cross_source_manifest"),
        "cross_bipartite_rows": load_csv("cross_bipartite_primary"),
        "threshold_rows": load_csv("cross_threshold_sensitivity"),
    }
    data["primary"] = primary_rows(load_csv("cross_primary"))
    validate(data)
    configure_style()

    gripper_specs = [
        {
            "id": "gripper_fig01",
            "stem": "gripper_fig01_scenario_variability",
            "title": "Gripper scenario clusters and reference alignment",
            "factory": gripper_scenario_figure,
            "source_keys": ["gripper_scenario"],
            "metric_definition": (
                "Observed average-linkage clusters at the calibrated gripper "
                "scenario threshold; trial novelty indicates at least one "
                "off-reference scenario, and exact coverage indicates all four "
                "frozen scenario references are represented."
            ),
            "suggested_caption": (
                "Gripper-v3 scenario cluster richness and reference-relative "
                "novelty/exact coverage by model at the product-specific "
                "calibrated threshold (t=0.85015178)."
            ),
            "caveats": [
                "Off-reference does not mean inaccurate or low quality.",
                "The four references are frozen pilot medoids.",
            ],
        },
        {
            "id": "gripper_fig02",
            "stem": "gripper_fig02_requirement_clusters",
            "title": "Gripper end-to-end versus isolated requirement clusters",
            "factory": gripper_requirement_clusters,
            "source_keys": ["gripper_e2e", "gripper_isolated"],
            "metric_definition": (
                "Observed average-linkage requirement clusters among 800 "
                "requirements/model/scope at the calibrated gripper requirement "
                "threshold, with 16 frozen medoids shown as context."
            ),
            "suggested_caption": (
                "Gripper-v3 requirement cluster counts under end-to-end and "
                "isolated generation at the product-specific calibrated threshold "
                "(t=0.87878219; reference=16)."
            ),
            "caveats": [
                "Cluster count depends on threshold and sample size.",
                "The 16 pilot medoids are not a normative target.",
            ],
        },
        {
            "id": "gripper_fig03",
            "stem": "gripper_fig03_isolation_collapse",
            "title": "Gripper entity novelty and isolation collapse",
            "factory": gripper_isolation_collapse,
            "source_keys": ["gripper_coverage"],
            "metric_definition": (
                "Entity novelty is the fraction of 800 generated requirements "
                "whose nearest compatible frozen medoid is below the calibrated "
                "requirement threshold."
            ),
            "suggested_caption": (
                "Gripper-v3 entity novelty decreases from end-to-end to isolated "
                "generation for every model at the product-specific calibrated "
                "threshold, demonstrating isolation collapse."
            ),
            "caveats": [
                "Entities are nested within trials; fractions are descriptive.",
                "Novelty is reference-relative, not accuracy.",
            ],
        },
        {
            "id": "gripper_fig04",
            "stem": "gripper_fig04_complementary_coverage",
            "title": "Complementary gripper requirement support and coverage",
            "factory": gripper_coverage_metrics,
            "source_keys": [
                "gripper_coverage",
                "cross_bipartite_primary",
            ],
            "metric_definition": (
                "Entity support is the matched generated-entity fraction out of "
                "800 total requirements; nearest occupancy is mean distinct "
                "covered medoids/16; exact one-to-one is mean threshold maximum-"
                "cardinality coverage/16. Entity support and the two reference "
                "metrics use different denominators and are read separately."
            ),
            "suggested_caption": (
                "Three complementary gripper-v3 requirement metrics by model and "
                "scope at the product-specific calibrated threshold, each read "
                "against its own denominator: entity support is matched generated "
                "entities/800 total requirements, while nearest occupancy and "
                "exact one-to-one are mean references covered per trial/16 "
                "reference medoids. These are complementary operational measures, "
                "not interchangeable estimates of one quantity; exact one-to-one "
                "uses threshold maximum-cardinality."
            ),
            "caveats": [
                "Coverage references are pilot-generated medoids.",
                "Entity support uses the 800-requirement denominator while "
                "nearest occupancy and exact one-to-one use the 16-medoid "
                "denominator, so bars are not comparable across metric families.",
                "Historical maximum-similarity-then-threshold Hungarian values "
                "are excluded because they can undercount feasible pairs.",
            ],
        },
    ]
    cross_common_caveats = [
        "Primary results use product-specific calibrated thresholds: juicer "
        "scenario/requirement 0.877206135/0.874759345 and gripper "
        "0.85015178/0.87878219.",
        "Model cluster-count ranking does not fully generalize across products; "
        "isolation collapse and end-to-end entity-match ordering do.",
        "Only two non-random products and three models are observed; interaction "
        "and rank comparisons are descriptive.",
        "Reference alignment is not an accuracy judgment.",
    ]
    cross_specs = [
        {
            "id": "cross_fig01",
            "stem": "cross_fig01_stratified_cluster_counts",
            "title": "Product-stratified cluster counts",
            "factory": cross_cluster_counts,
            "source_keys": [
                "cross_primary",
                "juicer_scenario",
                "juicer_e2e",
                "juicer_isolated",
                "gripper_scenario",
                "gripper_e2e",
                "gripper_isolated",
            ],
            "metric_definition": (
                "Observed average-linkage clusters are shown separately for each "
                "product and stage at that product's calibrated threshold; n=50 "
                "trials and 200/800 entities per model-stage."
            ),
            "suggested_caption": (
                "Scenario, end-to-end requirement, and isolated requirement "
                "cluster counts by product and model. Product-specific calibrated "
                "thresholds are used and raw counts are not pooled."
            ),
            "caveats": cross_common_caveats[:2],
        },
        {
            "id": "cross_fig02",
            "stem": "cross_fig02_normalized_cluster_inflation",
            "title": "Normalized cross-product cluster inflation",
            "factory": cross_normalized_inflation,
            "source_keys": ["cross_primary", "cross_analysis"],
            "metric_definition": (
                "Normalized excess = (observed clusters − reference count) / "
                "reference count, with 4 scenario and 16 requirement references."
            ),
            "suggested_caption": (
                "Normalized cluster inflation by product, stage, and model at "
                "product-specific calibrated thresholds. Model cluster ranking "
                "does not fully generalize across products."
            ),
            "caveats": cross_common_caveats[:3],
        },
        {
            "id": "cross_fig03",
            "stem": "cross_fig03_e2e_entity_match",
            "title": "Replicated end-to-end entity-match ordering",
            "factory": cross_e2e_match,
            "source_keys": [
                "cross_primary",
                "cross_analysis",
                "cross_bipartite_primary",
            ],
            "metric_definition": (
                "Entity match fraction = 1 − entity novelty fraction: the share "
                "of 800 requirements whose nearest compatible frozen medoid meets "
                "the product's calibrated threshold."
            ),
            "suggested_caption": (
                "End-to-end requirement entity match at product-specific "
                "calibrated thresholds. The ordering GPT-5.5 > GPT-5.6 Sol > "
                "GPT-4o replicates across juicer and gripper."
            ),
            "caveats": [cross_common_caveats[0], cross_common_caveats[3]],
        },
        {
            "id": "cross_fig04",
            "stem": "cross_fig04_isolation_collapse",
            "title": "Isolation collapse across six cells",
            "factory": cross_isolation_collapse,
            "source_keys": ["cross_primary", "cross_analysis"],
            "metric_definition": (
                "Isolation collapse is the absolute percentage-point reduction in "
                "entity novelty from end-to-end to isolated requirement generation."
            ),
            "suggested_caption": (
                "Entity novelty declines under isolated input in all six "
                "product×model cells at product-specific calibrated thresholds; "
                "collapse magnitude is product- and model-dependent."
            ),
            "caveats": [cross_common_caveats[0], cross_common_caveats[2]],
        },
        {
            "id": "cross_fig05",
            "stem": "cross_fig05_rank_replication",
            "title": "Descriptive model-rank replication",
            "factory": cross_rank_replication,
            "source_keys": ["cross_analysis"],
            "metric_definition": (
                "Spearman rho compares the three fixed model ranks between "
                "products for end-to-end cluster count and entity match."
            ),
            "suggested_caption": (
                "Descriptive cross-product rank agreement: end-to-end cluster "
                "count rho=0.5 versus entity-match rho=1.0 (n_models=3). Model "
                "cluster ranking does not fully generalize."
            ),
            "caveats": [cross_common_caveats[1], cross_common_caveats[2]],
        },
        {
            "id": "cross_fig06",
            "stem": "cross_fig06_threshold_sensitivity",
            "title": "Shared-threshold sensitivity",
            "factory": cross_threshold_sensitivity,
            "source_keys": [
                "cross_threshold_sensitivity",
                "cross_primary",
                "cross_analysis",
            ],
            "metric_definition": (
                "Cluster inflation ratio = observed/reference over completed "
                "common-threshold and product-threshold grids, stratified by "
                "product, stage, and model."
            ),
            "suggested_caption": (
                "Sensitivity-only shared-threshold curves. Dashed lines mark each "
                "panel product's calibrated threshold and dotted lines the other "
                "product's threshold; primary inference remains product-specific."
            ),
            "caveats": [
                cross_common_caveats[0],
                "Common numeric thresholds do not make product embedding "
                "distributions directly equivalent.",
            ],
        },
    ]

    gripper_records = render_family(GRIPPER_DIR, gripper_specs, data)
    write_manifest(
        GRIPPER_DIR,
        "Gripper-v3 publication figure manifest",
        [
            "gripper_summary",
            "gripper_scenario",
            "gripper_e2e",
            "gripper_isolated",
            "gripper_coverage",
            "cross_bipartite_primary",
        ],
        gripper_records,
        [
            "All results use the gripper-specific calibrated thresholds.",
            "Pilot medoids are reference controls, not SME-authored ground truth.",
            "No standalone complete-linkage/ARI/NMI gripper report exists; those "
            "figures are intentionally omitted.",
        ],
    )
    validate_output_family(GRIPPER_DIR, len(gripper_records))
    print("Validated gripper headline counts:", EXPECTED_GRIPPER)
    if args.gripper_only:
        print(
            f"Wrote {len(gripper_records)} gripper figures in "
            f"{len(FORMATS)} formats (cross-product family skipped)"
        )
        return

    cross_records = render_family(CROSS_DIR, cross_specs, data)
    write_manifest(
        CROSS_DIR,
        "Juicer–gripper cross-product publication figure manifest",
        [
            "cross_analysis",
            "cross_primary",
            "cross_bipartite_primary",
            "cross_threshold_sensitivity",
            "cross_source_manifest",
            "juicer_scenario",
            "juicer_e2e",
            "juicer_isolated",
            "gripper_scenario",
            "gripper_e2e",
            "gripper_isolated",
        ],
        cross_records,
        cross_common_caveats,
    )
    validate_output_family(CROSS_DIR, len(cross_records))
    print("Validated juicer headline counts:", EXPECTED_JUICER)
    print(
        f"Wrote {len(gripper_records)} gripper and {len(cross_records)} "
        f"cross-product figures in {len(FORMATS)} formats"
    )


if __name__ == "__main__":
    main()
