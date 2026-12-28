#!/usr/bin/env python3
"""Create journal-ready Monte Carlo summaries and figures for the FPGLB paper."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PARAMETER_LABELS = {
    "alpha": r"$\alpha$",
    "delta": r"$\delta$",
    "kappa": r"$\kappa$",
    "nu": r"$\nu$",
    "tau": r"$\tau$",
}

COLORS = {0.0: "#0072B2", 0.2: "#009E73", 0.4: "#D55E00"}
MARKERS = {0.0: "o", 0.2: "s", 0.4: "^"}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.0,
            "axes.labelsize": 9.0,
            "axes.titlesize": 10.0,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.8,
            "savefig.dpi": 400,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    """Summarize finite estimates conditional on declared convergence.

    Convergence is reported separately so that failed fits are not silently
    removed from the Monte Carlo experiment.
    """
    keys = [
        "scenario",
        "generating_model",
        "n",
        "target_censoring",
        "method",
        "parameter",
    ]
    rows: list[dict] = []
    for key, group in detail.groupby(keys, sort=True):
        truth = float(group["truth"].iloc[0])
        successful = group[
            group["converged"].astype(bool) & np.isfinite(group["estimate"])
        ].copy()
        estimates = successful["estimate"].to_numpy(dtype=float)
        error = estimates - truth
        fit_count = int(group["replication"].nunique())
        success_count = int(successful["replication"].nunique())
        rows.append(
            {
                **dict(zip(keys, key)),
                "truth": truth,
                "mean_estimate": float(np.mean(estimates)) if len(estimates) else np.nan,
                "bias": float(np.mean(error)) if len(error) else np.nan,
                "relative_bias_percent": (
                    100.0 * float(np.mean(error)) / truth if len(error) else np.nan
                ),
                "RMSE": (
                    float(np.sqrt(np.mean(np.square(error)))) if len(error) else np.nan
                ),
                "relative_RMSE_percent": (
                    100.0 * float(np.sqrt(np.mean(np.square(error)))) / abs(truth)
                    if len(error)
                    else np.nan
                ),
                "ESD": float(np.std(estimates, ddof=1)) if len(estimates) > 1 else np.nan,
                "median_estimate": float(np.median(estimates)) if len(estimates) else np.nan,
                "q025": float(np.quantile(estimates, 0.025)) if len(estimates) else np.nan,
                "q975": float(np.quantile(estimates, 0.975)) if len(estimates) else np.nan,
                "convergence_percent": 100.0 * success_count / fit_count,
                "successful_replications": success_count,
                "replications": fit_count,
                "mean_realized_censoring": float(group["realized_censoring"].mean()),
                "median_runtime_seconds": float(group["runtime"].median()),
                "median_gradient_max": float(group["gradient_max"].median()),
            }
        )
    return pd.DataFrame(rows)


def maybe_log_axis(axis: plt.Axes, values: list[float]) -> None:
    finite = np.asarray([value for value in values if np.isfinite(value) and value > 0])
    if finite.size and finite.max() / finite.min() > 25:
        axis.set_yscale("log")


def performance_figure(
    summary: pd.DataFrame,
    model: str,
    parameters: list[str],
    output_base: Path,
) -> None:
    subset = summary[(summary["generating_model"] == model) & (summary["method"] == "CML")]
    ncols = 2 if len(parameters) <= 4 else 3
    nrows = int(np.ceil(len(parameters) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.15, 2.65 * nrows), squeeze=False)
    all_axes = axes.ravel()
    legend_handles = []
    legend_labels = []
    for axis, parameter in zip(all_axes, parameters):
        panel = subset[subset["parameter"] == parameter]
        panel_values: list[float] = []
        for censoring in sorted(panel["target_censoring"].unique()):
            line = panel[np.isclose(panel["target_censoring"], censoring)].sort_values("n")
            handle = axis.plot(
                line["n"],
                line["relative_RMSE_percent"],
                marker=MARKERS.get(float(censoring), "o"),
                color=COLORS.get(float(censoring), "#333333"),
                label=f"{100 * censoring:.0f}% censored",
            )[0]
            panel_values.extend(line["relative_RMSE_percent"].tolist())
            if not legend_handles:
                legend_handles.append(handle)
                legend_labels.append(f"{100 * censoring:.0f}% censored")
            elif f"{100 * censoring:.0f}% censored" not in legend_labels:
                legend_handles.append(handle)
                legend_labels.append(f"{100 * censoring:.0f}% censored")
        axis.set_title(PARAMETER_LABELS[parameter])
        axis.set_xlabel("Sample size")
        axis.set_ylabel("Relative RMSE (%)")
        axis.set_xticks(sorted(panel["n"].unique()))
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        maybe_log_axis(axis, panel_values)
    for axis in all_axes[len(parameters) :]:
        axis.set_visible(False)
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        ncol=max(len(legend_labels), 1),
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for suffix in ("pdf", "png"):
        fig.savefig(output_base.with_suffix(f".{suffix}"), bbox_inches="tight")
    plt.close(fig)


def convergence_figure(summary: pd.DataFrame, output_base: Path) -> None:
    convergence = (
        summary[summary["method"] == "CML"]
        .groupby(["generating_model", "n", "target_censoring"], as_index=False)
        .agg(convergence_percent=("convergence_percent", "first"))
    )
    models = [model for model in ("PGLB", "FPGLB") if model in set(convergence["generating_model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(7.15, 2.8), squeeze=False)
    for axis, model in zip(axes.ravel(), models):
        panel = convergence[convergence["generating_model"] == model]
        for censoring in sorted(panel["target_censoring"].unique()):
            line = panel[np.isclose(panel["target_censoring"], censoring)].sort_values("n")
            axis.plot(
                line["n"],
                line["convergence_percent"],
                marker=MARKERS.get(float(censoring), "o"),
                color=COLORS.get(float(censoring), "#333333"),
                label=f"{100 * censoring:.0f}% censored",
            )
        axis.set_title(model)
        axis.set_xlabel("Sample size")
        axis.set_ylabel("Successful fits (%)")
        axis.set_ylim(0, 102)
        axis.set_xticks(sorted(panel["n"].unique()))
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    for suffix in ("pdf", "png"):
        fig.savefig(output_base.with_suffix(f".{suffix}"), bbox_inches="tight")
    plt.close(fig)


def cdf_recovery_figure(recovery: pd.DataFrame, output_base: Path) -> None:
    models = [model for model in ("PGLB", "FPGLB") if model in set(recovery["generating_model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(7.15, 2.8), squeeze=False)
    for axis, model in zip(axes.ravel(), models):
        panel = recovery[recovery["generating_model"] == model]
        for censoring in sorted(panel["target_censoring"].unique()):
            line = panel[np.isclose(panel["target_censoring"], censoring)].sort_values("n")
            axis.plot(
                line["n"],
                100.0 * line["mean_sup_cdf_error"],
                marker=MARKERS.get(float(censoring), "o"),
                color=COLORS.get(float(censoring), "#333333"),
                label=f"{100 * censoring:.0f}% censored",
            )
        axis.set_title(model)
        axis.set_xlabel("Sample size")
        axis.set_ylabel("Mean sup-CDF error (percentage points)")
        axis.set_xticks(sorted(panel["n"].unique()))
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    for suffix in ("pdf", "png"):
        fig.savefig(output_base.with_suffix(f".{suffix}"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--file-pattern",
        default="estimation_detail_*multistart.csv",
        help="Glob selecting the detail files to summarize.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    detail_files = sorted(args.input_dir.glob(args.file_pattern))
    if not detail_files:
        raise FileNotFoundError(f"No final estimation detail files found in {args.input_dir}")
    detail = pd.concat([pd.read_csv(path) for path in detail_files], ignore_index=True)
    summary = summarize(detail)
    summary.to_csv(args.output_dir / "monte_carlo_reporting_summary.csv", index=False)

    configure_matplotlib()
    if "PGLB" in set(summary["generating_model"]):
        performance_figure(
            summary,
            "PGLB",
            ["alpha", "delta", "kappa", "nu"],
            args.output_dir / "monte_carlo_pglb_performance",
        )
    if "FPGLB" in set(summary["generating_model"]):
        performance_figure(
            summary,
            "FPGLB",
            ["alpha", "delta", "kappa", "nu", "tau"],
            args.output_dir / "monte_carlo_fpglb_performance",
        )
    convergence_figure(summary, args.output_dir / "monte_carlo_convergence")
    recovery_file = args.input_dir / "distribution_recovery_summary.csv"
    if recovery_file.exists():
        cdf_recovery_figure(
            pd.read_csv(recovery_file),
            args.output_dir / "monte_carlo_cdf_recovery",
        )


if __name__ == "__main__":
    main()
