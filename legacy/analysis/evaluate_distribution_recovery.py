#!/usr/bin/env python3
"""Evaluate distribution-level recovery from Monte Carlo parameter estimates."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("fpglb_simulation", HERE / "simulate_fpglb_jscs.py")
SIM = importlib.util.module_from_spec(SPEC)
sys.modules["fpglb_simulation"] = SIM
assert SPEC.loader is not None
SPEC.loader.exec_module(SIM)


def mixture_cdf(z: np.ndarray, parameters: dict[str, float]) -> np.ndarray:
    return (
        (1.0 - parameters["delta"]) * special.gammainc(parameters["kappa"], z)
        + parameters["delta"]
        * special.gammainc(parameters["kappa"] + parameters["tau"], z)
    )


def true_log_quantile_grid(scenario, probabilities: np.ndarray) -> np.ndarray:
    truth = SIM.truth_dict(scenario)
    values = []
    for probability in probabilities:
        def equation(z: float) -> float:
            return float(mixture_cdf(np.asarray([z]), truth)[0] - probability)

        upper = max(scenario.kappa + scenario.tau + 10.0, 10.0)
        while equation(upper) < 0.0:
            upper *= 2.0
        z = optimize.brentq(equation, 1e-14, upper, xtol=1e-12, rtol=1e-12)
        values.append((z / scenario.alpha) ** (1.0 / scenario.nu))
    return np.asarray(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detail-files", type=Path, nargs="+", required=True)
    parser.add_argument("--output-detail", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    args = parser.parse_args()

    detail = pd.concat([pd.read_csv(path) for path in args.detail_files], ignore_index=True)
    detail = detail[(detail["method"] == "CML") & detail["converged"].astype(bool)].copy()
    probabilities = np.linspace(0.01, 0.99, 99)
    grids = {
        name: true_log_quantile_grid(SIM.SCENARIO_MAP[name], probabilities)
        for name in detail["scenario"].unique()
    }

    rows = []
    keys = ["scenario", "generating_model", "n", "target_censoring", "replication"]
    for key, group in detail.groupby(keys, sort=True):
        scenario_name, model, n, censoring, replication = key
        scenario = SIM.SCENARIO_MAP[scenario_name]
        estimates = SIM.complete_parameters(model, dict(zip(group["parameter"], group["estimate"])))
        y_grid = grids[scenario_name]
        z_estimated = estimates["alpha"] * np.power(y_grid, estimates["nu"])
        fitted = mixture_cdf(z_estimated, estimates)
        error = fitted - probabilities
        rows.append(
            {
                "scenario": scenario_name,
                "generating_model": model,
                "n": int(n),
                "target_censoring": float(censoring),
                "replication": int(replication),
                "sup_cdf_error": float(np.max(np.abs(error))),
                "rms_cdf_error": float(np.sqrt(np.mean(np.square(error)))),
            }
        )
    output = pd.DataFrame(rows)
    summary = (
        output.groupby(["scenario", "generating_model", "n", "target_censoring"], as_index=False)
        .agg(
            mean_sup_cdf_error=("sup_cdf_error", "mean"),
            median_sup_cdf_error=("sup_cdf_error", "median"),
            q95_sup_cdf_error=("sup_cdf_error", lambda x: x.quantile(0.95)),
            mean_rms_cdf_error=("rms_cdf_error", "mean"),
            successful_replications=("replication", "nunique"),
        )
    )
    args.output_detail.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output_detail, index=False)
    summary.to_csv(args.output_summary, index=False)


if __name__ == "__main__":
    main()
