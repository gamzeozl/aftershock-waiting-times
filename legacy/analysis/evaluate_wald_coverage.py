#!/usr/bin/env python3
"""Post-process Monte Carlo MLEs to obtain Wald interval diagnostics."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SIMULATION_SCRIPT = HERE / "simulate_fpglb_jscs.py"
SPEC = importlib.util.spec_from_file_location("fpglb_simulation", SIMULATION_SCRIPT)
SIM = importlib.util.module_from_spec(SPEC)
sys.modules["fpglb_simulation"] = SIM
assert SPEC.loader is not None
SPEC.loader.exec_module(SIM)


def interval_on_natural_scale(model: str, center: np.ndarray, se: np.ndarray, index: int) -> tuple[float, float]:
    lower = center.copy()
    upper = center.copy()
    lower[index] -= 1.959963984540054 * se[index]
    upper[index] += 1.959963984540054 * se[index]
    name = SIM.MODEL_FREE[model][index]
    return SIM.working_to_natural(model, lower)[name], SIM.working_to_natural(model, upper)[name]


def evaluate_fit(task: dict) -> list[dict]:
    scenario = SIM.SCENARIO_MAP[task["scenario"]]
    model = scenario.model
    n = int(task["n"])
    censoring = float(task["target_censoring"])
    replication = int(task["replication"])
    estimates = task["estimates"]
    truth = SIM.truth_dict(scenario)

    seed_sequence = np.random.SeedSequence(
        [SIM.BASE_SEED, int(scenario.name[1:]), n, int(round(100 * censoring)), replication, 1]
    )
    rng = np.random.default_rng(seed_sequence)
    exact_y, censored_y, _ = SIM.generate_sample(scenario, n, censoring, rng)
    working = SIM.natural_to_working(model, estimates)

    def objective(vector: np.ndarray) -> float:
        value = SIM.log_likelihood_y(exact_y, censored_y, SIM.working_to_natural(model, vector))
        return -value if np.isfinite(value) else 1e100

    positive = False
    condition = np.nan
    standard_errors = np.full(len(working), np.nan)
    covariance = None
    try:
        information = SIM.numerical_hessian(objective, working)
        eigenvalues = np.linalg.eigvalsh(information)
        condition = float(np.linalg.cond(information))
        positive = bool(np.all(eigenvalues > 1e-7) and np.isfinite(condition) and condition < 1e12)
        if positive:
            covariance = np.linalg.inv(information)
            standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass

    rows = []
    derivatives = SIM.working_derivatives(model, estimates)
    true_working = SIM.natural_to_working(model, truth)
    for index, parameter in enumerate(SIM.MODEL_FREE[model]):
        covered = np.nan
        interval_length = np.nan
        natural_se = np.nan
        if positive and covariance is not None:
            natural_se = derivatives[index] * standard_errors[index]
            low_natural, high_natural = interval_on_natural_scale(model, working, standard_errors, index)
            interval_length = high_natural - low_natural
            low_working = working[index] - 1.959963984540054 * standard_errors[index]
            high_working = working[index] + 1.959963984540054 * standard_errors[index]
            covered = float(low_working <= true_working[index] <= high_working)
        rows.append(
            {
                "scenario": scenario.name,
                "generating_model": model,
                "n": n,
                "target_censoring": censoring,
                "replication": replication,
                "parameter": parameter,
                "truth": truth[parameter],
                "estimate": estimates[parameter],
                "information_positive": positive,
                "information_condition": condition,
                "standard_error": natural_se,
                "covered": covered,
                "interval_length": interval_length,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detail-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    detail = pd.read_csv(args.detail_file)
    detail = detail[(detail["method"] == "CML") & detail["converged"].astype(bool)].copy()
    tasks = []
    keys = ["scenario", "n", "target_censoring", "replication"]
    for key, group in detail.groupby(keys, sort=True):
        estimates = dict(zip(group["parameter"], group["estimate"]))
        tasks.append(
            {
                "scenario": key[0],
                "n": int(key[1]),
                "target_censoring": float(key[2]),
                "replication": int(key[3]),
                "estimates": estimates,
            }
        )
    if args.workers == 1:
        results = [evaluate_fit(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(evaluate_fit, tasks, chunksize=4))
    output = pd.DataFrame([row for group in results for row in group])
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output_file, index=False)


if __name__ == "__main__":
    main()
