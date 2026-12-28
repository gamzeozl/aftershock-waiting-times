#!/usr/bin/env python3
"""Monte Carlo experiments for censored FPGLB inference and model selection.

The implementation works with Y=log(X), evaluates the FPGLB likelihood on
the log scale, uses deterministic multi-start optimization, and records
estimation, coverage, selection, and computational diagnostics.
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "jscs_simulation"
OUT.mkdir(parents=True, exist_ok=True)

BASE_SEED = 20260814


@dataclass(frozen=True)
class Scenario:
    name: str
    model: str
    alpha: float
    delta: float
    kappa: float
    nu: float
    tau: float


SCENARIOS = (
    Scenario("S1", "LB", 0.080, 0.35, 1.00, 2.00, 1.00),
    Scenario("S2", "GSLB", 0.060, 0.45, 0.55, 2.00, 1.00),
    Scenario("S3", "PLB", 0.060, 0.45, 1.00, 3.20, 1.00),
    Scenario("S4", "PGLB", 0.050, 0.50, 0.45, 1.60, 1.00),
    Scenario("S5", "FPGLB", 0.050, 0.55, 0.75, 2.60, 2.50),
    Scenario("S6", "FPGLB", 0.060, 0.15, 1.10, 2.20, 0.25),
    Scenario("S7", "PGLB", 0.060, 0.50, 1.10, 2.40, 1.00),
)
SCENARIO_MAP = {scenario.name: scenario for scenario in SCENARIOS}

MODEL_FREE = {
    "LB": ("alpha", "delta"),
    "GSLB": ("alpha", "delta", "kappa"),
    "PLB": ("alpha", "delta", "nu"),
    "PGLB": ("alpha", "delta", "kappa", "nu"),
    "FPGLB": ("alpha", "delta", "kappa", "nu", "tau"),
}
MODELS = tuple(MODEL_FREE)

WORKING_BOUNDS = {
    "alpha": (-9.0, 2.0),
    "delta": (-5.0, 5.0),
    "kappa": (-2.5, 1.6),
    "nu": (-2.3, 1.8),
    "tau": (-2.5, 2.3),
}


def complete_parameters(model: str, values: dict[str, float]) -> dict[str, float]:
    parameters = {
        "alpha": float(values.get("alpha", 0.06)),
        "delta": float(values.get("delta", 0.4)),
        "kappa": 1.0,
        "nu": 2.0,
        "tau": 1.0,
    }
    for name in MODEL_FREE[model]:
        if name in values:
            parameters[name] = float(values[name])
    return parameters


def natural_to_working(model: str, parameters: dict[str, float]) -> np.ndarray:
    result = []
    for name in MODEL_FREE[model]:
        value = parameters[name]
        if name == "delta":
            result.append(float(special.logit(np.clip(value, 1e-8, 1.0 - 1e-8))))
        elif name == "nu":
            result.append(math.log(max(value - 1.0, 1e-8)))
        else:
            result.append(math.log(max(value, 1e-8)))
    return np.asarray(result, dtype=float)


def working_to_natural(model: str, vector: np.ndarray) -> dict[str, float]:
    values: dict[str, float] = {}
    for name, value in zip(MODEL_FREE[model], np.asarray(vector, dtype=float)):
        if name == "delta":
            values[name] = float(special.expit(value))
        elif name == "nu":
            values[name] = 1.0 + math.exp(float(value))
        else:
            values[name] = math.exp(float(value))
    return complete_parameters(model, values)


def working_derivatives(model: str, parameters: dict[str, float]) -> np.ndarray:
    values = []
    for name in MODEL_FREE[model]:
        value = parameters[name]
        if name == "delta":
            values.append(value * (1.0 - value))
        elif name == "nu":
            values.append(value - 1.0)
        else:
            values.append(value)
    return np.asarray(values, dtype=float)


def logsumexp_pair(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return special.logsumexp(np.vstack((first, second)), axis=0)


def log_likelihood_y(
    exact_y: np.ndarray,
    censored_y: np.ndarray,
    parameters: dict[str, float],
) -> float:
    """Observed-data log likelihood for X, evaluated using Y=log(X)."""
    alpha = parameters["alpha"]
    delta = parameters["delta"]
    kappa = parameters["kappa"]
    nu = parameters["nu"]
    tau = parameters["tau"]

    value = 0.0
    if exact_y.size:
        log_y = np.log(np.maximum(exact_y, 1e-300))
        log_z = math.log(alpha) + nu * log_y
        z = np.exp(np.minimum(log_z, 700.0))
        component0 = (
            math.log1p(-delta)
            + (kappa - 1.0) * log_z
            - special.gammaln(kappa)
        )
        component1 = (
            math.log(delta)
            + (kappa + tau - 1.0) * log_z
            - special.gammaln(kappa + tau)
        )
        log_density = (
            math.log(alpha)
            + math.log(nu)
            + (nu - 1.0) * log_y
            - exact_y
            - z
            + logsumexp_pair(component0, component1)
        )
        if not np.all(np.isfinite(log_density)):
            return -np.inf
        value += float(np.sum(log_density))

    if censored_y.size:
        log_y = np.log(np.maximum(censored_y, 1e-300))
        log_z = math.log(alpha) + nu * log_y
        z = np.exp(np.minimum(log_z, 700.0))
        q0 = special.gammaincc(kappa, z)
        q1 = special.gammaincc(kappa + tau, z)
        with np.errstate(divide="ignore"):
            log_q0 = np.where(q0 > 0.0, np.log(q0), -np.inf)
            log_q1 = np.where(q1 > 0.0, np.log(q1), -np.inf)
        log_survival = logsumexp_pair(
            math.log1p(-delta) + log_q0,
            math.log(delta) + log_q1,
        )
        if not np.all(np.isfinite(log_survival)):
            return -np.inf
        value += float(np.sum(log_survival))
    return value


def mixture_quantile_z(probability: float, scenario: Scenario) -> float:
    def equation(z: float) -> float:
        return (
            (1.0 - scenario.delta) * special.gammainc(scenario.kappa, z)
            + scenario.delta * special.gammainc(scenario.kappa + scenario.tau, z)
            - probability
        )

    upper = max(
        float(stats.gamma.ppf(min(probability + 0.02, 1.0 - 1e-12), scenario.kappa + scenario.tau)),
        1.0,
    )
    while equation(upper) < 0.0:
        upper *= 2.0
    return float(optimize.brentq(equation, 1e-14, upper, xtol=1e-13, rtol=1e-13))


def generate_sample(
    scenario: Scenario,
    n: int,
    censoring: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    component = rng.random(n) < scenario.delta
    z = rng.gamma(scenario.kappa + component.astype(float) * scenario.tau, 1.0)
    y = (z / scenario.alpha) ** (1.0 / scenario.nu)
    if censoring <= 0.0:
        return y, np.empty(0, dtype=float), 0.0
    threshold_z = mixture_quantile_z(1.0 - censoring, scenario)
    threshold_y = (threshold_z / scenario.alpha) ** (1.0 / scenario.nu)
    censored_mask = y > threshold_y
    exact = y[~censored_mask]
    censored_values = np.full(int(np.sum(censored_mask)), threshold_y)
    return exact, censored_values, float(np.mean(censored_mask))


def make_starts(model: str, exact_y: np.ndarray, seed: int, count: int) -> list[np.ndarray]:
    templates = (
        {"delta": 0.35, "kappa": 1.00, "nu": 2.00, "tau": 1.00},
        {"delta": 0.18, "kappa": 0.55, "nu": 1.55, "tau": 0.30},
        {"delta": 0.55, "kappa": 0.75, "nu": 2.60, "tau": 2.50},
        {"delta": 0.78, "kappa": 1.40, "nu": 3.40, "tau": 1.40},
        {"delta": 0.50, "kappa": 0.35, "nu": 1.30, "tau": 4.00},
        {"delta": 0.08, "kappa": 1.80, "nu": 2.20, "tau": 0.18},
    )
    starts: list[np.ndarray] = []
    mean_y = max(float(np.mean(exact_y)), 1e-4)
    for template in templates[: max(1, count)]:
        parameters = complete_parameters(model, template)
        latent_mean = parameters["kappa"] + parameters["delta"] * parameters["tau"]
        alpha = latent_mean / max(float(np.mean(exact_y ** parameters["nu"])), 1e-8)
        parameters["alpha"] = float(np.clip(alpha, math.exp(-8.5), math.exp(1.5)))
        starts.append(natural_to_working(model, parameters))

    rng = np.random.default_rng(seed)
    while len(starts) < count:
        base = starts[len(starts) % max(len(starts), 1)].copy()
        starts.append(base + rng.normal(0.0, 0.35, len(base)))
    if not starts:
        parameters = complete_parameters(model, {"alpha": 1.0 / max(mean_y**2, 1e-8)})
        starts = [natural_to_working(model, parameters)]
    return starts[:count]


def numerical_hessian(function, point: np.ndarray, relative_step: float = 1.5e-4) -> np.ndarray:
    point = np.asarray(point, dtype=float)
    dimension = len(point)
    steps = relative_step * (1.0 + np.abs(point))
    hessian = np.zeros((dimension, dimension), dtype=float)
    center = float(function(point))
    for i in range(dimension):
        ei = np.zeros(dimension)
        ei[i] = steps[i]
        hessian[i, i] = (
            function(point + ei) - 2.0 * center + function(point - ei)
        ) / steps[i] ** 2
        for j in range(i + 1, dimension):
            ej = np.zeros(dimension)
            ej[j] = steps[j]
            value = (
                function(point + ei + ej)
                - function(point + ei - ej)
                - function(point - ei + ej)
                + function(point - ei - ej)
            ) / (4.0 * steps[i] * steps[j])
            hessian[i, j] = value
            hessian[j, i] = value
    return hessian


def fit_model(
    model: str,
    exact_y: np.ndarray,
    censored_y: np.ndarray,
    seed: int,
    starts_count: int = 4,
    calculate_information: bool = False,
    initial_parameters: dict[str, float] | None = None,
) -> dict:
    bounds = [WORKING_BOUNDS[name] for name in MODEL_FREE[model]]

    def objective(vector: np.ndarray) -> float:
        value = log_likelihood_y(exact_y, censored_y, working_to_natural(model, vector))
        return -value if np.isfinite(value) else 1e100

    starts = make_starts(model, exact_y, seed, starts_count)
    if initial_parameters is not None:
        starts = [natural_to_working(model, initial_parameters)] + starts
        starts = starts[:starts_count]
    start_time = time.perf_counter()
    results = []
    for start in starts:
        result = optimize.minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 1500, "ftol": 1e-11, "gtol": 2e-6, "maxls": 40},
        )
        results.append(result)
    elapsed = time.perf_counter() - start_time
    finite = [result for result in results if np.isfinite(result.fun)]
    if not finite:
        return {"model": model, "converged": False, "logLik": -np.inf, "runtime": elapsed}
    best = min(finite, key=lambda item: item.fun)
    parameters = working_to_natural(model, best.x)
    gradient_max = float(np.max(np.abs(best.jac))) if best.jac is not None else np.inf
    bounds_array = np.asarray(bounds, dtype=float)
    bound_distance = np.min(
        np.concatenate((best.x - bounds_array[:, 0], bounds_array[:, 1] - best.x))
    )
    converged = bool(best.success and np.isfinite(best.fun) and gradient_max < 5e-3 and bound_distance > 1e-5)
    output = {
        **parameters,
        "model": model,
        "converged": converged,
        "optimizer_success": bool(best.success),
        "logLik": -float(best.fun),
        "single_logLik": -float(finite[0].fun),
        "multistart_gain": max(float(finite[0].fun - best.fun), 0.0),
        "gradient_max": gradient_max,
        "bound_distance": float(bound_distance),
        "function_evaluations": int(sum(result.nfev for result in results)),
        "runtime": elapsed,
        "working": best.x,
        "information_positive": False,
        "information_condition": np.nan,
        "se_working": None,
        "se_natural": None,
    }
    if calculate_information and np.isfinite(best.fun):
        try:
            information = numerical_hessian(objective, best.x)
            eigenvalues = np.linalg.eigvalsh(information)
            positive = bool(np.all(eigenvalues > 1e-7))
            condition = float(np.linalg.cond(information))
            output["information_positive"] = positive
            output["information_condition"] = condition
            if positive and np.isfinite(condition) and condition < 1e14:
                covariance_working = np.linalg.inv(information)
                se_working = np.sqrt(np.maximum(np.diag(covariance_working), 0.0))
                derivatives = working_derivatives(model, parameters)
                output["se_working"] = se_working
                output["se_natural"] = derivatives * se_working
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
    return output


def truth_dict(scenario: Scenario) -> dict[str, float]:
    return {
        "alpha": scenario.alpha,
        "delta": scenario.delta,
        "kappa": scenario.kappa,
        "nu": scenario.nu,
        "tau": scenario.tau,
    }


def estimation_task(task: tuple) -> list[dict]:
    (
        scenario_name,
        n,
        censoring,
        replication,
        starts_count,
        include_complete_case,
        calculate_information,
        use_generating_start,
    ) = task
    scenario = SCENARIO_MAP[scenario_name]
    seed_sequence = np.random.SeedSequence(
        [BASE_SEED, int(scenario_name[1:]), n, int(round(100 * censoring)), replication, 1]
    )
    rng = np.random.default_rng(seed_sequence)
    exact_y, censored_y, realized = generate_sample(scenario, n, censoring, rng)
    rows = []
    methods = [("CML", censored_y)]
    if include_complete_case:
        methods.append(("CC", np.empty(0, dtype=float)))
    for method, censored in methods:
        fit = fit_model(
            scenario.model,
            exact_y,
            censored,
            int(seed_sequence.generate_state(1)[0]) + (0 if method == "CML" else 37),
            starts_count=starts_count,
            calculate_information=(method == "CML" and calculate_information),
            initial_parameters=(truth_dict(scenario) if use_generating_start else None),
        )
        base = {
            "scenario": scenario.name,
            "generating_model": scenario.model,
            "n": n,
            "target_censoring": censoring,
            "realized_censoring": realized,
            "replication": replication,
            "method": method,
            "n_exact": len(exact_y),
            "n_censored": len(censored_y),
            "converged": fit.get("converged", False),
            "optimizer_success": fit.get("optimizer_success", False),
            "bound_distance": fit.get("bound_distance", np.nan),
            "information_positive": fit.get("information_positive", False),
            "information_condition": fit.get("information_condition", np.nan),
            "logLik": fit.get("logLik", -np.inf),
            "multistart_gain": fit.get("multistart_gain", np.nan),
            "gradient_max": fit.get("gradient_max", np.nan),
            "function_evaluations": fit.get("function_evaluations", 0),
            "runtime": fit.get("runtime", np.nan),
        }
        true = truth_dict(scenario)
        se_natural = fit.get("se_natural")
        se_working = fit.get("se_working")
        true_working = natural_to_working(scenario.model, true)
        for index, parameter in enumerate(MODEL_FREE[scenario.model]):
            estimate = fit.get(parameter, np.nan)
            natural_se = (
                float(se_natural[index]) if se_natural is not None and index < len(se_natural) else np.nan
            )
            coverage = np.nan
            interval_length = np.nan
            if method == "CML" and se_working is not None:
                lower_w = fit["working"][index] - 1.959963984540054 * se_working[index]
                upper_w = fit["working"][index] + 1.959963984540054 * se_working[index]
                coverage = float(lower_w <= true_working[index] <= upper_w)
                low_vector = fit["working"].copy()
                up_vector = fit["working"].copy()
                low_vector[index] = lower_w
                up_vector[index] = upper_w
                lower_n = working_to_natural(scenario.model, low_vector)[parameter]
                upper_n = working_to_natural(scenario.model, up_vector)[parameter]
                interval_length = upper_n - lower_n
            rows.append(
                {
                    **base,
                    "parameter": parameter,
                    "truth": true[parameter],
                    "estimate": estimate,
                    "standard_error": natural_se,
                    "covered": coverage,
                    "interval_length": interval_length,
                }
            )
    return rows


def selection_task(task: tuple) -> dict:
    scenario_name, n, censoring, replication, starts_count = task
    scenario = SCENARIO_MAP[scenario_name]
    seed_sequence = np.random.SeedSequence(
        [BASE_SEED, int(scenario_name[1:]), n, int(round(100 * censoring)), replication, 2]
    )
    rng = np.random.default_rng(seed_sequence)
    exact_y, censored_y, realized = generate_sample(scenario, n, censoring, rng)
    fits = []
    for model_index, model in enumerate(MODELS):
        fit = fit_model(
            model,
            exact_y,
            censored_y,
            int(seed_sequence.generate_state(1)[0]) + 101 * model_index,
            starts_count=starts_count,
            calculate_information=False,
        )
        p = len(MODEL_FREE[model])
        fit["BIC"] = p * math.log(n) - 2.0 * fit.get("logLik", -np.inf)
        fit["parameters"] = p
        fits.append(fit)
    finite = [fit for fit in fits if np.isfinite(fit["BIC"])]
    minimum = min(fit["BIC"] for fit in finite)
    eligible = [fit for fit in finite if fit["BIC"] - minimum <= 2.0 + 1e-10]
    selected = min(eligible, key=lambda fit: (fit["parameters"], fit["BIC"]))
    return {
        "scenario": scenario.name,
        "generating_model": scenario.model,
        "n": n,
        "target_censoring": censoring,
        "realized_censoring": realized,
        "replication": replication,
        "selected_model": selected["model"],
        "exact_recovery": selected["model"] == scenario.model,
        "all_converged": all(fit.get("converged", False) for fit in fits),
        "selected_delta_BIC": selected["BIC"] - minimum,
        "total_runtime": sum(float(fit.get("runtime", 0.0)) for fit in fits),
    }


def run_parallel(function, tasks: list[tuple], workers: int) -> list:
    if workers == 1:
        return [function(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(function, tasks, chunksize=1))


def summarize_estimation(detail: pd.DataFrame) -> pd.DataFrame:
    keys = ["scenario", "generating_model", "n", "target_censoring", "method", "parameter"]
    rows = []
    for key, group in detail.groupby(keys, sort=True):
        valid = group[np.isfinite(group["estimate"])].copy()
        truth = float(group["truth"].iloc[0])
        estimates = valid["estimate"].to_numpy(dtype=float)
        bias = float(np.mean(estimates - truth)) if len(estimates) else np.nan
        rmse = float(np.sqrt(np.mean((estimates - truth) ** 2))) if len(estimates) else np.nan
        se_values = valid["standard_error"].dropna().to_numpy(dtype=float)
        covered = valid["covered"].dropna().to_numpy(dtype=float)
        lengths = valid["interval_length"].dropna().to_numpy(dtype=float)
        rows.append(
            {
                **dict(zip(keys, key)),
                "truth": truth,
                "mean": float(np.mean(estimates)) if len(estimates) else np.nan,
                "bias": bias,
                "relative_bias_percent": 100.0 * bias / truth,
                "RMSE": rmse,
                "relative_RMSE_percent": 100.0 * rmse / abs(truth),
                "ESD": float(np.std(estimates, ddof=1)) if len(estimates) > 1 else np.nan,
                "ASE": float(np.mean(se_values)) if len(se_values) else np.nan,
                "coverage": float(np.mean(covered)) if len(covered) else np.nan,
                "average_interval_length": float(np.mean(lengths)) if len(lengths) else np.nan,
                "convergence_percent": 100.0 * float(group["converged"].mean()),
                "positive_information_percent": 100.0 * float(group["information_positive"].mean()),
                "mean_realized_censoring": float(group["realized_censoring"].mean()),
                "median_runtime": float(group["runtime"].median()),
                "median_function_evaluations": float(group["function_evaluations"].median()),
                "multistart_improvement_percent": 100.0 * float((group["multistart_gain"] > 1e-6).mean()),
                "replications": int(group["replication"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def summarize_selection(detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["scenario", "generating_model", "n", "target_censoring"]
    accuracy = (
        detail.groupby(keys, as_index=False)
        .agg(
            recovery_percent=("exact_recovery", lambda x: 100.0 * np.mean(x)),
            all_models_converged_percent=("all_converged", lambda x: 100.0 * np.mean(x)),
            mean_realized_censoring=("realized_censoring", "mean"),
            median_total_runtime=("total_runtime", "median"),
            replications=("replication", "nunique"),
        )
    )
    confusion = (
        detail.groupby(keys + ["selected_model"], as_index=False)
        .size()
        .rename(columns={"size": "selection_count"})
    )
    confusion["selection_percent"] = 100.0 * confusion["selection_count"] / confusion.groupby(keys)[
        "selection_count"
    ].transform("sum")
    return accuracy, confusion


def parse_scenarios(value: str) -> list[str]:
    if value.lower() == "all":
        return [scenario.name for scenario in SCENARIOS]
    names = [item.strip().upper() for item in value.split(",") if item.strip()]
    unknown = sorted(set(names) - set(SCENARIO_MAP))
    if unknown:
        raise ValueError(f"Unknown scenarios: {unknown}")
    return names


def parse_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("estimation", "selection", "both"), default="both")
    parser.add_argument("--scenarios", default="all")
    parser.add_argument("--sample-sizes", default="100,250,500,1000")
    parser.add_argument("--censoring", default="0,0.2,0.4")
    parser.add_argument("--replications", type=int, default=2000)
    parser.add_argument("--selection-replications", type=int, default=1000)
    parser.add_argument("--starts", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--include-complete-case", action="store_true")
    parser.add_argument("--calculate-information", action="store_true")
    parser.add_argument("--use-generating-start", action="store_true")
    parser.add_argument("--tag", default="full")
    arguments = parser.parse_args()

    scenarios = parse_scenarios(arguments.scenarios)
    sample_sizes = parse_ints(arguments.sample_sizes)
    censoring_levels = parse_floats(arguments.censoring)

    if arguments.experiment in ("estimation", "both"):
        tasks = [
            (
                scenario,
                n,
                censoring,
                replication,
                arguments.starts,
                arguments.include_complete_case,
                arguments.calculate_information,
                arguments.use_generating_start,
            )
            for scenario in scenarios
            for n in sample_sizes
            for censoring in censoring_levels
            for replication in range(1, arguments.replications + 1)
        ]
        nested_rows = run_parallel(estimation_task, tasks, arguments.workers)
        rows = [row for collection in nested_rows for row in collection]
        detail = pd.DataFrame(rows)
        detail.to_csv(OUT / f"estimation_detail_{arguments.tag}.csv", index=False)
        summarize_estimation(detail).to_csv(
            OUT / f"estimation_summary_{arguments.tag}.csv", index=False
        )

    if arguments.experiment in ("selection", "both"):
        tasks = [
            (scenario, n, censoring, replication, arguments.starts)
            for scenario in scenarios
            for n in sample_sizes
            for censoring in censoring_levels
            for replication in range(1, arguments.selection_replications + 1)
        ]
        rows = run_parallel(selection_task, tasks, arguments.workers)
        detail = pd.DataFrame(rows)
        detail.to_csv(OUT / f"selection_detail_{arguments.tag}.csv", index=False)
        accuracy, confusion = summarize_selection(detail)
        accuracy.to_csv(OUT / f"selection_accuracy_{arguments.tag}.csv", index=False)
        confusion.to_csv(OUT / f"selection_confusion_{arguments.tag}.csv", index=False)


if __name__ == "__main__":
    main()
