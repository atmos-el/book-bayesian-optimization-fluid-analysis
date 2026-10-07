#!/usr/bin/env python3
"""Constrained Bayesian optimization using Optuna's GP sampler."""
import argparse
import copy
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import optuna
import pandas as pd

from .case import Case
from .evaluator import Evaluator
from .optimization_visualization import plot_tradeoff
from .geometry import GeometryBuilder
from .solver import Solver

ROOT = Path.cwd().resolve()


def result_parameter_name(config_path: str) -> str:
    """Return the concise CSV column name for a dotted case-config path."""
    return config_path.rsplit(".", 1)[-1]


def constraints(trial: optuna.trial.FrozenTrial) -> tuple[float, ...]:
    """Return non-positive values for feasible trials."""
    return tuple(trial.user_attrs.get("constraints", (1.0,)))


@dataclass
class OpenFoamObjective:
    """Generate, solve, and evaluate one Optuna trial."""

    base_config: dict
    runs: Path
    design_variables: dict
    minimum_mixing: float | None
    initial_trials: int
    infeasible_penalty_base: float
    infeasible_penalty_scale: float

    def __call__(self, trial: optuna.Trial) -> float:
        name = f"bo_{trial.number + 1:05d}"
        path = self.runs / name
        if path.exists():
            shutil.rmtree(path)

        config = copy.deepcopy(self.base_config)
        for config_path, bounds in self.design_variables.items():
            if bounds["type"] == "int":
                value = trial.suggest_int(
                    config_path, int(bounds["low"]), int(bounds["high"])
                )
            elif bounds["type"] == "float":
                value = trial.suggest_float(
                    config_path, float(bounds["low"]), float(bounds["high"])
                )
            else:
                raise ValueError(
                    f"Unknown design-variable type for {config_path}: "
                    f"{bounds['type']!r}"
                )

            keys = config_path.split(".")
            target = config
            for key in keys[:-1]:
                target = target[key]
            if keys[-1] not in target:
                raise KeyError(f"Unknown case-config path: {config_path}")
            target[keys[-1]] = value

        try:
            case = Case.from_config(path, config)
            GeometryBuilder().build(case)
            Solver().run(case)
            metrics = Evaluator().run(case)
        except Exception as error:
            trial.set_user_attr("status", f"failed: {type(error).__name__}")
            trial.set_user_attr("case", name)
            print(f"[failed] {name}: {error}", flush=True)
            raise

        status = "ok"
        print(
            f"[completed] {name}: M={metrics['mixing_index']:.3f}, "
            f"deltaP={metrics['pressure_drop_Pa']:.3f} Pa",
            flush=True,
        )

        trial.set_user_attr("status", status)
        trial.set_user_attr(
            "stage", "initial" if trial.number < self.initial_trials else "adaptive"
        )
        violation = None
        if self.minimum_mixing is not None:
            violation = self.minimum_mixing - metrics["mixing_index"]
            trial.set_user_attr("constraints", (violation,))
        for key, value in metrics.items():
            trial.set_user_attr(key, value)
        objective = metrics["pressure_drop_Pa"]
        if violation is not None and violation > 0:
            objective = (
                self.infeasible_penalty_base
                + self.infeasible_penalty_scale * violation
            )
        trial.set_user_attr("optimization_objective", objective)
        return objective


def main() -> None:
    # Load optimization settings.
    parser = argparse.ArgumentParser()
    parser.add_argument("opt_config", type=Path)
    args = parser.parse_args()

    opt_path = args.opt_config.resolve()
    opt_config = json.loads(opt_path.read_text())
    initial_trials = int(opt_config["initial_trials"])
    iterations = int(opt_config["iterations"])
    configured_minimum = opt_config.get("minimum_mixing")
    minimum_mixing = (
        None if configured_minimum is None else float(configured_minimum)
    )
    infeasible_penalty_base = float(opt_config["infeasible_penalty_base"])
    infeasible_penalty_scale = float(opt_config["infeasible_penalty_scale"])
    if min(initial_trials, iterations) < 1:
        parser.error("trial counts must be positive")
    if minimum_mixing is not None and not 0 < minimum_mixing <= 1:
        parser.error("minimum_mixing must be in (0, 1]")
    if min(infeasible_penalty_base, infeasible_penalty_scale) <= 0:
        parser.error("infeasible penalties must be positive")

    # Prepare the Study directory.
    study_name = opt_config["study_name"]
    output = ROOT / "studies" / study_name
    runs = output / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    # Create or resume the Optuna Study.
    sampler_arguments = dict(
        seed=int(opt_config["seed"]),
        n_startup_trials=initial_trials,
        deterministic_objective=True,
    )
    if minimum_mixing is not None:
        sampler_arguments["constraints_func"] = constraints
    sampler = optuna.samplers.GPSampler(**sampler_arguments)
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{output / 'study.db'}",
        sampler=sampler,
        direction="minimize",
        load_if_exists=True,
    )

    # Run the missing trials up to the configured total.
    case_config_path = opt_path.parent / opt_config["case_config"]
    case_config = json.loads(case_config_path.read_text())
    objective = OpenFoamObjective(
        case_config,
        runs,
        opt_config["design_variables"],
        minimum_mixing,
        initial_trials,
        infeasible_penalty_base,
        infeasible_penalty_scale,
    )
    target = initial_trials + iterations
    completed = len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
    study.optimize(
        objective,
        n_trials=max(0, target - completed),
        catch=(Exception,),
    )

    # Collect completed trials in one table.
    records = []
    for trial in study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
        parameters = {
            result_parameter_name(path): value
            for path, value in trial.params.items()
        }
        records.append({
            "sample": trial.number + 1,
            "case": f"bo_{trial.number + 1:05d}",
            "stage": trial.user_attrs["stage"],
            "status": trial.user_attrs["status"],
            **parameters,
            "mixing_index": trial.user_attrs["mixing_index"],
            "pressure_drop_Pa": trial.user_attrs["pressure_drop_Pa"],
            "outlet_mean": trial.user_attrs["outlet_mean"],
            "outlet_std": trial.user_attrs["outlet_std"],
        })
    columns = [
        "sample", "case", "stage", "status",
        *(result_parameter_name(path) for path in opt_config["design_variables"]),
        "mixing_index", "pressure_drop_Pa", "outlet_mean", "outlet_std",
    ]
    results = pd.DataFrame.from_records(records, columns=columns)
    results.sort_values("sample", inplace=True)

    # Save the table and Pareto plot.
    results.to_csv(output / "bo_samples.csv", index=False)
    successful = results[results["status"] == "ok"]
    plot_tradeoff(successful, output / "bo_tradeoff.png")

    # Report the lowest-pressure feasible case.
    if minimum_mixing is None:
        best = successful.loc[successful["pressure_drop_Pa"].idxmin()]
        print(
            f"Best unconstrained case: {best['case']} "
            f"M={best['mixing_index']:.3f}, "
            f"deltaP={best['pressure_drop_Pa']:.3f} Pa"
        )
    else:
        feasible = successful[successful["mixing_index"] >= minimum_mixing]
        if feasible.empty:
            print("No feasible case found")
        else:
            best = feasible.loc[feasible["pressure_drop_Pa"].idxmin()]
            print(
                f"Best feasible case: {best['case']} "
                f"M={best['mixing_index']:.3f}, "
                f"deltaP={best['pressure_drop_Pa']:.3f} Pa"
            )


if __name__ == "__main__":
    main()
