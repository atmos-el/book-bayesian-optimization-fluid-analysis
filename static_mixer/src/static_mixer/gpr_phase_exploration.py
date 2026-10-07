"""Reusable Gaussian-process exploration of the baffle phase offset."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .case import Case
from .evaluator import Evaluator
from .geometry import GeometryBuilder
from .solver import Solver


FEATURES = (
    "baffle_count",
    "baffle_first_length",
    "baffle_last_length",
    "baffle_stagger",
    "baffle_angle",
)
LOWER = np.array([3.0, 0.05, 0.05, 0.0, 0.0])
UPPER = np.array([6.0, 0.40, 0.40, 1.0, 45.0])


def _scale(values: np.ndarray) -> np.ndarray:
    return (values - LOWER) / (UPPER - LOWER)


def _matern52(x1: np.ndarray, x2: np.ndarray, length_scales: np.ndarray) -> np.ndarray:
    delta = (x1[:, None, :] - x2[None, :, :]) / length_scales
    distance = np.sqrt(np.sum(delta * delta, axis=2))
    root5_distance = np.sqrt(5.0) * distance
    return (1.0 + root5_distance + 5.0 * distance**2 / 3.0) * np.exp(-root5_distance)


@dataclass
class GaussianProcess:
    """Small serializable Matérn-5/2 GP for deterministic CAE responses."""

    x: np.ndarray
    y_mean: float
    y_scale: float
    y_standardized: np.ndarray
    length_scales: np.ndarray
    noise: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> "GaussianProcess":
        y_mean = float(np.mean(y))
        y_scale = float(np.std(y)) or 1.0
        standardized = (y - y_mean) / y_scale

        def negative_log_likelihood(parameters: np.ndarray) -> float:
            length_scales = np.exp(parameters[:-1])
            noise = float(np.exp(parameters[-1]))
            covariance = _matern52(x, x, length_scales)
            covariance.flat[:: len(x) + 1] += noise**2 + 1e-8
            try:
                factor = cho_factor(covariance, lower=True, check_finite=False)
                alpha = cho_solve(factor, standardized, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12
            return float(
                0.5 * standardized @ alpha
                + np.sum(np.log(np.diag(factor[0])))
                + 0.5 * len(x) * np.log(2.0 * np.pi)
            )

        starts = (
            np.log([0.3, 0.3, 0.3, 0.3, 0.3, 0.01]),
            np.log([0.7, 0.7, 0.7, 0.7, 0.7, 0.03]),
            np.log([0.15, 0.5, 0.5, 0.5, 0.5, 0.01]),
        )
        bounds = [(np.log(0.03), np.log(5.0))] * x.shape[1]
        bounds.append((np.log(1e-4), np.log(0.5)))
        fits = [minimize(negative_log_likelihood, start, method="L-BFGS-B", bounds=bounds)
                for start in starts]
        best = min(fits, key=lambda result: result.fun)
        return cls(
            x=x,
            y_mean=y_mean,
            y_scale=y_scale,
            y_standardized=standardized,
            length_scales=np.exp(best.x[:-1]),
            noise=float(np.exp(best.x[-1])),
        )

    def predict(self, x_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        covariance = _matern52(self.x, self.x, self.length_scales)
        covariance.flat[:: len(self.x) + 1] += self.noise**2 + 1e-8
        factor = cho_factor(covariance, lower=True, check_finite=False)
        cross = _matern52(self.x, x_new, self.length_scales)
        alpha = cho_solve(factor, self.y_standardized, check_finite=False)
        mean = cross.T @ alpha
        solved = cho_solve(factor, cross, check_finite=False)
        variance = np.maximum(1.0 - np.sum(cross * solved, axis=0), 0.0)
        return self.y_mean + self.y_scale * mean, self.y_scale * np.sqrt(variance)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            x=self.x,
            y_mean=self.y_mean,
            y_scale=self.y_scale,
            y_standardized=self.y_standardized,
            length_scales=self.length_scales,
            noise=self.noise,
            lower=LOWER,
            upper=UPPER,
            features=np.asarray(FEATURES),
        )

    @classmethod
    def load(cls, path: Path) -> "GaussianProcess":
        """Restore a fitted model without refitting the optimization data."""
        saved = np.load(path)
        return cls(
            x=saved["x"],
            y_mean=float(saved["y_mean"]),
            y_scale=float(saved["y_scale"]),
            y_standardized=saved["y_standardized"],
            length_scales=saved["length_scales"],
            noise=float(saved["noise"]),
        )


def _validation_cases(study: Path, reference: pd.Series) -> pd.DataFrame:
    output = study / "phase_validation"
    base_case = study / "runs" / reference["case"]
    base_config = json.loads((base_case / "input.json").read_text())
    records = [{
        "baffle_stagger": 0.0,
        "mixing_index": reference["mixing_index"],
        "pressure_drop_Pa": reference["pressure_drop_Pa"],
        "case": reference["case"],
    }]
    for phase in (0.25, 0.50, 0.75, 1.00):
        name = f"bo_00041_phase_{phase:.2f}".replace(".", "p")
        path = output / name
        metrics_path = path / "evaluation" / "metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
        else:
            config = copy.deepcopy(base_config)
            config["geometry"]["baffle_stagger"] = phase
            case = Case.from_config(path, config)
            GeometryBuilder().build(case)
            Solver().run(case)
            metrics = Evaluator().run(case)
        records.append({
            "baffle_stagger": phase,
            "mixing_index": metrics["mixing_index"],
            "pressure_drop_Pa": metrics["pressure_drop_Pa"],
            "case": name,
        })
    validation = pd.DataFrame(records)
    validation.to_csv(output / "phase_validation.csv", index=False)
    return validation


def _render(
    phase: np.ndarray,
    original_predictions: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    updated_predictions: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    validation: pd.DataFrame,
    output: Path,
) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    figure, axes = plt.subplots(2, 1, figsize=(8.8, 7.2), sharex=True)
    series = (
        (axes[0], original_predictions[0], updated_predictions[0],
         "Mixing index M [-]", validation["mixing_index"]),
        (axes[1], original_predictions[1], updated_predictions[1],
         "Pressure drop Δp [Pa]", validation["pressure_drop_Pa"]),
    )
    for axis, original, updated, label, observed in series:
        original_mean, _ = original
        mean, standard_deviation = updated
        axis.plot(phase, original_mean, color="#777777", linewidth=1.5,
                  linestyle="--", label="64-case GP mean")
        axis.plot(phase, mean, color="#2166ac", linewidth=2,
                  label="Updated GP mean")
        axis.fill_between(
            phase,
            mean - 1.96 * standard_deviation,
            mean + 1.96 * standard_deviation,
            color="#67a9cf",
            alpha=0.28,
            label="Updated GP 95% interval",
        )
        axis.scatter(validation["baffle_stagger"], observed, color="#d73027",
                     edgecolor="white", s=58, zorder=4, label="CAE validation")
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.25)
    axes[0].axhline(0.8, color="#555555", linestyle="--", linewidth=1.1,
                    label="Constraint M=0.80")
    axes[0].legend(loc="best", ncol=2, fontsize=8)
    axes[1].legend(loc="best", fontsize=8)
    axes[1].set_xlabel("Upper/lower baffle phase offset (baffle_stagger) [-]")
    figure.suptitle("Local GP exploration around bo_00041")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    study = Path("studies/static-mixer-bo-64-m080-penalty")
    data = pd.read_csv(study / "bo_samples.csv")
    x = _scale(data.loc[:, FEATURES].to_numpy(dtype=float))
    mixing_gp = GaussianProcess.fit(x, data["mixing_index"].to_numpy(dtype=float))
    pressure_gp = GaussianProcess.fit(x, data["pressure_drop_Pa"].to_numpy(dtype=float))
    models = study / "surrogate_models"
    mixing_gp.save(models / "mixing_index_gp.npz")
    pressure_gp.save(models / "pressure_drop_gp.npz")

    reference = data.loc[data["case"] == "bo_00041"].iloc[0]
    phase = np.linspace(0.0, 1.0, 201)
    sweep = np.tile(reference.loc[list(FEATURES)].to_numpy(dtype=float), (len(phase), 1))
    sweep[:, FEATURES.index("baffle_stagger")] = phase
    sweep = _scale(sweep)
    mixing_prediction = mixing_gp.predict(sweep)
    pressure_prediction = pressure_gp.predict(sweep)
    predictions = pd.DataFrame({
        "baffle_stagger": phase,
        "mixing_mean": mixing_prediction[0],
        "mixing_std": mixing_prediction[1],
        "pressure_mean_Pa": pressure_prediction[0],
        "pressure_std_Pa": pressure_prediction[1],
    })
    predictions.to_csv(study / "phase_sweep_gp.csv", index=False)
    validation = _validation_cases(study, reference)
    added = validation.loc[validation["baffle_stagger"] > 0].copy()
    added_x = np.tile(reference.loc[list(FEATURES)].to_numpy(dtype=float), (len(added), 1))
    added_x[:, FEATURES.index("baffle_stagger")] = added["baffle_stagger"].to_numpy()
    augmented_x = np.vstack((x, _scale(added_x)))
    updated_mixing_gp = GaussianProcess.fit(
        augmented_x,
        np.concatenate((data["mixing_index"].to_numpy(dtype=float),
                        added["mixing_index"].to_numpy(dtype=float))),
    )
    updated_pressure_gp = GaussianProcess.fit(
        augmented_x,
        np.concatenate((data["pressure_drop_Pa"].to_numpy(dtype=float),
                        added["pressure_drop_Pa"].to_numpy(dtype=float))),
    )
    updated_mixing_gp.save(models / "mixing_index_gp_with_phase_validation.npz")
    updated_pressure_gp.save(models / "pressure_drop_gp_with_phase_validation.npz")
    updated_predictions = (
        updated_mixing_gp.predict(sweep),
        updated_pressure_gp.predict(sweep),
    )
    _render(
        phase,
        (mixing_prediction, pressure_prediction),
        updated_predictions,
        validation,
        study / "diagnostics" / "gpr_phase_exploration.png",
    )
    print(validation.to_string(index=False))
    print("mixing length scales:", mixing_gp.length_scales)
    print("pressure length scales:", pressure_gp.length_scales)


if __name__ == "__main__":
    main()
