"""Minimal two-dimensional Bayesian optimization with Optuna."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import optuna
import torch
from optuna._gp.acqf import logei
from optuna.samplers._gp.sampler import _standardize_values


SNAPSHOT_STEPS = (4, 10, 20, 30)


def branin(x1: float, x2: float) -> float:
    """Branin function: three global minima with f(x) about 0.397887."""
    a = 1.0
    b = 5.1 / (4.0 * np.pi**2)
    c = 5.0 / np.pi
    r = 6.0
    s = 10.0
    t = 1.0 / (8.0 * np.pi)
    return float(a * (x2 - b * x1**2 + c * x1 - r) ** 2
                 + s * (1.0 - t) * np.cos(x1) + s)


def objective(trial: optuna.Trial) -> float:
    x1 = trial.suggest_float("x1", -5.0, 10.0)
    x2 = trial.suggest_float("x2", 0.0, 15.0)
    return branin(x1, x2)


def plot_history(study: optuna.Study, output: Path) -> None:
    x1 = np.linspace(-5.0, 10.0, 300)
    x2 = np.linspace(0.0, 15.0, 300)
    xx1, xx2 = np.meshgrid(x1, x2)
    zz = np.vectorize(branin)(xx1, xx2)
    trials = study.best_trials or [study.best_trial]
    completed = [t for t in study.trials if t.value is not None]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    true_log = np.log10(zz + 1.0)
    function_levels = np.linspace(0.0, float(np.max(true_log)), 11)
    contour = axes[0].contourf(
        xx1, xx2, true_log, levels=function_levels, cmap="viridis"
    )
    axes[0].contour(
        xx1, xx2, true_log, levels=function_levels,
        colors="white", linewidths=0.45, alpha=0.7,
    )
    axes[0].scatter(
        [trial.params["x1"] for trial in completed],
        [trial.params["x2"] for trial in completed],
        s=20, facecolor="white", edgecolor="black", linewidth=0.55, zorder=3,
        label="observations",
    )
    best = trials[0]
    axes[0].scatter(best.params["x1"], best.params["x2"], marker="*", s=220,
                    color="red", edgecolor="white", linewidth=1.0, label="best observed")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set(xlabel="$x_1$", ylabel="$x_2$", title="True function and sample locations")
    axes[0].legend(loc="upper right")
    figure.colorbar(contour, ax=axes[0], label="$\\log_{10}(f+1)$")

    values = np.asarray([trial.value for trial in completed], dtype=float)
    axes[1].plot(range(1, len(values) + 1), np.minimum.accumulate(values),
                 color="#1769aa", marker="o", markersize=3)
    axes[1].axhline(0.397887, color="#d95f02", linestyle="--", label="global minimum")
    axes[1].set(xlabel="Trial", ylabel="Best objective", title="Optimization history",
                yscale="log")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def evaluate_snapshot(
    sampler: optuna.samplers.GPSampler,
    completed: list[optuna.trial.FrozenTrial],
    proposed: dict[str, float],
    resolution: int = 180,
) -> dict[str, np.ndarray | int]:
    """Evaluate Optuna's fitted GP and logEI on a regular two-dimensional grid."""
    x1 = np.linspace(-5.0, 10.0, resolution)
    x2 = np.linspace(0.0, 15.0, resolution)
    xx1, xx2 = np.meshgrid(x1, x2)
    normalized = np.column_stack(((xx1.ravel() + 5.0) / 15.0, xx2.ravel() / 15.0))

    gpr = sampler._gprs_cache_list[0]  # The GP fitted for the proposal just returned by Optuna.
    with torch.no_grad():
        mean_z, variance_z = gpr.posterior(torch.from_numpy(normalized))
        scores = -np.asarray([trial.value for trial in completed], dtype=float)
        standardized, score_mean, score_std = _standardize_values(scores[:, None])
        acquisition = logei(
            mean=mean_z,
            var=variance_z + 1.0e-12,
            f0=float(standardized.max()),
        )

    scale = float(score_std[0])
    predicted_objective = -(mean_z.numpy() * scale + float(score_mean[0]))
    objective_variance = variance_z.numpy() * scale**2
    true_objective = np.vectorize(branin)(xx1, xx2)
    observed = np.asarray([[t.params["x1"], t.params["x2"]] for t in completed])
    log_acquisition = acquisition.numpy().reshape(xx1.shape)
    relative_ei = np.exp(log_acquisition - np.max(log_acquisition))
    return {
        "step": len(completed),
        "x1": xx1,
        "x2": xx2,
        "mean": predicted_objective.reshape(xx1.shape),
        "true": true_objective,
        "variance": objective_variance.reshape(xx1.shape),
        "acquisition": relative_ei,
        "observed": observed,
        "proposed": np.asarray([proposed["x1"], proposed["x2"]]),
    }


def plot_snapshots(snapshots: list[dict[str, np.ndarray | int]], output: Path) -> None:
    """Compare the true function, GP prediction, and absolute error at four stages."""
    figure = plt.figure(figsize=(13.8, 9.7), constrained_layout=True)
    grid = figure.add_gridspec(3, 5, width_ratios=(1, 1, 1, 1, 0.055))
    axes = np.asarray([
        [figure.add_subplot(grid[row, column]) for column in range(4)]
        for row in range(3)
    ])
    colorbar_axes = [figure.add_subplot(grid[row, 4]) for row in range(3)]
    for axis in axes.flat:
        axis.set_xlim(-5.0, 10.0)
        axis.set_ylim(0.0, 15.0)
    for snapshot in snapshots:
        snapshot["true_log"] = np.log10(np.asarray(snapshot["true"]) + 1.0)
        snapshot["mean_log"] = np.log10(np.clip(np.asarray(snapshot["mean"]), 0.0, None) + 1.0)
        snapshot["error_log"] = np.abs(snapshot["mean_log"] - snapshot["true_log"])

    function_max = max(
        max(float(np.max(snapshot["true_log"])), float(np.max(snapshot["mean_log"])))
        for snapshot in snapshots
    )
    error_max = max(float(np.max(snapshot["error_log"])) for snapshot in snapshots)
    function_levels = np.linspace(0.0, function_max, 11)
    error_levels = np.linspace(0.0, error_max, 11)

    for column in range(3):
        axes[0, column].set_visible(False)

    true_snapshot = snapshots[-1]
    true_contour = axes[0, 3].contourf(
        true_snapshot["x1"], true_snapshot["x2"], true_snapshot["true_log"],
        levels=function_levels, cmap="viridis",
    )
    axes[0, 3].contour(
        true_snapshot["x1"], true_snapshot["x2"], true_snapshot["true_log"],
        levels=function_levels, colors="white", linewidths=0.45, alpha=0.7,
    )
    axes[0, 3].set_aspect("equal", adjustable="box")
    axes[0, 3].set_title("True function")
    axes[0, 3].set_xlabel("$x_1$")
    axes[0, 3].set_ylabel("$x_2$")

    for column, snapshot in enumerate(snapshots):
        xx1 = snapshot["x1"]
        xx2 = snapshot["x2"]
        observed = snapshot["observed"]
        fields = (
            (snapshot["mean_log"], function_levels),
            (snapshot["error_log"], error_levels),
        )
        for row, (field, levels) in enumerate(fields, start=1):
            axis = axes[row, column]
            contour = axis.contourf(
                xx1, xx2, field, levels=levels,
                cmap="viridis" if row == 1 else "plasma",
            )
            axis.contour(
                xx1, xx2, field,
                levels=function_levels if row == 1 else error_levels,
                colors="white", linewidths=0.45, alpha=0.7,
            )
            if row == 1:
                axis.scatter(observed[:, 0], observed[:, 1], s=20, facecolor="white",
                             edgecolor="black", linewidth=0.55, zorder=3)
            axis.set_aspect("equal", adjustable="box")
            if row == 1:
                axis.set_title(f"After {snapshot['step']} trials")
            if row == 2:
                axis.set_xlabel("$x_1$")
            if column == 0:
                axis.set_ylabel(("GP prediction\n$x_2$",
                                 "Log-space error\n$x_2$")[row - 1])

    figure.colorbar(true_contour, cax=colorbar_axes[0],
                    label="$\\log_{10}(f+1)$")
    figure.colorbar(axes[1, 0].collections[0], cax=colorbar_axes[1],
                    label="$\\log_{10}(\\hat{f}+1)$")
    figure.colorbar(axes[2, 0].collections[0], cax=colorbar_axes[2],
                    label="Log-space absolute error")
    # Freeze the layout, then frame the reference true-function panel.
    figure.canvas.draw()
    figure.set_layout_engine("none")
    renderer = figure.canvas.get_renderer()
    bbox = axes[0, 3].get_tightbbox(renderer).transformed(figure.transFigure.inverted())
    pad = 0.006
    figure.add_artist(Rectangle(
        (bbox.x0 - pad, bbox.y0 - pad), bbox.width + 2 * pad, bbox.height + 2 * pad,
        transform=figure.transFigure, fill=False, edgecolor="red",
        linestyle="--", linewidth=1.6, zorder=10,
    ))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190)
    plt.close(figure)


def main() -> None:
    sampler = optuna.samplers.GPSampler(seed=42, n_startup_trials=4)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    snapshots = []
    for _ in range(31):
        trial = study.ask()
        x1 = trial.suggest_float("x1", -5.0, 10.0)
        x2 = trial.suggest_float("x2", 0.0, 15.0)
        proposed = {"x1": x1, "x2": x2}
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if len(completed) in SNAPSHOT_STEPS:
            snapshots.append(evaluate_snapshot(sampler, completed, proposed))
        if len(completed) == 30:
            break
        study.tell(trial, branin(x1, x2))

    plot_history(study, Path("results/branin_search.png"))
    plot_snapshots(snapshots, Path("results/branin_gp_snapshots.png"))
    print(f"best value = {study.best_value:.6f}")
    print(f"best params = {study.best_params}")


if __name__ == "__main__":
    main()
