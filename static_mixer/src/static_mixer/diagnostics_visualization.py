"""Create diagnostic figures for the saved static-mixer optimization study."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VARIABLES = [
    ("baffle_count", "Baffle count"),
    ("baffle_first_length", "First length ratio"),
    ("baffle_last_length", "Last length ratio"),
    ("baffle_stagger", "Stagger"),
    ("baffle_angle", "Angle [deg]"),
]


def search_progress(
    data: pd.DataFrame,
    output: Path,
    minimum_mixing: float = 0.8,
    initial_trials: int = 8,
) -> None:
    feasible = data["mixing_index"] >= minimum_mixing
    best = []
    current = np.nan
    for pressure, accepted in zip(data["pressure_drop_Pa"], feasible):
        if accepted:
            current = pressure if np.isnan(current) else min(current, pressure)
        best.append(current)

    figure, axes = plt.subplots(2, 1, figsize=(9.2, 6.2), sharex=True)
    axes[0].scatter(data["sample"], data["pressure_drop_Pa"], c=np.where(feasible, "#1b9e77", "#bdbdbd"), s=48)
    axes[0].plot(data["sample"], best, color="#d95f02", linewidth=2.2, drawstyle="steps-post", label="Best feasible pressure drop")
    initial_boundary = initial_trials + 0.5
    axes[0].axvline(initial_boundary, color="#555555", linestyle="--", linewidth=1.2)
    axes[0].set_ylabel("Pressure drop [Pa]")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")

    axes[1].step(data["sample"], feasible.cumsum(), where="post", color="#2166ac", linewidth=2.2)
    axes[1].axvline(initial_boundary, color="#555555", linestyle="--", linewidth=1.2, label="End of initial design")
    axes[1].set(xlabel="Trial", ylabel="Cumulative feasible cases")
    axes[1].set_xticks(np.arange(0, len(data) + 1, 8))
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="upper left")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def parameter_relationships(data: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(2, 5, figsize=(13.5, 5.8), sharey="row")
    for column, label, top, bottom in zip(
        (name for name, _ in VARIABLES),
        (label for _, label in VARIABLES),
        axes[0], axes[1],
    ):
        top.scatter(data[column], data["mixing_index"], c=data["sample"], cmap="viridis", s=42)
        bottom.scatter(data[column], data["pressure_drop_Pa"], c=data["sample"], cmap="viridis", s=42)
        top.axhline(0.8, color="#d73027", linestyle="--", linewidth=1.1)
        top.set_title(label, fontsize=10)
        bottom.set_xlabel(label, fontsize=9)
        top.grid(True, alpha=0.2)
        bottom.grid(True, alpha=0.2)
    axes[0, 0].set_ylabel("Mixing index")
    axes[1, 0].set_ylabel("Pressure drop [Pa]")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def specification_choices(data: pd.DataFrame, output: Path) -> None:
    thresholds = (0.7, 0.8, 0.9)
    colors = ("#7570b3", "#1b9e77", "#d95f02")
    figure, axis = plt.subplots(figsize=(8.2, 5.4))
    axis.scatter(data["pressure_drop_Pa"], data["mixing_index"], color="#bdbdbd", s=48, label="Evaluated cases")
    for threshold, color in zip(thresholds, colors):
        feasible = data[data["mixing_index"] >= threshold]
        if feasible.empty:
            continue
        selected = feasible.loc[feasible["pressure_drop_Pa"].idxmin()]
        axis.axhline(threshold, color=color, linestyle="--", linewidth=1.1)
        axis.scatter([selected["pressure_drop_Pa"]], [selected["mixing_index"]], color=color, edgecolor="black", s=110, zorder=3,
                     label=f"Selected at M ≥ {threshold:.2f}")
    axis.set_xscale("log")
    axis.set(xlabel="Pressure drop [Pa] (log scale)", ylabel="Mixing index")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="lower right", fontsize=9)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def robustness_concept(output: Path) -> None:
    x = np.linspace(0.65, 0.95, 600)
    candidates = [
        ("A: high nominal, sensitive", 0.84, 0.035, "#d95f02"),
        ("B: moderate nominal, robust", 0.82, 0.015, "#1b9e77"),
    ]
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    for label, mean, std, color in candidates:
        density = np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
        axis.plot(x, density, color=color, linewidth=2.4, label=label)
        axis.fill_between(x, density, where=x < 0.8, color=color, alpha=0.18)
        axis.axvline(mean, color=color, linestyle=":", linewidth=1.4)
    axis.axvline(0.8, color="#333333", linestyle="--", linewidth=1.8, label="Requirement M = 0.80")
    axis.set(xlabel="Mixing index under operating variation", ylabel="Probability density", yticks=[])
    axis.grid(True, axis="x", alpha=0.22)
    axis.legend(loc="upper left")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    study = Path("studies/static-mixer-bo-64-m080-penalty")
    data = pd.read_csv(study / "bo_samples.csv").sort_values("sample")
    output = study / "diagnostics"
    search_progress(data, output / "search_progress.png")
    parameter_relationships(data, output / "parameter_relationships.png")
    specification_choices(data, output / "specification_choices.png")
    robustness_concept(output / "robustness_concept.png")


if __name__ == "__main__":
    main()
