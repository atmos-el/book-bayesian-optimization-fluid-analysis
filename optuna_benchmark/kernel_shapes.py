"""Visualize covariance shapes and prior sample smoothness of GP kernels."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def covariance(distance: np.ndarray, kind: str) -> np.ndarray:
    if kind == "matern12":
        return np.exp(-distance)
    if kind == "matern32":
        scaled = np.sqrt(3.0) * distance
        return (1.0 + scaled) * np.exp(-scaled)
    if kind == "matern52":
        scaled = np.sqrt(5.0) * distance
        return (1.0 + scaled + scaled**2 / 3.0) * np.exp(-scaled)
    if kind == "rbf":
        return np.exp(-0.5 * distance**2)
    raise ValueError(kind)


def sample_prior(x: np.ndarray, kind: str, standard_normal: np.ndarray) -> np.ndarray:
    distance = np.abs(x[:, None] - x[None, :])
    matrix = covariance(distance, kind) + 1e-9 * np.eye(len(x))
    return np.linalg.cholesky(matrix) @ standard_normal


def main() -> None:
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    colors = {
        "matern12": "#d95f02",
        "matern32": "#7570b3",
        "matern52": "#1b9e77",
        "rbf": "#1769aa",
    }
    labels = {
        "matern12": r"Matérn $\nu=1/2$ (exponential)",
        "matern32": r"Matérn $\nu=3/2$",
        "matern52": r"Matérn $\nu=5/2$",
        "rbf": "RBF",
    }

    figure = plt.figure(figsize=(9.2, 6.6))
    grid = figure.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.48, wspace=0.18)
    correlation_axis = figure.add_subplot(grid[0, :])
    distance = np.linspace(0.0, 4.0, 500)
    for kind in labels:
        correlation_axis.plot(
            distance, covariance(distance, kind), color=colors[kind],
            linewidth=2.2, label=labels[kind],
        )
    correlation_axis.set(
        xlabel=r"Normalized distance $r=|x-x'|/\ell$",
        ylabel=r"Correlation $k(r)/\sigma_f^2$",
        title="Matérn family: correlation with a reference point",
        xlim=(0.0, 4.0), ylim=(-0.03, 1.05),
    )
    correlation_axis.grid(True, alpha=0.25)
    correlation_axis.legend(ncol=2, loc="upper right")

    x = np.linspace(0.0, 8.0, 320)
    standard_normal = np.random.default_rng(12).normal(size=len(x))
    for index, kind in enumerate(labels):
        axis = figure.add_subplot(grid[1, index])
        axis.plot(x, sample_prior(x, kind, standard_normal), color=colors[kind], linewidth=1.65)
        axis.set_title(labels[kind], fontsize=10)
        axis.set_xlim(x[0], x[-1])
        axis.set_ylim(-2.8, 2.8)
        axis.set_xlabel("Input $x$")
        if index == 0:
            axis.set_ylabel("Prior sample $f(x)$")
        else:
            axis.set_yticklabels([])
        axis.grid(True, alpha=0.22)

    figure.suptitle(
        r"Same length scale $\ell=1$: larger $\nu$ gives smoother functions",
        y=0.995, fontsize=12,
    )
    output = Path("results/kernel_shapes.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
