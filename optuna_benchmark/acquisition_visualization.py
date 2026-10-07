"""Visualize how GP prediction and expected improvement select a point."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm


def target(x: np.ndarray) -> np.ndarray:
    return 0.12 * (x - 1.8) ** 2 + np.sin(1.7 * x)


def rbf(x1: np.ndarray, x2: np.ndarray, length: float = 0.85) -> np.ndarray:
    distance = (x1[:, None] - x2[None, :]) ** 2
    return np.exp(-distance / (2.0 * length**2))


def main() -> None:
    observed_x = np.array([-2.6, -1.4, -0.4, 1.0, 2.7])
    observed_y = target(observed_x)
    candidates = np.linspace(-3.2, 3.4, 700)

    covariance = rbf(observed_x, observed_x) + 1e-6 * np.eye(len(observed_x))
    cross_covariance = rbf(observed_x, candidates)
    factor = cho_factor(covariance, lower=True)
    mean = cross_covariance.T @ cho_solve(factor, observed_y)
    variance = 1.0 - np.sum(
        cross_covariance * cho_solve(factor, cross_covariance), axis=0
    )
    standard_deviation = np.sqrt(np.maximum(variance, 1e-12))

    best = observed_y.min()
    improvement = best - mean
    z = improvement / standard_deviation
    expected_improvement = (
        improvement * norm.cdf(z) + standard_deviation * norm.pdf(z)
    )
    next_index = int(np.argmax(expected_improvement))
    next_x = candidates[next_index]

    figure, (prediction_axis, acquisition_axis) = plt.subplots(
        2, 1, figsize=(9.2, 6.4), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0]},
    )
    prediction_axis.fill_between(
        candidates,
        mean - 1.96 * standard_deviation,
        mean + 1.96 * standard_deviation,
        color="#8db8df",
        alpha=0.45,
        label="95% credible interval",
    )
    prediction_axis.plot(candidates, mean, color="#1769aa", linewidth=2.2,
                         label="posterior mean")
    prediction_axis.scatter(observed_x, observed_y, color="#d95f02",
                            edgecolor="white", s=65, zorder=3,
                            label="observations")
    prediction_axis.axhline(best, color="#555555", linestyle="--",
                            linewidth=1.4, label="best observed value")
    prediction_axis.set_ylabel("objective value")
    prediction_axis.grid(True, alpha=0.22)
    prediction_axis.legend(ncol=2, loc="upper left")

    acquisition_axis.fill_between(candidates, expected_improvement,
                                  color="#86c27a", alpha=0.6)
    acquisition_axis.plot(candidates, expected_improvement,
                          color="#2e7d32", linewidth=2.2)
    acquisition_axis.axvline(next_x, color="#c62828", linestyle="--",
                             linewidth=2.0, label="next evaluation")
    acquisition_axis.scatter([next_x], [expected_improvement[next_index]],
                             color="#c62828", s=60, zorder=3)
    acquisition_axis.set(xlabel="$x$", ylabel="EI")
    acquisition_axis.grid(True, alpha=0.22)
    acquisition_axis.legend(loc="upper right")

    figure.tight_layout()
    output = Path("results/acquisition_ei.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
