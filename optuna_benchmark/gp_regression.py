"""One-dimensional Gaussian-process regression implemented with NumPy."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm


def target(x: np.ndarray) -> np.ndarray:
    return np.sin(1.5 * x) + 0.25 * x


def rbf(x1: np.ndarray, x2: np.ndarray,
        signal: float, length: float) -> np.ndarray:
    squared_distance = (x1[:, None] - x2[None, :]) ** 2
    return signal**2 * np.exp(-squared_distance / (2.0 * length**2))


def negative_log_marginal_likelihood(
    log_parameters: np.ndarray, x: np.ndarray, y: np.ndarray
) -> float:
    signal, length, noise = np.exp(log_parameters)
    covariance = rbf(x, x, signal, length) + noise**2 * np.eye(len(x))
    factor = cho_factor(covariance, lower=True)
    alpha = cho_solve(factor, y)
    return float(
        0.5 * y @ alpha
        + np.log(np.diag(factor[0])).sum()
        + 0.5 * len(x) * np.log(2.0 * np.pi)
    )


def main() -> None:
    rng = np.random.default_rng(7)
    x_train = np.array([-2.8, -2.1, -1.4, -0.7, 0.2, 1.5, 2.7])
    y_train = target(x_train) + rng.normal(0.0, 0.12, len(x_train))

    fitted = minimize(
        negative_log_marginal_likelihood,
        x0=np.log([1.0, 1.0, 0.1]),
        args=(x_train, y_train),
        method="L-BFGS-B",
        bounds=[(-4, 4), (-4, 4), (-6, 1)],
    )
    signal, length, noise = np.exp(fitted.x)

    x_test = np.linspace(-3.5, 3.5, 500)
    train_covariance = (
        rbf(x_train, x_train, signal, length)
        + noise**2 * np.eye(len(x_train))
    )
    cross_covariance = rbf(x_train, x_test, signal, length)
    test_covariance = rbf(x_test, x_test, signal, length)
    factor = cho_factor(train_covariance, lower=True)
    mean = cross_covariance.T @ cho_solve(factor, y_train)
    covariance = test_covariance - cross_covariance.T @ cho_solve(
        factor, cross_covariance
    )
    standard_deviation = np.sqrt(np.maximum(np.diag(covariance), 0.0))

    best = y_train.min()
    improvement = best - mean
    safe_deviation = np.maximum(standard_deviation, 1e-12)
    z = improvement / safe_deviation
    expected_improvement = improvement * norm.cdf(z) + safe_deviation * norm.pdf(z)
    next_index = int(np.argmax(expected_improvement))
    next_x = x_test[next_index]

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    figure, (axis, acquisition_axis) = plt.subplots(
        2, 1, figsize=(9.2, 6.4), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0]},
    )
    axis.fill_between(
        x_test,
        mean - 1.96 * standard_deviation,
        mean + 1.96 * standard_deviation,
        color="#8db8df",
        alpha=0.45,
        label="95% credible interval",
    )
    axis.plot(x_test, target(x_test), "--", color="#555555", label="True function (for reference)")
    axis.plot(x_test, mean, color="#1769aa", linewidth=2.2, label="GP posterior mean")
    axis.scatter(
        x_train, y_train, color="#d95f02", edgecolor="white", s=58,
        zorder=3, label="Observations"
    )
    axis.axhline(best, color="#555555", linestyle=":", linewidth=1.3,
                 label="Best observed value")
    axis.axvline(next_x, color="#c62828", linestyle="--", linewidth=1.7)
    axis.set(ylabel="Objective $f(x)$", title="Posterior mean and uncertainty from observations")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=2, loc="upper left")

    acquisition_axis.fill_between(x_test, expected_improvement,
                                  color="#86c27a", alpha=0.60)
    acquisition_axis.plot(x_test, expected_improvement, color="#2e7d32", linewidth=2.2)
    acquisition_axis.axvline(next_x, color="#c62828", linestyle="--", linewidth=2.0)
    acquisition_axis.scatter([next_x], [expected_improvement[next_index]],
                             color="#c62828", s=65, zorder=4,
                             label=f"Next evaluation  $x={next_x:.2f}$")
    acquisition_axis.set(xlabel="Design variable $x$", ylabel="Expected improvement (EI)",
                         title="Selecting the next point from mean and uncertainty")
    acquisition_axis.grid(True, alpha=0.25)
    acquisition_axis.legend(loc="upper right")

    figure.tight_layout()
    output = Path("results/gp_and_acquisition.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(f"signal={signal:.3f}, length={length:.3f}, noise={noise:.3f}")


if __name__ == "__main__":
    main()
