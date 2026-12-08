"""Create the local- and global-exploration concept figures in Chapter 1."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm, qmc


def peaks(points: np.ndarray) -> np.ndarray:
    """MATLAB peaks function with several local maxima of different heights."""
    x, y = points[..., 0], points[..., 1]
    return (
        3 * (1 - x) ** 2 * np.exp(-(x**2) - (y + 1) ** 2)
        - 10 * (x / 5 - x**3 - y**5) * np.exp(-(x**2) - y**2)
        - np.exp(-(x + 1) ** 2 - y**2) / 3
    )


def peaks_gradient(point: np.ndarray) -> np.ndarray:
    step = 1e-5
    gradient = np.empty(2)
    for axis in range(2):
        offset = np.zeros(2)
        offset[axis] = step
        gradient[axis] = (peaks(point + offset) - peaks(point - offset)) / (2 * step)
    return gradient


def local_gradient_path() -> np.ndarray:
    point = np.array([0.0, 0.0])
    dense_path = [point.copy()]
    for _ in range(60):
        point = point + 0.02 * peaks_gradient(point)
        dense_path.append(point.copy())
    indices = (0, 3, 6, 9, 13, 20, 35, 60)
    return np.asarray([dense_path[index] for index in indices])


def lhs_points(count: int = 6) -> np.ndarray:
    """Illustrative two-dimensional Latin hypercube samples on [-3, 3]^2."""
    if count != 6:
        raise ValueError("This figure uses exactly six LHS points.")
    # Each coordinate occupies a different one-unit stratum.  Point 3 lies
    # above-left of the global peak so that the next EI proposal demonstrates
    # progressive refinement of a promising region.
    return np.array([
        [-1.50, -1.47],
        [0.70, 0.90],
        [-0.40, 1.90],
        [2.61, -0.55],
        [1.25, -2.53],
        [-2.50, 2.60],
    ])


def gp_predict(observed: np.ndarray, values: np.ndarray, query: np.ndarray):
    """RBF Gaussian-process prediction, standardized for stable visualization."""
    length = 0.50

    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        squared_distance = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
        return np.exp(-squared_distance / (2 * length**2))

    center, scale = values.mean(), max(values.std(), 1e-6)
    standardized = (values - center) / scale
    covariance = kernel(observed, observed) + 1e-6 * np.eye(len(observed))
    cross = kernel(observed, query)
    factor = cho_factor(covariance, lower=True)
    weights = cho_solve(factor, standardized)
    mean = center + scale * (cross.T @ weights)
    variance = 1.0 - np.sum(cross * cho_solve(factor, cross), axis=0)
    deviation = scale * np.sqrt(np.maximum(variance, 1e-12))
    return mean, deviation


def expected_improvement(mean: np.ndarray, deviation: np.ndarray, best: float) -> np.ndarray:
    """Expected improvement for maximization."""
    improvement = mean - best
    ratio = np.divide(improvement, deviation, out=np.zeros_like(mean), where=deviation > 1e-12)
    expected = improvement * norm.cdf(ratio) + deviation * norm.pdf(ratio)
    expected[deviation <= 1e-12] = 0.0
    return np.maximum(expected, 0.0)


def broad_samples() -> np.ndarray:
    """Twelve points spread over the whole design space (Latin hypercube)."""
    sampler = qmc.LatinHypercube(d=2, seed=7, optimization="random-cd")
    return qmc.scale(sampler.random(12), [-3.0, -3.0], [3.0, 3.0])


def exploit_samples(broad: np.ndarray) -> np.ndarray:
    """Six broad points, then six points added around the best of them."""
    initial = broad[:6]
    best = initial[np.argmax(peaks(initial))]
    rng = np.random.default_rng(3)
    added = np.clip(best + rng.normal(scale=0.5, size=(6, 2)), -2.8, 2.8)
    return np.vstack((initial, added))


def surface_grid():
    axis = np.linspace(-3.0, 3.0, 240)
    x_grid, y_grid = np.meshgrid(axis, axis)
    query = np.column_stack((x_grid.ravel(), y_grid.ravel()))
    return x_grid, y_grid, query


def format_design_axis(axis, title: str, show_y_label: bool = True) -> None:
    axis.set_title(title, fontsize=12)
    axis.set_xlabel("Design variable $x_1$")
    if show_y_label:
        axis.set_ylabel("Design variable $x_2$")
    axis.set_xlim(-3, 3)
    axis.set_ylim(-3, 3)
    axis.set_aspect("equal")


def draw_local_figure(output_dir: Path) -> None:
    x_grid, y_grid, query = surface_grid()
    values = peaks(query).reshape(x_grid.shape)
    levels = np.linspace(-7.0, 9.0, 17)
    color_map = plt.get_cmap("viridis")

    figure = plt.figure(figsize=(15.8, 4.35))
    grid = figure.add_gridspec(1, 4)
    axes = [figure.add_subplot(grid[0, 1])]
    axes.append(figure.add_subplot(grid[0, 2], sharex=axes[0], sharey=axes[0]))
    filled = axes[0].contourf(
        x_grid, y_grid, values, levels=levels, cmap=color_map
    )
    axes[0].contour(
        x_grid, y_grid, values, levels=levels, colors="white",
        linewidths=0.4, alpha=0.65,
    )
    format_design_axis(axes[0], "True performance function")

    path = local_gradient_path()
    path_values = peaks(path)
    axes[1].plot(path[:, 0], path[:, 1], color="#444444", linewidth=2.2, zorder=2)
    axes[1].scatter(
        path[:, 0], path[:, 1], c=path_values, cmap=color_map,
        vmin=levels[0], vmax=levels[-1], s=92, edgecolor="black", linewidth=0.8, zorder=4,
    )
    for index, point in enumerate(path):
        axes[1].annotate(str(index), point, xytext=(7, 5), textcoords="offset points", fontsize=8)
    axes[1].scatter(0, 0, marker="s", s=130, c=[path_values[0]], cmap=color_map,
                    vmin=levels[0], vmax=levels[-1], edgecolor="black", linewidth=1.5, zorder=5)
    axes[1].annotate("Initial point (0, 0)", (0, 0), xytext=(18, -25), textcoords="offset points")
    local_peak = np.array([-0.460, -0.629])
    global_peak = np.array([-0.009, 1.581])
    axes[1].annotate("Nearby local optimum", local_peak, xytext=(-65, -45), textcoords="offset points",
                     arrowprops={"arrowstyle": "->", "color": "#333333"},
                     bbox={"boxstyle": "round,pad=0.25", "fc": "white"})
    # The global optimum is intentionally absent from the observation-only panel.
    format_design_axis(axes[1], "Evaluations observed during local search", show_y_label=False)
    color_bar_axis = figure.add_axes((0.265, 0.13, 0.47, 0.045))
    color_bar = figure.colorbar(filled, cax=color_bar_axis, orientation="horizontal")
    color_bar.set_label("Performance value of the peaks function")
    figure.subplots_adjust(left=0.045, right=0.99, top=0.90, bottom=0.32, wspace=0.10)
    figure.savefig(output_dir / "local_exploration_peaks.png", dpi=220)
    plt.close(figure)


def draw_sampling_figure(output_dir: Path) -> None:
    x_grid, y_grid, query = surface_grid()
    values = peaks(query).reshape(x_grid.shape)
    levels = np.linspace(-7.0, 9.0, 17)
    color_map = plt.get_cmap("viridis")

    explore = broad_samples()
    exploit = exploit_samples(explore)

    # Same canvas and panel size as the local-search figure; eight columns
    # let three panels sit in the centre with the same width as its two.
    figure = plt.figure(figsize=(15.8, 4.35))
    grid = figure.add_gridspec(1, 8)
    axes = [figure.add_subplot(grid[0, 1:3])]
    axes += [figure.add_subplot(grid[0, columns], sharex=axes[0], sharey=axes[0])
             for columns in (slice(3, 5), slice(5, 7))]
    filled = axes[0].contourf(x_grid, y_grid, values, levels=levels, cmap=color_map)
    axes[0].contour(x_grid, y_grid, values, levels=levels, colors="white",
                    linewidths=0.4, alpha=0.65)
    format_design_axis(axes[0], "True performance function")

    def scatter(axis, points, marker):
        axis.scatter(points[:, 0], points[:, 1], c=peaks(points), cmap=color_map,
                     vmin=levels[0], vmax=levels[-1], s=92, marker=marker,
                     edgecolor="black", linewidth=0.8, zorder=3)

    scatter(axes[1], explore, "o")
    format_design_axis(axes[1], "Exploration-oriented sampling (12 points)", show_y_label=False)

    scatter(axes[2], exploit[:6], "o")
    scatter(axes[2], exploit[6:], "D")
    handles = [
        axes[2].scatter([], [], marker="o", s=70, c="white", edgecolor="black",
                        label="Broad initial points (6)"),
        axes[2].scatter([], [], marker="D", s=60, c="white", edgecolor="black",
                        label="Added near best point (6)"),
    ]
    axes[2].legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
    format_design_axis(axes[2], "Exploitation-oriented sampling (12 points)", show_y_label=False)

    color_bar_axis = figure.add_axes((0.265, 0.13, 0.47, 0.045))
    color_bar = figure.colorbar(filled, cax=color_bar_axis, orientation="horizontal")
    color_bar.set_label("Performance value of the peaks function")
    figure.subplots_adjust(left=0.045, right=0.99, top=0.90, bottom=0.32, wspace=0.10)
    figure.savefig(output_dir / "global_sampling_peaks.png", dpi=220)
    plt.close(figure)


def draw_global_figure(output_dir: Path) -> None:
    x_grid, y_grid, query = surface_grid()
    true_values = peaks(query).reshape(x_grid.shape)
    observed = lhs_points()
    observed_values = peaks(observed)
    mean, deviation = gp_predict(observed, observed_values, query)
    improvement = expected_improvement(mean, deviation, observed_values.max())
    # Exclude a small neighborhood around measured points from the proposal.
    distance = np.min(np.linalg.norm(query[:, None, :] - observed[None, :, :], axis=2), axis=1)
    selectable_improvement = improvement.copy()
    selectable_improvement[distance < 0.18] = -1.0
    next_point = query[np.argmax(selectable_improvement)]

    figure, axes = plt.subplots(1, 4, figsize=(15.8, 4.35), sharex=True, sharey=True)
    performance_levels = np.linspace(-7.0, 9.0, 17)
    color_map = plt.get_cmap("viridis")

    true_plot = axes[0].contourf(x_grid, y_grid, true_values, levels=performance_levels,
                                 cmap=color_map)
    axes[0].contour(x_grid, y_grid, true_values, levels=performance_levels,
                    colors="white", linewidths=0.4, alpha=0.65)
    format_design_axis(axes[0], "1. True performance function")

    axes[1].scatter(
        observed[:, 0], observed[:, 1], c=observed_values, cmap=color_map,
        vmin=performance_levels[0], vmax=performance_levels[-1], s=92,
        edgecolor="black", linewidth=0.8, zorder=3,
    )
    for index, point in enumerate(observed, start=1):
        axes[1].annotate(str(index), point, xytext=(7, 5), textcoords="offset points", fontsize=8)
    format_design_axis(axes[1], "2. Six initial LHS evaluations", show_y_label=False)

    mean_surface = mean.reshape(x_grid.shape)
    mean_plot = axes[2].contourf(x_grid, y_grid, mean_surface, levels=performance_levels,
                                cmap=color_map)
    axes[2].contour(x_grid, y_grid, mean_surface, levels=performance_levels,
                    colors="white", linewidths=0.45, alpha=0.65)
    axes[2].scatter(observed[:, 0], observed[:, 1], c=observed_values, cmap=color_map,
                    vmin=performance_levels[0], vmax=performance_levels[-1], s=54,
                    edgecolor="black", linewidth=0.7)
    format_design_axis(axes[2], "3. Surrogate fitted to observations", show_y_label=False)

    improvement_surface = improvement.reshape(x_grid.shape)
    improvement_levels = np.linspace(0, improvement.max(), 11)
    improvement_plot = axes[3].contourf(x_grid, y_grid, improvement_surface,
                                        levels=improvement_levels, cmap="magma")
    axes[3].contour(x_grid, y_grid, improvement_surface, levels=improvement_levels,
                    colors="white", linewidths=0.4, alpha=0.55)
    axes[3].scatter(observed[:, 0], observed[:, 1], marker="o", s=35,
                    facecolor="white", edgecolor="black", linewidth=0.7)
    axes[3].scatter(*next_point, marker="*", s=230, facecolor="#00d5ff",
                    edgecolor="black", linewidth=1.0, zorder=5)
    axes[3].annotate("Next evaluation", next_point, xytext=(5, -32), textcoords="offset points",
                     ha="center", color="white",
                     arrowprops={"arrowstyle": "->", "color": "white"})
    format_design_axis(axes[3], "4. Next point proposed by EI", show_y_label=False)

    performance_bar_axis = figure.add_axes((0.10, 0.07, 0.57, 0.045))
    performance_bar = figure.colorbar(true_plot, cax=performance_bar_axis, orientation="horizontal")
    performance_bar.set_label("Performance (truth, observations, and surrogate mean)")
    improvement_bar_axis = figure.add_axes((0.76, 0.07, 0.19, 0.045))
    improvement_bar = figure.colorbar(improvement_plot, cax=improvement_bar_axis,
                                      orientation="horizontal")
    improvement_bar.set_label("Expected improvement")
    figure.subplots_adjust(left=0.045, right=0.99, top=0.90, bottom=0.27, wspace=0.10)
    figure.savefig(output_dir / "global_exploration_peaks.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)
    draw_local_figure(output_dir)
    draw_sampling_figure(output_dir)
    draw_global_figure(output_dir)


if __name__ == "__main__":
    main()
