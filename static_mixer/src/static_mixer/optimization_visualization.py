"""Visualize metrics and fields across multiple optimization cases."""
import math

from . import evaluator
from .case import Case


def _representative_rows(rows: list[dict], count: int = 4) -> list[dict]:
    """Select evenly spaced cases after sorting by outlet mixing index."""
    ordered = sorted(rows, key=lambda row: row["mixing_index"])
    if not ordered:
        raise ValueError("at least one result row is required")
    if count == 1:
        return [ordered[len(ordered) // 2]]
    return [ordered[round(index * (len(ordered) - 1) / (count - 1))] for index in range(count)]


def _comparison_rows(rows: list[dict], minimum_mixing: float = 0.8) -> list[dict]:
    """Select a minimum-mixing reference and three feasible Pareto cases."""
    reference = min(rows, key=lambda row: row["mixing_index"])
    feasible = [row for row in rows if row["mixing_index"] >= minimum_mixing]
    pareto = []
    for candidate in feasible:
        dominated = any(
            other["pressure_drop_Pa"] <= candidate["pressure_drop_Pa"]
            and other["mixing_index"] >= candidate["mixing_index"]
            and (other["pressure_drop_Pa"] < candidate["pressure_drop_Pa"]
                 or other["mixing_index"] > candidate["mixing_index"])
            for other in feasible
        )
        if not dominated:
            pareto.append(candidate)
    pareto.sort(key=lambda row: row["pressure_drop_Pa"])
    if len(pareto) < 3:
        raise ValueError("at least three feasible Pareto cases are required")
    indices = (0, round((len(pareto) - 1) / 2), len(pareto) - 1)
    return [reference, *(pareto[index] for index in indices)]


def _case_artifacts(row: dict, runs):
    """Load the geometry and latest VTK path referenced by one result row."""
    case = runs / row["case"]
    loaded_case = Case.load(case)
    geometry = loaded_case.geometry
    vtk_name = loaded_case.solver_config.postprocess.vtk_directory
    vtu_files = list((case / "foam" / vtk_name).glob("*/internal.vtu"))
    if not vtu_files:
        raise FileNotFoundError(f"VTK result not found for {case}")
    return geometry, max(vtu_files, key=lambda path: path.stat().st_mtime)


def render_representative_fields(rows, runs, output):
    """Link four trade-off points to their passive-scalar and velocity fields."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize
    from matplotlib.patches import Polygon
    from matplotlib.ticker import FuncFormatter

    selected = _comparison_rows(list(rows))
    datasets = []
    for row in selected:
        geometry, vtu = _case_artifacts(row, runs)
        points, connectivity, offsets, fields = evaluator.read_vtu(vtu)
        velocity = np.asarray(fields["U"]).reshape(-1, 3)
        speed = np.linalg.norm(velocity, axis=1)
        datasets.append((row, points, connectivity, offsets, fields["T"], speed, geometry))

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    figure = plt.figure(figsize=(12.5, 11.0))
    grid = figure.add_gridspec(5, 2, height_ratios=(2.2, 1, 1, 1, 1),
                               hspace=0.48, wspace=0.10)
    tradeoff_axis = figure.add_subplot(grid[0, :])
    field_axes = [[figure.add_subplot(grid[index + 1, column]) for column in range(2)]
                  for index in range(4)]
    figure.subplots_adjust(left=0.10, right=0.985, top=0.97, bottom=0.08)
    scalar_map, speed_map = evaluator.PAINT, plt.get_cmap("viridis")
    all_speed = np.concatenate([dataset[5] for dataset in datasets])
    speed_max = float(np.quantile(all_speed, 0.995))

    records = [row for row in rows if row["mixing_index"] >= 0.8]
    pareto = []
    for candidate in records:
        dominated = any(
            other["pressure_drop_Pa"] <= candidate["pressure_drop_Pa"]
            and other["mixing_index"] >= candidate["mixing_index"]
            and (other["pressure_drop_Pa"] < candidate["pressure_drop_Pa"]
                 or other["mixing_index"] > candidate["mixing_index"])
            for other in records
        )
        if not dominated:
            pareto.append(candidate)
    pareto.sort(key=lambda row: row["pressure_drop_Pa"])
    tradeoff_axis.scatter([row["pressure_drop_Pa"] for row in records],
                          [row["mixing_index"] for row in records],
                          color="#b5bdc5", edgecolor="white", s=46,
                          label=f"M ≥ 0.8 ({len(records)} cases)", zorder=2)
    tradeoff_axis.plot([row["pressure_drop_Pa"] for row in pareto],
                       [row["mixing_index"] for row in pareto],
                       color="#bd2d28", linewidth=2, marker="o",
                       markerfacecolor="white", label="Observed nondominated cases", zorder=3)
    labels = ("A", "B", "C", "D")
    colors = ("#2166ac", "#1b9e77", "#e6ab02", "#d73027")
    for label, color, row in zip(labels[1:], colors[1:], selected[1:]):
        tradeoff_axis.scatter(row["pressure_drop_Pa"], row["mixing_index"],
                              color=color, edgecolor="black", s=115, zorder=5)
        tradeoff_axis.annotate(f"{label}: {row['case']}",
                               (row["pressure_drop_Pa"], row["mixing_index"]),
                               xytext=(7, 6), textcoords="offset points",
                               fontsize=9, weight="bold", color=color)
    tradeoff_axis.axhline(0.80, color="#555555", linestyle="--", linewidth=1.2,
                          label="Mixing constraint M=0.80")
    tradeoff_axis.set_xscale("log")
    tradeoff_axis.set(xlabel="Pressure drop Δp [Pa] (log scale)", ylabel="Mixing index M [-]",
                      ylim=(0.8, 1.0), title="Feasible Pareto cases (B–D)")
    tradeoff_axis.grid(True, alpha=0.25)
    tradeoff_axis.legend(loc="lower right", ncol=2, fontsize=8)

    for label, color, axis_row, dataset in zip(labels, colors, field_axes, datasets):
        row, points, connectivity, offsets, scalar, speed, geometry = dataset
        xmin, xmax = min(point[0] for point in points), max(point[0] for point in points)
        ymin, ymax = min(point[1] for point in points), max(point[1] for point in points)
        starts = [0] + offsets[:-1]
        polygons = []
        for start, end in zip(starts, offsets):
            xy = list({(points[node][0], points[node][1]) for node in connectivity[start:end]})
            cx, cy = sum(x for x, _ in xy) / len(xy), sum(y for _, y in xy) / len(xy)
            polygons.append(sorted(xy, key=lambda p: math.atan2(p[1] - cy, p[0] - cx)))

        scalar_axis, speed_axis = axis_row
        scalar_collection = PolyCollection(polygons, array=np.asarray(scalar), cmap=scalar_map,
                                           norm=Normalize(0, 1), edgecolors="none",
                                           linewidths=0, antialiaseds=False, rasterized=True)
        scalar_axis.add_collection(scalar_collection)
        speed_collection = PolyCollection(polygons, array=np.asarray(speed), cmap=speed_map,
                                          norm=Normalize(0, speed_max), edgecolors="none",
                                          linewidths=0, antialiaseds=False, rasterized=True)
        speed_axis.add_collection(speed_collection)

        for axis in (scalar_axis, speed_axis):
            for polygon in geometry.baffle_polygons:
                axis.add_patch(Polygon(polygon, closed=True, facecolor="white",
                                       edgecolor="black", linewidth=0.45, zorder=5))
            axis.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", yticks=[])
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 1000:.0f}"))
            axis.tick_params(axis="x", labelsize=7, pad=1)
        scalar_axis.set_ylabel(
            f"{label}: {row['case']}\nM={row['mixing_index']:.3f}\nΔp={row['pressure_drop_Pa']:.3f} Pa",
            rotation=0, ha="right", va="center", fontsize=8, labelpad=9, color=color,
        )

    field_axes[0][0].set_title("Passive scalar T", fontsize=12, weight="bold")
    field_axes[0][1].set_title("Velocity magnitude |U|", fontsize=12, weight="bold")
    for row_axes in field_axes[:-1]:
        for axis in row_axes:
            axis.set_xticklabels([])
    for axis in field_axes[-1]:
        axis.set_xlabel("x [mm]", fontsize=8)
    scalar_position = field_axes[-1][0].get_position()
    speed_position = field_axes[-1][1].get_position()
    scalar_cax = figure.add_axes((scalar_position.x0, 0.035, scalar_position.width, 0.016))
    speed_cax = figure.add_axes((speed_position.x0, 0.035, speed_position.width, 0.016))
    scalar_bar = figure.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=scalar_map),
                                 cax=scalar_cax, orientation="horizontal")
    scalar_bar.set_label("T: blue=0, green=0.5, yellow=1", fontsize=8)
    speed_bar = figure.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, speed_max), cmap=speed_map),
                                cax=speed_cax, orientation="horizontal")
    speed_bar.set_label("Velocity magnitude [m/s]", fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.04)
    plt.close(figure)


def render_representative_mixing_profiles(rows, runs, output):
    """Compare streamwise cross-sectional mixing for four representative cases."""
    import matplotlib.pyplot as plt

    selected = _comparison_rows(list(rows))
    figure, axis = plt.subplots(figsize=(9.5, 4.8))
    colors = ("#2166ac", "#1b9e77", "#e6ab02", "#d73027")
    for row, color in zip(selected, colors):
        geometry, vtu = _case_artifacts(row, runs)
        x, mixing = evaluator.mixing_profile_data(vtu, geometry)
        axis.plot(x * 1000, mixing, color=color, linewidth=2,
                  label=f"{row['case']}  Mout={row['mixing_index']:.3f}, Δp={row['pressure_drop_Pa']:.3f} Pa")
    reference_shape, _ = _case_artifacts(selected[0], runs)
    start = reference_shape.mixing_start * 1000
    end = (reference_shape.mixing_start + reference_shape.mixing_length) * 1000
    axis.axvspan(start, end, color="#eeeeee", zorder=-2, label="Baffle region")
    axis.axvline(start, color="#999999", linewidth=0.8)
    axis.axvline(end, color="#999999", linewidth=0.8)
    axis.set(xlabel="x [mm]", ylabel="Cross-sectional mixing index [-]",
             xlim=(0, reference_shape.length * 1000), ylim=(-0.02, 1.02))
    axis.grid(True, alpha=0.25)
    axis.legend(loc="upper left", fontsize=8)
    axis.set_title("Streamwise development of cross-sectional mixing")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_tradeoff(rows, output):
    """Plot the mixing/pressure-drop Pareto trade-off."""
    import matplotlib.pyplot as plt

    records = rows.to_dict("records")
    pareto = []
    for candidate in records:
        dominated = any(
            other["pressure_drop_Pa"] <= candidate["pressure_drop_Pa"]
            and other["mixing_index"] >= candidate["mixing_index"]
            and (
                other["pressure_drop_Pa"] < candidate["pressure_drop_Pa"]
                or other["mixing_index"] > candidate["mixing_index"]
            )
            for other in records
        )
        if not dominated:
            pareto.append(candidate)
    pareto.sort(key=lambda row: row["pressure_drop_Pa"])

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = rows["sample"]
    points = ax.scatter(
        rows["pressure_drop_Pa"],
        rows["mixing_index"],
        c=colors, cmap="viridis", s=55,
    )
    ax.plot(
        [row["pressure_drop_Pa"] for row in pareto],
        [row["mixing_index"] for row in pareto],
        color="crimson", marker="o", markerfacecolor="none", linewidth=1.5,
        markersize=9, label="Pareto front",
    )
    for row in pareto:
        label = row.get("sample", row["case"])
        ax.annotate(str(label), (row["pressure_drop_Pa"], row["mixing_index"]), fontsize=8)
    ax.axhline(0.8, color="#555555", linestyle="--", linewidth=1.2,
               label="Mixing constraint M=0.80")
    fig.colorbar(points, ax=ax, label="Trial number")
    ax.set_xscale("log")
    ax.set(xlabel="Pressure drop [Pa] (log scale)", ylabel="Mixing index [-]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.suptitle("Mixing / pressure-drop trade-off")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_constraint_comparison(unconstrained, constrained, output):
    """Compare unconstrained and feasibility-first optimization histories."""
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharex=True, sharey=True)
    datasets = (
        (unconstrained, "(a) Unconstrained: minimize Δp only"),
        (constrained, "(b) Constrained: M ≥ 0.80"),
    )
    points = None
    for axis, (data, title) in zip(axes, datasets):
        points = axis.scatter(
            data["pressure_drop_Pa"], data["mixing_index"],
            c=data["sample"], cmap="viridis", vmin=1, vmax=64,
            s=48, edgecolor="white", linewidth=0.35,
        )
        axis.axhline(0.8, color="#555555", linestyle="--", linewidth=1.2,
                     label="Mixing constraint M=0.80")
        axis.set_xscale("log")
        axis.set(xlabel="Pressure drop Δp [Pa] (log scale)", title=title,
                 xlim=(0.045, 4.0), ylim=(0.0, 1.02))
        axis.grid(True, alpha=0.25)
        axis.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Mixing index M [-]")
    colorbar = figure.colorbar(points, ax=axes, pad=0.02, fraction=0.035)
    colorbar.set_label("Trial number")
    figure.subplots_adjust(left=0.08, right=0.91, bottom=0.14, top=0.90, wspace=0.12)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
