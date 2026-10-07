"""Evaluate and visualize a completed OpenFOAM case."""
import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont

from .case import Case


def _block(text, name):
    match = re.search(r"(?m)^\s*" + re.escape(name) + r"\s*\{", text)
    if not match:
        raise ValueError(f"patch {name} not found")
    start, depth = text.index("{", match.start()), 0
    for index in range(start, len(text)):
        depth += text[index] == "{"
        depth -= text[index] == "}"
        if depth == 0:
            return text[start + 1:index]
    raise ValueError(f"unclosed patch {name}")


def _numeric_directory(case, field):
    candidates = []
    for path in case.iterdir():
        try:
            time = float(path.name)
        except ValueError:
            continue
        if (path / field).exists():
            candidates.append((time, path))
    return max(candidates)[1]


def _internal_values(path):
    text = path.read_text()
    uniform = re.search(r"internalField\s+uniform\s+([-+0-9.eE]+)", text)
    if uniform:
        return None, float(uniform.group(1))
    values = re.search(r"internalField\s+nonuniform\s+List<scalar>\s+\d+\s*\((.*?)\)\s*;", text, re.S)
    if not values:
        raise ValueError(f"cannot parse internal field in {path}")
    return [float(x) for x in re.findall(r"[-+0-9.eE]+", values.group(1))], None


def _patch_values(case, path, name, count):
    patch = _block(path.read_text(), name)
    uniform = re.search(r"value\s+uniform\s+([-+0-9.eE]+)", patch)
    if uniform:
        return [float(uniform.group(1))] * count
    values = re.search(r"value\s+nonuniform\s+List<scalar>\s+\d+\s*\((.*?)\)\s*;", patch, re.S)
    if values:
        return [float(x) for x in re.findall(r"[-+0-9.eE]+", values.group(1))]
    boundary = _block((case / "constant/polyMesh/boundary").read_text(), name)
    start = int(re.search(r"startFace\s+(\d+)", boundary).group(1))
    owner_text = (case / "constant/polyMesh/owner").read_text()
    owners = [int(x) for x in re.findall(r"\d+", owner_text[owner_text.find("(") + 1:owner_text.rfind(")")])]
    internal, value = _internal_values(path)
    return [value if internal is None else internal[owner] for owner in owners[start:start + count]]


def calculate_metrics(case: Case):
    foam = case.foam_dir
    boundary_text = (foam / "constant/polyMesh/boundary").read_text()
    counts = {
        name: int(re.search(r"nFaces\s+(\d+)", _block(boundary_text, name)).group(1))
        for name in ("inletBottom", "inletTop", "outlet")
    }
    scalar_dir, pressure_dir = _numeric_directory(foam, "T"), _numeric_directory(foam, "p")
    scalar = _patch_values(foam, scalar_dir / "T", "outlet", counts["outlet"])
    mean = sum(scalar) / len(scalar)
    variance = sum((value - mean) ** 2 for value in scalar) / len(scalar)
    mixing = max(0.0, min(1.0, 1 - math.sqrt(variance) / math.sqrt(max(mean * (1 - mean), 1e-30))))
    inlet_pressure = sum(
        (_patch_values(foam, pressure_dir / "p", name, counts[name]) for name in ("inletBottom", "inletTop")), []
    )
    outlet_pressure = _patch_values(foam, pressure_dir / "p", "outlet", counts["outlet"])
    pressure_drop = (sum(inlet_pressure) / len(inlet_pressure) - sum(outlet_pressure) / len(outlet_pressure)) * case.solver_config.fluid.rho
    geometry = case.geometry
    result = {
        "case": case.path.name, "baffle_count": geometry.baffle_count,
        "baffle_first_length": geometry.baffle_first_length,
        "baffle_last_length": geometry.baffle_last_length,
        "baffle_stagger": geometry.baffle_stagger,
        "baffle_angle": geometry.baffle_angle,
        "mixing_index": mixing, "pressure_drop_Pa": pressure_drop,
        "outlet_mean": mean, "outlet_std": math.sqrt(variance),
    }
    case.evaluation_dir.mkdir(parents=True, exist_ok=True)
    (case.evaluation_dir / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def _numbers(node):
    return [float(value) for value in (node.text or "").split()]


def read_vtu(path):
    piece = ET.parse(path).getroot().find(".//Piece")
    raw = _numbers(piece.find("./Points/DataArray"))
    points = [tuple(raw[index:index + 3]) for index in range(0, len(raw), 3)]
    cells = {item.get("Name"): item for item in piece.findall("./Cells/DataArray")}
    connectivity = [int(value) for value in _numbers(cells["connectivity"])]
    offsets = [int(value) for value in _numbers(cells["offsets"])]
    fields = {item.get("Name"): _numbers(item) for item in piece.findall("./CellData/DataArray")}
    point_arrays = {item.get("Name"): item for item in piece.findall("./PointData/DataArray")}
    if point_arrays:
        starts = [0] + offsets[:-1]
        for name, item in point_arrays.items():
            raw_values = _numbers(item)
            components = int(item.get("NumberOfComponents", "1"))
            averaged = []
            for start, end in zip(starts, offsets):
                nodes = connectivity[start:end]
                for component in range(components):
                    averaged.append(sum(raw_values[node * components + component] for node in nodes) / len(nodes))
            fields[name] = averaged
    return points, connectivity, offsets, fields


PAINT = LinearSegmentedColormap.from_list("paintmix", ("#2457a6", "#3f9b68", "#f0c94d"), N=256)


def rgb(cmap, fraction):
    clipped = max(0.0, min(1.0, float(fraction)))
    color = (PAINT if cmap == "paintmix" else colormaps[cmap])(clipped)
    return tuple(round(channel * 255) for channel in color[:3])


def render_fields(vtu: Path, output: Path):
    points, connectivity, offsets, fields = read_vtu(vtu)
    velocity = fields["U"]
    speed = [math.hypot(velocity[index], velocity[index + 1]) for index in range(0, len(velocity), 3)]
    maximum = max(speed)
    image = Image.new("RGB", (1500, 760), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    left, width = 130, 1260
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
    height = round(width * (ymax - ymin) / (xmax - xmin))
    starts = [0] + offsets[:-1]
    for row, (values, cmap, value_max, title) in enumerate((
        (fields["T"], "paintmix", 1.0, "Passive scalar T (blue + yellow -> green)"),
        (speed, "viridis", maximum, f"Velocity magnitude |U| (max {maximum:.4f} m/s)"),
    )):
        top = 80 + row * 350
        draw.text((left, top - 40), title, fill="black", font=font)
        for cell, (start, end) in enumerate(zip(starts, offsets)):
            xy = {(round(points[node][0], 12), round(points[node][1], 12)) for node in connectivity[start:end]}
            if len(xy) < 3:
                continue
            cx, cy = sum(x for x, _ in xy) / len(xy), sum(y for _, y in xy) / len(xy)
            polygon = sorted(xy, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
            projected = [(left + (x - xmin) / (xmax - xmin) * width, top + height - (y - ymin) / (ymax - ymin) * height) for x, y in polygon]
            draw.polygon(projected, fill=rgb(cmap, values[cell] / value_max if value_max else 0))
        draw.rectangle((left, top, left + width, top + height), outline="black", width=2)
        bar_top = top + height + 35
        for index in range(700):
            x0, x1 = left + index * width / 700, left + (index + 1) * width / 700 + 1
            draw.rectangle((x0, bar_top, x1, bar_top + 16), fill=rgb(cmap, index / 699))
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def render_velocity_field(vtu: Path, output: Path):
    """Render a compact velocity-magnitude field for introductory material."""
    points, connectivity, offsets, fields = read_vtu(vtu)
    velocity = fields["U"]
    speed = [math.hypot(velocity[index], velocity[index + 1])
             for index in range(0, len(velocity), 3)]
    maximum = max(speed)
    image = Image.new("RGB", (1500, 330), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    left, width, top = 130, 1260, 70
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
    height = round(width * (ymax - ymin) / (xmax - xmin))
    starts = [0] + offsets[:-1]
    draw.text((left, top - 42), "Velocity magnitude |U| [m/s]", fill="black", font=font)
    for cell, (start, end) in enumerate(zip(starts, offsets)):
        xy = {(round(points[node][0], 12), round(points[node][1], 12))
              for node in connectivity[start:end]}
        if len(xy) < 3:
            continue
        cx, cy = sum(x for x, _ in xy) / len(xy), sum(y for _, y in xy) / len(xy)
        polygon = sorted(xy, key=lambda point: math.atan2(point[1] - cy, point[0] - cx))
        projected = [
            (left + (x - xmin) / (xmax - xmin) * width,
             top + height - (y - ymin) / (ymax - ymin) * height)
            for x, y in polygon
        ]
        draw.polygon(projected, fill=rgb("viridis", speed[cell] / maximum if maximum else 0))
    draw.rectangle((left, top, left + width, top + height), outline="black", width=2)
    bar_top = top + height + 32
    for index in range(700):
        x0, x1 = left + index * width / 700, left + (index + 1) * width / 700 + 1
        draw.rectangle((x0, bar_top, x1, bar_top + 18), fill=rgb("viridis", index / 699))
    draw.text((left, bar_top + 22), "0", fill="black", font=font)
    maximum_label = f"{maximum:.3f} m/s"
    draw.text((left + width - 105, bar_top + 22), maximum_label, fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def mixing_profile_data(vtu: Path, geometry, samples=500):
    points, connectivity, offsets, fields = read_vtu(vtu)
    starts = [0] + offsets[:-1]
    centers = np.asarray([[np.mean([points[n][0] for n in connectivity[s:e]]), np.mean([points[n][1] for n in connectivity[s:e]])] for s, e in zip(starts, offsets)])
    scalar = np.asarray(fields["T"])
    x = np.linspace(0, geometry.length, samples)
    dx, mixing = geometry.length / len(x), []
    for position in x:
        band = np.abs(centers[:, 0] - position) <= dx
        if not np.any(band):
            band[np.argmin(np.abs(centers[:, 0] - position))] = True
        values = scalar[band]
        mean = values.mean()
        mixing.append(np.clip(1 - values.std() / np.sqrt(max(mean * (1 - mean), 1e-30)), 0, 1))
    return x, np.asarray(mixing)


def render_mixing_profile(vtu: Path, geometry, output: Path):
    x, mixing = mixing_profile_data(vtu, geometry)
    figure, axis = plt.subplots(figsize=(12, 4.8))
    axis.plot(x * 1000, mixing, color="#e66101", linewidth=2.4)
    start = geometry.mixing_start * 1000
    end = (geometry.mixing_start + geometry.mixing_length) * 1000
    axis.axvspan(start, end, color="#eeeeee", zorder=-2)
    axis.set(xlabel="x [mm]", ylabel="Cross-sectional mixing index [-]", ylim=(-0.03, 1.03))
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


class Evaluator:
    """Evaluate and visualize one completed Case."""

    @staticmethod
    def _latest_vtu(case: Case) -> Path:
        vtk_name = case.solver_config.postprocess.vtk_directory
        relative = Path(vtk_name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("solver.postprocess.vtk_directory must be a relative path")
        files = list((case.foam_dir / relative).glob("*/internal.vtu"))
        if not files:
            raise RuntimeError("VTK result is unavailable; run Solver.run(case) first")
        return max(files, key=lambda path: path.stat().st_mtime)

    def evaluate(self, case: Case):
        self._latest_vtu(case)
        return calculate_metrics(case)

    def visualize(self, case: Case):
        latest_vtu = self._latest_vtu(case)
        render_fields(latest_vtu, case.evaluation_dir / "fields.png")
        render_mixing_profile(
            latest_vtu,
            case.geometry,
            case.evaluation_dir / "mixing_profile.png",
        )
        return self

    def run(self, case: Case):
        result = self.evaluate(case)
        self.visualize(case)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=Path)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    case_path = args.case.resolve()
    case = Case.load(case_path)
    evaluator = Evaluator()
    result = evaluator.evaluate(case) if args.metrics_only else evaluator.run(case)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
