"""Static-mixer geometry model and Gmsh geometry-file builder."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from threading import Lock
from typing import TYPE_CHECKING

import gmsh

if TYPE_CHECKING:
    from .case import Case


@dataclass(frozen=True)
class Geometry:
    """Physical dimensions and baffle arrangement of the static mixer."""

    width: float
    depth: float
    baffle_thickness: float
    inlet_length_ratio: float
    mixing_length_ratio: float
    outlet_length_ratio: float
    baffle_count: int
    baffle_first_length: float
    baffle_last_length: float
    baffle_stagger: float
    baffle_angle: float

    @classmethod
    def from_config(cls, config: dict) -> "Geometry":
        geometry = cls(
            width=config["width"],
            depth=config["depth"],
            baffle_thickness=config["baffle_thickness"],
            inlet_length_ratio=config["inlet_length_ratio"],
            mixing_length_ratio=config["mixing_length_ratio"],
            outlet_length_ratio=config["outlet_length_ratio"],
            baffle_count=int(config["baffle_count"]),
            baffle_first_length=config["baffle_first_length"],
            baffle_last_length=config["baffle_last_length"],
            baffle_stagger=config["baffle_stagger"],
            baffle_angle=config["baffle_angle"],
        )
        geometry.validate()
        return geometry

    def to_config(self) -> dict:
        """Return the JSON-serializable canonical representation."""
        return asdict(self)

    @property
    def length(self) -> float:
        return self.width * (
            self.inlet_length_ratio + self.mixing_length_ratio + self.outlet_length_ratio
        )

    @property
    def height(self) -> float:
        return self.width

    @property
    def mixing_start(self) -> float:
        return self.inlet_length_ratio * self.width

    @property
    def mixing_length(self) -> float:
        return self.mixing_length_ratio * self.width

    @property
    def pitch(self) -> float:
        return self.mixing_length / (self.baffle_count + 1)

    @property
    def baffle_length_ratios(self) -> tuple[float, ...]:
        if self.baffle_count == 1:
            return (self.baffle_first_length,)
        return tuple(
            self.baffle_first_length
            + (self.baffle_last_length - self.baffle_first_length) * i / (self.baffle_count - 1)
            for i in range(self.baffle_count)
        )

    @property
    def baffle_lengths(self) -> tuple[float, ...]:
        return tuple(ratio * self.width for ratio in self.baffle_length_ratios)

    @property
    def center_positions(self) -> tuple[float, ...]:
        return tuple(self.mixing_start + (i + 1) * self.pitch for i in range(self.baffle_count))

    @property
    def top_baffle_x(self) -> tuple[float, ...]:
        offset = self.baffle_stagger * self.pitch / 4
        return tuple(x - offset for x in self.center_positions)

    @property
    def bottom_baffle_x(self) -> tuple[float, ...]:
        offset = self.baffle_stagger * self.pitch / 4
        return tuple(x + offset for x in self.center_positions)

    @property
    def bottom_baffle_polygons(self) -> tuple[tuple[tuple[float, float], ...], ...]:
        return tuple(
            self._baffle_polygon(x, length, top=False)
            for x, length in zip(self.bottom_baffle_x, self.baffle_lengths)
        )

    @property
    def top_baffle_polygons(self) -> tuple[tuple[tuple[float, float], ...], ...]:
        return tuple(
            self._baffle_polygon(x, length, top=True)
            for x, length in zip(self.top_baffle_x, self.baffle_lengths)
        )

    @property
    def baffle_polygons(self) -> tuple[tuple[tuple[float, float], ...], ...]:
        """Return all wall-attached baffle polygons."""
        return self.bottom_baffle_polygons + self.top_baffle_polygons

    def _baffle_polygon(
        self, x: float, length: float, *, top: bool
    ) -> tuple[tuple[float, float], ...]:
        """Build one constant-thickness baffle rotated about its wall root."""
        # Avoid micron-scale root edges when an optimizer proposes an angle
        # numerically close to the exactly vertical special case.
        effective_angle = 0.0 if self.baffle_angle < 1.0 else self.baffle_angle
        angle = math.radians(effective_angle)
        sine, cosine = math.sin(angle), math.cos(angle)
        half = self.baffle_thickness / 2
        if not top:
            if effective_angle == 0:
                return ((x - half, 0), (x - half, length),
                        (x + half, length), (x + half, 0))
            return (
                (x, 0),
                (x - half * cosine, half * sine),
                (x + length * sine - half * cosine, length * cosine + half * sine),
                (x + length * sine + half * cosine, length * cosine - half * sine),
                (x + half / cosine, 0),
            )
        if effective_angle == 0:
            return ((x + half, self.height), (x + half, self.height - length),
                    (x - half, self.height - length), (x - half, self.height))
        return (
            (x + half / cosine, self.height),
            (x + length * sine + half * cosine, self.height - length * cosine + half * sine),
            (x + length * sine - half * cosine, self.height - length * cosine - half * sine),
            (x - half * cosine, self.height - half * sine),
            (x, self.height),
        )

    def validate(self) -> None:
        if not 3 <= self.baffle_count <= 6:
            raise ValueError("baffle_count must be between 3 and 6")
        if not 0 <= self.baffle_first_length <= 0.4:
            raise ValueError("baffle_first_length must be between 0 and 0.4")
        if not 0 <= self.baffle_last_length <= 0.4:
            raise ValueError("baffle_last_length must be between 0 and 0.4")
        if not 0 <= self.baffle_stagger <= 1:
            raise ValueError("baffle_stagger must be between 0 and 1")
        if not 0 <= self.baffle_angle <= 45:
            raise ValueError("baffle_angle must be between 0 and 45 degrees")
        half = self.baffle_thickness / 2
        if any(ratio >= 0.5 for ratio in self.baffle_length_ratios):
            raise ValueError("Every baffle must be shorter than half the channel width")


class GeometryBuilder:
    """Build and serialize a Gmsh model from the case geometry."""

    _gmsh_lock = Lock()

    def build(self, case: Case) -> None:
        """Write the case geometry file from its canonical input."""
        output = case.geometry_path
        if output.suffix != ".geo_unrolled":
            raise ValueError("builder output must use the .geo_unrolled extension")
        geometry = case.geometry
        output.parent.mkdir(parents=True, exist_ok=True)
        with self._gmsh_lock:
            gmsh.initialize()
            try:
                self._build_model(geometry)
                gmsh.write(str(output))
            finally:
                gmsh.finalize()

    def _build_model(self, geometry: Geometry) -> None:
        gmsh.model.add("staticMixer")
        coordinates = self._fluid_boundary(geometry)
        gmsh_geometry = gmsh.model.geo
        points = [gmsh_geometry.addPoint(x, y, 0) for x, y in coordinates]
        lines = [
            gmsh_geometry.addLine(points[i], points[(i + 1) % len(points)])
            for i in range(len(points))
        ]
        gmsh_geometry.addPlaneSurface([gmsh_geometry.addCurveLoop(lines)])
        gmsh_geometry.synchronize()

    def _fluid_boundary(self, geometry: Geometry) -> list[tuple[float, float]]:
        """Return the counter-clockwise channel boundary including baffle notches."""
        s = geometry
        points = [(0, 0)]
        for polygon, length in zip(s.bottom_baffle_polygons, s.baffle_lengths):
            if length == 0:
                continue
            points.extend(polygon)
        points.extend([(s.length, 0), (s.length, s.height)])
        for polygon, length in reversed(tuple(zip(s.top_baffle_polygons, s.baffle_lengths))):
            if length == 0:
                continue
            points.extend(polygon)
        points.extend([(0, s.height), (0, s.height / 2)])
        return points
