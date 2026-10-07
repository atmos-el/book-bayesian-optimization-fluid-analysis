"""Filesystem-backed input object for one simulation case."""
import json
from dataclasses import dataclass
from pathlib import Path

from .config import SolverConfig
from .geometry import Geometry


@dataclass
class Case:
    """One case directory and its canonical input configuration."""

    path: Path
    geometry: Geometry
    solver_config: SolverConfig

    def __post_init__(self) -> None:
        self.path = Path(self.path).resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        input_path = self.path / "input.json"
        config = self.to_config()
        if input_path.exists():
            existing = json.loads(input_path.read_text())
            if existing != config:
                raise ValueError(
                    f"case input differs from existing {input_path}; use a new case path"
                )
        else:
            input_path.write_text(json.dumps(config, indent=2) + "\n")

    @classmethod
    def from_config(cls, path: Path, config: dict) -> "Case":
        """Create a case from decoded case-config JSON."""
        return cls(
            path=path,
            geometry=Geometry.from_config(config["geometry"]),
            solver_config=SolverConfig.from_config(config["solver"]),
        )

    @classmethod
    def load(cls, path: Path) -> "Case":
        """Load the canonical input stored in an existing case directory."""
        path = Path(path)
        return cls.from_config(path, json.loads((path / "input.json").read_text()))

    def to_config(self) -> dict:
        """Return the JSON-serializable canonical case input."""
        return {
            "geometry": self.geometry.to_config(),
            "solver": self.solver_config.to_config(),
        }

    @property
    def geometry_dir(self) -> Path:
        """Directory owned by GeometryBuilder."""
        return self.path / "geometry"

    @property
    def foam_dir(self) -> Path:
        """Directory owned by Solver."""
        return self.path / "foam"

    @property
    def evaluation_dir(self) -> Path:
        """Directory owned by Evaluator."""
        return self.path / "evaluation"

    @property
    def geometry_path(self) -> Path:
        """Return the fixed geometry artifact path inside geometry/."""
        return self.geometry_dir / "geometry.geo_unrolled"

    def require_geometry(self) -> Path:
        """Return the geometry file or reject a case not yet generated."""
        if not self.geometry_path.exists():
            raise RuntimeError(
                "Geometry is unavailable; run GeometryBuilder.build(case) first"
            )
        return self.geometry_path
