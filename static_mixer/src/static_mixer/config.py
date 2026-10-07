"""Typed configuration for an OpenFOAM static-mixer solve."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MeshConfig:
    nx: int
    ny: int
    mesh_file: str


@dataclass(frozen=True)
class FluidConfig:
    nu: float
    scalar_diffusivity: float
    rho: float


@dataclass(frozen=True)
class BoundaryConfig:
    outlet_velocity: float


@dataclass(frozen=True)
class ControlConfig:
    flow_iterations: int
    write_interval: int = 10
    write_generations: int = 2
    cores: int = 1


@dataclass(frozen=True)
class PostprocessConfig:
    vtk_directory: str = "VTK"


@dataclass(frozen=True)
class SolverConfig:
    mesh: MeshConfig
    fluid: FluidConfig
    boundary: BoundaryConfig
    control: ControlConfig
    postprocess: PostprocessConfig = PostprocessConfig()

    @classmethod
    def from_config(cls, config: dict) -> "SolverConfig":
        """Build a typed solver configuration from decoded JSON."""
        return cls(
            mesh=MeshConfig(**config["mesh"]),
            fluid=FluidConfig(**config["fluid"]),
            boundary=BoundaryConfig(**config["boundary"]),
            control=ControlConfig(**config["control"]),
            postprocess=PostprocessConfig(**config.get("postprocess", {})),
        )

    def to_config(self) -> dict:
        """Return the JSON-serializable canonical representation."""
        return asdict(self)
