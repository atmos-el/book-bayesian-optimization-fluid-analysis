"""Parameterized Gmsh/OpenFOAM static-mixer package."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .case import Case
    from .config import SolverConfig
    from .evaluator import Evaluator
    from .geometry import Geometry, GeometryBuilder
    from .solver import Solver

__all__ = ["Case", "Geometry", "GeometryBuilder", "SolverConfig", "Solver", "Evaluator"]


def __getattr__(name: str):
    """Load public classes lazily so module CLIs do not import each other."""
    if name == "Case":
        from .case import Case
        return Case
    if name == "Geometry":
        from .geometry import Geometry
        return Geometry
    if name == "GeometryBuilder":
        from .geometry import GeometryBuilder

        return GeometryBuilder
    if name == "SolverConfig":
        from .config import SolverConfig

        return SolverConfig
    if name == "Evaluator":
        from .evaluator import Evaluator

        return Evaluator
    if name == "Solver":
        from .solver import Solver
        return Solver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
