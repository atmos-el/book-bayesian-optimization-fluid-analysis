"""OpenFOAM solver lifecycle: prepare, mesh, solve, and post-process a Case."""
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import gmsh

from .case import Case


FOAM_HEADER = """FoamFile
{{
    format ascii;
    class {field_class};
    object {name};
}}
"""


class Solver:
    """Create and execute the OpenFOAM files owned by one Case."""

    image = "opencfd/openfoam-run:2312"
    patches = ("inletBottom", "inletTop", "outlet", "walls", "frontAndBack")

    def _case_file(self, case: Case, configured_name: str) -> Path:
        relative = Path(configured_name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"case output must be a relative path: {configured_name!r}")
        return case.foam_dir / relative

    def _mesh_path(self, case: Case) -> Path:
        return self._case_file(case, case.solver_config.mesh.mesh_file)

    def _vtk_directory(self, case: Case) -> Path:
        return self._case_file(
            case,
            case.solver_config.postprocess.vtk_directory,
        )

    def run(self, case: Case) -> None:
        """Run the complete OpenFOAM lifecycle inside foam/."""
        self.prepare(case)
        self.mesh(case)
        self.solve(case)
        self.postprocess(case)

    def _latest_vtu(self, case: Case) -> Path:
        files = list(self._vtk_directory(case).glob("*/internal.vtu"))
        if not files:
            raise RuntimeError("VTK result is unavailable; run postprocess() first")
        return max(files, key=lambda path: path.stat().st_mtime)

    def prepare(self, case: Case) -> None:
        for name in ("0", "constant", "system"):
            (case.foam_dir / name).mkdir(parents=True, exist_ok=True)
        self._write_initial_fields(case)
        self._write_material_models(case)
        self._write_numerics(case)

    def mesh(self, case: Case) -> None:
        geometry = case.geometry
        if not (case.foam_dir / "system/controlDict").exists():
            raise RuntimeError("Case is not prepared; run prepare() first")
        geometry_path = case.require_geometry()
        mesh_path = self._mesh_path(case)
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        mesh = case.solver_config.mesh
        mesh_size = min(
            geometry.length / mesh.nx,
            geometry.height / mesh.ny,
        )
        gmsh.initialize()
        try:
            gmsh.open(str(geometry_path))
            surfaces = gmsh.model.getEntities(2)
            if len(surfaces) != 1:
                raise RuntimeError(
                    f"geometry file must contain one cross-section surface, got {len(surfaces)}"
                )
            gmsh.model.geo.extrude(
                surfaces, 0, 0, geometry.depth, numElements=[1], recombine=True
            )
            gmsh.model.geo.synchronize()
            self._create_physical_groups(case)
            gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh_size)
            gmsh.model.mesh.generate(3)
            gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.write(str(mesh_path))
        finally:
            gmsh.finalize()
        relative_mesh = shlex.quote(str(mesh_path.relative_to(case.foam_dir)))
        self._docker(case, f"gmshToFoam {relative_mesh} > log.gmshToFoam && "
                     "changeDictionary > log.changeDictionary && "
                     "checkMesh > log.checkMesh")

    def _create_physical_groups(self, case: Case) -> None:
        groups = {name: [] for name in self.patches}
        geometry, tolerance = case.geometry, 1e-10
        for _, tag in gmsh.model.getEntities(2):
            x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(2, tag)
            if z1 - z0 < tolerance:
                patch = "frontAndBack"
            elif abs(x0) < tolerance and abs(x1) < tolerance:
                patch = "inletBottom" if y1 <= geometry.height / 2 + tolerance else "inletTop"
            elif abs(x0 - geometry.length) < tolerance and abs(x1 - geometry.length) < tolerance:
                patch = "outlet"
            else:
                patch = "walls"
            groups[patch].append(tag)
        for name, tags in groups.items():
            if not tags:
                raise RuntimeError(f"Gmsh physical patch {name} is empty")
            group = gmsh.model.addPhysicalGroup(2, tags)
            gmsh.model.setPhysicalName(2, group, name)
        volumes = [tag for _, tag in gmsh.model.getEntities(3)]
        fluid = gmsh.model.addPhysicalGroup(3, volumes)
        gmsh.model.setPhysicalName(3, fluid, "fluid")

    def solve(self, case: Case) -> None:
        if not (case.foam_dir / "constant/polyMesh").exists():
            raise RuntimeError("Mesh is unavailable; run mesh() first")
        cores = case.solver_config.control.cores
        if cores < 1:
            raise ValueError("solver.cores must be at least 1")
        if cores == 1:
            self._docker(case, "simpleFoam > log.simpleFoam")
        else:
            self._docker(case,
                "decomposePar -force > log.decomposePar && "
                f"mpirun --oversubscribe -np {cores} simpleFoam -parallel "
                "> log.simpleFoam && "
                "reconstructPar > log.reconstructPar"
            )
            self._remove_processor_directories(case)

    def postprocess(self, case: Case) -> Path:
        vtk_name = case.solver_config.postprocess.vtk_directory
        if Path(vtk_name).is_absolute() or ".." in Path(vtk_name).parts:
            raise ValueError("solver.postprocess.vtk_directory must be a relative path")
        self._docker(case, "foamToVTK -latestTime -ascii -no-boundary "
                     f"-fields '(T U p)' -name {shlex.quote(vtk_name)} "
                     "> log.foamToVTK")
        return self._latest_vtu(case)

    def _docker(self, case: Case, command: str) -> None:
        workspace = Path.cwd().resolve()
        try:
            relative = case.foam_dir.relative_to(workspace)
        except ValueError as error:
            raise ValueError(f"foam path must be below workspace: {workspace}") from error
        docker = [
            "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
            "--entrypoint", "bash", "-v", f"{workspace}:/work",
            "-w", f"/work/{relative}", self.image, "-c",
            f"source /usr/lib/openfoam/openfoam2312/etc/bashrc && set -e && {command}",
        ]
        subprocess.run(docker, check=True)

    def _write(self, case: Case, relative_path, field_class, body):
        path = case.foam_dir / relative_path
        path.write_text(FOAM_HEADER.format(field_class=field_class, name=path.name) + "\n" + body.strip() + "\n")

    def _write_initial_fields(self, case: Case):
        velocity = case.solver_config.boundary.outlet_velocity
        self._write(case, "0/U", "volVectorField", f"""
dimensions [0 1 -1 0 0 0 0];
internalField uniform ({velocity} 0 0);
boundaryField
{{
    inletBottom {{ type fixedValue; value uniform ({velocity} 0 0); }}
    inletTop {{ type fixedValue; value uniform ({velocity} 0 0); }}
    outlet {{ type fixedValue; value uniform ({velocity} 0 0); }}
    walls {{ type fixedValue; value uniform (0 0 0); }}
    frontAndBack {{ type empty; }}
}}
""")
        self._write(case, "0/p", "volScalarField", """
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inletBottom { type zeroGradient; }
    inletTop { type zeroGradient; }
    outlet { type zeroGradient; }
    walls { type zeroGradient; }
    frontAndBack { type empty; }
}
""")
        self._write(case, "0/T", "volScalarField", """
dimensions [0 0 0 0 0 0 0];
internalField uniform 0.5;
boundaryField
{
    inletBottom { type fixedValue; value uniform 0; }
    inletTop { type fixedValue; value uniform 1; }
    outlet { type zeroGradient; }
    walls { type zeroGradient; }
    frontAndBack { type empty; }
}
""")

    def _write_material_models(self, case: Case):
        fluid = case.solver_config.fluid
        self._write(case, "constant/transportProperties", "dictionary", f"""
transportModel Newtonian;
nu [0 2 -1 0 0 0 0] {fluid.nu};
DT [0 2 -1 0 0 0 0] {fluid.scalar_diffusivity};
""")
        for name in ("momentumTransport", "turbulenceProperties"):
            self._write(case, f"constant/{name}", "dictionary", "simulationType laminar;")

    def _write_numerics(self, case: Case):
        solver = case.solver_config.control
        diffusivity = case.solver_config.fluid.scalar_diffusivity
        self._write(case, "system/controlDict", "dictionary", f"""
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {solver.flow_iterations};
deltaT 1;
writeControl timeStep;
writeInterval {solver.write_interval};
purgeWrite {solver.write_generations};
runTimeModifiable false;
functions
{{
    mixScalar
    {{
        type scalarTransport;
        libs (solverFunctionObjects);
        field T;
        D {diffusivity};
        executeControl timeStep;
        executeInterval 1;
        writeControl writeTime;
    }}
}}
""")
        self._write(case, "system/fvSchemes", "dictionary", """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss upwind;
    div(phi,T) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""")
        self._write(case, "system/fvSolution", "dictionary", """
solvers
{
    p { solver PCG; preconditioner DIC; tolerance 1e-8; relTol 0.05; maxIter 100; }
    U { solver PBiCGStab; preconditioner DILU; tolerance 1e-8; relTol 0.05; maxIter 100; }
    T { solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0; maxIter 200; }
}
SIMPLE { nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }
relaxationFactors { fields { p 0.3; } equations { U 0.7; T 0.7; } }
""")
        self._write(case, "system/changeDictionaryDict", "dictionary",
                    "boundary { walls { type wall; } frontAndBack { type empty; } }")
        self._write(case, "system/decomposeParDict", "dictionary", f"""
numberOfSubdomains {solver.cores};
method scotch;
""")

    def _remove_processor_directories(self, case: Case):
        """Remove decomposed data after successful reconstruction."""
        for path in case.foam_dir.glob("processor*"):
            suffix = path.name.removeprefix("processor")
            if path.is_dir() and suffix.isdigit():
                shutil.rmtree(path)
