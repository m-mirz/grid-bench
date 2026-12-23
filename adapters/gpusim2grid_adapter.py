"""gpusim2grid: AC Newton-Raphson on an NVIDIA GPU (CUDA, cuDSS), seeded
from a lightsim2grid grid. Its own image (tool-configs/gpusim2grid), built
from the commit of its v0.4.0 release, with lightsim2grid 1.3.2 compiled
from source next to it; results go to `results-docker/gpu/`, next to
lightsim2grid run on the same machine.

Input: lightsim2grid's `init_from_matpower` on the prepared `.mat`, exactly
as adapters/lightsim2grid_adapter.py, with its documented loss (online
generators on PQ-typed buses regulate voltage): gpusim2grid reads its
Ybus, injections and bus types off that grid through its C++ bridge, so
both solve the same imported problem. Bus ids: gpusim2grid works in
lightsim2grid's AC-solver numbering, mapped to the grid's buses (one per
MATPOWER bus, in file order) by `id_ac_solver_to_me`, asserted.

Settings:
- One session per case, `AcPfGPU((Ybus, v_flat, Sbus, slack, slack_weights,
  pv, pq), init_from_n_powerflow=False)`, built in `load` (upload, cuDSS
  analysis and a first solve), then `resolve(v_flat, max_iter=MAX_ITERATIONS,
  tol=TOLERANCE_PU)` per solve: gpusim2grid's way to run many power flows on
  one grid. It keeps the Ybus, the Jacobian structure and the cuDSS analysis,
  as the other tools' persistent models keep theirs, and always iterates from
  the voltage it is given, to the tolerance (‖F‖∞) or the limit. Not
  converged (`converged`) fails. The voltages' copy to the host is timed.
  Until 0.2.0rc0 (416ae9f) re-solving a session crashed the process, so
  results of that version include building a session per solve.
- The arrays are lightsim2grid's, read by gpusim2grid's own
  `extract_grid_arrays` off the grid once its base case is solved
  (`solved_grid`, untimed): AC-solver numbering, one slack. `v_flat` is the
  flat start lightsim2grid's `ac_pf` makes of all-ones: the setpoint
  magnitude at PV and slack buses (read off that solution), 1 p.u.
  elsewhere, every angle zero.
- The explicit arrays, not the grid itself (its C++ bridge), pose the bare
  [pvpq | pq] system, which with the case's one slack is the same system
  (no distributed slack, HVDC, SVC or remote control here).
- `commit`: the release's commit, which the Dockerfile builds
  (tests/test_reports.py checks).
- FP64 (its default, the build's precision), its default cuDSS settings
  (reordering, matching, pivoting), no step damping (off on the
  explicit-array path; lightsim2grid's own solve has none by default).
- No reactive limits or outer loop: gpusim2grid has none.
- One GPU, the one docker-compose passes in (`GRID_BENCH_GPU`);
  `dependencies` records it with the driver and CUDA runtime. Memory
  (`rss_*`) is host memory; device memory is not measured.
"""
import ctypes
import glob
import os

import numpy as np

from adapters.lightsim2grid_adapter import flat_start
from adapters.solver_adapter import MAX_ITERATIONS, TOLERANCE_PU, DidNotConverge, Solution, SolverAdapter
from cases.matpower import BUS_I, parse_m
from cases.registry import CASES, mat_path


def cuda_versions() -> dict[str, str]:
    """The device, driver and CUDA runtime the numbers were measured on, from
    the CUDA libraries the process loads (gpusim2grid reports none)."""
    cuda, cudart = ctypes.CDLL("libcuda.so.1"), ctypes.CDLL("libcudart.so.12")
    assert cuda.cuInit(0) == 0, "no usable CUDA device"
    device, name, driver, runtime = ctypes.c_int(), ctypes.create_string_buffer(256), ctypes.c_int(), ctypes.c_int()
    assert cuda.cuDeviceGet(ctypes.byref(device), 0) == 0 and cuda.cuDeviceGetName(name, 256, device) == 0
    cuda.cuDriverGetVersion(ctypes.byref(driver))
    cudart.cudaRuntimeGetVersion(ctypes.byref(runtime))
    v = lambda x: f"{x // 1000}.{x % 1000 // 10}"
    (cudss,) = glob.glob("/opt/cuda-rt/libcudss.so.*.*")   # the full version, whatever its major; none or two raise
    return {"gpu": name.value.decode(), "cuda_driver": v(driver.value), "cuda_runtime": v(runtime.value),
            "cudss": os.path.basename(cudss).rpartition(".so.")[2]}


def solved_grid(case: str):
    """lightsim2grid's grid of the case, its base case solved from the flat
    start on the CPU: every gpusim2grid session is built from a solved grid
    (built from one that is not, 0.2.0rc0's bridge crashed the process)."""
    from lightsim2grid.algorithm import AlgorithmType
    from lightsim2grid.network import init_from_matpower
    grid = init_from_matpower(str(mat_path(case)))
    grid.change_algorithm(AlgorithmType.NR_KLU)
    v_flat = flat_start(grid)
    if grid.ac_pf(v_flat.copy(), MAX_ITERATIONS, TOLERANCE_PU).shape[0] == 0:
        raise DidNotConverge("lightsim2grid's base case did not converge")
    return grid, v_flat


def bus_ids(case: str, grid) -> list[str]:
    """MATPOWER bus numbers of the AC solver's buses, in its order."""
    number = parse_m(CASES[case]["file"])["bus"][:, BUS_I].astype(int)
    assert len(grid.get_bus_vn_kv()) == len(number), "one lightsim2grid bus per MATPOWER bus"
    return [str(number[i]) for i in grid.id_ac_solver_to_me()]


COMMIT = "dcf5390bde3f3cd8f1572ea93fa0abbd26bb36fb"   # v0.4.0


class Gpusim2gridAdapter(SolverAdapter):
    name = "gpusim2grid"
    display_name = "gpusim2grid (GPU)"
    color = "#eda101"   # tools/palette.py: C++ yellow, base, dash-dotted (GPU)
    package = "gpusim2grid"
    modules = ("gpusim2grid", "lightsim2grid", "lightsim2grid.network", "lightsim2grid.algorithm")
    language = "c++"
    families = ("matpower", "distribution")
    settings = {"commit": COMMIT, "solver": "NewtonRaphson", "backend": "cuda", "linear_solver": "cudss", "precision": "fp64",
                "entry_point": "AcPfGPU.resolve (explicit arrays)", "init": "flat", "tolerance_pu": TOLERANCE_PU,
                "max_iteration": MAX_ITERATIONS}

    def dependencies(self):
        return SolverAdapter.dependencies(self) | cuda_versions()   # shared by the batch and N-1 adapters

    def load(self, case):
        from gpusim2grid import AcPfGPU
        from gpusim2grid._ls2g_utils import extract_grid_arrays
        grid, _ = solved_grid(case)
        d = extract_grid_arrays(grid, max_iter=MAX_ITERATIONS, tol=TOLERANCE_PU)
        v_flat = np.ones(d["n_bus"], dtype=complex)
        regulated = np.concatenate([d["slack"], d["pv"]])
        v_flat[regulated] = np.abs(d["v_converged"][regulated])
        arrays = (d["Ybus"], v_flat, d["Sbus"], d["slack"], d["slack_weights"], d["pv"], d["pq"])
        gpu = AcPfGPU(arrays, init_from_n_powerflow=False, max_iter=MAX_ITERATIONS, tol=TOLERANCE_PU)
        return {"gpu": gpu, "v_flat": v_flat, "ids": bus_ids(case, grid), "v": None, "iterations": None}

    def solve(self, model):
        timings = model["gpu"].resolve(model["v_flat"], max_iter=MAX_ITERATIONS, tol=TOLERANCE_PU)
        if not timings.converged:
            raise DidNotConverge(f"not converged in {MAX_ITERATIONS} iterations")
        model["v"], model["iterations"] = model["gpu"].solve(), int(timings.nb_iter)

    def solution(self, model, case):
        v, ids = model["v"], model["ids"]
        assert len(v) == len(ids)
        return Solution(dict(zip(ids, np.abs(v))), dict(zip(ids, np.rad2deg(np.angle(v)))), model["iterations"])
