"""gridoxide (GPU): what its adapters share, the tool's identity and its
session, and the power flow. See adapters/gridoxide_gpu_batch_adapter.py for
the batch's method and its settings.

Power flow: `GpuBatchSolver.solve_single(model, start="flat")`, a batch of one
on a session of capacity 1, on `Model.load`'s model and input as
adapters/gridoxide_adapter.py, flat start and tolerance as there. One system
is cuDSS's worst case, its cost roughly fixed per system: it is here to compare
with the other GPU tools, not because a device suits a single solve.

A session (`GpuBatchSolver`) is built from a model: it solves the base case
(on the CPU, from gridoxide's linear start, to the session's tolerance), takes
that solution as every scenario's start, and keeps cuDSS's symbolic analysis
and the device buffers for `CAPACITY` scenarios, so every later solve on it
costs no analysis.
"""
import ctypes
import glob
import os

import numpy as np

from adapters.gridoxide_adapter import GridoxideAdapter, bus_number
from adapters.solver_adapter import MAX_ITERATIONS, TOLERANCE_PU, DidNotConverge, Solution, SolverAdapter
from cases.registry import CASES, m_path

CAPACITY = 1024
# Steps on a sweep's shared first-step factors before Newton's; see
# adapters/gridoxide_gpu_batch_adapter.py.
CHORD_STEPS = 12
CHORD_BELOW = 0.9


def cuda_versions() -> dict[str, str]:
    """The device, driver, CUDA runtime and cuDSS the numbers were measured
    on, from the libraries the process loads."""
    cuda, cudart = ctypes.CDLL("libcuda.so.1"), ctypes.CDLL("libcudart.so.12")
    assert cuda.cuInit(0) == 0, "no usable CUDA device"
    device, name, driver, runtime = ctypes.c_int(), ctypes.create_string_buffer(256), ctypes.c_int(), ctypes.c_int()
    assert cuda.cuDeviceGet(ctypes.byref(device), 0) == 0 and cuda.cuDeviceGetName(name, 256, device) == 0
    cuda.cuDriverGetVersion(ctypes.byref(driver))
    cudart.cudaRuntimeGetVersion(ctypes.byref(runtime))
    v = lambda x: f"{x // 1000}.{x % 1000 // 10}"
    (cudss,) = glob.glob("/opt/cuda-rt/libcudss.so.*.*")
    return {"gpu": name.value.decode(), "cuda_driver": v(driver.value), "cuda_runtime": v(runtime.value),
            "cudss": os.path.basename(cudss).rpartition(".so.")[2]}


def session(case: str):
    """The model of `case` and a GPU session on it, whose scenarios start from
    its solved base case."""
    import gridoxide
    model = gridoxide.Model.load(str(m_path(case)))
    return model, gridoxide.GpuBatchSolver(model, capacity=CAPACITY, chord_steps=CHORD_STEPS, chord_below=CHORD_BELOW,
                                           tol=TOLERANCE_PU, max_iter=MAX_ITERATIONS)


def solve_base(model) -> None:
    """The base case from flat start, as the problem times it with a batch."""
    try:
        model.power_flow(init="flat", tol=TOLERANCE_PU, max_iter=MAX_ITERATIONS)
    except RuntimeError as e:
        raise DidNotConverge(f"base case: {e}") from e


class GridoxideGpu:
    name = "gridoxide_gpu"
    display_name = "gridoxide (GPU)"
    color = "#8b3202"   # tools/palette.py: Rust brown, base, dash-dotted (GPU); #8b3201 is gridoxide's CPU tool
    package = "gridoxide"
    language = "rust"
    modules = ("gridoxide",)
    settings = {"solver": "NewtonRaphson", "backend": "cuda", "linear_solver": "cudss", "precision": "fp64",
                "stopping": "per scenario", "tolerance_pu": TOLERANCE_PU, "max_iteration": MAX_ITERATIONS,
                "commit": os.environ.get("GRIDOXIDE_COMMIT", "unknown")}

    def dependencies(self):
        return SolverAdapter.dependencies(self) | cuda_versions()

    def step_counts(self, model):
        """What the last solve's scenarios took, untimed: `iterations` as
        gridoxide reports it, Newton steps plus one. A fixed-step tool's
        count would be its fixed steps; this shows what stopping every
        scenario at the tolerance costs against them."""
        counts = model["found"].iterations
        return {"iterations_mean": sum(counts) / len(counts), "iterations_max": max(counts),
                "iterations_min": min(counts)}


class GridoxideGpuAdapter(GridoxideGpu, SolverAdapter):
    families = GridoxideAdapter.families
    settings = GridoxideGpu.settings | {"init": "flat", "reader": "Model.load (.m)",
                                        "entry_point": "GpuBatchSolver.solve_single", "capacity": 1}

    def load(self, case):
        import gridoxide
        model = gridoxide.Model.load(str(CASES[case]["file"]))
        gpu = gridoxide.GpuBatchSolver(model, capacity=1, tol=TOLERANCE_PU, max_iter=MAX_ITERATIONS)
        return {"model": model, "gpu": gpu, "found": None}

    def solve(self, model):
        found = model["gpu"].solve_single(model["model"], start="flat")
        if found.status != ["converged"]:
            raise DidNotConverge(f"mismatch {found.max_mismatch[0]} after {found.iterations[0]} iterations")
        model["found"] = found

    def solution(self, model, case):
        found = model["found"]
        ids = [bus_number(n) for n in found.nodes]
        return Solution(dict(zip(ids, np.frombuffer(found.v_pu).tolist())),
                        dict(zip(ids, np.frombuffer(found.angle).tolist())), found.iterations[0])
