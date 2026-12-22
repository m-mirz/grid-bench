"""gridoxide (GPU): DC power flow through `GpuDcSolver.solve_single`, and DC
N-1 through `GpuDcSolver.solve_contingencies` (`native`, one GPU).

The DC power flow is the CPU's `DcSolver` with its reduced solve on the device,
on the session's cuDSS factorization: input, model and joins as below, one
right-hand side per solve, so one system's fixed cost, on a session of capacity
1. The rest of this docstring is DC N-1.

gridoxide's DC N-1 on an NVIDIA GPU (its `gpu` feature, gridoxide-gpu's
`GpuDcSolver`): the reduced susceptance matrix factored by cuDSS once per
session; per chunk of outages one solve with a right-hand side per outage
(the angle response to a unit transfer across the outaged branch), then
kernels for each outage's transfer and its angles and flows, the same
arithmetic as the CPU's `contingencies` (adapters/gridoxide_dc_adapter.py). The
chunks run through page-locked staging over two streams, so a chunk's copy to
the host overlaps the next one's compute: on case9241pegase#dcn1-full the
angles and flows are 2.9 GB, and bringing them to the host is most of the time.

Input and joins: the CPU adapter's. `Model.load` on the case's `.m`, buses by
MATPOWER bus number and branches by row of the branch matrix, from the ids the
session gives its rows (`nodes`, `branches`); each outage's buses asserted
against the outage file's.

Settings:
- The timed call is `solve_contingencies(outages)`: the base case's DC
  power flow on the CPU (one sparse solve, the session's `DcSolver`), every
  outage on the device, and the angles and flows on the host as read-only
  float64 buffers, which numpy views without a copy. The session (cuDSS's
  analysis and factorization, the device buffers) is built in `load`, as the
  CPU adapter's factorization is not: `dc_power_flow()` makes it in that
  adapter's timed call.
- `capacity=1024` outages per chunk: 512 and 2048 timed slower on
  case9241pegase#dcn1-full (gridoxide's plans/GPU_DC_PLAN.md).
- FP64, cuDSS's default settings.
- An outage the device reports unsolved (a radial branch) fails the case;
  none of these outages islands the grid (`cases.contingency`).
- Thread count: not a setting (one GPU); the host copies use every core.

Results (A100-SXM4-40GB, gridoxide 5d14426, cuDSS 1.0.0; ms per call, the
CPU adapter on 30 threads and ToOp on the same machine): every case
accepted, angles graded, within 8.2e-10 MW.

    case                       gridoxide (GPU)  gridoxide (CPU, 30)  ToOp (GPU, flows only)
    case9241pegase#dcn1        9.8              74                   51, rejected
    case1354pegase#dcn1-full   7.3              17                   55
    case2869pegase#dcn1-full   53               65                   112, rejected
    case9241pegase#dcn1-full   529              617                  893, rejected

The call includes freeing the previous call's result when the adapter
replaces it, about 300 ms of the 529 (2.9 GB) and the same in the CPU
adapter's 617; in gridoxide's own bench, which frees outside the clock,
234 against 324 ms. The CPU adapter also rebuilds its factorization in the
call (about 35 ms there), which this one keeps in its session.
"""
from adapters.batch_adapter import base_case
from adapters.dc_adapter import DcAdapter, DcContingencyAdapter
from adapters.gridoxide_dc_adapter import dc_solution, outage_arrays
from adapters.gridoxide_gpu_adapter import GridoxideGpu
from adapters.gridoxide_n1_adapter import outage_ids
from adapters.solver_adapter import DidNotConverge
from cases.registry import CASES

CAPACITY = 1024


class GridoxideGpuDc(GridoxideGpu, DcAdapter):
    settings = {"method": "dc, the reduced solve on the device", "api": "GpuDcSolver.solve_single",
                "linear_solver": "cudss", "precision": "fp64", "capacity": 1,
                "shunt_conductance": "as load (MATPOWER)", "reader": "Model.load (.m)",
                "commit": GridoxideGpu.settings["commit"]}

    def load(self, case):
        import gridoxide
        model = gridoxide.Model.load(str(CASES[base_case(case)]["file"]))
        return {"model": model, "gpu": gridoxide.GpuDcSolver(model, capacity=1), "out": None}

    def solve(self, model):
        try:
            model["out"] = model["gpu"].solve_single(model["model"])
        except RuntimeError as e:
            raise DidNotConverge(str(e)) from e

    def solution(self, model, case):
        angles, flows, _ = model["out"]
        return dc_solution(model["gpu"].nodes, model["gpu"].branches, angles, flows)


class GridoxideGpuDcN1(GridoxideGpu, DcContingencyAdapter):
    mode = "native"
    threaded = False
    settings = {"method": "LODF, angles and flows, on the device", "api": "GpuDcSolver.solve_contingencies",
                "linear_solver": "cudss", "precision": "fp64", "capacity": CAPACITY,
                "reader": "Model.load (.m)", "commit": GridoxideGpu.settings["commit"]}

    def load(self, case):
        import gridoxide
        model = gridoxide.Model.load(str(CASES[base_case(case)]["file"]))
        gpu = gridoxide.GpuDcSolver(model, capacity=CAPACITY)
        return {"gpu": gpu, "outages": outage_ids(case, model), "nodes": gpu.nodes, "branches": gpu.branches,
                "va": None, "pf": None}

    def solve(self, model, threads=1):
        assert threads == 1, "one GPU: threads are not a setting"
        found = model["gpu"].solve_contingencies(model["outages"])
        model["va"], model["pf"] = outage_arrays(found, model["outages"], model["nodes"], model["branches"])

    def solution(self, model, case):
        return dc_solution(model["nodes"], model["branches"], model["va"], model["pf"])
