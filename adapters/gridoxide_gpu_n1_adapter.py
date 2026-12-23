"""gridoxide (GPU): N-1 contingency analysis through
`GpuBatchSolver.solve_contingencies` (`native`, one GPU).

The batch adapter's method (adapters/gridoxide_gpu_batch_adapter.py) on a
case's outages. An outage that keeps the network connected changes only
the Y-bus values at the outaged branch's positions, not its pattern, so
every outage is a member of the same uniform batch: each carries its
changed values as a delta on the intact Y-bus, which two kernels apply to
the rows it touches. (An outage that splits the network would go to the
CPU; no outage here does, `cases.contingency`.)

Input: the batch adapter's model and session. Outages and their joins: the CPU
adapter's (`outage_ids` in adapters/gridoxide_n1_adapter.py), one branch per
contingency by its row in the `.m`'s branch matrix, its buses asserted against
the outage file's.

Settings: the batch adapter's. The timed call is the base case from flat
start and `solve_contingencies`, which copies the voltages to the host.
`capacity=1024`: case1354pegase#n1-full is two chunks, case2869pegase's four,
case9241pegase's fifteen. An outage that does not converge raises
DidNotConverge with the count.

Results (A100-SXM4-40GB, gridoxide d105bf4, cuDSS 1.0.0; ms per outage,
the batch adapter's comparison): every outage of every case accepted, the
only GPU tool here of which that holds.

    case                     gridoxide  gpusim2grid       ExaPF (GPU)          (lightsim2grid)
    case1354pegase#n1        0.58       0.51              0.52                 (0.13)
    case2869pegase#n1        1.37       160 NaN           167 not converged    (0.25)
    case9241pegase#n1        4.83       3.65              6.86                 (1.43)
    case1354pegase#n1-full   0.31       0.11, 148 failed  0.24                 (0.091)
    case2869pegase#n1-full   0.61       0.26, 1 failed    out of memory        (0.27)
    case9241pegase#n1-full   2.24       0.86, 16 failed   out of memory        (1.26)

gpusim2grid's figures here are 0.2.0rc0's. Since 0.4.0 it runs cuDSS 1.0.0,
accepts all of case2869pegase#n1 and is faster on every `#n1` case
(adapters/gpusim2grid_n1_adapter.py). In that comparison it and ExaPF.jl both
ran cuDSS 0.8.0, and both failed
case2869pegase#n1, which gridoxide on 1.0.0 solves whole. gpusim2grid is
accepted only on case1354pegase#n1 and case9241pegase#n1, 1.1-1.3x faster
there, for the batch adapter's reasons (e35773e's message said 1.1-2.6x,
counting the `#n1-full` cases, which gpusim2grid fails); 30 CPU threads are
faster than gridoxide on every N-1 case (1.8-5.4x).
"""
from adapters.batch_adapter import ContingencyAdapter, base_case
from adapters.gridoxide_batch_adapter import batch_solution, check
from adapters.gridoxide_gpu_adapter import CAPACITY, GridoxideGpu, session, solve_base
from adapters.gridoxide_n1_adapter import outage_ids


class GridoxideGpuN1(GridoxideGpu, ContingencyAdapter):
    mode = "native"
    threaded = False
    settings = GridoxideGpu.settings | {"mode": "native", "batch_api": "GpuBatchSolver.solve_contingencies",
                                        "entry_point": "GpuBatchSolver.solve_contingencies",
                                        "start": "base-case solution", "capacity": CAPACITY}

    def load(self, case):
        model, gpu = session(base_case(case))
        return {"model": model, "gpu": gpu, "contingencies": [[i] for i in outage_ids(case, model)], "found": None}

    def solve(self, model, threads=1):
        assert threads == 1, "one GPU: threads are not a setting"
        solve_base(model["model"])
        found = model["gpu"].solve_contingencies(model["contingencies"])
        check(found, "outages")
        model["found"] = found

    def solution(self, model, case):
        return batch_solution(model["found"])
