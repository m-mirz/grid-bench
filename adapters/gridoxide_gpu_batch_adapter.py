"""gridoxide (GPU): batch power flow through `GpuBatchSolver.solve_sweep`
(`native`, one GPU).

gridoxide's batched Newton-Raphson on an NVIDIA GPU (its `gpu` feature, the
`gridoxide-gpu` crate): the Jacobians, mismatches and updates of every
scenario in CUDA kernels, the linear systems as one uniform batch of cuDSS
1.0 (one symbolic analysis for the session, then masked refactorizations and
solves), and every scenario stopped at its own convergence: after each step
the host reads back one ‖F‖∞ per scenario and drops the converged ones from
the masks of the next. Its own image (tool-configs/gridoxide_gpu), built
from a pinned commit; results go to `results-docker/gpu/`.

Input: `Model.load` on `cases.prep`'s `.m` (`m_path`), gridoxide's own
MATPOWER reader, with `tol=TOLERANCE_PU` and `max_iter=MAX_ITERATIONS`.
Scenarios and joins: the CPU batch adapter's (`changes` in
adapters/gridoxide_batch_adapter.py), each load's `Pd` and `Qd` and each
generator's `Pg` by id, as arrays. Written into the session in `set_inputs`
(`set_scenarios`).

Settings:
- The timed call is gridoxide's solve of the base case on the CPU from flat
  start (`power_flow(init="flat")`), then `solve_sweep()`, which copies the
  voltages to the host (two float64 buffers). The session's scenarios start
  from the base case's solution as computed in `load`, since a session takes
  its start when it is built (as gpusim2grid's); repeating the solve in the
  call counts the base case, as the problem asks.
- Adaptive stopping, gridoxide's default: every scenario to `TOLERANCE_PU`
  (‖F‖∞ in per unit) or `MAX_ITERATIONS`, never a fixed step count. A
  scenario that does not converge raises DidNotConverge with the count.
- `capacity=1024`: scenarios per chunk on the device. Every `#sweep` and
  `#sweep-1k` is one chunk, a `#sweep-10k` ten. Larger chunks do not help
  on an A100: at 1024 one step keeps the device 99.8 % busy
  (plans/GPU_BATCH_PLAN.md in gridoxide, phase 5), and capacity 2048 timed
  the same on case9241pegase's 10 000.
- The first step on one Jacobian: every scenario starts from the same
  voltages on the same network, so it is one matrix, to the bit. It is
  factored once for the session and the step is one solve with a column per
  scenario, reading one factor where the batch reads one per system.
- `chord_steps=12`, `chord_below=0.9`: up to 12 more steps on those factors,
  each a column of the same solve, then Newton-Raphson. So not Newton-Raphson
  throughout: a chord method first, linear where Newton is quadratic, left
  early by a scenario whose mismatch falls by less than a tenth in a step.
  Every scenario still stops on the same mismatch at the same tolerance, and
  chord steps do not count towards `max_iteration`. On the distribution
  feeders the scenarios leave them at once, so they gain nothing.
- Factor reuse and the CPU hand-off off (`reuse_below=None`,
  `cpu_handoff=None`, the defaults).
- FP64, cuDSS's multiblock factorization and six levels of nested dissection
  (gridoxide's own choice, its scripts/bench/README.md, section 11: 1.3-2.7x
  at 1024 scenarios, half the memory on case9241pegase, the same steps and
  accuracy), no damping, the case's one slack.
- Thread count: not a setting (one GPU); cuDSS's analysis runs on the host
  in `load`.
- One GPU, the one docker-compose passes in (`GRID_BENCH_GPU`);
  `dependencies` records it with the driver, the CUDA runtime and cuDSS.

Results (A100-SXM4-40GB, gridoxide 1dd1c96, cuDSS 1.0.0, `results-docker/gpu/`; s a call,
gpusim2grid and lightsim2grid on its 30 threads as of their last run on the
same machine, "rejected" where the oracle does): every scenario of every sweep
accepted, the only GPU tool here of which that holds.

    case                     gridoxide  gpusim2grid      (lightsim2grid)
    case1354pegase#sweep     0.024      0.096            (0.015)
    case2869pegase#sweep     0.047      0.207            (0.036)
    case9241pegase#sweep     0.191      0.693            (0.198)
    mvlv10616#sweep          0.226      0.637            (0.093)
    case1354pegase#sweep-1k  0.061      0.145, rejected  (0.156)
    case2869pegase#sweep-1k  0.131      0.367            (0.330)
    case9241pegase#sweep-1k  0.554      1.330            (1.813)
    mvlv10616#sweep-1k       0.625      1.273            (1.052)
    case1354pegase#sweep-10k 0.617      1.220            (1.279)
    case2869pegase#sweep-10k 1.284      2.703            (3.335)
    case9241pegase#sweep-10k 5.899      9.209            (17.984)
    mvlv10616#sweep-10k      6.844      9.226            (9.031)

Faster than gpusim2grid on every sweep, 1.3-2.8x on the large ones, and than
lightsim2grid on every sweep of 1000 scenarios or more. gpusim2grid runs cuDSS
0.8.0, cheaper per system than 1.0.0 but NaN in a uniform batch (gridoxide's
plans/GPU_BATCH_PLAN.md, "Correction: A fails on 0.8.0"), which is why
gridoxide-gpu refuses it, and four fixed steps. Here a scenario takes 3 to 12
steps, most of them chord steps, a column of a shared solve each.
"""
from adapters.batch_adapter import BatchAdapter, base_case, scenarios
from adapters.gridoxide_batch_adapter import batch_solution, changes, check, element_ids
from adapters.gridoxide_gpu_adapter import CAPACITY, CHORD_BELOW, CHORD_STEPS, GridoxideGpu, session, solve_base


class GridoxideGpuBatch(GridoxideGpu, BatchAdapter):
    mode = "native"
    threaded = False
    settings = GridoxideGpu.settings | {"mode": "native", "batch_api": "GpuBatchSolver.solve_sweep",
                                        "entry_point": "GpuBatchSolver.solve_sweep",
                                        "chord_steps": CHORD_STEPS, "chord_below": CHORD_BELOW,
                                        "start": "base-case solution", "capacity": CAPACITY}

    def load(self, case):
        model, gpu = session(base_case(case))
        sweep = scenarios(case)
        held = {"model": model, "gpu": gpu, "ids": element_ids(sweep, model), "found": None}
        self.set_inputs(held, sweep)
        return held

    def set_inputs(self, model, sweep):
        model["gpu"].set_scenarios(changes(model["ids"], sweep))

    def solve(self, model, threads=1):
        assert threads == 1, "one GPU: threads are not a setting"
        solve_base(model["model"])
        found = model["gpu"].solve_sweep()
        check(found, "scenarios")
        model["found"] = found

    def solution(self, model, case):
        return batch_solution(model["found"])
