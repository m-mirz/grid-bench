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

Results (A100-SXM4-40GB, gridoxide 946c37e, cuDSS 1.0.0, `results-docker/gpu/`;
s a call, the sweep's input included; gpusim2grid 0.4.0 on the same GPU, and
lightsim2grid 1.3.2 on the machine's 30 threads): every scenario of every sweep
accepted.

    case                     gridoxide  gpusim2grid  (lightsim2grid)
    case1354pegase#sweep     0.027      0.034        (0.015)
    case2869pegase#sweep     0.062      0.057        (0.037)
    case9241pegase#sweep     0.233      0.210        (0.204)
    mvlv10616#sweep          0.271      0.147        (0.098)
    case1354pegase#sweep-1k  0.078      0.309        (0.152)
    case2869pegase#sweep-1k  0.152      0.557        (0.331)
    case9241pegase#sweep-1k  0.776      1.592        (1.786)
    mvlv10616#sweep-1k       0.746      1.284        (0.926)
    case1354pegase#sweep-10k 0.716      1.898        (1.387)
    case2869pegase#sweep-10k 1.848      3.789        (3.436)
    case9241pegase#sweep-10k 8.028      12.346       (18.095)
    mvlv10616#sweep-10k      6.548      11.239       (9.046)

The fastest of the three on every sweep of 1000 scenarios or more; at 100,
lightsim2grid's 30 threads are. gpusim2grid takes four fixed steps, here a
scenario takes 3 to 12, most of them chord steps, a column of a shared solve
each.

Earlier runs did not count the input. The array form has a cost beyond it:
`solve_sweep` itself takes longer after a sweep set as arrays than as dicts
(case9241pegase#sweep-1k 0.71 s against 0.60, the same steps and results; at
100 scenarios no difference), cause not traced. Building the dicts would
take longer than that.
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
