"""gpusim2grid: batch power flow through `InjectionSweepGPU` (`native`, one
GPU).

gpusim2grid's injection sweep starts every scenario from the base case's
solution, the problem's start: the session takes the base case's converged
voltage at construction and starts each scenario there
(`init_from_n_powerflow`).

Input and joins: lightsim2grid's (`adapters/lightsim2grid_batch_adapter.py`,
`injections`): the same grid from `init_from_matpower`, the scenarios'
generator P and load P/Q per element, which gpusim2grid assembles into bus
injections itself (`set_injections_from_elements`, in `set_inputs`). Bus ids:
the power-flow adapter's (AC-solver numbering, asserted).

Settings:
- The timed call is lightsim2grid's solve of the base case from its flat
  start (`ac_pf(v_flat, MAX_ITERATIONS, TOLERANCE_PU)`, gpusim2grid's own
  first step), then `compute` and the voltages' copy to the host. The
  session's scenarios start from that same solution, computed the same way
  when the session was built (`init_from_n_powerflow=True`, its default),
  since it takes its start only then; repeating the solve in the call
  counts the base case, as the problem asks.
- `nb_iter=4` (its default): a fixed number of Newton steps per scenario,
  with no convergence test of its own. Not tuned per case: the oracle
  grades every scenario, and one that 4 steps do not bring to the
  tolerance shows there.
- `batch_size=2048`, not its default of 512: the chunk at which an A100
  was full (below, issue #19). Every `#sweep` and `#sweep-1k` is one chunk on
  the device, a `#sweep-10k` five. It is the setting for a 40 GB device:
  case9241pegase's peaked at 20 GB on 0.2.0rc0, and 8192 ran out of memory.
- FP64, default cuDSS settings, no damping, distributed-slack formulation
  with the case's one slack: the power-flow adapter's.
- Thread count: not a setting (one GPU).

Results (A100, 0.4.0 with cuDSS 1.0.0, `results-docker/gpu/`; ms per
scenario, 0.2.0rc0 with cuDSS 0.8.0 in parentheses, whose runs did not count
the sweep's input):

    case            100            1 000                  10 000
    case1354pegase  0.34 (0.96)    0.31 (0.15, 485 NaN)   0.19 (0.12)
    case2869pegase  0.57 (2.1)     0.56 (0.37)            0.38 (0.27)
    case9241pegase  2.1 (6.9)      1.6 (1.3)              1.2 (0.92)
    mvlv10616       1.5 (6.4)      1.3 (1.3)              1.1 (0.92)

- No scenario is NaN any more. With cuDSS 0.8.0 up to 92 % of a sweep was,
  changing from run to run and with the chunk size.
- Three to four times faster at 100 scenarios. At 10 000 the input
  (`set_injections_from_elements`, on the host) is a fifth to a quarter of the
  call: 0.33 ms per scenario on case9241pegase. Without it the time is about
  the old one (0.91 against 0.92 there, 0.82 against 0.92 on mvlv10616), and
  0.15 against 0.12 on case1354pegase.
- mvlv1004#sweep is still rejected: 4 Newton steps from the base case leave 25
  of its 100 scenarios at up to 3.3e-3 MVA, above the oracle's 1e-3 (heavily
  loaded feeders, down to 0.67 p.u.): the fixed step count, reported, not
  tuned.

Batch size (issue #19). Chosen on 0.2.0rc0 and kept, not measured again on
0.4.0: from its default of 512 each doubling to 2048 saved about 30 % on
10 000 scenarios, and nothing after (case9241pegase 17.5 s at 512, 12.3 at
1024, 9.6 at 2048, 9.9 at 4096); 8192 ran out of the 40 GB.
"""
import numpy as np

from adapters.batch_adapter import BatchAdapter, BatchSolution, base_case, scenarios
from adapters.gpusim2grid_adapter import Gpusim2gridAdapter, bus_ids, solved_grid
from adapters.lightsim2grid_batch_adapter import injection_joins, injections
from adapters.solver_adapter import MAX_ITERATIONS, TOLERANCE_PU, DidNotConverge

NB_ITER = 4
BATCH_SIZE = 2048


class Gpusim2gridBatch(BatchAdapter):
    name = Gpusim2gridAdapter.name
    display_name = Gpusim2gridAdapter.display_name
    color = Gpusim2gridAdapter.color
    package = Gpusim2gridAdapter.package
    language = Gpusim2gridAdapter.language
    modules = Gpusim2gridAdapter.modules
    mode = "native"
    threaded = False
    settings = Gpusim2gridAdapter.settings | {"mode": "native", "batch_api": "InjectionSweepGPU.compute",
                                              "entry_point": "InjectionSweepGPU.compute", "init": "base-case solution",
                                              "start": "base-case solution", "nb_iter": NB_ITER,
                                              "batch_size": BATCH_SIZE}
    dependencies = Gpusim2gridAdapter.dependencies

    def load(self, case):
        from gpusim2grid import InjectionSweepGPU
        base = base_case(case)
        grid, v_flat = solved_grid(base)
        joins, _ = injection_joins(case, grid)
        session = InjectionSweepGPU(grid, nb_iter=NB_ITER, max_iter_base=MAX_ITERATIONS, tol_base=TOLERANCE_PU)
        model = {"grid": grid, "sweep": session, "v_flat": v_flat, "joins": joins, "ids": bus_ids(base, grid), "v": None}
        self.set_inputs(model, scenarios(case))
        return model

    def set_inputs(self, model, sweep):
        gen_p, load_p, load_q = injections(model["joins"], sweep)
        model["sweep"].set_injections_from_elements(load_p, load_q, gen_p)
        model["n"] = len(gen_p)

    def solve(self, model, threads=1):
        assert threads == 1, "one GPU: threads are not a setting"
        if model["grid"].ac_pf(model["v_flat"].copy(), MAX_ITERATIONS, TOLERANCE_PU).shape[0] == 0:
            raise DidNotConverge("lightsim2grid's base case did not converge")
        sweep = model["sweep"]
        sweep.compute(batch_size=BATCH_SIZE)
        model["v"] = sweep.V_results.to_numpy().reshape(model["n"], -1)

    def solution(self, model, case):
        v, ids = model["v"], model["ids"]
        assert v.shape == (model["n"], len(ids))
        return BatchSolution(ids, np.abs(v), np.angle(v, deg=True))
