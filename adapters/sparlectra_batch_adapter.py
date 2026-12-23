"""Sparlectra: batch power flow as `runInjectionBatch` (`native`), the
injection batch of `Sparlectra.Batch`.

One call is the base case from the common flat start and every scenario
from its solution (`start=:base`), each a `runpf!` with the power-flow
adapter's settings (`adapters/sparlectra_adapter.py`) on a working copy of
the network that keeps its Ybus and LU analysis over its scenarios
(`power_mode`). The batch itself turns reactive limits and the rescue ladder
off and counts, per scenario, the PV buses that would leave their reactive
limits; that count cannot be turned off, so it is part of the time.

Scenarios (`GridBenchSparlectra.load_sweep`, `set_inputs!`): the API takes one
factor per bus and scenario on the P and Q of the bus's loads; generators
keep their setpoints. A sweep also changes the dispatch, which is stated as
the opposite change of the load's P at the generator's bus: only the net P
of a PV bus enters the power-flow equations, so it is the same problem, as
the oracle checks. The load's Q there is scaled along, which at a PV bus is
in no equation either. A generator bus without a load gets one of 1 MW,
balanced by 1 MW more of its generator. What this cannot state, a sweep that
changes a load's P and Q by different factors or a generator at a PQ bus, is
asserted against in `load`. `set_inputs` turns the sweep's arrays into the
factors. Joined by MATPOWER bus number (`busOrigIdxDict`).

Threads: `executor=:auto`, Sparlectra's default. With the pool of worker
processes running it solves networks from 1000 buses in worker processes and
smaller ones on threads. The pool is started once, with Julia
(adapters/sparlectra_batch_julia.py), as Sparlectra's documentation says to
keep the start out of the first batch; without it `:auto` would stay on
threads for every 100-scenario sweep here, and threads of one process wait on
each other in the sparse LU (case2869pegase, 100 scenarios: 0.94 s on 16
threads, 0.56 s in 16 processes, 2.5 s serial). The thread count is the
number of workers either way (`max_processes`, `parallel_max_tasks`); 1 is a
serial batch in this process (`parallel_enabled=false`). `blas_threads=1`,
its default. The memory recorded includes the workers' (`worker_pids`): with
30 of them 13 GB before a case is loaded, 34 GB at case1354pegase's peak.
"""
import numpy as np

from adapters.batch_adapter import BatchAdapter, BatchSolution, base_case, bus_changes, change_joins, scenarios
from adapters.solver_adapter import MAX_ITERATIONS, DidNotConverge
from adapters.sparlectra_adapter import SparlectraAdapter, _gb


class _Single(SparlectraAdapter):
    julia = "adapters.sparlectra_batch_julia"


class SparlectraBatch(BatchAdapter):
    name = SparlectraAdapter.name
    display_name = SparlectraAdapter.display_name
    color = SparlectraAdapter.color
    package = SparlectraAdapter.package
    language = SparlectraAdapter.language
    single = _Single()
    julia = single.julia
    modules = (julia,)
    executor = "auto"
    gpu_strategy = "sequential"   # read on the GPU only (sparlectra_gpu)
    settings = SparlectraAdapter.settings | {"mode": "native", "api": "runInjectionBatch", "executor": executor,
                                             "update": "load factors, dispatch as the opposite load change",
                                             "start": "base-case solution (start=:base)"}
    version = SparlectraAdapter.version
    dependencies = SparlectraAdapter.dependencies

    def load(self, case):
        base = base_case(case)
        sweep = scenarios(case)
        joins = change_joins(base, sweep)
        gb = _gb(self.julia)
        model = self.single.load(base)
        return {"single": model, "joins": joins, "config": self.batch_config(),
                "executor": gb.symbol(self.executor), "strategy": gb.symbol(self.gpu_strategy),
                "bus_ids": [str(i) for i in gb.solution(model)[0]],
                "jl_sweep": gb.load_sweep(model, joins["numbers"].tolist(), *bus_changes(joins, sweep))}

    def worker_pids(self):
        from adapters.sparlectra_batch_julia import WORKER_PIDS
        return WORKER_PIDS

    def batch_config(self):
        return self.single.config

    def set_inputs(self, model, sweep):
        _gb(self.julia).set_inputs_b(model["jl_sweep"], *bus_changes(model["joins"], sweep))   # set_inputs!

    def solve(self, model, threads=1):
        gb = _gb(self.julia)
        failed = gb.solve_sweep_b(model["single"], model["jl_sweep"], model["config"], threads, model["executor"],
                                  gpu_strategy=model["strategy"])
        if failed:
            raise DidNotConverge(f"{failed} scenarios did not converge in {MAX_ITERATIONS} iterations")

    def solution(self, model, case):
        vm, va = _gb(self.julia).sweep_solution(model["single"], model["jl_sweep"])
        return BatchSolution(model["bus_ids"], np.asarray(vm).T, np.asarray(va).T)
