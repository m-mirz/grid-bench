"""Sienna: batch power flow as PowerFlows.jl's multi-period solve (`native`,
one thread).

PowerFlows solves several operating points of one system as the time steps
of one `PowerFlowData` (`ACPowerFlow(...; time_steps=n)`): one Ybus and one
bus mapping, every time step a Newton-Raphson of its own, one after another
(`solve_power_flow!` loops over them; Julia runs single-threaded here, see
the power-flow adapter). Time-varying callers are meant to overwrite the
columns PowerFlows seeds from the system, which is what `set_inputs!` does.

Input and settings: the power-flow adapter's (`adapters/sienna_adapter.py`):
PowerSystems' MATPOWER parser on the `.m`, `NewtonRaphsonACPowerFlow`,
`correct_bustypes=true`, `enhanced_flat_start=false`, `TOLERANCE_PU`,
`MAX_ITERATIONS`. Start: the timed call solves the base case with the
power-flow adapter's model from its flat start, then writes that solution
into every time step and solves them from there (the same bus lookup,
asserted), as the N-1 adapter does. Its losses stand (single-precision Ybus, transformer line charging on
one end, phase shifters that do not parse).

Scenarios: PowerFlows keeps injections and withdrawals per bus and time
step, so each scenario's change against the case is added per bus, in p.u.
on the case's base power: the change of every online generator's `Pg`
summed per bus to the injections, the change of `Pd` and `Qd` to the
withdrawals. Rows are joined by MATPOWER bus number through PowerFlows' own
bus lookup (`GridBenchSienna.load_batch`); the changes are computed
(`bus_changes`) and written in `set_inputs`. A time step that does not
converge fails the batch, with the count.

Result: the single-precision Ybus that leaves the single solve of mvlv1004
at 8.8e-4 MVA, just inside the oracle's 1e-3, takes most of that sweep's
scenarios just over it (1.3e-3 MVA); on case14 and case33bw the residual is
the single solve's.
"""
import numpy as np

from adapters.batch_adapter import BatchAdapter, BatchSolution, base_case, bus_changes, change_joins, scenarios
from adapters.sienna_adapter import SiennaAdapter, _gb
from adapters.solver_adapter import MAX_ITERATIONS, TOLERANCE_PU, DidNotConverge
from cases.matpower import parse_m
from cases.registry import CASES


class SiennaBatch(BatchAdapter):
    name = SiennaAdapter.name
    display_name = SiennaAdapter.display_name
    color = SiennaAdapter.color
    package = SiennaAdapter.package
    language = SiennaAdapter.language
    modules = SiennaAdapter.modules
    mode = "native"
    threaded = False
    settings = SiennaAdapter.settings | {"mode": "native", "batch_api": "PowerFlowData(time_steps=n)",
                                         "start": "base-case solution"}
    version = SiennaAdapter.version
    dependencies = SiennaAdapter.dependencies

    def load(self, case):
        base = base_case(case)
        base_mva, sweep = float(parse_m(CASES[base]["file"])["baseMVA"]), scenarios(case)
        joins = change_joins(base, sweep)
        dp_load, dq_load, dp_gen = (x / base_mva for x in bus_changes(joins, sweep))
        batch = _gb().load_batch(str(CASES[base]["file"]), joins["numbers"].tolist(), dp_gen, dp_load, dq_load)
        return {"batch": batch, "n": len(sweep["scale"]), "joins": joins, "base_mva": base_mva}

    def set_inputs(self, model, sweep):
        dp_load, dq_load, dp_gen = (x / model["base_mva"] for x in bus_changes(model["joins"], sweep))
        _gb().set_inputs_b(model["batch"], dp_gen, dp_load, dq_load)   # set_inputs!

    def solve(self, model, threads=1):
        assert threads == 1, "PowerFlows solves time steps one after another; Julia runs single-threaded"
        bad = int(_gb().solve_batch_b(model["batch"], TOLERANCE_PU, MAX_ITERATIONS))   # solve_batch!
        if bad < 0:
            raise DidNotConverge(f"base case: NR did not converge in {MAX_ITERATIONS} iterations")
        if bad:
            raise DidNotConverge(f"{bad} of {model['n']} time steps did not converge")

    def solution(self, model, case):
        numbers, vm, va = _gb().batch_solution(model["batch"])
        return BatchSolution([str(int(b)) for b in numbers], np.asarray(vm).T, np.asarray(va).T)
