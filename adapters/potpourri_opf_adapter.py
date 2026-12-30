"""potpourri: AC-OPF as a Pyomo model over a pandapower network, solved by
IPOPT (`potpourri.models.ACOPF_base.ACOPF`, polar form, through Pyomo's
`SolverFactory("ipopt")`, an external IPOPT executable with MUMPS).

Input: potpourri's own PGLib loader, `potpourri.benchmarks.load_pglib_case`
on the `.m` (not the prepared `.mat` the pandapower adapter reads: the loader
exists because `from_mpc` alone is not enough for an OPF, and does these
things on top of it, each documented in its docstring): drops out-of-service
generators and renumbers their cost rows, repairs a slack bus without a
generator, copies `ANGMIN`/`ANGMAX` onto the branch tables, puts each
transformer tap on the side MATPOWER puts it, and sets the transformer model
to the pi equivalent MATPOWER uses (pandapower's default T model changes the
series impedance of a transformer with a magnetising branch by about b*x/4,
a 0.12 MW balance residual on case300_ieee; needs potpourri with
`TRAFO_MODEL_KEY`). The model builds a network of its own, renumbering buses
to 0..n-1 (`net[BUS_ORIGIN_KEY]` maps a pandapower index to the model's).

Joins: buses by MATPOWER number (pandapower index + 1, through the origin
map, asserted to cover every energized bus); generators by `.m` row. The
importer makes the first generator at a reference bus an `ext_grid`, the
first at a PV bus a `gen`, and every further generator at a bus and every
generator at a PQ bus an `sgen`, each table in row order; `solution` walks the online rows the same
way and asserts each element's bus and P limit against the row's. A mismatch raises, it
is never skipped.

Settings:
- Formulation (`add_OPF`): `thermal_limit="mva"` (a constant MVA limit at
  both ends of a branch, MATPOWER's `rateA`; the default is a current limit,
  which the oracle would show as a violation, as it does for pandapower),
  `angle_limits=True` (MATPOWER's `angmin`/`angmax`, off by default),
  `free_slack_vm=True` (the slack bus's voltage free within its bounds, as in
  MATPOWER; pinned by default), `fix_hv_buses=False` (no voltage fixing at
  high-voltage buses, which the case does not ask for). Cost: the case's
  polynomial `gencost` through `add_poly_cost_objective`.
- Flat start, set before every solve (`_flat_start`): |V| = 1, angle 0,
  every dispatchable generator's P and Q at the middle of its range, every
  other variable cleared so IPOPT chooses it. A persistent Pyomo model keeps
  its last solution as the next start; without this reset repeated solves
  would warm-start, which the benchmark forbids. The first solve is reset
  the same way, so it does not start from the base power flow potpourri
  runs while building the model either.
- IPOPT: `tol`, `dual_inf_tol`, `constr_viol_tol`, `compl_inf_tol` =
  `OPF_TOLERANCE`, `max_iter = OPF_MAX_ITERATIONS`, `max_wall_time` =
  `WALL_TIME_S`, `print_level = 0`, `linear_solver = mumps` (IPOPT's
  default; stated here so a build with another default does not change the
  result). The image's IPOPT is 3.14.20, compiled in the image with MUMPS 5.9.1
  (its own AMD/AMF/PORD ordering, no METIS) against a single-threaded OpenBLAS
  (tool-configs/potpourri/Dockerfile): a solve's time does not depend on the
  machine's core count, and IPOPT's linear algebra is serial like the other
  tools' single solves. `Basemodel.solve` takes no solver
  tolerances, so the adapter calls Pyomo's solver directly on `model.model`,
  the model potpourri builds, as `Basemodel.solve` does after it.
- `fast_step_computation = yes`: IPOPT reuses the factorization of the
  previous iteration for the step where it can. Measured on top of the bounds
  below, with the oracle's verdict and the gap unchanged: case9241_pegase
  43 s to 31 s, case2869_pegase 7.2 s to 6.5 s, case300_ieee 0.39 s to 0.31 s.
- Limits as bounds (`limits_as_bounds_for_solve`, potpourri 0.10.3): the voltage
  and generator limits are constraints `lo <= x <= hi` in the model. During the
  solve they are handed to IPOPT as variable bounds, which it treats with a
  diagonal term instead of a slack variable and a KKT row each; potpourri
  restores the constraints afterwards. Same problem, same optimum
  (case9241_pegase: 12 131 of 60 278 inequalities become bounds, about -20 %
  solve time).
- What `solve` times: Pyomo writing the NL file, the IPOPT process, and
  loading the solution into the Pyomo variables. That is what a potpourri
  OPF costs; Pyomo's per-solve NL export is not removable. Mapping the
  result to `net.res_*` is potpourri's post-processing and is in `solution`
  (untimed), as for every tool.
- Memory: the harness's `rss_*` figures are those of the Python process.
  IPOPT runs as a child process that Pyomo starts for every solve, so its
  memory is not in them; they measure potpourri's model and the NL export,
  which understates what a solve needs.
- Not done: no DC or previous-solution warm start (potpourri's own
  benchmark script retries failed solves from a DC start; here a failed
  solve is a result), no discrete controls, no OLTC.

Result: the oracle accepts case14, 118 and 300, their `__api` and `__sad`
variants, case1354, case2869, case9241, case10000_goc, case10480_goc,
case19402_goc and case30000_goc, gap within 5e-5 of PGLib's reference.
case13659_pegase stops at the 500-iteration limit (it converges with a limit
of 3000, in 945 s). case24464_goc does not converge: it stops at 500
iterations, and at 3000 iterations it runs into IPOPT's one-hour wall-clock
limit.
"""
from adapters.optimizer_adapter import OPF_MAX_ITERATIONS, OPF_TOLERANCE, OptimizerAdapter
from adapters.solver_adapter import DidNotConverge, Solution
from cases.matpower import BUS_TYPE, GEN_BUS, GEN_STATUS, PMAX, parse_m
from cases.registry import CASES

WALL_TIME_S = 3600   # IPOPT's wall-clock cap; a solve that long is recorded as not converged


def _flat_start(m) -> None:
    """Reset every variable the solver may move to the benchmark's flat start.

    Flat voltages, every dispatchable unit at the middle of its P and Q
    range, all other free variables cleared (flows, transformer terms).
    Fixed variables (demand, taps, the reference angle) are left alone.
    """
    import pyomo.environ as pyo

    model = m.model
    for var in model.component_objects(pyo.Var, descend_into=False):
        for x in var.values():
            if not x.fixed:
                x.set_value(None)
    for b in model.B:
        if not model.v[b].fixed:
            model.v[b].set_value(1.0)
        if not model.delta[b].fixed:
            model.delta[b].set_value(0.0)
    for g in model.G:
        model.pG[g].set_value((pyo.value(model.PGmin[g]) + pyo.value(model.PGmax[g])) / 2)
        model.qG[g].set_value((pyo.value(model.QGmin[g]) + pyo.value(model.QGmax[g])) / 2)
    for s in getattr(model, "sGc", ()):
        model.psG[s].set_value((pyo.value(model.sPGmin[s]) + pyo.value(model.sPGmax[s])) / 2)
        model.qsG[s].set_value((pyo.value(model.QsGmin[s]) + pyo.value(model.QsGmax[s])) / 2)


class PotpourriOptimizer(OptimizerAdapter):
    name = "potpourri"
    display_name = "potpourri (IPOPT)"
    color = "#4996f7"   # tools/palette.py: Python, step 1 (long-dashed); see the palette's docstring
    package = "opf-potpourri"
    modules = ("potpourri.models.ACOPF_base", "potpourri.models.bound_presolve", "potpourri.models.cost_objective",
               "potpourri.benchmarks.pglib", "pyomo.environ", "pandapower")
    language = "python"
    settings = {"formulation": "ACOPF (polar, Pyomo)", "solver": "IPOPT", "linear_solver": "mumps",
                "thermal_limit": "mva", "angle_limits": True, "free_slack_vm": True, "init": "flat",
                "trafo_model": "pi", "tol": OPF_TOLERANCE, "max_iter": OPF_MAX_ITERATIONS,
                "fast_step_computation": "yes", "limits_as_bounds": True}

    def load(self, case):
        import pyomo.environ as pyo
        from potpourri.benchmarks import load_pglib_case
        from potpourri.models.ACOPF_base import ACOPF
        from potpourri.models.cost_objective import add_poly_cost_objective

        m = ACOPF(load_pglib_case(str(CASES[case]["file"])))
        m.add_OPF(thermal_limit="mva", free_slack_vm=True, fix_hv_buses=False, angle_limits=True)
        add_poly_cost_objective(m, allow_quadratic=True)
        opt = pyo.SolverFactory("ipopt")
        opt.options.update({"tol": OPF_TOLERANCE, "dual_inf_tol": OPF_TOLERANCE, "constr_viol_tol": OPF_TOLERANCE,
                            "compl_inf_tol": OPF_TOLERANCE, "max_iter": OPF_MAX_ITERATIONS,
                            "max_wall_time": float(WALL_TIME_S), "print_level": 0, "linear_solver": "mumps",
                            "fast_step_computation": "yes"})
        return {"m": m, "opt": opt}

    def solve(self, model):
        import pyomo.environ as pyo
        from potpourri.models.bound_presolve import limits_as_bounds_for_solve

        _flat_start(model["m"])
        with limits_as_bounds_for_solve(model["m"].model):
            res = model["opt"].solve(model["m"].model, load_solutions=True, tee=False)
        if not pyo.check_optimal_termination(res):
            raise DidNotConverge(f"IPOPT: {res.solver.termination_condition} ({res.solver.message})")

    def solution(self, model, case):
        from potpourri.models.basemodel import BUS_ORIGIN_KEY
        from potpourri.models.bus_labels import res_bus_by_model_bus
        from potpourri.models.pyo_to_net import pyo_sol_to_net_res

        m = model["m"]
        net = m.net
        pyo_sol_to_net_res(net, m.model)
        origin = net[BUS_ORIGIN_KEY]   # pandapower index -> model index
        back = {new: old for old, new in origin.items()}
        res = res_bus_by_model_bus(net)   # res_bus carries the caller's labels since 0.11.0; this is model-numbered
        ids = [str(back[int(i)] + 1) for i in res.index]   # from_mpc: index = MATPOWER number - 1

        mpc = parse_m(CASES[case]["file"])
        gen, bus = mpc["gen"], mpc["bus"]
        type_of = {int(b): int(t) for b, t in zip(bus[:, 0], bus[:, BUS_TYPE])}
        queues = {et: list(net[et].index) for et in ("ext_grid", "gen", "sgen")}
        pg, qg, bus_seen = {}, {}, set()
        for row in range(len(gen)):
            if gen[row, GEN_STATUS] <= 0:
                continue
            b = int(gen[row, GEN_BUS])
            if b in bus_seen or type_of[b] not in (2, 3):
                et = "sgen"   # a further generator at a bus, or one at a PQ bus
            else:
                et = "ext_grid" if type_of[b] == 3 else "gen"
            bus_seen.add(b)
            idx = queues[et].pop(0)
            assert int(net[et].at[idx, "bus"]) == origin[b - 1], f"gen row {row}: {et} {idx} is at another bus"
            assert abs(float(net[et].at[idx, "max_p_mw"]) - gen[row, PMAX]) < 1e-6, (
                f"gen row {row}: {et} {idx} has another P limit")   # two generators at one bus must not swap
            r = net[f"res_{et}"].loc[idx]
            pg[str(row)], qg[str(row)] = float(r.p_mw), float(r.q_mvar)
        return Solution(dict(zip(ids, map(float, res.vm_pu))), dict(zip(ids, map(float, res.va_degree))),
                        pg_mw=pg, qg_mvar=qg)
