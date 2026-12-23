"""Sparlectra: Sparlectra.jl's rectangular complex-state Newton-Raphson
(Julia, KLU sparse LU), driven from Python through juliacall, which runs
Julia inside the benchmark process: a call costs microseconds, so the timing
is Julia's.

Version: 2.0.2, the newest release when it was last updated (2026-12-23), chosen
deliberately over the 7-day rule every other pin follows (the package
releases almost daily); tool-configs/sparlectra/julia/setup.jl says so too.
Since 2.0.0 the importers are a package of their own, SparlectraAdapters.

Inputs:
- matpower, distribution: `createNetFromMatPowerFile` on the original `.m`
  (Sparlectra's own MATPOWER parser; it maps `baseKV == 0` itself). Every
  import option that has a default in Sparlectra's configuration file is
  passed explicitly, so no configuration file can change the problem:
  `matpower_shift_sign=1`, `matpower_shift_unit=:deg`, `matpower_ratio=:normal`
  (MATPOWER's own conventions), `tap_changer_model=:ideal` (the tap only
  changes the ratio; the case's r and x are used as given),
  `matpower_pv_voltage_source=:gen_vg` (the generator's Vg is the PV
  setpoint, as MATPOWER uses it), `bus_shunt_model=:admittance`,
  `matpower_dcline_mode=:pf_injections` (the default). None of Sparlectra's
  per-case sidecar conventions: every tool solves the case as written.
  Bus mapping: `Net.busOrigIdxDict`, the MATPOWER bus number `addBus!`
  records for each node, asserted complete and unique.
- cgmes, converted-*: `importCGMES` on the zip of the case's profiles built
  by `cases.prep` (never the SV). Bus mapping: the importer names each bus
  after its TopologicalNode (`result.topo.bus_name`); `net.busDict` gives the
  node. Per-side boundary buses and auxiliary buses have no TN and are left
  out (the oracle's `n_checked` shows it).

Import settings (CGMES):
- `tap_control=false`: no tap-changer outer loop; the SSH tap positions are
  used (the SvTapStep positions would be, but no SV is given).
- `machine_control=false`: see the remote-regulation finding below.
- `multi_slack=false`: a single slack, chosen by the importer from
  `referencePriority`, else the largest machine.
- `require_boundary=true`, `hvdc_mode=:injections` (defaults).
- `equivalent_injection_as_source=false`, `read_dynamics=false` (defaults,
  passed so a change of default cannot change the problem): an
  EquivalentInjection stays an injection, not a voltage source, and no DY
  profile is read (none is given).

Solve settings (`runpf!` with a `PowerFlowConfig`, `GridBenchSparlectra.settings`):
- `rescue=false`, `dc.fallback=false`: a diverged solve is not retried with
  other strategies (`rescue` is on by default) nor replaced by a DC solution.
- `autodamp`, `merit_enabled`, `trust_region_enabled` off: no step control,
  plain Newton-Raphson, as the other tools do.
- Flat start on every solve, as MATPOWER's runpf defines it: PQ buses at
  1 p.u., PV and slack buses at their generators' setpoints, every angle 0.
  The adapter writes it into the nodes before every solve, and the solver
  starts from the nodes (`flatstart=false`). Sparlectra's own flat start is
  another one: since 1.3.0 it puts PQ buses at the mean setpoint of their
  island, and it takes PV magnitudes and the slack angle from the node, i.e.
  from the case's bus VM/VA columns. One part of it is kept: the star
  points of three-winding transformers (CGMES; no bus of the case) start at
  the ratio of their stiffest winding (`_aux_bus_flat_start!`), as they did
  in 1.0.0.
- The imported bus types are restored before every solve too: a solve
  writes its internal bus types back to the `Net`, and it carries isolated
  buses internally as PQ, so it turns every Isolated bus into PQ. The next
  solve on the same `Net` then includes buses without a branch and diverges
  (cgmes_smallgrid: 5 steps on the first solve, divergence on every later
  one). Restoring undoes the side effect; the problem is unchanged.
- `start_projection`, `start_current_iteration`, `apslf_start`,
  `rotate_behind_pst` off: none of Sparlectra's
  start-value improvers (the last starts buses behind a phase shifter at
  the shifted angle, which is not the flat start).
- `ignore_q_limits=true`, `enable_pq_gen_controllers=false` (import): no
  reactive limits and no P(U)/Q(U) controllers on PQ generators (with them,
  each generator is clamped to its limits).
- `distributed_slack` off: single slack.
- `wrong_branch_detection=:off`: a plausibility check on the solved
  voltages, which could reject a converged solution the oracle should judge.
- `tol=TOLERANCE_PU`: Sparlectra stops when the infinity norm of the
  mismatch vector (P and Q in p.u. at PQ buses, P and |V|-Vset at PV buses)
  is at most `tol`. The loop counts mismatch evaluations, so it gets
  `MAX_ITERATIONS + 1` for `MAX_ITERATIONS` Newton steps.
- `newton_update=:polar` (the default since 0.30.0, passed so a change of
  default cannot change the iteration): the rectangular Newton step is
  applied to magnitude and angle, as MATPOWER's newtonpf does, not added to
  the complex voltage. Same equations and solution, different iterates.
- `power_mode=true`: what a repeated solve of the same network can reuse is
  kept on the `Net` between solves (Ybus, the symbolic LU analysis, work
  arrays; the ranked mismatch diagnostics after convergence are skipped),
  as the other tools' persistent models keep theirs. Voltages are not kept,
  so the flat start above holds. The Ybus is reused only while a
  fingerprint of every branch and shunt (with its status) is unchanged, and
  the LU is re-analysed when the Jacobian pattern changes, so an N-1 outage
  rebuilds both. The first solve builds them: warm-up, as for every tool.
- The sparse LU of power mode is Sparlectra's choice per network
  (`power_mode_lu=:auto`, the default): KLU up to 5e7 estimated flops of a
  factorization, UMFPACK above, where it is faster. KLU comes through
  Sparlectra's KLU extension (`using KLU` in GridBenchSparlectra; asserted at
  load); without it every case would run on UMFPACK.
- Julia runs single-threaded (`PYTHON_JULIACALL_THREADS=1`); `verbose=0`,
  info and warning logs off.

Known losses, reported by the oracle rather than hidden:
- Remote voltage regulation (CGMES): Sparlectra solves it only as an outer
  loop (`machine_control=true`: the machine turns PQ and a secant controller
  moves its Q until the remote bus is within a deadband, clamped to Q
  limits). That breaks the no-outer-loop and no-limit rules, so it is off, and
  such a machine is held PV at its own bus at its start voltage (1 p.u.
  without SV) instead: a different problem wherever a case regulates
  remotely. cgmes_microgrid_be: 2.6% median deviation from SV (pypowsybl,
  which regulates remotely: 0.48%; pypowsybl with it off measured 2.5%).

Robustness (not a loss: the model is exact):
- The polar update decides which hard cases converge from the common flat
  start, against `newton_update=:rectangular` (V + dV, the default before
  0.30): case9241pegase (and @cimoxide) now converges in 6 steps, as in
  MATPOWER, lightsim2grid, PyPSA and VeraGrid, where the rectangular update
  diverged (mismatch 530, 1.1e4, 1.4e6 p.u. after two steps); case1888rte
  and cgmes_minigrid, which the rectangular update solved in 12 and 7 steps,
  then diverged, as case1888rte does for every polar Newton-Raphson in the
  benchmark. Measured on 0.30.1 with both updates; power mode makes no
  difference to either. case1888rte is no lost operating state: the
  rectangular result is a low-voltage root (min Vm 0.060 p.u., 1396.9 MW of
  losses, against 0.843 p.u. and 980.7 MW at the case's own VM/VA), which
  satisfies the equations, so the tier-1 oracle accepted it. cgmes_minigrid
  (by ENTSO-E's documentation, ch. 2, a short-circuit test set "not for load
  flow") diverged at the 110 kV star windings of T3/T4; since 0.50.0, whose
  0.41.0 and 0.42.0 corrected the import of three-winding transformers, it
  solves in 4 polar steps to its SV (4e-7 p.u.). case6495rte and cgmes_realgrid
  diverge with the polar update and diverged with the rectangular one in
  0.17.3.
"""
from functools import cached_property
from importlib import import_module
from importlib.metadata import version

from adapters.cgmes_ids import by_node
from adapters.solver_adapter import MAX_ITERATIONS, TOLERANCE_PU, DidNotConverge, Solution, SolverAdapter
from cases.registry import CACHE, CASES, is_cgmes


def _gb(julia: str = "adapters.sparlectra_julia"):
    return import_module(julia).GB   # starts Julia on first use


class SparlectraAdapter(SolverAdapter):
    name = "sparlectra"
    display_name = "Sparlectra.jl"
    color = "#e87ba4"   # tools/palette.py: Julia magenta, base
    package = "juliacall"
    julia = "adapters.sparlectra_julia"
    modules = (julia,)
    gpu = False   # the backend of the Newton steps' linear systems (sparlectra_gpu: True)
    language = "julia"
    families = ("matpower", "distribution", "cgmes", "converted-cimoxide", "converted-pypowsybl")
    settings = {"solver": "runpf!", "formulation": "rectangular", "init": "flat", "damping": 1.0,
                "newton_update": "polar", "linear_solver": "klu or umfpack (power_mode_lu=auto)", "power_mode": True,
                "start_improvers": False, "reactive_limits": False, "distributed_slack": False,
                "remote_voltage_control": False, "outer_loop_controls": "off", "tolerance_pu": TOLERANCE_PU,
                "max_iteration": MAX_ITERATIONS}

    def version(self):
        return self.dependencies()["Sparlectra"]

    def dependencies(self):
        return import_module(self.julia).versions() | {"juliacall": version("juliacall")}

    @cached_property
    def config(self):
        return _gb(self.julia).settings(TOLERANCE_PU, MAX_ITERATIONS, gpu=self.gpu)

    def load(self, case):
        if is_cgmes(case):
            return _gb(self.julia).load_cgmes(str(CACHE / f"{case}.zip"))
        return _gb(self.julia).load_matpower(str(CASES[case]["file"]))

    def solve(self, model):
        steps = _gb(self.julia).solve_b(model, self.config)   # juliacall spells solve! as solve_b
        if steps < 0:
            raise DidNotConverge(f"NR did not converge in {MAX_ITERATIONS} iterations")
        self._iterations = int(steps)

    def solution(self, model, case):
        assert self.gpu == (str(_gb(self.julia).compute_backend(model)) == "gpu")   # no silent fallback
        ids, vm, va = _gb(self.julia).solution(model)
        ids = [str(i) for i in ids]
        vm, va = dict(zip(ids, map(float, vm))), dict(zip(ids, map(float, va)))
        if is_cgmes(case):
            vm, va = by_node(case, {i: (vm[i], va[i]) for i in ids}, "node")
        return Solution(vm, va, self._iterations)
