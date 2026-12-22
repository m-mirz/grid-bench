"""gridoxide: `Model.state_estimation`, Gauss-Newton on the normal equations
(`newton_raphson`), in Rust, driven through its Python bindings.

Input: `Model.load` on the raw `.m`, gridoxide's own MATPOWER reader, the one
the power-flow adapter (`adapters/gridoxide_adapter.py`) uses, with the case's
measurement set (`cases.measurements`) as given: `measurements=` reads the
file itself, whose format is gridoxide's too. Each measurement has the set's
own kind, the bus by its MATPOWER number or the branch by its row in the
`.m`'s branch matrix, and the value and sigma in the set's units (|V| p.u.,
MW, MVAr). gridoxide reads the same conventions the set is written in: an
injection is generation less load, positive into the network, with the shunt
part of the network; a from-end flow is positive out of the from bus. The
join is by bus number and branch row, never by position; gridoxide refuses a
measurement naming a bus or a row it does not have, or a row whose buses are
not the ones the file says. A measurement it reports as without influence
(`unused`) fails the case.

No converter stands in between, so the network is exactly the case's: phase
shifts unrounded, transformer line charging where the case puts it.
power-grid-model's estimator, given the PGM conversion, loses both (see
`adapters/pgm_se_adapter.py`).

Settings:
- `method="newton_raphson"`: WLS Gauss-Newton on the nonlinear measurement
  functions.
- The case's reference bus is the angle reference, its magnitude estimated
  like any other bus's.
- `zero_injection=False`: a bus without load or generator injects what its
  measurements say. By default gridoxide holds it at zero injection, a
  constraint this problem does not have.
- `suspects=0`: no normalized residuals. By default gridoxide computes the 20
  worst with every estimate, which is bad-data analysis, not the estimate.
- `tol=SE_TOLERANCE` on the largest state update, `max_iter=MAX_ITERATIONS`.
- `backend`: SuiteSparse KLU (`BACKEND`, see the power-flow adapter).
- Start (hardcoded, not settable from Python), on every call: of a linear
  solve of the network, a DC state and the flat state, each with and without
  the measured magnitudes applied, the plausible one the measurements fit
  best; not always flat.
- `state_estimation` returns the whole estimate by id (voltages, the flows of
  every branch, a residual per measurement, the chi-squared test) as Python
  objects, and has no call that leaves it in Rust, so making them is part of
  the timed solve.
- The model keeps no estimator between calls: each one lays out the state,
  builds the measurement rows and runs KLU's symbolic analysis anew, and
  factorizes the gain matrix once more for the chi-squared test. That is part
  of the timed solve, and about two thirds of it on case1354pegase~noisy and
  case2869pegase~noisy.

Results: see the benchmark JSON; first host run in the commit message that
switched this adapter to the `.m`.
"""
from adapters.estimator_adapter import SE_TOLERANCE, EstimatorAdapter
from adapters.gridoxide_adapter import BACKEND, GridoxideAdapter, bus_number
from adapters.solver_adapter import MAX_ITERATIONS, DidNotConverge, Solution
from cases.registry import CASES, measurements_path


class GridoxideEstimator(EstimatorAdapter):
    name = GridoxideAdapter.name
    display_name = GridoxideAdapter.display_name
    color = GridoxideAdapter.color
    package = GridoxideAdapter.package
    language = GridoxideAdapter.language
    modules = GridoxideAdapter.modules
    settings = {"method": "newton_raphson", "backend": BACKEND, "reader": "Model.load (.m)",
                "init": "best plausible of linear, DC and flat (hardcoded)", "zero_injection": False,
                "suspects": 0, "tol": SE_TOLERANCE, "max_iter": MAX_ITERATIONS,
                "commit": GridoxideAdapter.settings["commit"]}

    def load(self, case):
        import gridoxide
        model = gridoxide.Model.load(str(CASES[case]["file"]), measurements=str(measurements_path(case)))
        return {"model": model, "result": None}

    def solve(self, model):
        try:
            model["result"] = model["model"].state_estimation(
                method="newton_raphson", zero_injection=False, suspects=0, backend=BACKEND, tol=SE_TOLERANCE,
                max_iter=MAX_ITERATIONS)
        except RuntimeError as e:
            raise DidNotConverge(str(e)) from e

    def solution(self, model, case):
        r = model["result"]
        if r.unused:
            raise RuntimeError(f"{len(r.unused)} measurements without influence: {dict(list(r.unused.items())[:3])}")
        return Solution({bus_number(n): v for n, v in r.v_pu.items()},
                        {bus_number(n): v for n, v in r.angle.items()}, r.iterations)
