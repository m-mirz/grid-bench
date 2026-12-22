"""gridoxide: N-1 contingency analysis through `Model.power_flows`
(`native`), Newton-Raphson on rayon threads, in Rust, driven through its
Python bindings.

Input: the base case's `.m` through `Model.load`, as in the power-flow
adapter (`adapters/gridoxide_adapter.py`), with its tolerance and iteration
limit.

Joins, built in `load` and asserted: each outage, named by its row in the
`.m`'s branch matrix, is the scenario `{"out": ["branch <row>"]}`, the
branch's two buses checked against the outage file's. Results come back in
the order the outages are given, the case's.

Settings:
- The timed `solve` is one `power_flows(outages, start="base")`: gridoxide
  solves the base case, then every outage from that solution, the problem's
  base-case start. The base case is solved from gridoxide's own linear start,
  not from flat, as in the batch adapter (`adapters/gridoxide_batch_adapter.py`),
  which says why.
- `backend`: SuiteSparse KLU (`BACKEND`, see the power-flow adapter).
- `threads`: the thread count. Each worker takes an outage's branches off
  its copy of the intact Y-bus in place, updates only the Jacobian entries
  they touch, solves, and restores both, so its symbolic factorization and
  Jacobian pattern carry across the sweep; none of these outages islands the
  grid (`cases.contingency`). The model keeps the workers between calls.
  Results do not depend on the thread count, which the oracle checks per
  thread count.
- The voltages come back as two float64 buffers, which numpy views without a
  copy.
- A batch with an outage that did not converge fails, with the count.
"""
from adapters.batch_adapter import ContingencyAdapter, base_case, outages
from adapters.gridoxide_adapter import BACKEND, GridoxideAdapter, branch_id
from adapters.gridoxide_batch_adapter import batch_solution, check
from adapters.solver_adapter import MAX_ITERATIONS, TOLERANCE_PU, DidNotConverge
from cases.registry import CASES


def outage_ids(case: str, model) -> list[str]:
    """The branch of each of the case's outages, its ends asserted."""
    out = outages(case)
    ids = [branch_id(int(row)) for row in out["branch_row"]]
    for i, f, t in zip(ids, out["from_bus"], out["to_bus"]):
        branch = model.lines[i] if i in model.lines else model.transformers[i]
        assert (getattr(branch, "from"), branch.to) == (f"bus {int(f)}", f"bus {int(t)}"), i
    return ids


class GridoxideN1(ContingencyAdapter):
    name = GridoxideAdapter.name
    display_name = GridoxideAdapter.display_name
    color = GridoxideAdapter.color
    package = GridoxideAdapter.package
    language = GridoxideAdapter.language
    modules = GridoxideAdapter.modules
    mode = "native"
    settings = GridoxideAdapter.settings | {"backend": BACKEND, "init": "linear (base case)",
                                            "mode": "native", "batch_api": "Model.power_flows",
                                            "start": "base-case solution (start=\"base\")",
                                            "threads": "the thread count"}

    def load(self, case):
        import gridoxide
        model = gridoxide.Model.load(str(CASES[base_case(case)]["file"]))
        return {"model": model, "outages": [{"out": [i]} for i in outage_ids(case, model)], "found": None}

    def solve(self, model, threads=1):
        try:
            found = model["model"].power_flows(model["outages"], threads=threads, start="base", tol=TOLERANCE_PU,
                                               max_iter=MAX_ITERATIONS, backend=BACKEND)
        except ValueError as e:
            raise DidNotConverge(f"base case: {e}") from e
        check(found, "outages")
        model["found"] = found

    def solution(self, model, case):
        return batch_solution(model["found"])
