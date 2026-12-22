"""gridoxide: batch power flow through `Model.power_flows` (`native`),
Newton-Raphson on rayon threads, in Rust, driven through its Python bindings.

Input: the base case's `.m` through `Model.load`, as in the power-flow
adapter (`adapters/gridoxide_adapter.py`), with its tolerance and iteration
limit.

Scenarios: a dict per scenario of what it changes, by the model's ids:
`"loads"`, each load's (`Pd`, `Qd`) in MW and MVAr, and `"generators"`, each
generator's `Pg` in MW. gridoxide replaces those values and keeps the rest of
the case, `Qg` included, as the sweep does. Joined by bus number
(`load <number>`) and gen row (`gen <row>`), each asserted to be in the model,
the generators at the sweep's bus.

Settings:
- The timed `solve` is one `power_flows(scenarios, start="base")`: gridoxide
  solves the base case, then every scenario from that solution, the problem's
  base-case start. It solves that base case from its own start, a
  constant-admittance linear solve, not from flat: `power_flows` takes no
  other, and a flat solve before it would count the base case twice. The
  solution the scenarios start from is the same.
- `backend`: `klu_native` (`BACKEND`, see the power-flow adapter).
- `threads`: the thread count. Each worker keeps one solver and its symbolic
  factorization across its scenarios, and the model keeps the workers between
  calls. Results do not depend on the thread count, which the oracle checks
  per thread count.
- The scenarios are Python dicts, built in `load`, which `power_flows` reads
  on every call: it has no way to be given them beforehand (the GPU's session
  has, `set_scenarios`). That reading runs on one thread and is part of the
  timed call, 5 to 7 % of it on 8 threads, so it limits the thread scaling of
  a sweep.
- A batch with a scenario that did not converge fails, with the count.
- The voltages come back as two float64 buffers, which numpy views without a
  copy.
"""
import numpy as np

from adapters.batch_adapter import BatchAdapter, BatchSolution, base_case, scenarios
from adapters.gridoxide_adapter import BACKEND, GridoxideAdapter, bus_number, gen_id
from adapters.solver_adapter import MAX_ITERATIONS, TOLERANCE_PU, DidNotConverge
from cases.registry import CASES


def changes(case: str, model) -> list[dict]:
    """Every scenario as gridoxide takes it; see the module docstring."""
    sweep = scenarios(case)
    loads = [f"load {int(b)}" for b in sweep["load_bus"]]
    gens = [gen_id(int(row)) for row in sweep["gen_row"]]
    missing = [i for i in loads if i not in model.loads]
    assert not missing, f"no load for {missing[:5]}"
    for i, bus in zip(gens, sweep["gen_bus"]):
        gen = model.generators[i]
        assert gen.node == f"bus {int(bus)}" and gen.in_service, f"{i} is not online at bus {int(bus)}"
    return [{"loads": dict(zip(loads, zip(pd, qd))), "generators": dict(zip(gens, pg))}
            for pd, qd, pg in zip(sweep["pd"].tolist(), sweep["qd"].tolist(), sweep["pg"].tolist())]


def check(found, what: str) -> None:
    """Raises DidNotConverge, with the count, if any of `found` did not."""
    bad = sum(s != "converged" for s in found.status)
    if bad:
        raise DidNotConverge(f"{bad} of {len(found)} {what} did not converge")


def batch_solution(found) -> BatchSolution:
    """The voltages of a `ModelPowerFlows`, a row per scenario."""
    vm, va = (np.frombuffer(b).reshape(len(found), len(found.nodes)) for b in (found.v_pu, found.angle))
    return BatchSolution([bus_number(n) for n in found.nodes], vm, va)


class GridoxideBatch(BatchAdapter):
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
        return {"model": model, "scenarios": changes(case, model), "found": None}

    def solve(self, model, threads=1):
        try:
            found = model["model"].power_flows(model["scenarios"], threads=threads, start="base", tol=TOLERANCE_PU,
                                               max_iter=MAX_ITERATIONS, backend=BACKEND)
        except ValueError as e:
            raise DidNotConverge(f"base case: {e}") from e
        check(found, "scenarios")
        model["found"] = found

    def solution(self, model, case):
        return batch_solution(model["found"])
