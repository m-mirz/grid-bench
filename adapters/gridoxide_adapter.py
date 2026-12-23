"""gridoxide: Rust Newton-Raphson with KLU (its own Rust port of it here),
driven through its Python bindings.

Input: `Model.load` on the raw `.m`, gridoxide's own MATPOWER reader
(`src/matpower.rs`), which solves the problem MATPOWER's `runpf` does:
reference and PV buses only with an online generator, the first PV bus as
reference if none remains, regulated buses at their generators' `Vg`,
isolated buses and out-of-service equipment left out.
Joins: the reader names every element after the case, `bus <number>`,
`load <bus number>`, `gen <row>` and `branch <row>` with rows from 1, and
every result is by these ids (`bus_number`, `gen_id`, `branch_id`,
`branch_row` below); nothing is joined by position.
gridoxide also reads MATPOWER through PGM JSON (`gridoxide.matpower`, what
power-grid-model is given here); that path puts the reference bus behind a
source impedance and rounds phase shifts to 30 degrees, so it is not used.
The distribution feeders are read from their plain-data copies: the reader
refuses a case that edits its matrices with MATLAB code rather than solve
the unconverted numbers. gridoxide also reads CGMES; that family is not run
yet, since this adapter was added for the MATPOWER comparison only.

Settings:
- Linear solver: `klu_native`, gridoxide's Rust port of SuiteSparse KLU and
  its default. `Model.power_flow` uses it and takes no `backend`; the batch,
  N-1 and state-estimation calls do, and are given the same (`BACKEND`
  below). lightsim2grid and p3s factor with SuiteSparse KLU itself: the same
  algorithm, other code. `GRIDOXIDE_BACKEND=klu` runs those calls on it
  through FFI, for a comparison. The model keeps the admittance matrix
  and the symbolic factorization between solves, as lightsim2grid does its own.
- `init="flat"`: |V| = 1 p.u. and zero angle at every PQ bus, the setpoints
  elsewhere, on every solve. gridoxide's default starts from a
  constant-admittance linear solve instead.
- `tol=TOLERANCE_PU`: gridoxide's tolerance is the largest active or
  reactive power mismatch, per unit on the case's own `baseMVA`, the
  quantity `TOLERANCE_PU` is defined in. `max_iter=MAX_ITERATIONS`.
- No reactive limits, tap control, area interchange or shared slack:
  `power_flow`'s outer loops are all off by default and left off.
- Built from a gridoxide commit, not a release (docker/build.sh): `Model` with
  these calls is newer than the last release, v0.7.0, and the commit still
  calls itself 0.7.0. It is in `settings`. Release profile, no target-cpu.
- `power_flow` solves for the voltages, which stay in Rust. What its result
  gives by id (voltages, the flows of every branch, the output of every
  generator) is worked out, and made into Python dicts, when it is first read:
  `solution` reads the voltages, outside the timed solve.
"""
import os

from adapters.solver_adapter import MAX_ITERATIONS, TOLERANCE_PU, DidNotConverge, Solution, SolverAdapter
from cases.registry import CASES

# The linear solver of the calls that take one: batch, N-1, state estimation.
BACKEND = os.environ.get("GRIDOXIDE_BACKEND", "klu_native")


def bus_number(node: str) -> str:
    """The MATPOWER bus number (as str) of a node id."""
    kind, number = node.split(" ")
    assert kind == "bus", node
    return number


def branch_row(branch: str) -> int:
    """The row in the `.m`'s branch matrix, from 0, of a branch id."""
    kind, row = branch.split(" ")
    assert kind == "branch", branch
    return int(row) - 1


def branch_id(row: int) -> str:
    return f"branch {row + 1}"


def gen_id(row: int) -> str:
    return f"gen {row + 1}"


class GridoxideAdapter(SolverAdapter):
    name = "gridoxide"
    display_name = "gridoxide (KLU)"
    color = "#8b3201"   # tools/palette.py: Rust brown, base
    package = "gridoxide"
    modules = ("gridoxide",)
    language = "rust"
    families = ("matpower", "distribution")
    settings = {"backend": "klu_native", "init": "flat", "reader": "Model.load (.m)",
                "tolerance_pu": TOLERANCE_PU, "max_iteration": MAX_ITERATIONS,
                "commit": os.environ.get("GRIDOXIDE_COMMIT", "unknown"),
                "build": "release profile, rustc 1.95, no target-cpu"}

    def load(self, case):
        import gridoxide
        return {"model": gridoxide.Model.load(str(CASES[case]["file"])), "result": None}

    def solve(self, model):
        try:
            model["result"] = model["model"].power_flow(init="flat", tol=TOLERANCE_PU, max_iter=MAX_ITERATIONS)
        except RuntimeError as e:
            raise DidNotConverge(str(e)) from e

    def solution(self, model, case):
        r = model["result"]
        return Solution({bus_number(n): v for n, v in r.v_pu.items()},
                        {bus_number(n): v for n, v in r.angle.items()}, r.iterations)
