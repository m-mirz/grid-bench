"""lightsim2grid: DC power flow (`dc_pf`) and DC N-1 (`ContingencyAnalysisCPP`
on its DC algorithm, `native`, one thread), driven without grid2op.

Input: the base case's `.mat` through `init_from_matpower`, as the power-flow
adapter (`adapters/lightsim2grid_adapter.py`). Branches: a line of every
branch row with no tap ratio and no phase shift, a transformer of every
other, each in file order, lines first (the N-1 adapter's join,
`contingency_ids`); each element has a side 1 and a side 2, and the row's
from-end flow is the side whose bus is the row's from bus (`sides`, asserted
for every row).

Settings:
- `change_algorithm(DC_KLU)`: the DC solver on KLU (lightsim2grid's default
  is Eigen's SparseLU), as the AC adapter uses NRSing_KLU.
- `dc_pf(v_init, MAX_ITERATIONS, TOLERANCE_PU)` with the power-flow
  adapter's flat `v_init` (a DC solve is one linear solve; the arguments are
  lightsim2grid's signature). An empty result means a failed solve.
- Results: angles from the returned voltages, flows from `get_line_res1` /
  `get_trafo_res1` and their side-2 counterparts (MW).
- DC N-1: `ContingencyAnalysisCPP` with `change_algorithm(DC_KLU)`, the
  outages given by `add_multiple_n1` (one branch each), `compute` and
  `compute_power_flows` (MW per contingency and branch, lines then
  transformers, side 1; a row whose from end is side 2 carries minus that,
  DC having no losses), angles from `get_voltages`; results mapped back to
  the case's outage order by `my_defaults`. Each outage is a new DC solve on
  its own modified Ybus (lightsim2grid's contingency analysis does not use
  LODF here).
- `nb_thread` is the thread count of the run, as in the AC contingency
  analysis. (In 1.1.0 more than one crashed the process on a DC algorithm.)

Results (1.3.2, AMD EPYC 7J13): the DC power flow and the DC N-1 are exact
on every case, phase shifters included (N-1: balance and flows to 1e-9 MW on
case9241pegase, at 1, 2 and 30 threads). 1.1.0's contingency analysis left a
phase shifter's shift out of its flow, so its PEGASE outages were rejected.
"""
import numpy as np

from adapters.batch_adapter import base_case, outages
from adapters.dc_adapter import DcAdapter, DcContingencyAdapter, DcSolution
from adapters.lightsim2grid_adapter import Lightsim2gridAdapter, flat_start
from adapters.lightsim2grid_n1_adapter import contingency_ids
from adapters.solver_adapter import MAX_ITERATIONS, TOLERANCE_PU, DidNotConverge
from cases.matpower import ANGLE, BUS_I, F_BUS, RATIO, T_BUS, parse_m
from cases.registry import CASES, mat_path


def sides(case: str, grid) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per branch row: its column among lightsim2grid's lines then
    transformers, whether its from end is side 1, and the case's bus numbers."""
    mpc = parse_m(CASES[case]["file"])
    branch, number = mpc["branch"], mpc["bus"][:, BUS_I].astype(int)
    lines, trafos = grid.get_lines(), grid.get_trafos()
    is_trafo = (branch[:, RATIO] != 0) | (branch[:, ANGLE] != 0)
    col = np.empty(len(branch), dtype=np.int64)
    col[~is_trafo] = np.arange((~is_trafo).sum())
    col[is_trafo] = len(lines) + np.arange(is_trafo.sum())
    elements = list(lines) + list(trafos)
    side1 = np.empty(len(branch), dtype=bool)
    for r in range(len(branch)):
        e = elements[col[r]]
        ends = (int(number[e.bus1_id]), int(number[e.bus2_id]))
        assert set(ends) == {int(branch[r, F_BUS]), int(branch[r, T_BUS])}, f"branch row {r}"
        side1[r] = ends[0] == int(branch[r, F_BUS])
    return col, side1, [str(b) for b in number]


def _from_end(p1: np.ndarray, p2: np.ndarray, col: np.ndarray, side1: np.ndarray) -> np.ndarray:
    return np.where(side1, p1[..., col], p2[..., col])


class Lightsim2gridDc(DcAdapter):
    name = Lightsim2gridAdapter.name
    display_name = Lightsim2gridAdapter.display_name
    color = Lightsim2gridAdapter.color
    package = Lightsim2gridAdapter.package
    language = Lightsim2gridAdapter.language
    modules = Lightsim2gridAdapter.modules
    settings = {"algorithm": "DC_KLU", "api": "dc_pf"}

    def load(self, case):
        from lightsim2grid.algorithm import AlgorithmType
        from lightsim2grid.network import init_from_matpower
        base = base_case(case)
        grid = init_from_matpower(str(mat_path(base)))
        grid.change_algorithm(AlgorithmType.DC_KLU)
        col, side1, ids = sides(base, grid)
        return {"grid": grid, "v_init": flat_start(grid), "col": col,
                "side1": side1, "ids": ids, "v": None}

    def solve(self, model):
        v = model["grid"].dc_pf(model["v_init"], MAX_ITERATIONS, TOLERANCE_PU)
        if v.shape[0] == 0:
            raise DidNotConverge("dc_pf returned an empty voltage vector")
        model["v"] = v

    def solution(self, model, case):
        g = model["grid"]
        p1 = np.r_[g.get_line_res1()[0], g.get_trafo_res1()[0]]
        p2 = np.r_[g.get_line_res2()[0], g.get_trafo_res2()[0]]
        pf = _from_end(p1, p2, model["col"], model["side1"])
        return DcSolution(model["ids"], np.angle(model["v"], deg=True), list(range(len(pf))), pf)


class Lightsim2gridDcN1(DcContingencyAdapter):
    name = Lightsim2gridAdapter.name
    display_name = Lightsim2gridAdapter.display_name
    color = Lightsim2gridAdapter.color
    package = Lightsim2gridAdapter.package
    language = Lightsim2gridAdapter.language
    modules = Lightsim2gridAdapter.modules + ("lightsim2grid.contingencyAnalysis",)
    mode = "native"
    settings = {"algorithm": "DC_KLU", "api": "ContingencyAnalysisCPP.compute, compute_power_flows",
                "method": "a new DC solve per outage", "nb_thread": "the thread count"}

    def load(self, case):
        from lightsim2grid.algorithm import AlgorithmType
        from lightsim2grid.contingencyAnalysis import ContingencyAnalysisCPP
        from lightsim2grid.network import init_from_matpower
        base = base_case(case)
        grid = init_from_matpower(str(mat_path(base)))
        ids, _ = contingency_ids(case, grid)
        col, side1, bus_ids = sides(base, grid)
        computer = ContingencyAnalysisCPP(grid)
        computer.change_algorithm(AlgorithmType.DC_KLU)
        computer.add_multiple_n1([int(i) for i in ids])
        order = [int(d[0]) for d in computer.my_defaults()]
        row_of = {d: j for j, d in enumerate(order)}
        return {"computer": computer, "v_init": flat_start(grid),
                "rows": np.array([row_of[int(i)] for i in ids]), "col": col, "side1": side1, "bus_ids": bus_ids,
                "n": len(ids), "v": None, "p": None}

    def solve(self, model, threads=1):
        computer = model["computer"]
        computer.nb_thread = threads
        computer.compute(model["v_init"], MAX_ITERATIONS, TOLERANCE_PU)
        bad = model["n"] - int(np.asarray(computer.converged_mask(), bool).sum())
        if bad:
            raise DidNotConverge(f"{bad} of {model['n']} outages not solved")
        computer.compute_power_flows()
        model["v"] = computer.get_voltages()[model["rows"]]
        model["p"] = np.asarray(computer.get_power_flows())[model["rows"]]

    def solution(self, model, case):
        p = model["p"]
        # side-1 flows only; DC is lossless, so a row whose from end is side 2 carries minus that
        pf = np.where(model["side1"], p[:, model["col"]], -p[:, model["col"]])
        return DcSolution(model["bus_ids"], np.angle(model["v"], deg=True), list(range(pf.shape[1])), pf)


class Lightsim2gridDcN1Lodf(DcContingencyAdapter):
    """lightsim2grid's DC N-1 from sensitivities (`get_lodf`), its own
    documented alternative to a DC solve per outage, and ToOp's method on
    the CPU: the base case by `dc_pf`, the LODF matrix by `get_lodf` (which
    computes the PTDF internally; C++, one thread: the library has no thread
    setting for it), then every outage's flows as lightsim2grid's docstring
    gives them, the base flows plus the outaged branch's LODF column times its
    base flow (numpy). All three are the timed call. Flows only, like ToOp:
    graded by `oracle.dc`'s flows-only verdict. The base flows come from
    `dc_pf`, exact on phase shifters, and an outaged shifter's injection
    travels with its flow.

    Results (AMD EPYC 7J13): exact on every DC N-1 case, full ones
    included (to 8e-10 MW). The time is
    `get_lodf`, which builds the whole branch x branch matrix whatever the
    number of outages: case1354pegase 117 ms of 131, case2869pegase 628 of
    686, case9241pegase 7.9 s of 8.6 (`dc_pf` 13 ms, the flows of 14384
    outages 0.7 s), so 200 outages cost about as much as all of them."""
    name = "lightsim2grid_lodf"
    display_name = "lightsim2grid (LODF)"
    color = "#eda102"   # tools/palette.py: C++ yellow, base, dotted (lightsim2grid's LODF)
    package = Lightsim2gridAdapter.package
    language = Lightsim2gridAdapter.language
    modules = Lightsim2gridAdapter.modules
    mode = "native"
    threaded = False
    settings = {"algorithm": "DC_KLU", "api": "dc_pf, get_lodf", "method": "LODF (flows only)",
                "threads": "1 (get_lodf has no thread setting)"}

    def load(self, case):
        from lightsim2grid.algorithm import AlgorithmType
        from lightsim2grid.network import init_from_matpower
        base = base_case(case)
        grid = init_from_matpower(str(mat_path(base)))
        grid.change_algorithm(AlgorithmType.DC_KLU)
        col, side1, _ = sides(base, grid)
        return {"grid": grid, "v_init": flat_start(grid), "col": col, "side1": side1,
                "out": col[outages(case)["branch_row"]], "p": None}

    def solve(self, model, threads=1):
        assert threads == 1, "get_lodf has no thread setting"
        g = model["grid"]
        if g.dc_pf(model["v_init"], MAX_ITERATIONS, TOLERANCE_PU).shape[0] == 0:
            raise DidNotConverge("dc_pf returned an empty voltage vector")
        lodf = g.get_lodf()
        p0 = np.r_[g.get_line_res1()[0], g.get_trafo_res1()[0]]
        out = model["out"]
        model["p"] = p0[None, :] + lodf[:, out].T * p0[out][:, None]   # outages x (lines, transformers), side 1

    def solution(self, model, case):
        p = model["p"]
        pf = np.where(model["side1"], p[:, model["col"]], -p[:, model["col"]])
        return DcSolution(None, None, list(range(pf.shape[1])), pf)
