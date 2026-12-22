"""gridoxide: DC power flow (`Model.dc_power_flow`) and DC N-1 from line
outage distribution factors (`ModelDcPowerFlow.contingencies`), in Rust,
driven through its Python bindings.

Input: the base case's `.m` through `Model.load`, as in the power-flow
adapter (`adapters/gridoxide_adapter.py`). `dc_power_flow` solves MATPOWER's
DC model: b = 1 / (x * tap) (`approximation="ignore_r"`, the default),
resistance and charging left out, phase shifts as injections, shunt
conductance as load. Joins: buses and branches by the ids the result gives
its rows (`nodes`, `branches`), which are the MATPOWER bus number and the row
in the `.m`'s branch matrix; the outages' buses are asserted.

Settings:
- DC power flow: one `dc_power_flow()`. The model keeps the factorizations of
  the reduced susceptance matrix, for the power flow and for the sensitivity
  factors its result offers, until a branch or an angle reference changes. The
  warm-up solve makes them; a timed solve is one solve against them, the
  angles and the flows. Angles in degrees, from-end flows in MW, made into
  Python lists when `solution` reads them.
- DC N-1 (`native`, angles and flows, threaded): `dc_power_flow()`, then
  `contingencies(outages, threads)` on its result, every outage in one call:
  per outage one triangular solve for the angle response to a unit transfer
  across the branch, and from it the angles and the flows after the outage
  (the base plus the transfer the removed branch would carry, which is the
  LODF column times its base flow for the flows), the outages in parallel on
  `threads` workers. The model keeps the factorization and the workers between
  calls. All else is the timed call, the readout included: the two arrays come back as read-only float64 buffers
  that numpy views without a copy (case9241pegase#dcn1-full's are 2.9 GB).
  The oracle grades angles and flows.
- An outage `contingencies` reports unsolved (a radial branch: no post-outage
  state) fails the case; none of these outages islands the grid
  (`cases.contingency`).
"""
import numpy as np

from adapters.batch_adapter import base_case
from adapters.dc_adapter import DcAdapter, DcContingencyAdapter, DcSolution
from adapters.gridoxide_adapter import GridoxideAdapter, branch_row, bus_number
from adapters.gridoxide_n1_adapter import outage_ids
from adapters.solver_adapter import DidNotConverge
from cases.registry import CASES


def dc_solution(nodes, branches, angles, flows) -> DcSolution:
    """Angles (degrees) and flows (MW) by gridoxide's ids, one row or one per outage."""
    return DcSolution([bus_number(n) for n in nodes], np.asarray(angles), [branch_row(b) for b in branches],
                      np.asarray(flows))


def outage_arrays(found, ids, nodes, branches) -> tuple[np.ndarray, np.ndarray]:
    """What `contingencies` returns, as outages x nodes and outages x branches."""
    angles, flows, solved = found
    if not all(solved):
        raise DidNotConverge(f"the outage of {ids[solved.index(False)]} is radial: no post-outage state")
    return (np.frombuffer(angles).reshape(len(ids), len(nodes)),
            np.frombuffer(flows).reshape(len(ids), len(branches)))


class GridoxideDc(DcAdapter):
    name = GridoxideAdapter.name
    display_name = GridoxideAdapter.display_name
    color = GridoxideAdapter.color
    package = GridoxideAdapter.package
    language = GridoxideAdapter.language
    modules = GridoxideAdapter.modules
    settings = {"method": "dc", "api": "Model.dc_power_flow", "factorization": "kept by the model",
                "reader": "Model.load (.m)", "shunt_conductance": "as load (MATPOWER)",
                "commit": GridoxideAdapter.settings["commit"]}

    def load(self, case):
        import gridoxide
        return {"model": gridoxide.Model.load(str(CASES[base_case(case)]["file"])), "dc": None}

    def solve(self, model):
        try:
            model["dc"] = model["model"].dc_power_flow()
        except ValueError as e:
            raise DidNotConverge(str(e)) from e

    def solution(self, model, case):
        dc = model["dc"]
        return dc_solution(dc.nodes, dc.branches, dc.angles, dc.flows)


class GridoxideDcN1(DcContingencyAdapter):
    name = GridoxideAdapter.name
    display_name = GridoxideAdapter.display_name
    color = GridoxideAdapter.color
    package = GridoxideAdapter.package
    language = GridoxideAdapter.language
    modules = GridoxideAdapter.modules
    mode = "native"
    threaded = True
    settings = {"method": "LODF, angles and flows", "api": "Model.dc_power_flow, contingencies",
                "reader": "Model.load (.m)", "commit": GridoxideAdapter.settings["commit"]}

    def load(self, case):
        import gridoxide
        model = gridoxide.Model.load(str(CASES[base_case(case)]["file"]))
        dc = model.dc_power_flow()
        return {"model": model, "outages": outage_ids(case, model), "nodes": dc.nodes, "branches": dc.branches,
                "va": None, "pf": None}

    def solve(self, model, threads=1):
        try:
            dc = model["model"].dc_power_flow()
        except ValueError as e:
            raise DidNotConverge(f"base case: {e}") from e
        found = dc.contingencies(model["outages"], threads=threads)
        model["va"], model["pf"] = outage_arrays(found, model["outages"], model["nodes"], model["branches"])

    def solution(self, model, case):
        return dc_solution(model["nodes"], model["branches"], model["va"], model["pf"])
