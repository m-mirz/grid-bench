"""The conversions of a sweep into a tool's input that need no tool
(`adapters.batch_adapter.bus_changes`): timed, so written in bulk, and held
here to the scenario they stand for."""
import numpy as np
import pytest

from adapters.batch_adapter import bus_changes, change_joins
from cases import sweep
from cases.matpower import BUS_I, GEN_BUS, PD, PG, QD, parse_m
from cases.registry import CASES


@pytest.mark.parametrize("case", ["case14", "case33bw", "case118"])
def test_bus_changes_are_the_scenarios(case):
    mpc = parse_m(CASES[case]["file"])
    data = sweep.generate(mpc, f"{case}#sweep")
    joins = change_joins(case, data)
    dp, dq, dg = bus_changes(joins, data)
    row = {int(b): i for i, b in enumerate(mpc["bus"][:, BUS_I])}
    at = [row[int(b)] for b in joins["numbers"]]
    for k in (0, 42):
        there = sweep.scenario(mpc, data, k)
        assert np.allclose(dp[:, k], (there["bus"] - mpc["bus"])[at, PD], atol=1e-12)
        assert np.allclose(dq[:, k], (there["bus"] - mpc["bus"])[at, QD], atol=1e-12)
        change = np.zeros(len(mpc["bus"]))
        np.add.at(change, [row[int(b)] for b in mpc["gen"][:, GEN_BUS]], (there["gen"] - mpc["gen"])[:, PG])
        assert np.allclose(dg[:, k], change[at], atol=1e-12)
        assert np.count_nonzero(change) == np.count_nonzero(change[at])
