"""The interface every batch power-flow tool implements.

A batch case (`cases.sweep`) is one network and many operating points. The
same three calls as a power-flow adapter (`adapters.solver_adapter`), and one
more: `load` reads the network and the scenarios (timed as `import`),
`set_inputs` gives the tool the values of a sweep, `solve` solves every
scenario in one call, on `threads` threads, `solution` returns every
scenario's voltages for the oracle (`oracle.batch`).

Timed as `solve`, once per thread count, are `set_inputs` and `solve`
together: a study solves one grid many times, but each sweep once, so its
values are new on every call and getting them into the tool is part of what
it costs. `set_inputs` starts from plain arrays (`cases.sweep`: scenarios x
loads, scenarios x generators, MW and MVAr) and ends with whatever the tool's
API takes: arrays in its own element order and units, a table, a list of
dicts. What holds for every sweep of a grid belongs in `load`: the joins, the
base values, positions. So does the adapter's care: `set_inputs` is timed, so
it is written as a user who minds the time would, in numpy and without
checks. Its share is recorded with every result (`input_ms`).

Each scenario is the problem a power-flow adapter solves (a single slack,
no reactive limits, no outer-loop controls, `TOLERANCE_PU`,
`MAX_ITERATIONS`), started from the tool's own solution of the base case
(the case's own demand and dispatch), as N-1 starts its outages: one timed
`solve` is the base-case power flow from flat start and every scenario,
each from that solution. That is how a sweep is run from a solved base case
(a Monte-Carlo study, an operating-point scan), and every scenario still
starts from the same point, never from another scenario's result (which
most time-series APIs default to), so scenarios stay independent and
threads cannot share state through them. A tool that cannot start a
scenario from the base case says so in its docstring and what it does
instead. What changes between
scenarios is demand (`Pd`, `Qd` per bus) and dispatch (`Pg` per generator);
an adapter updates exactly the elements its importer created for those,
joined by MATPOWER bus number and gen row, never by position.

Two modes, recorded in `settings["mode"]`:

- `native`: the tool's own batch API, given the scenarios as data. Only
  these are timed at more than one thread count (`thread_counts`), if the
  API has a thread setting (`threaded`), with that setting; BLAS stays single-threaded (the run scripts
  set `OPENBLAS_NUM_THREADS=1`), so the parallelism measured is the tool's.
- `loop`: a tool with no batch API, or none that states this problem, solves
  the base case on its power-flow adapter's model, then every scenario
  written into that model and started from the base solution
  (`solve_base`, `solve_scenario`), on one thread. That is how such a tool
  is used for a sweep, and it is the reference the native batch APIs are
  compared against: the time per scenario of a loop is close to a single
  solve from a near start, plus the cost of the update.

Reading the voltages of every scenario is part of the timed call: a sweep
that keeps only the last result is not a sweep.

A tool keeps its power-flow adapter's identity (`name`, `color`, ...); its
batch results go to `<tool>-batch.json`.

N-1 contingency analysis (`ContingencyAdapter`, problem "n1") is the same
machinery on a case's outages, each outage starting from the base case's
solution the same way (see its docstring).
"""
import os
from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_array

from adapters.solver_adapter import SolvingAdapter, ToolAdapter
from cases.contingency import read as read_outages
from cases.matpower import BUS_I, PD, PG, QD, parse_m
from cases.registry import CASES, contingency_path, sweep_path
from cases.sweep import read


@dataclass
class BatchSolution:
    """Voltages of every scenario, columns keyed by MATPOWER bus number (as
    str), rows in scenario order."""
    bus_ids: list[str]
    vm: np.ndarray        # scenarios x buses, p.u.
    va_deg: np.ndarray


def available_threads() -> int:
    """Cores this process may run on (the container's cpuset), not the host's."""
    return len(os.sched_getaffinity(0))


def thread_counts() -> tuple[int, ...]:
    """1, 2, 4, ... and every available core."""
    n = available_threads()
    return tuple(sorted({2 ** i for i in range(n.bit_length()) if 2 ** i <= n} | {n}))


def change_joins(base: str, sweep: dict) -> dict:
    """What `bus_changes` needs of case `base`: the buses the sweep touches
    (`numbers`), the row of each load column among them, the sum of generator
    columns per bus, and the case's own values of every column."""
    mpc = parse_m(CASES[base]["file"])
    numbers = np.union1d(sweep["load_bus"], sweep["gen_bus"])
    row = columns(sweep["load_bus"], mpc["bus"][:, BUS_I])
    gens = np.arange(len(sweep["gen_row"]))
    at = csr_array((np.ones(len(gens)), (columns(sweep["gen_bus"], numbers), gens)), shape=(len(numbers), len(gens)))
    return {"numbers": numbers, "load": columns(sweep["load_bus"], numbers), "gen_sum": at,
            "pd": mpc["bus"][row, PD], "qd": mpc["bus"][row, QD], "pg": mpc["gen"][sweep["gen_row"], PG]}


def bus_changes(joins: dict, sweep: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The change of every bus's demand P and Q and its generators' summed P
    against the case, MW and MVAr, buses (`joins["numbers"]`) x scenarios, for
    the tools whose sweep is written that way (Sienna, Sparlectra)."""
    dp, dq = np.zeros((2, len(joins["numbers"]), len(sweep["pd"])))
    dp[joins["load"]] = (sweep["pd"] - joins["pd"]).T
    dq[joins["load"]] = (sweep["qd"] - joins["qd"]).T
    return dp, dq, joins["gen_sum"] @ (sweep["pg"] - joins["pg"]).T


def case_thread_counts(case: str, counts: tuple[int, ...]) -> tuple[int, ...]:
    """The thread counts a case is timed at: all of `counts`, or for a large
    batch (group `large`) only the ends, one thread and every core. Those
    are what the GPU tools are compared against, and every count between costs a
    CPU baseline about an hour on the 10 000-scenario sweeps; the scaling
    plot keeps its full axis on the default cases. A sweep of 10 000 is timed
    at every core only: at one thread its time per scenario is that of the
    1 000 (within 1.2 % on all four grids, gridoxide and lightsim2grid), for up
    to six minutes a solve."""
    if CASES[case].get("scenarios", 0) >= 10_000:
        return counts[-1:]
    return (counts[0], counts[-1]) if "large" in CASES[case]["groups"] and len(counts) > 2 else counts


def base_case(case: str) -> str:
    return CASES[case]["base_case"]


def scenarios(case: str) -> dict[str, np.ndarray]:
    return read(sweep_path(case))


def columns(ids, keys) -> np.ndarray:
    """Position of each of `ids` (MATPOWER bus numbers) in `keys`, the
    scenario data's column ids; every one must exist (rule 5)."""
    pos = {int(k): i for i, k in enumerate(keys)}
    missing = [int(i) for i in ids if int(i) not in pos]
    assert not missing, f"no scenario column for {missing[:5]}"
    return np.array([pos[int(i)] for i in ids], dtype=np.int64)


class BatchAdapter(SolvingAdapter):
    problem = "batch"
    families = ("sweep-matpower", "sweep-distribution")
    mode = "native"

    def tags(self) -> list[str]:
        return ["powerflow", "ac", "batch", self.mode, self.language]

    threaded = True   # the batch API takes a thread count

    def set_inputs(self, model, sweep: dict[str, np.ndarray]) -> None:
        """Gives the tool the values of `sweep` (`scenarios(case)`, or one of
        the same shape and columns) in place of those it holds; timed with the
        solve (the module docstring). `load` ends with it. Of the batch
        problem only: an N-1 case's outages are a list of branches."""
        raise NotImplementedError(f"{type(self).__name__} takes no sweep")

    def thread_counts(self) -> tuple[int, ...]:
        return thread_counts() if self.mode == "native" and self.threaded else (1,)

    def step_counts(self, model) -> dict:
        """What the last solve's scenarios took, for `extra_info`, if the tool
        says; informational and untimed."""
        return {}

    @abstractmethod
    def solve(self, model, threads: int = 1) -> None:
        """Every scenario. Raises DidNotConverge if any does not converge."""


class LoopBatchAdapter(BatchAdapter):
    """A loop over the power-flow adapter's model: solve the base case, then
    for every scenario write it into the model, solve from the base
    solution, keep the voltages. Subclasses set `single` and implement the
    hooks; joins belong in `load`."""
    mode = "loop"
    single: ToolAdapter

    @abstractmethod
    def solve_base(self, model) -> None:
        """Restores the case's own demand and dispatch and solves it from
        flat start; keeps what the scenarios start from. Raises DidNotConverge."""

    @abstractmethod
    def solve_scenario(self, model, k: int) -> None:
        """Writes scenario k's demand and dispatch into the model and solves
        it from the base solution. Raises DidNotConverge."""

    @abstractmethod
    def voltages(self, model) -> tuple[np.ndarray, np.ndarray]:
        """|V| and angle (degrees) of the last solve, in `model["bus_ids"]` order."""

    def solve(self, model, threads: int = 1) -> None:
        assert threads == 1, "a loop runs on one thread"
        n = len(model["sweep"]["scale"])
        vm, va = np.empty((n, len(model["bus_ids"]))), np.empty((n, len(model["bus_ids"])))
        self.solve_base(model)
        for k in range(n):
            self.solve_scenario(model, k)
            vm[k], va[k] = self.voltages(model)
        model["vm"], model["va"] = vm, va

    def solution(self, model, case) -> BatchSolution:
        return BatchSolution(model["bus_ids"], model["vm"], model["va"])


def outages(case: str) -> dict[str, np.ndarray]:
    return read_outages(contingency_path(case))


class ContingencyAdapter(BatchAdapter):
    """N-1 contingency analysis (`cases.contingency`): the same calls and
    modes as a batch, on the outages of a case. One timed `solve` is the
    base-case power flow (flat start, as everywhere) and every outage, each
    started from the tool's own solution of the base case: the one exception
    to the flat start, as contingency analysis is done. A tool that cannot
    start an outage from the base case says so in its docstring and what it
    does instead. `solution` returns the outages' voltages, in outage order.
    Results go to `<tool>-n1.json`."""
    problem = "n1"
    families = ("n1-matpower",)

    def tags(self) -> list[str]:
        return ["powerflow", "ac", "contingency", self.mode, self.language]


class LoopContingencyAdapter(ContingencyAdapter):
    """A loop over the power-flow adapter's model: solve the base case, then
    for every outage take its branch out, solve from the base solution,
    keep the voltages, put the branch back. Subclasses implement the hooks."""
    mode = "loop"

    @abstractmethod
    def solve_base(self, model) -> None:
        """The base case from flat start; keeps what the outages start from.
        Raises DidNotConverge."""

    @abstractmethod
    def solve_outage(self, model, k: int) -> None:
        """Outage k from the base solution, leaving the model as it was
        except for the result. Raises DidNotConverge."""

    @abstractmethod
    def voltages(self, model) -> tuple[np.ndarray, np.ndarray]:
        """|V| and angle (degrees) of the last solve, in `model["bus_ids"]` order."""

    def solve(self, model, threads: int = 1) -> None:
        assert threads == 1, "a loop runs on one thread"
        n = len(model["outages"]["branch_row"])
        vm, va = np.empty((n, len(model["bus_ids"]))), np.empty((n, len(model["bus_ids"])))
        self.solve_base(model)
        for k in range(n):
            self.solve_outage(model, k)
            vm[k], va[k] = self.voltages(model)
        model["vm"], model["va"] = vm, va

    def solution(self, model, case) -> BatchSolution:
        return BatchSolution(model["bus_ids"], model["vm"], model["va"])
