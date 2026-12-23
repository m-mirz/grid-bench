"""Generates the benchmark tests for one tool. A tool's benchmark file is:

    from benchmarks.benchmark_template import create_benchmarks
    create_benchmarks("pandapower")

(a state-estimation benchmark file passes `"se"`, an optimal-power-flow one
`"opf"`: the same tests, on the tool's `EstimatorAdapter` or
`OptimizerAdapter`, over that problem's cases, graded by `oracle.wls` or
`oracle.opf`; a batch one `"batch"` and an N-1 one `"n1"`, see below; a DC
power flow `"dc"` and DC N-1 `"dcn1"`, graded by `oracle.dc` on angles and
branch flows, DC N-1 with the thread axis of N-1)

which injects two tests into that module, each parametrized over every case
the tool can read (selected by `--groups` / `--cases`, see conftest.py):

- `test_import[case]`: cold load from disk into the tool's model.
  1 untimed warm-up round (lazy imports, first-call setup), then
  `IMPORT_ROUNDS` timed rounds, or 1 if the warm-up alone took longer than
  `SLOW_IMPORT_SECONDS` (the 10 000-point sweeps take up to 30 s to load,
  and cgmes2pgm uploading RealGrid to Fuseki would approach the 30-minute
  test timeout). Over the published results, the first of three rounds of
  such imports was within 13 % of their median, and most within 5 %. Peak memory is measured separately in a
  fresh process (adapters/memory.py) and attached to this record, before
  this process loads the case: the two never hold it at once, which a
  model of half the machine's memory needs (ExaPF's batch of
  case9241pegase, 16 GB). For the same reason the timed rounds never hold
  two models: each round's model is released before the next round starts,
  outside the timer. A case that does not load leaves no memory record;
  this process's own load then raises and is recorded.
- `test_solve[case]`: repeated solves on ONE persistent model, as every tool
  is used in practice and as every tool here supports. 1 untimed warm-up
  solve (JIT, first symbolic factorization), then enough timed rounds to
  fill `TARGET_SECONDS`, clamped to [MIN_ROUNDS, MAX_ROUNDS] (the first of
  them sets that count, and counts as a round), or 1 round
  if the warm-up and that round each took longer than
  `SLOW_SOLVE_SECONDS` (an OPF of a few thousand buses in a Python solver
  takes a minute; eight of them per case made one tool's sweep take an
  hour, and repeats do not change a minute-long median). Outside OPF it
  applies to VeraGrid's state estimation on mvlv29840~exact (152 s) and can
  to PyPSA's power flow on mvlv29840 (29 s).
  A slow warm-up before a fast round was compilation (a GPU tool's kernels,
  Julia's JIT on a session's first case), not a slow solve: that round is
  then a second warm-up, and the rounds are as many as for any fast solve
  (examodelspower_gpu's case14 OPF had one round, of 385 ms, where a run
  before had measured 81 ms). The solution of the last round is
  graded by the oracle and attached to the record.

A tool in a process of its own (`SolverAdapter.clock`) is timed by that
process: the records hold the time measured inside the tool.

Batch power flow and N-1 (`"batch"`, `"n1"`, `adapters.batch_adapter`): `test_solve` is
also parametrized by `threads`, the adapter's `thread_counts()`. A round is
one call that solves every scenario of the sweep, timed the same way; for
batch power flow it first gives the tool the sweep's values from plain arrays
(`BatchAdapter.set_inputs`), as every new sweep needs, and the median time of
that part over the rounds is recorded as `input_ms`. Every
thread count's solution is graded, scenario by scenario
(`oracle.evaluate.evaluate_batch`), since a race between threads would show
only there. The thread counts of a case share one model, as the rounds do:
loading a 10 000-point sweep again for each costs as much as solving it. A
thread count that fails leaves no model to the next, which loads its own.
A 10 000-point sweep is timed at every core only
(`adapters.batch_adapter.case_thread_counts`). One round is a whole batch; like every test it gets the 30
minutes of pyproject.toml (the longest that passes, MATPOWER's loop over
case2869pegase's 3804 DC outages, takes about 11 minutes; a case that cannot
finish gets a `too_slow` entry with its measured time instead of a longer
limit).

CIM libraries (`"cim"`, `adapters.cim_adapter`) get no `test_solve`. They
get `test_import`, with what the model holds attached (`counts`), and:

- `test_export[case]`: one model, repeated exports of it into an emptied
  directory (emptied untimed, before each round), rounds chosen like a
  solve's. Files and bytes written are attached.
- `test_validate[case]` (validators only): files to violation report,
  `VALIDATE_ROUNDS` timed after a warm-up, or 1 if that took longer than
  `SLOW_VALIDATE_SECONDS`. The violation counts are attached, and the peak
  memory of one validate in a fresh process (`adapters/memory.py`).

These are timed, not graded: the one exception to "no speed number without
a correctness number" (AGENTS.md, rule 1), as in cim-bench.

Warm solve is the headline because cold numbers mostly measure one-time
setup: in gridoxide's bench, a 1.3-1.7x cold gap to lightsim2grid traced
entirely to symbolic factorization being redone.

A case the adapter lists in `too_slow` (a timeout seen in a measured run)
is not run: each of its tests fails at once with `NotRun` and the measured
reason, recorded like any failure, instead of costing the timeout again.

A test that raises (non-convergence, unsupported input, timeout) is recorded
as a failure with its real exception by conftest.py; it never becomes a
blank cell.
"""
import inspect
import json
import math
import os
import shutil
import statistics
import time
from pathlib import Path

import pytest

from adapters import get, memory
from adapters.batch_adapter import scenarios
from adapters.solver_adapter import NotRun
from cases.registry import CASES
from oracle.evaluate import evaluate, evaluate_batch, evaluate_dc

IMPORT_ROUNDS = 3
SLOW_IMPORT_SECONDS = 5.0
VALIDATE_ROUNDS = 3
SLOW_VALIDATE_SECONDS = 30.0
SLOW_SOLVE_SECONDS = 30.0
TARGET_SECONDS = 2.0
MIN_ROUNDS, MAX_ROUNDS = 5, 200
RESULTS = Path(os.environ.get("GRID_BENCH_RESULTS", Path(__file__).resolve().parent.parent / "results"))


def _record(benchmark, adapter, case: str, operation: str) -> None:
    benchmark.group = f"{operation}:{case}"
    if adapter.clock is not None:
        # pytest-benchmark (pinned) measures each round as the difference of
        # its `_timer` around the call: the tool's own clock makes that the
        # time measured inside the tool, bridge excluded.
        benchmark._timer = adapter.clock  # noqa: SLF001
    benchmark.extra_info.update({
        "tool": adapter.name, "case": case, "family": CASES[case]["family"],
        "groups": CASES[case]["groups"], "operation": operation, "problem": CASES[case]["problem"],
    })


def _dump_solution(tool: str, case: str, sol) -> None:
    path = RESULTS / "solutions" / tool / f"{case}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"vm": sol.vm, "va_deg": sol.va_deg}
                               | ({"pg_mw": sol.pg_mw, "qg_mvar": sol.qg_mvar} if sol.pg_mw is not None else {})))


def _skip_too_slow(adapter, case: str) -> None:
    """A case the adapter lists as too slow (`too_slow`) fails at once, with
    the measured reason, before anything is loaded or measured."""
    if case in adapter.too_slow:
        raise NotRun(adapter.too_slow[case])


def _time_warm(benchmark, call, setup=None) -> None:
    """Warm-up, then the timed rounds of a solve or an export; see the module
    docstring. `setup` runs untimed before every call."""
    walls = []

    def timed_call() -> None:
        t0 = time.perf_counter()
        call()
        walls.append(time.perf_counter() - t0)

    def once() -> float:
        """Seconds on the record's own clock (`_record`), as pytest-benchmark measures a round."""
        if setup is not None:
            setup()
        start = benchmark._timer()  # noqa: SLF001
        timed_call()
        return benchmark._timer() - start  # noqa: SLF001

    once()                                        # warm-up; raises on non-convergence
    slow = walls[-1] > SLOW_SOLVE_SECONDS
    benchmark.pedantic(timed_call, setup=setup, rounds=1, iterations=1)
    if slow and walls[-1] > SLOW_SOLVE_SECONDS:
        return
    data = benchmark.stats.stats.data             # pytest-benchmark (pinned) computes its statistics from it later
    if slow:                                      # the warm-up compiled: this call may have too, and is not kept
        data[:] = [once()]
    rounds = min(MAX_ROUNDS, max(MIN_ROUNDS, math.ceil(TARGET_SECONDS / walls[-1])))
    data.extend(once() for _ in range(rounds - 1))


def create_benchmarks(tool: str, problem: str = "pf") -> None:
    adapter = get(tool, problem)
    namespace = inspect.currentframe().f_back.f_globals
    namespace["ADAPTER"] = adapter

    # The model of the last batch or N-1 case solved, reused for its next thread count.
    held_model = {}

    def test_import(benchmark, case):
        _record(benchmark, adapter, case, "import")
        _skip_too_slow(adapter, case)
        held_model.clear()
        benchmark.extra_info.update(memory.measure(tool, case))   # first: see the module docstring
        t0 = time.perf_counter()
        adapter.load(case)                        # warm-up, timed only to choose the round count
        rounds = 1 if time.perf_counter() - t0 > SLOW_IMPORT_SECONDS else IMPORT_ROUNDS
        # pytest-benchmark holds a round's return value until the next round
        # returns, i.e. two models at once; `setup` (untimed, before every
        # round) releases the previous one instead.
        held = []
        benchmark.pedantic(lambda: held.append(adapter.load(case)), setup=held.clear, rounds=rounds, iterations=1)
        if problem == "cim":
            benchmark.extra_info.update(adapter.counts(held[0]))

    def test_solve(benchmark, case):
        _record(benchmark, adapter, case, "solve")
        _skip_too_slow(adapter, case)
        model = adapter.load(case)
        _time_warm(benchmark, lambda: adapter.solve(model))
        sol = adapter.solution(model, case)
        _dump_solution(tool, case, sol)
        benchmark.extra_info.update({"iterations": sol.iterations, "n_reported": len(sol.vm)})
        benchmark.extra_info.update(evaluate(case, sol.vm, sol.va_deg, sol.pg_mw, sol.qg_mvar))

    def solve_threads(benchmark, case, threads):
        """Times one thread count and returns the model, solved. A model is
        kept only once its solve and grading passed (`held_model`, set by the
        caller): after a failure the next thread count loads its own."""
        _record(benchmark, adapter, case, "solve")
        benchmark.extra_info.update({"threads": threads, "mode": adapter.mode})
        _skip_too_slow(adapter, case)
        model = held_model.pop(case, None)
        if model is None:
            held_model.clear()                    # before the load: never two models at once
            model = adapter.load(case)
        if problem != "batch":
            _time_warm(benchmark, lambda: adapter.solve(model, threads))
            return model
        sweep, inputs = scenarios(case), []

        def solve_new_sweep() -> None:
            start = benchmark._timer()  # noqa: SLF001
            adapter.set_inputs(model, sweep)
            inputs.append(benchmark._timer() - start)  # noqa: SLF001
            adapter.solve(model, threads)

        _time_warm(benchmark, solve_new_sweep)
        benchmark.extra_info["input_ms"] = statistics.median(inputs[-benchmark.stats.stats.rounds:]) * 1e3   # the rounds kept
        return model

    def test_solve_batch(benchmark, case, threads):
        model = solve_threads(benchmark, case, threads)
        sol = adapter.solution(model, case)
        benchmark.extra_info.update(evaluate_batch(case, sol.bus_ids, sol.vm, sol.va_deg))
        benchmark.extra_info.update(adapter.step_counts(model))
        held_model[case] = model

    def test_solve_dc(benchmark, case):
        _record(benchmark, adapter, case, "solve")
        _skip_too_slow(adapter, case)
        model = adapter.load(case)
        _time_warm(benchmark, lambda: adapter.solve(model))
        sol = adapter.solution(model, case)
        benchmark.extra_info.update(evaluate_dc(case, sol.bus_ids, sol.va_deg, sol.branch_rows, sol.pf_mw))

    def test_solve_dcn1(benchmark, case, threads):
        model = solve_threads(benchmark, case, threads)
        sol = adapter.solution(model, case)
        benchmark.extra_info.update(evaluate_dc(case, sol.bus_ids, sol.va_deg, sol.branch_rows, sol.pf_mw))
        benchmark.extra_info["scenarios"] = len(sol.pf_mw)
        held_model[case] = model

    def test_export(benchmark, case, tmp_path):
        _record(benchmark, adapter, case, "export")
        _skip_too_slow(adapter, case)
        model = adapter.load(case)
        out = tmp_path / "export"

        def empty():
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir()

        _time_warm(benchmark, lambda: adapter.export(model, out), setup=empty)
        written = [p for p in out.rglob("*") if p.is_file()]
        assert written, f"{tool} wrote nothing"
        benchmark.extra_info.update({"files_written": len(written), "bytes_written": sum(p.stat().st_size for p in written)})

    def test_validate(benchmark, case):
        _record(benchmark, adapter, case, "validate")
        _skip_too_slow(adapter, case)
        t0 = time.perf_counter()
        adapter.validate(case)                    # warm-up
        rounds = 1 if time.perf_counter() - t0 > SLOW_VALIDATE_SECONDS else VALIDATE_ROUNDS
        report = benchmark.pedantic(adapter.validate, args=(case,), rounds=rounds, iterations=1)
        benchmark.extra_info.update(report)
        benchmark.extra_info.update(memory.measure(tool, case, "validate"))

    namespace["test_import"] = test_import
    if problem == "cim":
        namespace["test_export"] = test_export
        if adapter.validates:
            namespace["test_validate"] = test_validate
    else:
        namespace["test_solve"] = {"batch": test_solve_batch, "n1": test_solve_batch, "dc": test_solve_dc,
                                   "dcn1": test_solve_dcn1}.get(problem, test_solve)
