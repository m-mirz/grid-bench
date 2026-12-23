"""The benchmark template's own rules: how many calls a record costs, which
of them it holds, and when a model is reused. A stub stands in for the tool."""
from types import SimpleNamespace

import pytest

from adapters.batch_adapter import case_thread_counts
from benchmarks import benchmark_template as template
from cases.registry import CASES


def test_the_calibration_solve_is_the_first_round(benchmark):
    calls = []
    template._time_warm(benchmark, lambda: calls.append("solve"), setup=lambda: calls.append("setup"))
    stats = benchmark.stats.stats
    assert stats.rounds == template.MAX_ROUNDS == len(stats.data)
    assert calls == ["setup", "solve"] * (template.MAX_ROUNDS + 1)   # one untimed warm-up


def test_a_slow_solve_is_timed_once(benchmark, monkeypatch):
    monkeypatch.setattr(template, "SLOW_SOLVE_SECONDS", -1.0)
    calls = []
    template._time_warm(benchmark, lambda: calls.append(1))
    assert benchmark.stats.stats.rounds == 1 and len(calls) == 2


def test_a_warm_up_that_compiled_is_not_a_slow_solve(benchmark, monkeypatch):
    """The first call slow, the second still settling, the rest fast: neither
    of the first two is a round, and the rounds are a fast solve's."""
    clock, seconds = SimpleNamespace(now=0.0), iter([90.0, 0.385])
    monkeypatch.setattr(template.time, "perf_counter", lambda: clock.now)
    monkeypatch.setattr(benchmark, "_timer", lambda: clock.now)
    template._time_warm(benchmark, lambda: setattr(clock, "now", clock.now + next(seconds, 0.125)))
    assert benchmark.stats.stats.data == [0.125] * 16   # TARGET_SECONDS of them


def test_rounds_are_timed_by_the_tools_own_clock(benchmark, monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(benchmark, "_timer", lambda: clock.now)
    template._time_warm(benchmark, lambda: setattr(clock, "now", clock.now + 7.0))
    assert set(benchmark.stats.stats.data) == {7.0}


class Stub:
    name, mode, clock, too_slow = "stub", "native", None, {}

    def __init__(self):
        self.loads, self.fail = [], False

    def load(self, case):
        self.loads.append(case)
        return {}

    def solve(self, model, threads):
        if self.fail:
            raise RuntimeError("no convergence")

    def set_inputs(self, model, sweep):
        pass

    def solution(self, model, case):
        return SimpleNamespace(bus_ids=[], vm=None, va_deg=None)

    def step_counts(self, model):
        return {}


def test_a_batch_round_gives_the_tool_its_sweep_first(benchmark, monkeypatch):
    """Every round, the warm-up's too, sets the sweep's values before it
    solves; the record holds both, and the input's share of it."""
    clock, stub, calls = SimpleNamespace(now=0.0), Stub(), []

    def step(name, seconds):
        calls.append(name)
        clock.now += seconds

    stub.clock = lambda: clock.now
    stub.set_inputs = lambda model, sweep: step("input", 1.0)
    stub.solve = lambda model, threads: step("solve", 3.0)
    monkeypatch.setattr(template, "get", lambda tool, problem: stub)
    monkeypatch.setattr(template, "scenarios", lambda case: {})
    monkeypatch.setattr(template, "evaluate_batch", lambda *a: {})
    tests = {"create_benchmarks": template.create_benchmarks}
    exec("create_benchmarks('stub', 'batch')", tests)
    tests["test_solve"](benchmark, "case14#sweep", 1)
    assert calls == ["input", "solve"] * (template.MAX_ROUNDS + 1)
    assert set(benchmark.stats.stats.data) == {4.0}
    assert benchmark.extra_info["input_ms"] == 1e3


def test_thread_counts_share_a_model_but_not_after_a_failure(monkeypatch):
    stub = Stub()
    monkeypatch.setattr(template, "get", lambda tool, problem: stub)
    monkeypatch.setattr(template, "scenarios", lambda case: {})   # CI runs the tests before any case is prepared
    monkeypatch.setattr(template, "evaluate_batch", lambda *a: {})
    monkeypatch.setattr(template, "_time_warm", lambda benchmark, call: call())
    tests = {"create_benchmarks": template.create_benchmarks}
    exec("create_benchmarks('stub', 'batch')", tests)   # it writes its tests into its caller's globals

    def solve(case, threads):
        stats = SimpleNamespace(stats=SimpleNamespace(rounds=1))
        tests["test_solve"](SimpleNamespace(extra_info={}, stats=stats, _timer=lambda: 0.0), case, threads)

    solve("case14#sweep", 1)
    solve("case14#sweep", 2)
    assert stub.loads == ["case14#sweep"]
    solve("case33bw#sweep", 1)
    solve("case14#sweep", 1)   # only the last case's model is held
    assert stub.loads == ["case14#sweep", "case33bw#sweep", "case14#sweep"]
    stub.fail = True
    with pytest.raises(RuntimeError):
        solve("case14#sweep", 2)
    stub.fail = False
    solve("case14#sweep", 4)
    assert len(stub.loads) == 4


def test_thread_counts_of_large_batches():
    counts = (1, 2, 4, 8)
    assert case_thread_counts("case14#sweep", counts) == counts
    assert case_thread_counts("case9241pegase#sweep-1k", counts) == (1, 8)
    assert case_thread_counts("case9241pegase#n1-full", counts) == (1, 8)
    tens = [c for c, k in CASES.items() if k.get("scenarios") == 10_000]
    assert len(tens) == 4 and all(case_thread_counts(c, counts) == (8,) for c in tens)
    assert case_thread_counts(tens[0], (1,)) == (1,)   # a tool without a thread count still runs them
