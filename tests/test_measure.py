import pytest

from qloop import AerIdealBackend, LatencyInjector, RunResult
from qloop.circuits import bell
from qloop.ibm_backend import BudgetExceeded
from qloop.measure import advise, main, measure, round_trip, summarize


class _Fixed:
    """Backend that reports a client-side wall time, like the live IBM backend."""
    name = "fixed"

    def __init__(self, times):
        self.times, self.i = list(times), 0

    def run(self, circuit, shots=128, seed=None):
        t = self.times[self.i]
        self.i += 1
        return RunResult({"00": shots}, shots, self.name, {"wall_s": t, "queue_s": t - 1.0, "exec_s": 1.0})


def test_round_trip_prefers_wall_then_total_then_measured():
    assert round_trip({"wall_s": 9.0, "total": 2.0}, 0.1) == 9.0
    assert round_trip({"total": 2.0}, 0.1) == 2.0
    assert round_trip({}, 0.1) == 0.1


def test_measure_and_summarize_a_known_set_of_latencies():
    samples = measure(_Fixed([4.0, 6.0, 8.0, 10.0, 12.0]), bell(), repeats=5)
    assert [s["latency_s"] for s in samples] == [4.0, 6.0, 8.0, 10.0, 12.0]
    assert samples[0]["queue_s"] == 3.0 and samples[0]["exec_s"] == 1.0
    st = summarize(samples)
    assert st["n"] == 5 and st["median"] == 8.0 and st["min"] == 4.0 and st["max"] == 12.0
    assert st["p10"] < st["median"] < st["p90"]


def test_measure_sees_a_modelled_latency():
    backend = LatencyInjector(AerIdealBackend(), latency_s=3.0)
    samples = measure(backend, bell(), repeats=2)
    assert all(3.0 <= s["latency_s"] < 4.0 for s in samples)


def test_measure_returns_what_it_has_when_the_budget_runs_out():
    class _Budget(_Fixed):
        def run(self, circuit, shots=128, seed=None):
            if self.i == 2:
                raise BudgetExceeded("budget")
            return super().run(circuit, shots, seed)

    assert len(measure(_Budget([1.0, 2.0, 3.0]), bell(), repeats=5)) == 2


def test_summarize_needs_samples():
    with pytest.raises(ValueError):
        summarize([])


def test_advise_uses_the_requested_quantile():
    samples = [dict(latency_s=x) for x in (0.1, 0.2, 0.3, 9.0, 12.0)]
    assert advise(samples, task_s=3.0, quantile=0.5).mode == "block"                    # median 0.3 s, 10% of T
    assert advise(samples, task_s=3.0, quantile=1.0, queue="serial").mode == "skip"     # 12 s against a serial queue
    with pytest.raises(ValueError):
        advise(samples, 3.0, quantile=1.5)


def test_command_line_offline(capsys, tmp_path):
    out = tmp_path / "samples.csv"
    samples = main(["--simulate", "8.0", "--jobs", "2", "--waypoints", "6", "--task-s", "3.3", "--csv", str(out)])
    text = capsys.readouterr().out
    assert len(samples) == 2 and "recommendation: async_lookahead (lookahead 3)" in text
    assert out.read_text().splitlines()[0].startswith("call,backend,latency_s")
