import numpy as np
import pytest

from qloop.classical import anneal, exact_enumeration, sa_surrogate_rerank, sa_true, true_ratio
from qloop.exact import solve
from qloop.qaoa import make_instance, make_makespan_instance
from qloop.replay import draw_latencies, fit_lognormal


# ---- simulated annealing and exact enumeration --------------------------------------------------------------------------------
def test_anneal_uses_exactly_the_budget_and_stays_in_range():
    inst = make_makespan_instance(8, seed=3)
    visited = anneal(inst.T, 8, 100, np.random.default_rng(0))
    assert len(visited) == 100 and all(0 <= v < 2 ** 8 for v in visited)
    with pytest.raises(ValueError):
        anneal(inst.T, 8, 9, np.random.default_rng(0))


def test_exact_enumeration_is_optimal_and_annealing_is_close():
    inst = make_makespan_instance(8, seed=3)
    assert true_ratio(inst, exact_enumeration(inst)) == 1.0
    for fn in (sa_true, sa_surrogate_rerank):
        r = true_ratio(inst, fn(inst, budget=200, seed=1))
        assert 1.0 <= r < 1.2


# ---- exact MIP ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,seed", [(8, 1), (10, 2)])
def test_exact_solver_matches_enumeration(n, seed):
    inst = make_instance(n, seed)
    res = solve(inst, time_limit_s=30)
    assert res.optimal and res.energy == pytest.approx(inst.e_min, abs=1e-6)
    z = 1 - 2 * np.array([(res.bitmask >> q) & 1 for q in range(n)])
    assert float(z @ inst.J @ z) == pytest.approx(res.energy)


def test_exact_solver_refuses_makespan_instances():
    with pytest.raises(ValueError):
        solve(make_makespan_instance(6, seed=1))


# ---- latency replay -------------------------------------------------------------------------------------------------------------
def test_fit_lognormal_and_draws():
    x = np.exp(np.random.default_rng(0).normal(2.0, 0.3, 400))
    mu, sigma = fit_lognormal(x)
    assert mu == pytest.approx(2.0, abs=0.05) and sigma == pytest.approx(0.3, abs=0.05)
    rng = np.random.default_rng(1)
    assert set(draw_latencies([1.0, 2.0, 3.0], 50, "empirical", rng)) <= {1.0, 2.0, 3.0}
    assert (draw_latencies([1.0, 2.0, 3.0], 5, "constant", rng) == 2.0).all()
    assert (draw_latencies(x, 20, "lognormal", rng) > 0).all()
    with pytest.raises(ValueError):
        fit_lognormal([1.0])
    with pytest.raises(ValueError):
        draw_latencies([1.0, 2.0], 3, "nope", rng)


def test_stream_with_constant_sequence_equals_scalar_latency():
    pytest.importorskip("pybullet")
    from qloop.loopsim import stream_total_time
    insts = [make_makespan_instance(6, seed=40 + k) for k in range(3)]
    pts, xs = [i.pts for i in insts], [0b010101, 0b001011, 0b110010]
    scalar = stream_total_time(pts, xs, 1.0, 1, "async", 50)
    assert stream_total_time(pts, xs, [1.0, 1.0, 1.0], 1, "async", 50) == pytest.approx(scalar)
    assert stream_total_time(pts, xs, [0.0, 0.0, 0.0], 1, "async", 50) <= scalar + 1e-9


def test_replay_returns_a_ratio_per_source_and_a_slower_service_is_no_better():
    pytest.importorskip("pybullet")
    from qloop.replay import replay
    insts = [make_makespan_instance(6, seed=40 + k) for k in range(3)]
    pts, xs = [i.pts for i in insts], [0b010101, 0b001011, 0b110010]
    fast = replay(pts, xs, [0.1, 0.2, 0.15], lookahead=1, mode="sync", draws=3, seed=0)
    slow = replay(pts, xs, [6.0, 8.0, 7.0], lookahead=1, mode="sync", draws=3, seed=0)
    assert set(fast) == {"greedy_total", "constant", "empirical", "lognormal"}
    assert len(fast["constant"]["ratios"]) == 1 and len(fast["empirical"]["ratios"]) == 3
    assert slow["empirical"]["median_ratio"] > fast["empirical"]["median_ratio"]
