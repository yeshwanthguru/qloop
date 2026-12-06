import pytest

from qloop.model import block_threshold, fit_alpha, full_gain_latency, stream_ratio


def test_no_latency_gives_the_full_gain_in_both_modes():
    for mode in ("sync", "async"):
        assert stream_ratio(0.0, 3.0, 1, 8, mode, False, alpha=0.1) == pytest.approx(0.9)


def test_single_blocking_call_costs_one_minus_alpha_plus_l_over_t():
    assert stream_ratio(1.5, 3.0, 0, 1, "sync", False, alpha=0.1) == pytest.approx(0.9 + 0.5)


def test_async_is_never_worse_than_greedy_and_blocking_can_be():
    for L in (0.5, 3.0, 12.0, 60.0):
        assert stream_ratio(L, 3.0, 2, 8, "async", False, alpha=0.1) <= 1.0 + 1e-12
    assert stream_ratio(12.0, 3.0, 2, 8, "sync", False, alpha=0.1) > 1.0


def test_lookahead_hides_latency_up_to_d_times_t():
    T, alpha = 3.0, 0.1
    L = full_gain_latency(T, 3, alpha)                 # 3 * 0.9 * 3 = 8.1 s
    steady = stream_ratio(L, T, 3, 40, "async", False, alpha)
    assert steady < 0.93                                # close to the full-gain 0.90, apart from the warm-up batches
    assert stream_ratio(5 * T, T, 3, 40, "async", False, alpha) > 0.99     # beyond (D + 1) T the gain is gone


def test_serial_queue_with_latency_above_one_batch_loses_the_gain():
    assert stream_ratio(1.5 * 3.0, 3.0, 3, 40, "async", True, alpha=0.1) > stream_ratio(1.5 * 3.0, 3.0, 3, 40, "async", False, alpha=0.1)
    assert stream_ratio(2 * 3.0, 3.0, 3, 40, "async", True, alpha=0.1) > 0.99


def test_per_request_latencies_are_accepted():
    const = stream_ratio(4.0, 3.0, 2, 6, "async", False, 0.1)
    assert stream_ratio([4.0] * 6, 3.0, 2, 6, "async", False, 0.1) == pytest.approx(const)
    assert stream_ratio([0.0] * 6, 3.0, 2, 6, "async", False, 0.1) < const


def test_fit_alpha_recovers_the_alpha_that_made_the_data():
    rows = [(L, 3.0, D, stream_ratio(L, 3.0, D, 8, "async", False, 0.07)) for L in (1, 3, 6, 9) for D in (1, 2, 3)]
    assert fit_alpha(rows, 8) == pytest.approx(0.07, abs=0.002)


def test_block_threshold():
    assert block_threshold(0.07) == pytest.approx(0.17)


def test_bad_input():
    with pytest.raises(ValueError):
        stream_ratio(1.0, 3.0, 1, 8, "other")
    with pytest.raises(ValueError):
        stream_ratio(1.0, 0.0, 1, 8)
