import pytest

from qloop.rule import recommend


def test_small_latency_can_block():
    assert recommend(0.2, 3.3).mode == "block"


def test_serial_queue_with_long_latency_is_skipped():
    r = recommend(10.0, 3.3, queue="serial")
    assert r.mode == "skip" and r.lookahead == 0


def test_parallel_queue_needs_lookahead_of_l_over_t():
    r = recommend(10.0, 3.3, queue="parallel")
    assert r.mode == "async_lookahead" and r.lookahead == 4        # ceil(10 / 3.3)


def test_latency_below_one_task_runs_async_without_lookahead():
    for q in ("parallel", "serial"):
        r = recommend(2.0, 3.3, queue=q)
        assert r.mode == "async" and r.lookahead == 0


def test_block_fraction_is_adjustable():
    assert recommend(1.0, 3.3).mode == "async"
    assert recommend(1.0, 3.3, block_fraction=0.4).mode == "block"


def test_bad_arguments():
    with pytest.raises(ValueError):
        recommend(-1, 3.3)
    with pytest.raises(ValueError):
        recommend(1, 0)
    with pytest.raises(ValueError):
        recommend(1, 3.3, queue="fifo")
