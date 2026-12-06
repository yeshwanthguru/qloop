import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("pybullet")

from qloop.qaoa import make_makespan_instance
from qloop.viz import record_episode, save_frames, save_gif, snapshot_indices


@pytest.fixture(scope="module")
def episode():
    inst = make_makespan_instance(6, seed=1)
    return record_episode(inst.pts, 0b101010, latency_s=0.4, mode="async")


def test_episode_records_every_tick_and_the_switch(episode):
    assert episode.ticks and episode.plan_used
    t_switch = episode.t_switch
    assert t_switch is not None and 0.3 < t_switch < 0.6
    assert episode.ticks[-1][0] == pytest.approx(episode.makespan)
    assert not episode.ticks[-1][2].any()          # every waypoint visited


def test_without_a_plan_there_is_no_switch():
    inst = make_makespan_instance(6, seed=1)
    ep = record_episode(inst.pts, None, latency_s=0.0, mode="none")
    assert ep.t_switch is None and not ep.plan_used


def test_snapshot_indices_are_ordered_and_in_range(episode):
    idx = snapshot_indices(episode)
    assert len(idx) == 5 and idx == sorted(idx) and 0 <= idx[0] and idx[-1] == len(episode.ticks) - 1


def test_gif_and_frames_are_written(episode, tmp_path):
    gif, png = tmp_path / "ep.gif", tmp_path / "frames.png"
    save_gif(episode, gif, every=10)
    save_frames(episode, png, dpi=60)
    assert gif.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_blocking_episode_records_the_wait_and_the_gif_shows_it(tmp_path):
    from PIL import Image
    inst = make_makespan_instance(6, seed=1)
    ep = record_episode(inst.pts, 0b101010, latency_s=0.6, mode="sync")
    assert ep.stall == pytest.approx(0.6, abs=0.03) and ep.ticks[0][0] >= ep.stall
    gif = tmp_path / "blocking.gif"
    save_gif(ep, gif, every=10)
    with Image.open(gif) as im:
        assert im.n_frames >= round(0.6 * 10) + 2                     # idle frames plus the moving ones
