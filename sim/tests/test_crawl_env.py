import numpy as np
import pytest

pytest.importorskip("gymnasium")
from rubiksnake.crawl_env import TOF_WEDGES, CrawlEnv  # noqa: E402


def test_gap_and_sensors():
    env = CrawlEnv(sense="all", gap=(0.3, 0.3), arena=1.3)
    obs, _ = env.reset(seed=3)
    assert env.observation_space.contains(obs)
    gx, wy, width = env.wall
    m, d = env.snake.model, env.snake.data
    left, right = (d.geom(f"box_gap{i}").xpos[0] for i in (0, 1))
    assert (right - 1.2) - (left + 1.2) == pytest.approx(width)
    assert not any(m.geom(g).name.startswith("box") for c in d.contact[: d.ncon] for g in (c.geom1, c.geom2))
    assert [w for w, _, _ in env.read_tof()] == TOF_WEDGES


def test_distance_sensors_read_the_wall():
    env = CrawlEnv(sense="all", gap=(0.3, 0.3), arena=1.3)
    read = 0
    for seed in range(8):
        env.reset(seed=seed)
        gx, wy, _ = env.wall
        env._set_walls(gx, wy, 0.0)            # close the gap
        for w, r, n in env.read_tof():
            if r is not None and n[1] > 0.3 and abs(n[2]) < 0.05:      # level beam toward the wall
                want = (wy - 0.025 - env.snake.data.xpos[env.snake.wedge_body[w]][1]) / n[1]
                assert r < want + 0.05         # never beyond the wall (shorter: the snake is in the way)
                read += abs(r - want) < 0.05
    assert read >= 3


def test_waypoints_and_modes():
    for sense in ("none", "load", "all"):
        env = CrawlEnv(sense=sense, gap=(0.4, 0.4), arena=1.3)
        obs, _ = env.reset(seed=1)
        obs, *_ = env.step(int(np.flatnonzero(env.action_masks())[0]))
        assert (np.abs(obs["sense"][:, :2]).max() > 0) == (sense != "none")
        assert (np.abs(obs["sense"][:, 2:]).max() > 0) == (sense == "all")
    env.waypoints = env.waypoints[1:]
    assert not env.waypoint_reached()      # still in front of the wall
