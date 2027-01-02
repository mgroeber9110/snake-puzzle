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


def test_echo_map_sees_the_wall_and_the_gap():
    env = CrawlEnv(sense="all", nav="map", scan=True, gap=(0.3, 0.3), gap_distance=(0.45, 0.45), arena=1.3)
    marked = 0
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        for _ in range(4):
            obs, *_ = env.step(int(np.flatnonzero(env.action_masks())[seed]))
        gx, wy, width = env.wall
        e = env.echoes
        x, y = e.cx[e.walls()], e.cy[e.walls()]
        wall = (np.abs(y - wy) < 0.08) & (np.abs(x - gx) > width / 2 - 0.05)
        assert (wall | (np.maximum(np.abs(x), np.abs(y)) > 1.2)).all()      # nothing marked in the gap or in the open
        marked += int(wall.sum())
    assert marked >= 3


def test_planner_goes_around_what_it_has_seen():
    from rubiksnake.echo_map import EchoMap
    e = EchoMap(1.3)
    assert e.carrot((0, 0), (0, 0.8)) == (0, 0.8)           # nothing seen: straight on
    e.hit[(np.abs(e.cy - 0.4) < 0.03) & (e.cx < 0.3)] = 5
    x, y = e.carrot((0, 0), (0, 0.8))
    assert x > 0.1 and y < 0.4


def test_goal_only_reward_leads_through_the_gap():
    env = CrawlEnv(sense="none", nav="goal", gap=(0.3, 0.3), arena=1.3)
    env.reset(seed=2)
    assert env.shown_goal(env.com()) == env.waypoints[-1] and len(env.waypoints) == 1
    gx, wy, _ = env.wall
    c, g = env.com(), env.waypoints[-1]
    assert env.way_left() == pytest.approx(np.hypot(c[0] - gx, c[1] - wy) + np.hypot(g[0] - gx, g[1] - wy))


def test_look_ahead_shows_a_nearer_point():
    env = CrawlEnv(goal_dist=(0.9, 0.9), arena=1.3, look_ahead=0.45)
    env.reset(seed=0)
    c, g = env.com(), env.shown_goal(env.com())
    assert np.hypot(g[0] - c[0], g[1] - c[1]) == pytest.approx(0.45)
    assert env.goal_distance() == pytest.approx(0.9)
