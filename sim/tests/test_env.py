import json
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rubiksnake.env import RubikSnakeEnv
from rubiksnake.kinematics import straight, valid_move_mask, valid_moves
from rubiksnake.search import astar
from rubiksnake.shapes import NAMED, is_flat_in_layer, named, random_flat_shape
from rubiksnake.sweep import is_twist_free

VECTORS = json.loads((Path(__file__).parents[2] / "test" / "vectors.json").read_text())
SWEEP_CONFIGS = [v for v in VECTORS["configs"] if "freeMoves" in v]


def test_mask_matches_valid_moves():
    for v in VECTORS["configs"]:
        if "validMoves" in v:
            mask = valid_move_mask(v["angles"])
            moves = [(a // 2, 1 - 2 * (a % 2)) for a in np.flatnonzero(mask)]
            assert moves == valid_moves(v["angles"])


@pytest.mark.parametrize("v", SWEEP_CONFIGS, ids=lambda v: "".join(map(str, v["angles"])))
def test_sweep_port_matches_js(v):
    free = [[j, d] for j, d in v["validMoves"] if is_twist_free(v["angles"], j, d)]
    assert free == v["freeMoves"]


def test_mujoco_agrees_with_exact_sweep():
    from rubiksnake.executor import MujocoExecutor
    ex = MujocoExecutor()
    agree = total = 0
    for v in SWEEP_CONFIGS:
        if len(v["angles"]) != 23:
            continue
        free = {tuple(m) for m in v["freeMoves"]}
        for j, d in v["validMoves"]:
            agree += ex.execute(v["angles"], j, d).done == ((j, d) in free)
            total += 1
    assert agree / total > 0.95, f"{agree}/{total}"


def test_every_stick_move_completes_in_mujoco():
    from rubiksnake.executor import MujocoExecutor
    ex = MujocoExecutor()
    for j in range(23):
        for d in (1, -1):
            r = ex.execute(straight(), j, d)
            assert r.done and 0.3 < r.sim_time < 0.8


@pytest.mark.parametrize("executor", ["none", "kinematic", "mujoco"])
def test_env_checker(executor):
    check_env(RubikSnakeEnv(executor=executor, target_depth=2), skip_render_check=True)


def test_reversed_reading_counts_as_success():
    target = named("wolf")
    env = RubikSnakeEnv(executor="none", targets=[target])
    env.reset(seed=0, options={"start": target[::-1]})
    assert env.is_success() and env.distance() == 0


def test_astar_solution_reaches_target():
    env = RubikSnakeEnv(executor="kinematic", target_depth=5)
    env.reset(seed=3)
    moves = astar(env.angles, env.target, env.executor)
    assert moves is not None and len(moves) <= 5
    for joint, direction in moves:
        _, _, term, _, info = env.step(2 * joint + (0 if direction == 1 else 1))
        assert not info["blocked"]
    assert term


def test_named_shapes_and_flat_layers():
    assert is_flat_in_layer(straight())
    assert is_flat_in_layer(named("wolf"))
    assert not is_flat_in_layer(named("ball"))
    assert not is_flat_in_layer(named("snowflake"))  # flat in a diagonal plane only
    assert is_flat_in_layer(random_flat_shape(np.random.default_rng(0)))
    assert set(NAMED) == {"wolf", "cat", "snowflake", "cobra", "ball"}


def test_flat_walk_targets_are_flat_and_reachable_by_construction():
    from rubiksnake.executor import KinematicExecutor
    from rubiksnake.shapes import flat_walk
    ex = KinematicExecutor()
    for seed in range(5):
        target = flat_walk(np.random.default_rng(seed), 6, executor=ex)
        assert is_flat_in_layer(target) and set(target.tolist()) <= {0, 2}
        # two neighbouring half turns between straight joints never come out of the walk
        s = "".join(map(str, target.tolist()))
        assert "0220" not in s


def test_neighbouring_half_turns_are_blocked_with_sharp_edges():
    # ...,0,2,1,0 -> ...,0,2,2,0: the last quarter turn is blocked on the way in the
    # exact check and in MuJoCo. This is why the Wolf and the Cat cannot be reached.
    from rubiksnake.executor import MujocoExecutor
    s = straight()
    s[10], s[11] = 2, 1
    assert valid_move_mask(s)[2 * 11]
    assert not is_twist_free(s, 11, 1)
    assert not MujocoExecutor().execute(s, 11, 1).done
    # with 0.15 cells of clearance the twist goes through
    assert is_twist_free(s, 11, 1, tolerance=0.15)


def test_inset_wedge_moves_every_face_inward():
    from rubiksnake.mjcf import inset_wedge
    v = inset_wedge(0.01)
    assert np.allclose(np.abs(v[:, 0]), 0.49)
    assert np.isclose(v[:, 1].min(), -0.49) and np.isclose(v[:, 2].min(), -0.49)
    assert np.isclose((v[:, 1] + v[:, 2]).max(), -0.01 * np.sqrt(2))


def test_revisit_flags_and_penalty():
    env = RubikSnakeEnv(executor="none", target_depth=6, revisit=True)
    obs, _ = env.reset(seed=1)
    assert not obs["revisit"].any()
    a = int(np.flatnonzero(env.action_masks())[0])
    obs, _, _, _, info = env.step(a)
    assert not info["revisit"]
    # turning back leads to the start shape, which was visited
    back = a ^ 1
    assert obs["revisit"][back] and obs["revisit"].sum() == 1
    _, r, _, _, info = env.step(back)
    assert info["revisit"]
    # same transitions without the flag: the only difference is the revisit penalty
    env2 = RubikSnakeEnv(executor="none", target_depth=6)
    env2.reset(seed=1)
    env2.step(a)
    _, r2, _, _, _ = env2.step(back)
    assert np.isclose(r - r2, -0.05)


def test_history_observation():
    env = RubikSnakeEnv(executor="none", target_depth=6, history=3, history_tokens=4)
    obs, _ = env.reset(seed=1)
    assert not obs["history"].any() and (obs["hist_moves"][:, 0] == -1).all()
    a = int(np.flatnonzero(env.action_masks())[0])
    env.step(a)
    obs, *_ = env.step(a ^ 1)
    j, d = a // 2, 1 - 2 * (a % 2)
    # most recent first: turned back (age 0), then the first move (age 1); nothing blocked
    assert obs["history"][j, 0] == -d and obs["history"][j, 1] == d and np.abs(obs["history"]).sum() == 2
    assert obs["hist_moves"][:2].tolist() == [[j, -d, 0], [j, d, 0]] and obs["hist_moves"][2, 0] == -1


def test_blocked_memory_keeps_flags_per_shape():
    from rubiksnake.shapes import named
    ball = named("ball")
    for keep in (False, True):
        env = RubikSnakeEnv(executor="kinematic", blocked_memory=keep, targets=[straight()])
        obs, _ = env.reset(seed=0, options={"start": ball})
        # try every move of the Ball until one is blocked, then one that completes and back
        mask = env.action_masks().copy()
        blocked = done = None
        for a in np.flatnonzero(mask):
            _, _, _, _, info = env.step(int(a))
            if info["blocked"]:
                blocked = int(a)
            else:
                done = int(a)
                break
        assert blocked is not None and done is not None
        obs, *_ = env.step(done ^ 1)
        assert np.array_equal(env.angles, ball)
        assert bool(obs["blocked"][blocked]) == keep
