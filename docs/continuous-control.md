# Draft: Continuous low-level control for the Rubik's Snake robot

Status: draft for discussion · 2026-12-04

The question behind this draft: should the network learn continuous motions (small fractional twists) instead of
choosing discrete quarter turns and masking out impossible ones?

**Short answer: not as a replacement, but as a second layer underneath.** The discrete network (stage 5,
`deadend`) stays the planner: it picks which joint turns next. A new low-level controller carries out that move
in small angle steps in a physics simulation that is closer to a real robot (gravity, ground, weaker motors).
A measurement in section 5 shows that letting two joints turn at the same time almost never opens a path that
single moves cannot, so the planner keeps its single moves.

## 1. Why not replace the discrete network

The training environment draft (`docs/training-environment.md`, decided 2026-11-15) already rejected fully
continuous control. The reasons still hold, and the results since then add to them:

| | Discrete moves + mask (today) | End-to-end continuous control |
|---|---|---|
| Action space | 46 moves | 23 joint targets per control step (`Box(-1, 1, (23,))`), at 20-50 Hz |
| Horizon | 18-30 moves to Cobra, Snowflake, Ball | the same moves times 20-50 control steps each, so 500-1500 steps |
| Invalid end states | masked exactly in 0.2 ms | must be learned from collision penalties |
| Collisions on the way | executed in MuJoCo, blocked = small penalty | must be learned; soft contacts let parts squeeze through (seen with soft servos in stage 1, Ball) |
| Target | discrete shape, exact check | the robot still has to end in a discrete shape, so the network has to learn to snap to quarter turns |
| What we have | trained network, 135/139 unseen shapes with the most likely move | nothing yet |

The masking itself is not the weak point: it costs almost nothing and is exact. What masking does not cover are
the things a real robot adds: motors that cannot lift every part of the snake, gravity that tips it over, and
moves that need several joints at once. Those are what the continuous layer is for.

## 2. What exists

- `sim/rubiksnake/mjcf.py`: 24 wedge bodies (exact prism meshes), hinges, a position servo per joint.
  **Gravity is off, wedge 0 is fixed in the world**, units are made up (wedge mass 0.001, torque limit 40).
- `sim/rubiksnake/executor.py`: `MujocoExecutor` ramps one joint by 90° in 0.4 s; every other joint is held by an
  extra stiff spring (`hold_stiffness 1e5`). A move is blocked if the joint has not arrived after 0.8 s or pushed
  another joint off by more than 0.05 rad. Agrees with the exact sweep on 1043/1046 moves.

So the "continuous" part already exists in a minimal form: the move is executed as a smooth ramp. What is
missing is everything that makes it a robot problem.

## 3. Physics model v2: closer to a robot

### 3.1 Changes

1. **Real units.** Assumed robot: cell edge 4 cm, 50 g per wedge (housing + servo + electronics), so 1.2 kg in all.
   These values are a guess and stay configurable (`Physics`).
2. **Gravity and ground.** A floor plane with friction (μ ≈ 0.5). Wedge 0 is no longer fixed: the snake gets a
   free joint and lies on the floor (see question Q1 for the alternative of a mounted snake).
3. **Motors like real servos.** Position servo with a stall torque, a maximum speed and no extra holding spring:
   the joints that are not moving are held only by their own servo, so they can sag under load.
   Example values: stall torque 1.5 Nm, 60°/0.15 s at no load (typical for a 20 kg·cm hobby servo).
4. **Contacts** as today (sharp edges, the `shrink` inset), plus contacts with the floor.

### 3.2 Why gravity changes the problem

A part of the snake that sticks out has to be held against gravity. Holding torque at the joint for a straight
part of `n` wedges held out horizontally (wedge centres about half a cell apart):

| Part held out | Torque at the joint |
|---|---|
| 6 wedges | 0.2 Nm |
| 12 wedges (half the snake) | 0.8 Nm |
| 23 wedges (all but one) | 2.7 Nm |

So with a 1.5 Nm servo the robot can lift half of itself, but not all of it. Lifting the long half of the
stick, which every twist in the puzzle model does freely, becomes impossible. Which moves still work then
depends on how the snake lies on the floor, which the purely kinematic mask cannot know. Moves can also fail in
a new way: the snake tips over or slides.

## 4. Low-level controller

**Task:** given a move command (one joint, or later several, each ±90°), drive all joints so that the commanded
joints arrive, all other joints end where they were (within a tolerance), and nothing collides or tips over. It
reports done or failed, as the executor does today, so the discrete network above stays unchanged.

### 4.1 Step A: scripted controller as baseline

The existing ramp, now with the new physics: target of the commanded joint ramps by 90°, all other servos hold
their angle. Measure on the shapes we already use (stick → Cobra, Snowflake, Ball paths from stage 5, random
compact shapes):

- share of moves that still work with gravity, compared to the floating snake,
- why the others fail: torque limit (stall without contact), collision, tipping, sliding.

This shows whether a learned controller is needed at all, and for which moves.

### 4.2 Step B: learned controller

Only if step A leaves many moves failing. A separate small RL problem, one episode per move:

- **Observation:** joint angles and velocities, the move command (which joints, direction, progress), the
  gravity direction in each wedge's frame (or the orientation of wedge 0), contact flags with the floor per wedge.
- **Action:** a change of the servo target per joint per control step (`Box(-1, 1, (23,))`, scaled to a few
  degrees at 50 Hz). The scripted ramp is added as the default (**residual policy**), so the network starts
  from the controller that already works and only learns the corrections.
- **Reward:** progress of the commanded joints toward their target; penalties for deviation of the other joints
  (they may move on the way, for example to shift weight or lift a part, but must be back at the end), for
  contact forces between wedges, for tipping (tilt of wedge 0) and for energy.
- **Success:** commanded joints within 0.05 rad of their target, all others within 0.05 rad of their old
  quarter turn, everything at rest, within a time limit (for example 2 s).
- **Network:** the same chain structure as the planner (`ChainPolicy`: 1D convolutions along the joints with a
  shared head per joint) fits here as well, with continuous outputs. PPO or SAC.
- **Training data:** states and moves from the planner's own trajectories (stage 5 on the targets above), so
  the controller learns exactly the moves the planner asks for.

Letting the other joints move on the way is the real gain over the scripted ramp: a lying snake can lift one
part off the floor by bending another, or move its centre of mass before a move so it does not tip.

### 4.3 Connection to the planner

- The low-level controller replaces `MujocoExecutor` behind the same interface (`execute(angles, joint,
  direction) -> TwistResult`). The planner then sees moves that fail physically as blocked, as it does today
  with collisions; its blocked memory handles them without retraining the architecture.
- The planner needs fine-tuning, since moves that were free before may now fail. Its observation should then
  include something about how the snake lies (at least which way is down, as `geometry` relative to gravity),
  because the same angles can be executable lying one way and not the other.
- Speed: a learned controller runs for each move, so a planner step costs more. The executor cache keyed on the
  angles no longer works once the pose on the floor matters. Planner fine-tuning will be slower than today
  (about 150-350k steps in 20-60 minutes); to be measured in step A.

## 5. Moves with two joints at once

### 5.1 Measurement

Do simultaneous or interleaved fractional moves open paths that one joint at a time cannot? Measured on the
dead-end states from the stage 5 curriculum (`sim/runs/deadend/bank.json`, 565 states where the network looped
near the target). Candidates: every pair of quarter-turn moves on two different joints whose end state is valid
but which cannot be done one after the other in either order.

| Check | States | Pairs blocked in both orders | Possible with both joints moving | Of those, toward the target |
|---|---|---|---|---|
| MuJoCo, both servos ramp at the same time (all pairs) | 130 | 36,667 | 353 (1.0 %) | 3 states |
| Exact geometry, same rate (all pairs) | 8 | 2,003 | 2 (0.1 %) | 0 |
| Exact geometry, 7 paths: same rate, or one joint to 25/50/75 %, the other all the way, then the rest (pairs with at least one joint that still differs from the target) | 81 | 4,224 | 8 (0.2 %) | 0 |

`sim/train/two_joint_moves.py` reproduces the last row (exact two-joint sweep, the same SAT test as
`sweep.py`, samples so that no vertex moves more than 0.05).

Findings:

- **In rigid geometry two joints at once almost never help.** 0.1-0.2 % of the pairs that are blocked one
  after the other get through when both move together, and none of them brings a dead-end state closer to its
  target.
- MuJoCo finds about ten times as many. The difference is softness: with two joints released, the parts can
  give way a little more than the 0.05 rad the executor allows for single moves. With weaker real servos this
  effect grows; it is the same kind of squeezing as the Ball in stage 1.
- So the stage 5 dead ends are not caused by missing simultaneous moves. They are a planning problem (the
  network does not find the detour), which the dead-end curriculum already addresses.

### 5.2 Consequence

- The planner keeps single quarter-turn moves. Two-joint moves are not added to its action space; that would
  more than square the number of actions for almost no new reachable shapes.
- Simultaneous motion still matters below the planner, for two other reasons: speed (several joints of
  consecutive moves can overlap in time when their paths are free), and balance under gravity (moving another
  joint a little during a move to keep the centre of mass over the floor). Both are jobs for the low-level
  controller in section 4, with the planner's move sequence fixed.
- Turning this around: a learned low-level controller that is allowed to move several joints has to be kept
  from squeezing through. Its reward penalises contact forces between wedges, and its results are checked
  against the exact sweep, as the MuJoCo executor is today.

## 6. Proposed order

| Step | Result | Acceptance |
|---|---|---|
| 1 | Physics v2 (`Physics` options: gravity, floor, free base, real units, servo speed/torque, no holding spring); old behaviour stays the default | existing tests green; with the old settings 1043/1046 agreement as before |
| 2 | Scripted ramp on physics v2 (step A) | report: share of planner moves that still work, failure causes, time per move |
| 3 | Learned low-level controller (step B), only if step 2 shows many failures | success rate per move clearly above the scripted ramp on held-out moves |
| 4 | Planner on the new executor | stage-5 targets (Cobra, Snowflake, Ball, compact shapes) reached lying on the floor |
| 5 | Browser: replay with physics (recorded joint trajectories in `snake5`/`snake-xr`) | the robot motion is visible, not only the quarter turns |
| 6 | Overlapping consecutive moves in the low-level controller (optional) | same shapes, shorter total time, no move that the exact sweep blocks |

## 7. Open questions

- **Q1: How does the robot lie?** (a) free on the floor (realistic, can tip and slide; recommended),
  (b) wedge 0 mounted on a stand, gravity on (simpler, no tipping, but the whole snake hangs from one joint, so
  2.7 Nm and more are needed), (c) keep gravity off and only make the servos weaker and slower.
- **Q2: Robot size and servos.** Use the example values from 3.1 (4 cm cells, 50 g per wedge, 1.5 Nm servos), or
  is there a target hardware to model?
- **Q3: Learned controller right away, or scripted first?** Recommended: scripted first (step 2), because it
  measures which moves need learning at all and gives the baseline to beat.
- **Q4: Edges.** With sharp edges `0,2,2,0` stays unreachable (Wolf, Cat). A real robot might have rounded edges
  or play; that is a separate decision and not needed for this draft.
