# Draft: Continuous low-level control for the Rubik's Snake robot

Status: draft for discussion · updated 2026-12-06

Decided so far: the robot lies free on the floor (Q1, 2026-12-05). Steps 1, 2, 4 and 5 are done (sections 3.3, 4.1, 4.4 and 4.5); step 3, a learned controller, is not needed for 1.5 N m servos.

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
   free joint and lies on the floor (decided, Q1).
3. **Motors like real servos.** Position servo with a stall torque, a maximum speed and no extra holding spring:
   the joints that are not moving are held only by their own servo, so they can sag under load.
   Example values: stall torque 1.5 Nm, 60°/0.15 s at no load (typical for a 20 kg·cm hobby servo).
   In the model: position servo with kp 30 N m/rad, kv 1 N m s/rad, armature 5·10⁻⁴ kg m², time step 1 ms.
4. **Contacts** as today (sharp edges, the `shrink` inset), plus contacts with the floor.

### 3.2 Why gravity changes the problem

A part of the snake that sticks out has to be held against gravity. Holding torque at the joint for a straight
part of `n` wedges held out horizontally (wedge centres about half a cell apart):

| Part held out | Torque at the joint |
|---|---|
| 6 wedges | 0.2 Nm |
| 12 wedges (half the snake) | 0.8 Nm |
| 23 wedges (all but one) | 2.7 Nm |

So with a 1.5 Nm servo the robot could lift half of itself, but not all of it. That estimate assumes that
one side of the joint stays put and the other is lifted. The measurement in 4.1 shows that a snake lying free
does something else: it rolls. Half of all moves roll the part that stays by more than 17°, and the servos never
have to lift the long half.

### 3.3 Implementation (step 1)

- `sim/rubiksnake/mjcf.py`: new `Physics` fields `length_unit`, `gravity`, `floor`, `floor_friction`,
  `free_base`; `robot_physics()` returns the values above. The defaults keep the old floating snake, and all
  existing tests pass unchanged.
- `sim/rubiksnake/robot.py`: `PhysicalSnake` keeps one running simulation, so the pose on the floor carries over
  from move to move. All wedge pairs collide (with soft servos, parts on the same side of a joint can move
  against each other too). Servo targets are continuous: a joint at three quarter turns twisted by +1 goes on to
  2π, not back to 0.
- `sim/tests/test_robot.py`: the stick lies still on the floor, four quarter turns of one joint end at 2π,
  a too-weak servo cannot twist.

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

**Result** (`sim/train/robot_moves.py`, `sim/runs/robot`): the 137 paths of the stage 5 planner from the stick
to the 139 evaluation shapes plus Ball, Cobra and Snowflake (3,254 moves, `scripts/planner-paths.mjs`), each
move executed on the robot lying on the floor. After a failed move the snake is put down afresh in the shape
after that move, so the rest of the path is still measured.

| Servo stall torque | Moves done | Failed: torque | collision | drift | settle | Paths without any failure |
|---|---|---|---|---|---|---|
| 0.25 N m | 46.6 % | 249 | 149 | 460 | 880 | 0/137 |
| 0.5 N m | 93.6 % | 29 | 39 | 119 | 22 | 31/137 |
| 1 N m | 99.4 % | 0 | 6 | 11 | 1 | 122/137 |
| **1.5 N m** | **99.6 %** | 0 | 4 | 8 | 0 | **126/137** |
| 3 N m | 99.7 % | 0 | 4 | 6 | 0 | 128/137 |
| 6 N m | 99.7 % | 0 | 4 | 5 | 0 | 129/137 |

(`torque`: the joint stalled without wedge contact; `collision`: stalled with wedge contact across the joint;
`drift`: another joint was pushed more than 0.1 rad off its quarter turn; `settle`: a joint was off after the
snake came to rest.)

Findings:

- **From about 1 N m on, the scripted ramp is enough.** At 1.5 N m the twisted joint needs 0.37 N m in the median,
  0.74 N m at the 90th and 1.34 N m at the 99th percentile; it hits the limit in 2 % of the moves and still
  arrives. Every move takes about 0.54 s.
- **The snake rolls instead of lifting.** In 51 % of the moves the part that should stay rolls by more than
  0.3 rad, in 3.5 % by more than 1.2 rad. Its pose on the floor changes all the time, which the planner does
  not see; it does not need to as long as the moves go through.
- **The 12 failures at 1.5 N m are all in compact shapes** (8 in `compact3d`, 3 in `compact40`, 1 in `far60`). The
  exact sweep lets these moves through; with soft servos (kp 30) the other joints give a little, and in tight
  spots the moving part then touches or pushes another joint off by 0.1-0.8 rad. Stiffer servos (kp 2000) or a
  looser drift limit let them through: they are tight moves, not impossible ones.
- **Below 1 N m it breaks down quickly**: at 0.5 N m 6 % of the moves fail and only 31 of 137 paths get through
  without failure; at 0.25 N m half of the moves fail.
- A first run gave 95 %; the cause was a bug in my executor, not physics: a joint at three quarter turns twisted
  by +1 was driven back to 0 instead of on to 2π. Fixed, with a test.

### 4.2 Step B: learned controller

Only if step A leaves many moves failing. With servos from 1 N m on it does not (4.1), so step B is only worth
it for weaker motors, for the tight moves of compact shapes, or for speed (overlapping moves, section 5.2).
A separate small RL problem, one episode per move:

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

### 4.4 Result: the planner on the robot (step 4)

`RobotExecutor` (`sim/rubiksnake/robot.py`, `executor="robot"` in `RubikSnakeEnv`) puts `PhysicalSnake` behind the
executor interface. The robot keeps its pose on the floor from move to move; a move that fails physically is
reported as blocked, like a collision in training. If a failed move leaves a joint off its quarter turn, the
robot is put down afresh in its shape (a "rescue"). `sim/train/robot_eval.py` runs the stage 5 network
(`deadend`) unchanged on it: most likely move, 200 steps, and for shapes not reached up to 4 sampled attempts.

| Shapes | Reached (most likely move) | Best of 1+4 | Moves / distance | Blocked per run: geometry / physics only | Rescues |
|---|---|---|---|---|---|
| Ball, Cobra, Snowflake | 3/3 | 3/3 | 1.26 / 1.00 / 1.00 | 0 / 0 | 0 |
| compact3d | 20/20 | 20/20 | 1.95 | 3.5 / 0.45 | 6 |
| compact40 | 39/40 | 40/40 | 1.48 | 6.1 / 0.12 | 4 |
| far60 + far100 | 40/40 | 40/40 | 1.20 / 1.35 | 0.3-0.8 / 0.05 | 2 |
| flat18 + flat24 | 39/39 | 39/39 | 1.02 / 1.03 | 0.1 / 0 | 0 |
| **all** | **141/142** | **142/142** | | | 12 |

(`sim/runs/robot/planner_eval.md`; "geometry" are moves the exact sweep blocks too, "physics only" moves the exact
sweep lets through but the robot does not. With the exact executor the same network reaches 137/142 with the
most likely move, `sim/runs/robot/paths.json`.)

Findings:

- **No fine-tuning needed.** The network reaches every shape on the robot without any change. The few moves that
  fail only physically (0.05-0.45 per run) are absorbed by its blocked memory, as collisions are.
- The robot even does slightly better than the exact executor (141 against 137). The physical failures change
  the course of a run a little and break some of the loops of the most likely move; this is luck, not skill.
- **The robot gets through some moves that the exact geometry blocks**: 65 of the 4,244 moves tried in the evaluation. A
  separate check of 2,581 geometrically blocked moves gave 123 (4.8 %) that the robot completes. In all of them
  the other joints bend by up to 0.098 rad (5.6°, the drift limit is 0.1 rad) and the wedges overlap by at most
  0.9 mm (median 0.2 mm) on 4 cm cells. The robot squeezes through by giving way in the other servos. A real
  robot with servo play of a few degrees might do the same; whether that is allowed is a question of the drift
  limit (Q5, decided 2026-12-27: it stays at 0.1 rad for now).
- The pose on the floor is not in the planner's observation, and it does not need it at 1.5 N m.

### 4.5 Browser replay (step 5)

`src/snake6.html` plays the recorded robot motion: base position and orientation plus all 23 joint angles at 30
frames per second, written by `robot_eval.py` for Ball, Cobra and Snowflake (`src/replays/robot-*.json`, 150-230 KB
each). The page rebuilds every wedge the way the MuJoCo model chains its bodies (checked against MuJoCo's own
body positions to 0.05 mm), shows the floor, follows the snake with the camera, and lists every move tried with
its outcome. Time slider, speed 0.25-4×, `?replay=<url>&t=<seconds>&speed=<x>`, or a recorded file.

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
| 1 ✓ | Physics v2 (`Physics` options: gravity, floor, free base, real units, servo speed/torque, no holding spring); old behaviour stays the default | existing tests green (241 with the new ones) |
| 2 ✓ | Scripted ramp on physics v2 (step A) | section 4.1: 99.6 % of the planner's moves at 1.5 N m, failure causes, 0.54 s per move |
| 3 | Learned low-level controller (step B): not needed for servos from 1 N m on; only for weaker motors or the tight moves of compact shapes | success rate per move clearly above the scripted ramp on held-out moves |
| 4 ✓ | Planner on the new executor: `RobotExecutor`, the stage 5 network unchanged | section 4.4: 141/142 shapes with the most likely move, 142/142 best of 5; no fine-tuning needed |
| 5 ✓ | Browser: replay with physics (`src/snake6.html`, recorded robot motion) | section 4.5: the robot motion is visible, not only the quarter turns |
| 6 | Overlapping consecutive moves in the low-level controller (optional) | same shapes, shorter total time, no move that the exact sweep blocks |

## 7. Open questions

- **Q1: How does the robot lie?** Decided 2026-12-05: free on the floor.
- **Q2: Robot size and servos.** Use the example values from 3.1 (4 cm cells, 50 g per wedge, 1.5 Nm servos), or
  is there a target hardware to model?
- **Q3: Learned controller right away, or scripted first?** Recommended: scripted first (step 2), because it
  measures which moves need learning at all and gives the baseline to beat.
- **Q4: Edges.** With sharp edges `0,2,2,0` stays unreachable (Wolf, Cat). A real robot might have rounded edges
  or play; that is a separate decision and not needed for this draft.
- **Q5: How much may the robot give way?** Decided 2026-12-27: the drift limit stays at 0.1 rad for now. The robot completes about 5 % of the moves that the exact (rigid)
  geometry blocks. A tighter drift limit does not stop that: with 0.05 rad instead of 0.1 rad it still completes
  75 such moves in the evaluation (65 before), and reaches 139/142 shapes with the most likely move, 142/142 best
  of 5 (`sim/runs/robot/drift005`). The give comes from the soft servos (kp 30 N m/rad) together with the contact
  softness, not from the limit alone. To make the robot as strict as the puzzle, the servos would have to be much
  stiffer (kp 2000 removed the tight-move failures in 4.1). For reaching shapes it makes no difference.
