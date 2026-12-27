# Draft: Testing the robot on actual tasks

Status: draft for discussion (2026-12-27). Builds on `docs/continuous-control.md` (PR #13, merged).

## 1. Where we are

Everything so far tests one task: **reach a target shape**. The stage 5 network (`deadend`) does that on the
physical robot model (`PhysicalSnake`: free on the floor, gravity, 4 cm cells, 50 g wedges, 1.5 N m servos)
for 141/142 test shapes with the most likely move and 142/142 best of 5, without fine-tuning.

A robot is only useful if a shape change serves a purpose. This draft collects tasks that test the design for
that, says what each one would need from the stack, and proposes an order. There is no hardware, so all tests
are in simulation; section 6 says what a small hardware test would add.

## 2. Candidate tasks

| # | Task | What it tests | New in the stack | Effort |
|---|---|---|---|---|
| T1 | **Crawl to a point** on the floor | locomotion from shape changes alone | base pose + goal in the observation, reward for progress | medium |
| T2 | **Robustness**: reach shapes and crawl with randomised friction, mass, servo strength, backlash, sensor noise, one weak or dead servo | whether results survive a real robot that differs from the model | domain randomisation in `Physics`, evaluation sweep | small to medium |
| T3 | **Push an object** (a box or ball on the floor) to a target | interaction with the world, contact with things that are not the snake | object bodies in the MJCF, object pose in the observation | medium |
| T4 | **Pass a gap or a low tunnel**: fold compact, crawl through, unfold | shape change and locomotion combined, planning over both | obstacles in the MJCF, a height/width limit as a constraint | large |
| T5 | **Stand up / build height**: raise a point of the snake as high as possible, or stand on a small footprint without tipping | balance under gravity, the torque limits | reward on height and stability, nothing else | small |
| T6 | **Self-righting** after a push or a fall | recovery from a pose the planner did not choose | random pushes in the simulation, rescue becomes a skill instead of a reset | medium |
| T7 | **Carry an object**: enclose it (a Ball-like cage) and move with it | T1 + T3 together | as T1 and T3 | large |

T1 is the most natural first task: it is the classic job of a modular snake robot, it uses only what exists,
and section 3 shows it is possible in the current model. T2 should run alongside every other task, because each
result is only as good as the model behind it. T5 is cheap and shows the torque limits that will matter for T4.

## 3. First measurement: the robot can crawl

`sim/train/gait_search.py` repeats short cycles of quarter-turn moves on `PhysicalSnake`, starting from the
stick, and measures how far the centre of mass travels (`sim/runs/gaits/search.json`, about 2 minutes).

| Cycle (joint, direction) | 4 cycles | 20 cycles | Straightness (20) |
|---|---|---|---|
| (7,+1) (15,−1) | 23.8 cm, 2.9 cm/s | 64 cm in 42 s, 1.6 cm/s | 0.77 |
| (16,+1) (6,−1) | 20.2 cm, 2.4 cm/s | 55 cm in 42 s, 1.3 cm/s | 0.75 |
| (5,−1) (21,+1) (11,+1) | 27.2 cm, 2.2 cm/s | 91 cm in 62 s, 1.5 cm/s | 0.93 |

(Straightness = net distance / path length of the centre of mass, measured once per cycle.)

Findings:

- **Locomotion works with the existing moves and the scripted ramp.** 122 of 163 cycles (3 hand-picked, 160
  random ones of 2-4 moves) run without a failed move, and the best move the snake about 1.5 cm/s over a long run,
  close to one cell length in 3 s. A single joint turned all the way round four times moves it 10-16 cm in 12 s;
  turning a joint forth and back moves it at most 8 cm.
- **The paths curve.** Over 20 cycles the speed falls to about half of the short run, because the snake turns
  as it goes. Steering is therefore part of T1, not an extra: a goal-directed policy has to mix cycles that
  turn left and right.
- **Caveat: the friction model.** The floor has isotropic Coulomb friction (μ 0.5, `condim 3`) and soft
  contacts. Crawling relies on rolling and on uneven load, which depend on these values. T2 has to check that
  the gaits survive μ 0.3-0.8 and stiffer contacts before we trust the speeds.

## 4. T1 in more detail: crawl to a point

**Action space:** unchanged, the planner's quarter-turn moves (46 actions). Locomotion as a sequence of shape
changes keeps the scripted low-level controller and everything we know about blocked moves.

**Observation:** the existing per-joint features, plus the goal in the robot's frame (direction and distance
from the centre of mass, rotated into the frame of a reference wedge) and the gravity direction in that frame.
`ChainPolicy` gets these as extra global inputs, broadcast to every joint.

**Reward:** progress toward the goal per move (change of distance), a small cost per move, a bonus on arrival
(within one cell), the existing penalty for blocked moves.

**Curriculum:** goals at 20 cm first, then up to 1 m in any direction. The gait cycles of section 3 can seed it
(behaviour cloning of a few cycles, or simply as a check that the learned policy is at least as fast).

**Cost:** a robot move takes about 1 s of simulated time and about 0.06 s of wall time, so 150k moves (the size
of the first PPO run) are about 2.5 hours on 4 cores. That goes to a cloud run, as agreed for long runs.

**Acceptance:** goals at 50 cm in random directions reached in ≥ 90 % of episodes within 200 moves, average speed
at least that of the best fixed cycle (1.5 cm/s), on held-out friction values from T2.

**Simple baseline first:** a scripted steering controller that picks, after each cycle, the cycle from a small
library whose measured displacement points closest to the goal. If that already reaches 90 %, the network is a
question of speed, not of whether the task is possible.

## 5. Benchmark harness

All tasks share one evaluation script (`sim/train/task_eval.py`, to be written) with a fixed seed set per task
and the same report format as `planner_eval.md`: success rate, moves, simulated time, failed moves by cause,
rescues. Each run can record frames for `src/snake6.html`, which needs only a goal marker and objects/obstacles
drawn to show T1, T3 and T4.

## 6. Hardware (optional, later)

No hardware exists. A small test rig of 3-4 wedges with real hobby servos would answer the questions that the
model guesses at: the real servo torque/speed curve, backlash (how much the robot gives way, the old Q5), the
friction of the housing on a table, and the weight per wedge. One or two of these numbers decide whether the
crawling gaits of section 3 are real. This is only worth it if a physical robot is a goal.

## 7. Proposed order

| Step | Result | Acceptance |
|---|---|---|
| 1 ✓ | Locomotion probe (`gait_search.py`) | section 3: the robot crawls, 1.5 cm/s over 20 cycles |
| 2 | T2 light: friction/mass/servo sweep on the shape benchmark (142 shapes) and the three gaits | table of success rate and speed per parameter; tells which results are robust |
| 3 | T1 baseline: scripted steering from a cycle library | success rate on goals at 50 cm |
| 4 | T1 learned: goal in the observation, PPO from the stage 5 weights (cloud run) | section 4 acceptance |
| 5 | T5 stand up / height (cheap, shows the torque margin) | highest reachable point and tipping margin per servo strength |
| 6 | snake6: goal marker, objects, obstacles; recorded runs of T1 | the crawl is visible in the browser and on the Quest |
| 7 | T3 push an object, then T4 gap/tunnel | to be specified after step 4 |

## 8. Open questions

- **Q1: Which task matters most to you?** Recommended: T1 (crawl to a point) first, with T2 alongside. If the
  real interest is in shape change itself (for example for display or as a puzzle solver), T5/T4 come first instead.
- **Q2: Is a physical robot a goal?** It decides how much effort goes into robustness (T2) and whether section 6
  is worth planning.
- **Q3: Floor.** Keep the plain floor with μ 0.5, or model a specific surface (table, carpet, tiles)?
