# Draft: Testing the robot on actual tasks

Status: draft, steps 1-4 done (2026-12-27). Builds on `docs/continuous-control.md` (PR #13, merged).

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
and section 3 shows it is possible in the current model; section 4 shows a scripted controller already does it. T2 should run alongside every other task, because each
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
- **The crawl is rolling, not sliding.** The best cycles move the stick mostly sideways (across its long axis),
  and the result hardly depends on the floor (next table). That makes it a property of the shape changes
  themselves, not of a lucky friction value.

### 3.1 Robustness (T2 light)

`sim/train/gait_robustness.py` runs the three cycles above for 8 cycles while one physics value changes
(`sim/runs/gaits/robustness.json`). Every move succeeds in every setting.

| Changed value | Range | Speed of the three cycles (cm/s) |
|---|---|---|
| (reference: μ 0.5, 50 g, 1.5 N m, kp 30) | | 1.21 / 1.03 / 1.47 |
| floor friction μ | 0.3 … 1.0 | 1.19-1.37 / 1.00-1.09 / 1.40-1.59 |
| wedge mass | 35 … 70 g | 1.20-1.24 / 0.99-1.03 / 1.40-1.51 |
| servo stall torque | 1.0 … 2.5 N m | no change (±0.02) |
| servo stiffness kp | 15 … 100 N m/rad | 1.11-1.42 / 0.91-1.14 / 1.46-1.47 |
| contact stiffness (solref time constant) | 2 … 8 ms | 1.20-1.26 / 1.01-1.03 / 1.41-1.47 |

Speeds change by at most about 15 %, friction from 0.3 to 1.0 by about 10 %. Mass and servo strength in these
ranges do not matter for crawling from the stick, because the stick never has to lift a long part.

## 4. T1: crawl to a point

### 4.1 Macro library

Single cycles leave the snake in another shape, so their effect depends on where in the cycle the robot is.
A **macro** repeats a cycle until every joint is back at 0: four full turns of one joint (4 moves), or four
times a pair of joints (8 moves). It starts and ends at the stick, so it can be measured once and reused.
`sim/train/gait_macros.py` tries all 46 single-joint macros and 120 random pairs, measures their effect in the
stick frame (displacement along and across the stick, change of heading), and repeats each one 3 times after
other random macros to see whether the effect repeats (`sim/runs/gaits/macros.json`).

- 152 of 166 macros get back to the stick with every move done.
- The effect repeats to a median of 5.4 cm (90th percentile 10.9 cm); 107 macros stay within 8 cm.
- Most macros roll the stick sideways by 7-20 cm; some also turn it by up to 60°. With both sideways directions
  and turns to either side in the library, the robot can reach any point and heading.
- Examples: joint 0 one full turn rolls 7.8 cm sideways and turns 13° (spread 0.3 cm), joints 9 and 15
  together roll 21 cm and turn 62°.

### 4.2 Scripted steering

`sim/train/crawl_steer.py` puts the robot as a stick in the middle of a walled 2 × 2 m arena (`Physics.arena`,
new) and gives it a goal point. The controller knows only the library (mean effect of the 107 repeatable
macros) and the pose of the stick (centre of mass and heading). Before each macro it looks two macros ahead,
runs the first macro of the best pair and then measures where it really is. A macro that fails halfway is
undone move by move. Goals in random directions, reached when the centre of mass is within the tolerance.

| Setting | Reached | Moves | Simulated time | Speed (straight line) |
|---|---|---|---|---|
| goal 50 cm away, tolerance 10 cm | 20/20 | 33 | 34 s | 1.61 cm/s |
| goal 80 cm away (up to 0.7 m from the centre), tolerance 10 cm | 20/20 | 51 | 53 s | 1.58 cm/s |
| goal 50 cm, tolerance 5 cm | 20/20 | 42 | 44 s | 1.35 cm/s |
| goal 50 cm, floor μ 0.3 | 20/20 | 36 | 37 s | 1.48 cm/s |
| goal 50 cm, floor μ 1.0 | 20/20 | 36 | 37 s | 1.44 cm/s |

No macro failed in any of the 100 episodes, and the robot never touched a wall: the controller keeps the
centre of mass 35 cm from the walls, and no goal lay closer than 30 cm to one. So the walls are in the model but
not yet tested by contact.

`src/snake6.html` shows the run (choose "Crawl to a point (arena)"): goal ring, walls and the path of the
centre, recorded with `--record ../src/replays/robot-crawl.json --record-episode 2`.

**Consequence:** crawling to a point needs no learning. The open questions for T1 are now speed (the
controller uses only whole macros, 4-8 moves, from the stick) and moving near walls and obstacles. A learned
policy (old plan: goal and pose in the observation, reward for progress, PPO from the stage 5 weights, about
2.5 hours in the cloud) is only worth it to beat 1.6 cm/s or for shapes other than the stick.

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
| 2 ✓ | T2 light: friction/mass/servo sweep on the gaits (`gait_robustness.py`) | section 3.1: speeds within about 15 %, no failed move |
| 3 ✓ | T1 baseline: macro library and scripted steering in a walled arena (`gait_macros.py`, `crawl_steer.py`) | section 4: 20/20 goals at 50 and 80 cm, 1.6 cm/s |
| 4 ✓ | snake6: goal marker, walls, trail; recorded crawl | section 4.2 |
| 5 | Walls and obstacles: goals next to a wall, in a corner, behind a box; macros near a wall measured separately | success rate; whether the robot gets stuck at walls |
| 6 | T3 push an object (a box on the floor) to a target, with the same macro idea | success rate, pushes per metre |
| 7 | T5 stand up / height (cheap, shows the torque margin) | highest reachable point and tipping margin per servo strength |
| 8 | T1 learned (only if speed matters): goal in the observation, PPO (cloud run) | faster than 1.6 cm/s, same success rate |
| 9 | T4 gap/tunnel | to be specified after step 6 |

## 8. Decisions

- 2026-12-27 (Marcus): crawling first. A physical robot is the eventual goal, but for now the point is to
  experiment with the form factor: how easy it is to control and how to make it do things. The floor type does
  not matter much; the area should be bounded (hence the walled arena).

## 9. Open questions

- **Q1: After crawling, object pushing (step 6) or obstacles (step 5) first?** Recommended: walls and obstacles,
  because they are small and every later task happens in the same arena.
