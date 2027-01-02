# Draft: Testing the robot on actual tasks

Status: draft, steps 1-5, 5b, 5c, 8 and 8b-8n done (2027-01-02). Builds on `docs/continuous-control.md` (PR #13, merged).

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

`sim/train/crawl_steer.py` puts the robot as a stick in the middle of a walled arena (`Physics.arena`, new;
2 × 2 m unless stated) and gives it a goal point. The controller knows only the library (mean effect of the 107
repeatable macros), the pose of the stick (centre of mass and heading) and a map of walls and boxes. Before
each macro it looks two macros ahead and runs the first macro of the best pair; "best" is the predicted
distance to the goal plus a penalty when the stick (a 0.7 m segment) would come closer than 5 cm to a wall or
box. Then it measures where it really is. A macro that fails halfway is undone move by move. Reached means the
centre of mass is within the tolerance of the goal.

| Scenario (`--scenario`) | Reached | Moves | Simulated time | Speed (straight line) |
|---|---|---|---|---|
| open: goal 50 cm away, tolerance 10 cm | 20/20 | 34 | 35 s | 1.60 cm/s |
| open: goal 80 cm away | 20/20 | 49 | 51 s | 1.62 cm/s |
| open: goal 50 cm, tolerance 5 cm | 20/20 | 44 | 46 s | 1.32 cm/s |
| open: goal 50 cm, floor μ 0.3 | 20/20 | 35 | 37 s | 1.49 cm/s |
| open: goal 50 cm, floor μ 1.0 | 20/20 | 36 | 37 s | 1.44 cm/s |
| wall: goal 10 cm from a wall | 20/20 | 67 | 70 s | 1.47 cm/s |
| corner: goal 10 cm from one wall, 40 cm from the other | 20/20 | 76 | 79 s | 1.39 cm/s |
| box: 30 × 30 cm box, 30 cm high, halfway to a goal 1.4 m away (3 × 3 m arena) | 20/20 | 142 | 147 s | 1.01 cm/s |

(`sim/runs/gaits/crawl_<scenario>*.json`.) No macro failed in any of the 160 episodes.

### 4.3 Walls and obstacles

- **Walls are no problem.** The robot ends up resting against the wall in 4 of 20 wall runs and 5 of 20 corner
  runs, without a failed move. It rolls sideways, so it arrives parallel to the wall, and its centre of mass can
  get within a few centimetres of it.
- **Corners are limited by the stick itself.** A 0.7 m stick keeps its centre at least 25 cm from both walls
  of a corner (lying diagonally), so the corner test used goals 10 cm from one wall and 40 cm from the other.
  Getting closer needs another shape than the stick (section 4.4).
- **A box needs a route.** With only the clearance penalty, the robot reached 0 of 20 goals behind the box: it
  rolls up to the box and stays there (a local minimum). With waypoints (the shortest path over the corners of
  the box grown by 30 cm, planned again before every macro) it reaches 20 of 20. A first version planned the
  route only once and got stuck at the corner of the box once in 20 runs, pushing against it.
- The detour costs speed: 1.0 cm/s along the straight line, against 1.6 in the open.

`src/snake6.html` shows three runs: "Crawl to a point (arena)", "Crawl into a corner" and "Crawl around a box",
with goal ring, walls, box and the path of the centre (`--record ../src/replays/robot-crawl-box.json`, 15 frames
per second).

**Consequence:** crawling to a point, also near walls and around a box, needs no learning. A learned policy
(goal and pose in the observation, reward for progress, PPO from the stage 5 weights, about 2.5 hours in the
cloud) is only worth it for speed (the controller uses only whole macros of 4-8 moves from the stick) or for
shapes other than the stick.

### 4.4 Other base shapes than the stick

`sim/train/crawl_shapes.py`. Three flat shapes a few half turns from the stick, all reached from the stick on
the robot (folding where it lies) and lying flat on the floor:

| Base | Notation | Folding moves | Size on the floor | Closest centre of mass to both walls of a corner |
|---|---|---|---|---|
| stick | | 0 | 70 × 4 cm | 25 cm |
| L | 7L2 | 2 | 42 × 30 cm | 18 cm |
| U | 5R2-8L2 | 4 | 27 × 19 cm | 10 cm |
| C | 3L2-6R2-9L2 | 6 | 23 × 19 cm | 9 cm |

Each base gets its own macro library (`gait_macros.py --base`, `sim/runs/gaits/macros_<notation>.json`): 131
(L), 85 (U) and 64 (C) of 166 candidate macros get back to the base shape. Their effect repeats much less well
than the stick's: median spread 13-15 cm against 5.4 cm. About 40 % of the macros turn the flat shape over, and
seen from above a turned-over shape is mirrored, so the library is measured separately for each face down
(`side()`); per face down the median spread is 4-8 cm, the 90th percentile still 17-21 cm. The controller uses
the true footprint of the shape (wedge centres) for the clearance check, and drops a macro for the rest of a
stage once it has failed.

| Scenario | Reached | Time | Notes |
|---|---|---|---|
| open, L: fold, then 50 cm | 20/20 | 39 s | as good as the stick |
| open, U | 18/20 | 48 s | 2 runs do not arrive within 30 macros |
| open, C | 12/20 | 74 s | 46 failed macros in 20 runs: macros that worked in the library fail once the shape has moved |
| corner, goal 15 cm from both walls: stick to 60 cm from the corner, fold into U, crawl in | 15/20 | 121 s | all 5 failures in the same corner |
| same goal, stick only | 0/20 | | closest 18 cm, as the geometry says |
| gap of 40 cm in a wall across the arena, stick only | 7/10 | 162 s | the stick folds partly during its macros and gets through |
| gap of 30 cm, stick only | 0/10 | | |
| gap of 40 cm: stick to the gap, fold into C, through, unfold, on to the goal | 1/10 | 289 s | most runs do not even reach the gap in C |

(`sim/runs/gaits/shapes_*.json`; replays "Into a corner, folded into a U" and "Through a 40 cm gap (stick)" in
`src/snake6.html`.) Blending what each macro really did into its estimate as the robot goes (`--adapt`) did not
help: U 19/20, C 13/20, corner 8/20.

Findings:

- **Compact shapes do what the stick cannot**: the U gets its centre within 10 cm of a corner's walls (15/20),
  where the stick stops at 18 cm. Folding and unfolding on the floor never failed.
- **But they are much harder to steer with macros.** The stick rolls like a log: the same macro does nearly the
  same thing every time. A compact shape tumbles: it turns over, slides and pivots, and the same 4-8 moves give
  results that differ by 10-20 cm. A controller that plans whole macros ahead from a table cannot steer that
  precisely, and the C does not reach the gap reliably.
- The stick is also less limited than expected: it squeezes through 40 cm gaps (it bends during its macros),
  only 30 cm stops it.

**Consequence:** for compact shapes the controller needs feedback after every move, not after every 4-8 moves.
That is where a learned policy (moves chosen one at a time from the pose, the face down and the goal) has a
real job, unlike for the stick.

### 4.5 Two joints at once

`sim/train/gait_simultaneous.py` runs each two-joint macro of the stick library (106) in two ways: one joint
after the other as before (8 moves), and both servo targets ramping together (4 double moves). Each version
runs 3 times from the stick (`sim/runs/gaits/simultaneous.json`).

| | Every run works | Distance (median) | Time (median) | Speed median / best | Spread over runs |
|---|---|---|---|---|---|
| one after the other | 106/106 | 6.6 cm | 8.3 s | 0.79 / 2.47 cm/s | 5.5 cm |
| together | 106/106 | 5.2 cm | 4.2 s | 1.25 / 4.84 cm/s | 4.6 cm |

- **Together is about 1.6 times faster per macro and up to twice as fast at the best**: half the time for about
  0.9 of the distance. No macro that worked one after the other failed when done together, or the other way round.
- **It is a different movement, not the same one faster.** The direction of travel differs by 24° in the
  median and by more than 140° for one macro in ten. So simultaneous macros need their own library; the old one
  cannot be reused.
- It does not make the motion less predictable (spread 4.6 cm against 5.5 cm).
- This fits section 5 of `docs/continuous-control.md`: for reaching shapes two joints at once almost never open
  a new path, but for locomotion they change the motion itself. Moving more joints together, or with a phase
  shift (a travelling wave along the body, as in real snake robots), is the obvious next step for speed.

### 4.6 Learned, move by move

`sim/rubiksnake/crawl_env.py` (`CrawlEnv`), `sim/train/ppo_crawl.py`, `sim/train/crawl_eval.py`. The robot starts
folded as C at a random heading and has to bring its centre of mass within 10 cm of a goal. One action is one
quarter turn, chosen after every move. A compactness rule masks every move that would put a cell more than 4.5
cells (18 cm) from the centre of the shape, so the robot stays small; any shape within that is allowed, also 3D
ones. Observation per joint: its angle, allowed and blocked moves, its position relative to the centre of mass
and its hinge axis, both in the goal frame (x toward the goal, z up), and the distance to the goal. Reward: 10 ×
progress in metres per move, −0.01 per move, −0.05 for a blocked move, +1 on arrival; an episode ends with −1
when the robot loses its shape (a servo gives way). `CrawlPolicy` is the chain network of the shape planner
(`ChainExtractor` with these inputs), trained with MaskablePPO, 1 core per robot simulation.

| Run (`sim/runs/crawl/`) | Goals | Moves trained | Training success at the end |
|---|---|---|---|
| pilot | 30-60 cm | 100k (31 min) | 11 %, a fifth of the episodes end with a lost shape |
| stick (no compactness rule, same setup, start straight) | 30-60 cm | 40k, stopped | 7 % |
| c_near, from pilot | 15-30 cm | 60k | 81 % |
| **c_mid, from c_near** | 25-50 cm | 80k (33 min) | 96-99 %, 16-18 moves per goal |

**Correction (2026-12-29).** The goals in this table are 50 cm from the origin, while the centre of the folded C starts
18 cm away from it, so the real distances are 32-68 cm; and the speeds count the last 10 cm (the tolerance) as
travelled. Measured properly in 4.8 (goals exactly 50 cm from the robot, distance really covered): **36/40, 2.6 cm/s**
for the most likely move, not 3.8. The macro speeds also count the tolerance (1.6 cm/s is about 1.2-1.3 covered), so the
learned C is about twice as fast as the stick with macros.

Held-out evaluation of c_mid (fixed seed; `eval_*.json`):

| Test | Most likely move | Sampled moves | Macro controller (4.4) |
|---|---|---|---|
| open, 50 cm, C | 19/20, 13 moves, 13 s | 20/20, 17 moves, 18 s | C 12/20, 74 s |
| 30 cm gap (waypoints in front of and behind the gap, then a goal 30 cm behind the wall) | 3/10 | 4/10 | stick 0/10; C 1/10 even at 40 cm |

Findings:

- **Far goals alone barely train; close goals first do.** The pilot hardly improved in 100k moves. From goals
  15-30 cm the network learned in 60k moves, and then extended to 25-50 cm in another 80k. This is the same
  lesson as the shape curriculum of stage 1.
- **The learned controller is much faster than any macro**: 2.6 cm/s covered (3.8 cm/s as first counted, see the correction above), against
  1.6 cm/s for the stick with macros and 0.7 cm/s for the C with macros. It found its own gait: it turns one
  joint round and round (for example joint 13 by −90° eleven times in one run), so that half of the folded
  snake swings over and the whole robot rolls. Wedge 0 moves at up to 0.5 m/s, which is what the servo speed
  allows at that radius. In the recorded run 1 of 17 moves is one the exact geometry blocks (the robot squeezes
  through, as in section 4.4 of `continuous-control.md`).
- **It does not lose its shape any more**: no lost shape in 60 evaluation episodes, against a fifth of the
  pilot's training episodes.
- **The gap is the open part.** The network does not see the wall; it only follows waypoints, and it was never
  trained to stop precisely (it was rewarded for arriving within 10 cm, the first waypoint needs 6 cm). Most
  failures stop at the first or second waypoint. Training with walls in the observation (or distances to the
  nearest obstacle per joint) and precise stops is the next step.
- The stick, with the same setup and no compactness rule, learned no better than the C in 40k moves: the long
  free chain has many more ways to fold up, and the curriculum would be needed there too.

### 4.7 The same training for the stick

Same `CrawlEnv`, started straight and without the compactness rule (`--start "" --compact 0`).

| Run (`sim/runs/crawl/`) | Goals | Moves | Training success |
|---|---|---|---|
| stick_near, from scratch | 15-30 cm | 60k | about 50 % in the first rollouts, then flat at 33 % |
| stick_near2, continued | 15-30 cm | +35k, stopped | 32 %, no progress |
| **stick_from_c**, from the trained C network (c_mid) | 25-50 cm | 60k (19 min) | 97 %, 30 moves per goal |

Held-out (same seeds as 4.6):

| Test | stick, learned (stick_from_c) | C, learned (c_mid) | stick, macros (4.2/4.4) |
|---|---|---|---|
| open, 50 cm, most likely move | 18/20, 34 moves, 36 s (1.4 cm/s) | 19/20, 13 s (3.8 cm/s; 2.6 when measured properly, 4.6) | 20/20, 35 s (1.6 cm/s) |
| open, sampled | 19/20, 36 s | 20/20, 18 s | |
| 30 cm gap | 1/10 | 3/10 | 0/10 |
| 40 cm gap | 0/10 | | 7/10 |

Findings:

- **From scratch the stick does not learn with this curriculum.** Close goals look easy at first (half of
  them are reached by chance, because folding a 70 cm stick alone moves its centre by up to 25 cm), and the
  network then gets stuck at a third. The free stick has far more ways to fold into large 3D shapes than the
  compact C; it loses its shape in 10-13 % of the episodes.
- **Starting from the C network it learns quickly**: 60k moves to 97 % on 25-50 cm goals. What the C learned
  carries over to the stick, which is what the shared per-joint network is for. So the order "learn compact
  first, then free" works, and the reverse does not.
- The learned stick does not stay straight: in the recorded run it folds its middle (joints 8-12, at most 6 cells
  from the centre instead of 8 for the straight stick) and spins joint 12, the same kind of gait as the C. It
  reaches goals as reliably as the macros but no faster, and much slower than the C (36 s against 13 s).
  Compact is faster for crawling.
- At gaps the learned stick fails (0/10 at 40 cm). **Correction (2026-12-29):** in 3 of 10 of these runs the stick
  started against or across the wall, so this was not a fair test, and the macro stick's 7/10 came from another
  layout. With enough room (4.8) the learned stick still passes only 1/20.

### 4.8 Sensing walls, passing gaps

**Instrumentation assumed.** An overhead camera gives the robot's position and the goal; servo angles and IMUs give
its shape and orientation. Everything about walls comes from onboard sensors, with noise (`CrawlEnv(sense=...)`):

- *Servo load* (smart servos report it): per joint the torque at rest and the peak during the last move, 5 % noise.
- *12 laser distance sensors* (VL53L0X class: one beam, 1 cm to 1 m, 1 cm noise) on the sloped faces of wedges
  0, 1, 4, 5, 8, 9, ... They also see the floor and the snake itself. The first idea, one on every second wedge,
  is nearly useless: neighbouring slopes face opposite ways, so all of them point to the same side of a straight
  snake, and in the resting C they see only floor, sky or the snake. In pairs, the same 12 sensors see 3.2 of 4 sides
  on average while crawling (2.5 for every second wedge; all four sides 44 % of the time against 1 %).

**Task.** A 30 cm high wall 45 cm beyond the robot, the gap up to 30 cm to the side, random heading. Waypoints 20 cm in
front of the gap, behind it, then a goal 30 cm behind the wall. Three networks start from c_mid and train on the
same mix (80 % gaps of 28-50 cm, 20 % open goals) for 80k moves each; they differ only in the sensor inputs.
`train/gap_eval.py` tests all of them on the same 40 unseen walls (`sim/runs/crawl/gap/*.json`):

| Network | 30 cm, most likely move | 30 cm, sampled | 30 cm, sampled, waypoints up to 10 cm off sideways | 40 cm, sampled |
|---|---|---|---|---|
| c_mid, not trained on gaps | 8/40 | 14/40 | | |
| gaps, no wall sensing | 21/40 | 30/40 | 27/40 | 32/40 |
| gaps, servo load | 28/40 | 31/40 | 25/40 | |
| gaps, load + distance sensors | 18/40 | 32/40 | 29/40 | 36/40 |
| the same with sensor readings set to zero | | 28/40 | | |

Findings:

- **Practising gaps is what helps, not the sensors.** 14 to 30-32 of 40. Between the three trained networks the
  difference is within chance (at 40 runs, about ±6), and setting the sensor inputs to zero costs only 4 runs,
  also within chance. One training run each, so a small benefit cannot be excluded.
- **The likely reason: the waypoints already tell the robot where the gap is.** The planner that sets them knows the map,
  so there is little left for the sensors to add. Errors of up to 10 cm in these waypoints were not enough to separate
  the networks (none of them was trained with such errors). Sensors should matter when the robot has to find the gap
  itself: only the goal behind the wall is given, or something is not on the map.
- **Failures are almost all in the gap itself**: the robot arrives in front and does not get through in 200
  moves. Sampling beats the most likely move because it breaks loops, as with the shape planner.
- Passing takes 75 s on average (1.2 cm/s). In the open the network with sensors still reaches 39/40 goals.

### 4.9 Finding the gap

The robot is now told only the goal behind the wall, not where the gap is (`CrawlEnv(nav="goal"|"map")`). The 12
distance sensors are read ten times a second, also during moves, and fill a 5 cm grid of the floor
(`rubiksnake/echo_map.py`): free cells along each beam, wall cells at echoes. Echoes from the floor and from the robot
itself are dropped (it knows its pose and shape). Three ways to use it:

- **Planner:** a shortest path on that grid, unseen cells counting as free, gives the network of 4.8 (gap_all) a point
  25 cm ahead to go to. No new training.
- **Trained with sensors:** the grid as 24 directions (nearest wall, farthest free cell) goes into the network, which
  sees the direction of the goal and has to work out the detour itself. 60k more moves, in two parts (30k, then
  restarted from there with another seed).
- **No sensors:** the blind network of 4.8 (gap_none), heading for the goal. Another 40k moves of training did not
  change its result.

40 unseen walls each, 30 cm gap, sampled moves (`sim/runs/crawl/find/*.json`):

| | gap 0-30 cm to the side | gap 30-60 cm to the side (300 moves allowed) | both |
|---|---|---|---|
| planner on the sensor map | 33/40 | 30/40 | 63/80 |
| trained with sensors | 22/40 | 30/40 | 52/80 |
| no sensors | 27/40 | 23/40 | 50/80 |
| gap_all without planner | 19/40 | | |

- **Sensors plus a planner help: 63 against 50 of 80** (about 2.3 standard errors, so probably real, not certain). It is
  as good as being told the gap (32/40 in 4.8).
- **The network did not learn to use the map well.** During training its success at gaps stayed at 55-65 %, like the blind
  one. One run each, with a memoryless network; a longer run or another design may do better.
- **The blind robot does better than expected**: it slides along the wall by sampling moves until it falls through the
  gap. A clear test of sensing would need several walls or dead ends.

### 4.10 Searching for better base shapes

The fast gait of the learned C is one joint spun round and round. `train/shape_search.py` tries exactly that on many
shapes, without learning: 1,000 generated shapes (random walks, flat, compact, repeating patterns) plus L, U, C, the
stick and the named shapes; the 28 most promising again with both turning directions from four starting orientations;
seven of them with other friction (0.3-1.0), wedge mass (35-70 g) and servo strength (0.7-1.5 N m).

*Best* is the speed of the fastest spin; *any direction* the speed toward the heading the shape serves worst with one
spin, so 0 means it cannot go everywhere. Ranges over the four starting orientations, cm/s:

| Shape | Best | Any direction | Spins that fail | Best, weakest servo (0.7 N m) |
|---|---|---|---|---|
| **3L1-6L3-7R1-11L1-12L1** | 6.9-8.0 | 2.1-2.8 | 0 % | 7.4 |
| 2L3-2R1-7L3-7R1-8L1-9R3-11L3-11R1-12R3 | 5.4-6.9 | 1.4-2.6 | 3 % | 6.9 |
| 3R2-10R2 | 3.6-4.8 | 2.7-2.8 | 17 % | 3.0 |
| L | 2.4-3.4 | 1.3-2.2 | 9 % | 2.3 |
| C | 4.1-5.7 | 0.4-1.9 | 30 % | 2.4 |
| stick | 2.0-2.1 | 0.9-1.1 | 0 % | 2.0 |

- **Better shapes exist.** The best one is a loosely bent stick, five quarter turns from straight, with a narrowest width of
  18 cm. It does not depend on which side it lies on, nor on friction, mass or servo strength.
- **Open, slightly bent shapes beat compact ones.** Median best speed: about 4 cm/s for random walks and flat shapes,
  1.4 for compact ones, whose joints are mostly blocked.
- **Named shapes** (screening, 2 turns): Snowflake 4.2 cm/s, but only in some directions; Cobra 2.6; Cat 2.1; Wolf 0.5; the
  Ball does not move at all (2 of 4 possible spins work, 0.01 cm/s). None can go in every direction. Wolf and Cat cannot
  be folded from the stick with sharp edges anyway.

**Steering check** (`train/spin_steer.py`): a table of the measured spins, two spins of lookahead, no learning, 40
goals 50 cm away:

| Shape | Reached | Time | Speed covered |
|---|---|---|---|
| 2L3-2R1-7L3-... | 40/40 | 25 s | 2.0 cm/s |
| 3L1-6L3-7R1-11L1-12L1 | 40/40 | 31 s | 1.6 cm/s |
| stick | 37/40 | 26 s | 1.7 cm/s |
| C | 37/40 | 48 s | 1.0 cm/s |
| 3R2-10R2 | 33/40 | 47 s | 1.0 cm/s |
| L | 24/40 | 44 s | 1.1 cm/s |

A full turn moves the best shape by up to 30 cm, so over 50 cm it cannot use its speed; the learned C
is still faster there (2.6 cm/s). That is what learning on top of these shapes should improve.

Limits: only single-joint spins were tried, so gaits of several joints are missed; the screening turned each joint one way
only; the shapes were not tested at gaps.

### 4.11 RL with all joints free, from the new shapes

PPO as in 4.6 without the compactness rule, goals 15-50 cm, one run each:

- **From scratch**, starting in 3L1-6L3-7R1-11L1-12L1: flat at 18-20 % of training goals for 25k moves, stopped.
- **From the C network** (60k moves): 96 % (3L1-6L3-..., in the following "first") and 97 % (2L3-2R1-7L3-..., "second").

40 unseen goals each (`sim/runs/crawl/free/*.json`, `sim/runs/shapes/steer/`), most likely move unless noted:

| | 50 cm | 50 cm, weak servos (0.7 N m) | 50 cm, friction 0.3 | 1 m |
|---|---|---|---|---|
| C, learned (4.6) | 36/40, 17 s | 33/40, 39 s | 38/40, 18 s | 27/40, 45 s |
| first, learned | 26/40, 39 s (sampled 38/40, 42 s) | 32/40, 33 s | 33/40, 40 s | |
| second, learned | 39/40, 27 s | 34/40, 23 s | 38/40, 27 s | 17/40, 67 s |
| first, spin table, no learning | 40/40, 31 s | | | **40/40, 36 s** |
| second, spin table, no learning | 40/40, 25 s | | | 40/40, 40 s |
| C, spin table, no learning | 37/40, 48 s | | | 36/40, 88 s |

- **RL did not discover other base shapes.** With all joints free it stays near the shape it starts in, one or two joints
  changed. The search of 4.10 is the better tool for that; RL refines.
- **On short trips the learned C stays fastest; on 1 m trips the best new shape with the spin table wins**, in both
  reliability and time.
- **The networks do badly at 1 m**, twice the longest distance they trained on. Showing them a point only 45 cm ahead
  did not help (C 21/40, second 16/40), so the size of the goal distance is not the reason. A guess: on
  long trips they end up in shapes and positions that hardly occurred in training.

### 4.12 New shapes at walls and gaps, with planned spins

`rubiksnake/spins.py`, `train/spin_nav.py`. No learning. For a base shape the simulation measures once (20-35 s), for each
side it can lie on and each spin: where the centre goes, how much the robot turns, which side it ends on, and which patch of
floor it sweeps. A search (weighted A*) strings spins together so that no swept patch touches a wall, does the first
spin and plans again. If no clear way exists it allows 1 cm, then 4 cm of contact.

Same walls as in 4.8 and 4.9 (random heading, 40 runs each, at most 200 moves, 300 for the gap far to the side), "sensed" = walls
only from the robot's own distance sensors (`sim/runs/shapes/nav/*.json`; first = 3L1-6L3-7R1-11L1-12L1,
second = 2L3-2R1-7L3-7R1-8L1-9R3-11L3-11R1-12R3):

| Task | second | first | C | earlier best |
|---|---|---|---|---|
| gap 30 cm | **40/40**, 50 s | 39/40, 59 s | 39/40, 64 s | 32/40, 75 s (learned C, 4.8) |
| gap 25 cm | **40/40**, 59 s | 32/40, 95 s | 37/40, 91 s | |
| gap 20 cm | **35/40**, 87 s | 14/40, 125 s | 1/40 | |
| gap 30 cm, sensed | **40/40**, 86 s | 38/40, 94 s | 39/40, 86 s | 33/40 (4.9) |
| gap 30 cm, 30-60 cm to the side, sensed | **40/40**, 76 s | 37/40, 96 s | 36/40, 95 s | 30/40 (4.9) |
| corner, goal 20 cm from both walls | 40/40, 31 s | 40/40, 33 s | 40/40, 66 s | |
| goal behind a 30 cm box | 40/40, 47 s | 37/40, 50 s | 40/40, 59 s | 20/20 (stick, 4.3) |

- **Planning is the main gain, the shape comes second.** The same planner takes the C from 32 to 39 of 40, and even the straight stick
  passes the 30 cm gap in 40/40 runs (121 s), where it reached 0/10 with macros.
- **The second shape is the best all-rounder**: fastest in every task (level with the C at the sensed 30 cm gap) and the only one that is reliable below 30 cm. The first,
  best on open floor, is longer and gets stuck in narrow gaps. The C often loses its shape at 20 cm (19 of 40).
- **The robot's own sensors are enough** for one wall with a gap: 80/80 for the second shape, only slower (it first
  has to find out where the wall is).
- The 3 box failures of the first shape are a flaw of the test: the box was placed 9 cm inside the robot. Without them it is 37/37.
- Limits: exact position and orientation of the robot assumed (overhead camera, IMUs), one wall at a time, obstacles that do not move.
  The table comes from the same simulation as the test; a real robot would have to measure its own.

### 4.13 A network taught by the planner

`rubiksnake/imitate.py` (network), `train/teach_data.py` (examples), `train/teach_net.py` (training),
`train/spin_nav.py --net` (driving in the simulation).

The planner of 4.12 is the teacher: the network learns to pick the spin that the planner would do first. It sees the chain
(position, hinge axis and angle of every joint), the direction and distance of the goal and the map the robot has at that
moment. It does not get the spin table, so what a spin does it has to know from the examples. A spin that was just blocked is
excluded. No search while driving.

Examples need no physics (positions come from the spin table): 32,000 trips on random maps, 268,000 examples in 10 minutes
on 4 cores, 20 minutes of training. The training has **only open floor and single walls with gaps of 28-50 cm**, a part of the
wall unseen as with the robot's own sensors.

**Same shape (2L3-2R1-7L3-7R1-8L1-9R3-11L3-11R1-12R3), new situations.** Full simulation, 40 runs each
(`sim/runs/shapes/teach/eval/`), most likely spin:

| Task | In the training? | Network | Planner |
|---|---|---|---|
| gap 30 cm | yes, other walls | 40/40, 43 s | 40/40, 50 s |
| gap 30 cm, own sensors | yes, other walls | 40/40, 55 s | 40/40, 86 s |
| gap 30 cm, 30-60 cm to the side, own sensors | yes, other walls | 40/40, 62 s | 40/40, 76 s |
| gap 25 cm | narrower than trained | 40/40, 50 s | 40/40, 59 s |
| gap 20 cm | narrower than trained | 30/40, 84 s (sampled 36/40, 93 s) | 35/40, 87 s |
| goal behind a box | no | 40/40, 45 s | 40/40, 47 s |
| goal in a corner | no | 40/40, 28 s | 40/40, 31 s |
| two walls in a row, offset gaps of 30 cm | no | 37/40, 95 s | 38/40, 111 s |
| two walls, own sensors | no | 38/40, 132 s | 37/40, 176 s |

- **It generalizes to new obstacles as well as the planner does**, and needs somewhat less time. The likely reason for the time: the planner
  accepts the first good enough way and plans anew after every spin; the network learned the average of many plans.
- The robot's own sensors now go straight into a network that uses them, which reinforcement learning did not reach (4.9).

**New base shapes.** A second network, started from the first, with 410,000 examples of 64 shapes (`sim/runs/shapes/teach/shapes.txt`).
Gap of 30 cm, choices sampled (temperature 0.5), four shapes that were not in the training:

| Shape | Quarter turns to the nearest trained shape | 64 shapes | control: trained on one shape | Planner with the shape's own table |
|---|---|---|---|---|
| 3R2-9R2-12R2 | 2 | 40/40 | 13/40 | 40/40 |
| U (5R2-8L2) | 4 | 37/40 | 1/40 | 40/40 |
| C (3L2-6R2-9L2) | 4 | 29/40 | 3/40 | 39/40 |
| 3L1-6L3-7R1-11L1-12L1 | 6 | 15/40 | 0/40 | 39/40 |

- **Partly.** The network learned something about how a shape moves that carries over, but it gets worse with the distance
  to the shapes it knows. On the all-rounder, which is among the 64, it reaches 39/40.
- More shapes in training should help. So should giving the network a short measurement of the new shape (30 s in
  simulation), as the planner has. Not tried.
- One training run each; at 40 runs differences of up to about 6 are within chance.

### 4.14 One network for any base shape

`train/spin_tables.py` (measure many shapes), `train/teach_data.py --tables`, `train/teach_net.py --measured`,
`train/spin_nav.py --tables --net`.

Two networks, trained from scratch on the same 665,000 examples (72,000 planned trips, open floor and single walls) with **291 base
shapes** instead of 64:

- **any**: as in 4.13, it sees only the chain. What a spin does to an unknown shape it has to guess from similar shapes.
- **any_measured**: also gets a **measurement of the shape**: for every spin from every side the robot can lie on, how far and
  where it moves the robot, how much it turns, whether it works, and how far the robot swings out in 8 directions. That is 13
  numbers per spin, taken from the spin table.

Twelve shapes were set aside before the training (`sim/runs/shapes/teach/any_split.json`). Gap of 30 cm, full simulation, choices sampled
(temperature 0.5), results in `sim/runs/shapes/teach/eval/any/`:

| Shape (none of them in the training) | Chain only | With measurement | Planner |
|---|---|---|---|
| 3R2-9R2-12R2 | 40/40 | 40/40 | 40/40 |
| U (5R2-8L2) | 28/40 | 34/40 | 40/40 |
| C (3L2-6R2-9L2) | 34/40 | 40/40 | 39/40 |
| 3L1-6L3-7R1-11L1-12L1 | 35/40 | 40/40 | 39/40 |
| 3L2-9L2-11L2 | 19/20 | 18/20 | 14/20 |
| 4L2-5L2-5R2-11L2 | 19/20 | 20/20 | 20/20 |
| 1R2-5R2 | 17/20 | 20/20 | 20/20 |
| 4L3-4R1-9R3-11L3 | 16/20 | 20/20 | 20/20 |
| 2L3-5R1-6L1-6R3-8R1-10L3-10R3-11R1-12R1 | 6/20 | 20/20 | 20/20 |
| 2R1-6R3-8R3-12L3 | 7/20 | 12/20 | 20/20 |
| 2R3-3R3-5L1-6L1-7R3-8R3-10L1-11L1-12R3 | 3/20 | 20/20 | 20/20 |
| 5L1-6R3-11R3 | 13/20 | 18/20 | 20/20 |
| **Together** | **237/320 (74 %)** | **302/320 (94 %)** | **312/320 (98 %)** |

On paper (1,500 trips with the 12 shapes) the network picks the planner's own spin in 21 % of the cases with the chain only and in
58 % with the measurement. On its training shapes it is 58 % and 63 %.

- **With the measurement one network drives shapes it has never seen**, nearly as well as the planner. Unlike with the
  chain only, it is about equally good on all but one of them.
- **More shapes alone help only in part.** The four shapes of 4.13 went from 121/160 to 137/160, but the odd new shapes stay hard: the chain
  does not tell the network enough about how the robot will roll.
- Weak spot: 2R1-6R3-8R3-12L3 (12/20, 4 of the failures rolled into a position the table does not know). The planner has no such trouble.
- **Two walls in a row with own sensors, unseen shape**: network 13/20 (C) and 11/20 (3L1-6L3-7R1-11L1-12L1), planner 15/20 and
  16/20. New shape and new situation together is harder than either.
- On the all-rounder of 4.12, which is in the training, 36/40; the specialist of 4.13 had 40/40.
- **Price of the measurement.** The 12 shapes rest on 2 to 8 sides, mostly 3; 46 spins of about 4 s from each side are 6 to 25 minutes of
  spinning on a real robot, watched from above. Here it comes from the simulation that is also used for the test, so it is exact. How much error
  it tolerates is not tested.
- One training run each; at 20 runs differences of up to about 4 are within chance, at 40 up to about 6.

### 4.15 Realistic errors

`rubiksnake/errors.py` (the errors), `train/spin_nav.py --errors`, `train/offset_clearance.py`.

So far the robot was exactly the one in the spin table and knew exactly where it was. Here the table stays the one of the ideal robot, and the
robot that drives differs from it, drawn anew in every run. Gap of 30 cm, two shapes (all-rounder 2L3-2R1-7L3-7R1-8L1-9R3-11L3-11R1-12R3 and
3L1-6L3-7R1-11L1-12L1, which the network never saw), 20 runs each, so 40 per number; network `any_measured.pt`. Sizes are standard deviations and
my estimates of hobby parts, not measured on hardware. Results in `sim/runs/shapes/teach/eval/errors/`.

| Error | Network | Planner |
|---|---|---|
| none | 38/40 | 39/40 |
| position and heading off by 1 cm / 3° | 35/40 | 40/40 |
| 3 cm / 10° | 38/40 | 39/40 |
| 5 cm / 20° | 40/40 | 35/40 |
| floor friction 0.3 or 1.0 instead of 0.5 | 37 and 36/40 | 40 and 38/40 |
| wedges rub on each other (friction 0.2) | 37/40 | 40/40 |
| measured effect of a spin off by 1 cm / 4° | 39/40 | 38/40 |
| 3 cm / 12° | 33/40 | 22/40 |
| 6 cm / 25° | 19/40 | 5/40 |
| weak servos (1.0 instead of 1.5 N m, half as stiff, wedges 60 g) | 27/40 | 27/40 |
| zero of every servo off by 1° | 31/40 | 18/40 |
| 2° | 9/40 | 4/40 |
| 4° | 2/40 | 0/40 |
| all together, mild (1 cm / 3°, 1 cm / 4°, 1°, some friction) | 20/40 | 11/40 |
| all together, strong (3 cm / 10°, 3 cm / 12°, 2°, weak servos, random friction) | 3/40 | 0/40 |

**Where it breaks: crooked servos.** The model so far had 0.16 mm between neighbouring wedges. A robot that is slightly crooked at 23 joints then
hits itself in many spins. The remedy is space. Every wedge face moved inward, spins of ten random robots and both shapes that still work (of 160):

| Space between two faces | zeros off by 1° | 2° | 4° |
|---|---|---|---|
| 0.16 mm (so far) | 117 | 94 | 66 |
| 0.5 mm | 155 | 135 | 90 |
| 1 mm | 158 | 153 | 126 |
| 2 mm | 159 | 158 | 151 |
| 3 mm | 160 | 158 | 157 |

Driving with more space:

| Error | Space | Network | Planner |
|---|---|---|---|
| servo zeros 2° | 1 mm | 39/40 | 34/40 |
| servo zeros 4° | 1 mm | 25/40 | 14/40 |
| servo zeros 4° | 2 mm | 33/40 | 29/40 |
| weak servos | 1 mm | 39/40 | 38/40 |
| all together, mild | 1 mm | 34/40 | 37/40 |
| all together, strong | 1 mm | 29/40 | 14/40 |
| all together, strong | 2 mm | 25/40 | 16/40 |
| own sensors, no errors | 0.16 mm | 36/40 | 40/40 |
| own sensors, 3 cm / 10° | 0.16 mm | 34/40 | 37/40 |
| own sensors, all together, strong | 1 mm | 24/40 | 4/40 |

- **For a real robot: 1 to 2 mm of space between the wedges, servo zeros set to about 2°.** Then 1.0 N m servos are also enough here. Wedges
  printed without space would be the first thing to fail.
- **Position and floor are uncritical.** The robot looks again after every spin, so errors do not add up. Most of a position error that changes at every look
  averages out.
- **With strong errors the network is clearly better than the planner** (29 against 14 of 40, with own sensors 24 against 4), although it was
  never trained with errors. It is not the drawing among several spins: with always the most likely spin it
  reaches 31/40 (4.16). Why it copes better is open.
- **Correcting the table while driving** (`--learn`: after every spin the robot averages in what it saw) helps when only the
  measurement is wrong: 3 cm / 12° network 33 to 38, planner 22 to 32; 6 cm / 25° network 19 to 30, planner 5 to 16 of 40. With all strong
  errors it changes nothing (29 and 14), because the robot then sees the effect of a spin no better than it knew it.
- Not covered: play in the gears, a robot that gets stuck for good or has to recover its shape (counted as failed here), slopes and steps, delays.
  A run counts as reached when the robot truly comes within 10 cm of the goal.
- At 40 runs differences of up to about 6 are within chance.

### 4.16 The network trained with errors

`train/teach_data.py --errors`, `train/teach_net.py --errors`, `train/spin_nav.py --recover`; model `any_errors.pt`, results in
`sim/runs/shapes/teach/eval/errors_trained/`.

The same 291 shapes, walls, planned trips and network as in 4.14, trained from scratch. The planner that gives the answers knows the true
position and the true effect of every spin; the network sees both wrong, by anything from nothing to 1.5 times the strong errors of 4.15.
Servo errors are not part of the training. All tests: gap of 30 cm, choices sampled (temperature 0.5), 1 mm between the wedges when there are errors.

**First result: better decisions, but a robot that jams stays jammed.** Strong errors, two shapes of 4.15 / 11 more unseen shapes:

| | New network | Old network | Planner |
|---|---|---|---|
| two shapes of 4.15 | 55/80 | 54/80 | 30/80 |
| 11 more unseen shapes | 138/220 | 112/220 | 87/220 |

Of the new network's 107 failures 65 were robots stuck in the middle of a spin, where the test used to end. So the robot got a routine
(`--recover`): wind the joint back either way round; if that is blocked, move another joint by a quarter turn to make room, try again, put the other joint back.
Up to 8 tries, all counted in the 200 moves.

**With this routine for all three**, strong errors:

| Shape | New network | Old network | Planner |
|---|---|---|---|
| 2L3-2R1-7L3-7R1-8L1-9R3-11L3-11R1-12R3 (in the training) | 34/40 | 26/40 | 14/40 |
| 3L1-6L3-7R1-11L1-12L1 | 36/40 | 30/40 | 18/40 |
| 1R2-5R2 | 20/20 | 17/20 | 14/20 |
| 4L2-5L2-5R2-11L2 | 20/20 | 14/20 | 10/20 |
| 4L3-4R1-9R3-11L3 | 20/20 | 17/20 | 11/20 |
| 3L2-9L2-11L2 | 17/20 | 9/20 | 6/20 |
| 2R1-6R3-8R3-12L3 | 16/20 | 8/20 | 9/20 |
| 3R2-9R2-12R2 | 14/20 | 13/20 | 12/20 |
| 2L3-5R1-6L1-6R3-8R1-10L3-10R3-11R1-12R1 | 14/20 | 12/20 | 8/20 |
| 2R3-3R3-5L1-6L1-7R3-8R3-10L1-11L1-12R3 | 12/20 | 11/20 | 9/20 |
| 5L1-6R3-11R3 | 12/20 | 9/20 | 9/20 |
| U (5R2-8L2) | 11/20 | 11/20 | 7/20 |
| C (3L2-6R2-9L2) | 4/20 | 5/20 | 2/20 |
| **Together** | **230/300 (77 %)** | **182/300 (61 %)** | **129/300 (43 %)** |

Other tests of the new network:

| Test | New network | Old network | Planner |
|---|---|---|---|
| no errors, 12 unseen shapes | 226/240 | 224/240 | see 4.14 |
| no errors, two shapes of 4.15 | 39/40 | 38/40 | 39/40 |
| only the measurement wrong, 6 cm / 25° | 36/40 | 19/40 | 5/40 |
| all together, mild | 38/40 | 34/40 | 37/40 |
| strong, own sensors, with the routine | 30/40 | not run | 5/40 |

- **Training with errors helps, and costs nothing when there are none.** On paper it picks the planner's spin less often with exact values (49 % against 59 %
  on unseen shapes), but it drives through just as many gaps.
- **The routine matters as much for the new network** (193 to 230 of 300), less for the other two (166 to 182, 117 to 129), which more often run out of moves.
- **The shape still decides.** Three unseen shapes pass 20/20, the C only 4/20: it runs out of moves, in many runs after many blocked spins.
- One training run. The difference between the networks over all 300 runs is far beyond chance; for a single shape it often is not.

### 4.17 Changing the base shape on the way

`rubiksnake/shape_change.py`, `train/sill.py`, `train/shape_course.py`; results in `sim/runs/gait/`. No errors, true position known, no learning.

Marcus' question: the robot can take any shape, so does it gain from taking another one for another part of the way?

**One well-chosen shape passes narrower gaps than before.** Planned single-joint spins as in 4.12, 20 runs each (best so far: 20 cm, 35/40):

| Shape | 16 cm | 13 cm | 11.5 cm | 10 cm |
|---|---|---|---|---|
| 1R2-5L2-7L2-12R2 | 18 | **20** | 17 | 12 |
| 3R2-10R2 | 17 | 16 | 17 | not run |
| 3R2-9R2-12R2 | 19 | 15 | 5 | 6 |

**Changes are cheap.** Between 8 good shapes 462 measured changes work, with 6.3 quarter turns on average (a spin has 4); the robot moves by 8 cm.
The planner can use them like spins. On paper (12 trips each) that gains nothing at gaps: the best single shape is as short and passes as often, for every width.

**A task where shapes differ: an 8 cm sill** (two cells high). 4R2, 4L2, 3R2 and 5L2-6L2-9R2 get over it in 12 of 12 runs,
3R2-9R2-12R2 in 1 of 12. At 12 cm no shape is reliable (3 of 12 at best).

**Course with both**: sill, then a wall with a 13 cm gap:

| Shape | Reached | Time |
|---|---|---|
| 3R2-9R2-12R2 | 13/40 | |
| 3R2-9R2-12R2, changing into 3R2 at the sill and back | 37/40 | 212 s |
| **4R2 (a plain V), no change** | **39/40** | **180 s** |
| 4L2 / 3R2 | 17/20 / 16/20 | |

- **Changing shape rescues a shape that does not suit a part of the way** (13 to 37 of 40).
- **It does not beat the right single shape.** For the tasks tried so far there is one: the V. Tasks that pull further apart could still need a change.

### 4.18 Fast gaits

`rubiksnake/gait_env.py`, `gait_table.py`, `gait_steer.py`, `gait_policy.py`; `train/pair_speed.py`, `gait_eval.py`, `gait_teach.py`, `ppo_gait.py`.

So far every quarter turn took 0.5 s plus 0.5 s pause. Here 0.4 s (225° per second) and no pause. All speeds: running for 16 s in a given random direction,
12 runs. The steering looks three full turns ahead in a table of measured full turns; nothing is learned.

| Shape | One joint at a time | Up to three at once |
|---|---|---|
| **3R2** | 11.2 cm/s | **18.8 cm/s** |
| 4L2 | | 17.9 |
| 4R2 | 8.6 | 17.4 |
| 2L3-2R1-7L3-7R1-8L1-9R3-11L3-11R1-12R3 | 11.3 | 18.1 (slowest run 1.7) |
| 3L1-6L3-7R1-11L1-12L1 | 15.9 | 15.9 |

With pauses the robot made 4 to 4.5 cm/s. **Turning several joints together helps most where one joint is slow: the plain V becomes as fast as the best shapes.**

**Learning.** PPO with all joints free, or with up to three joints per step, only learned to stand still. So the network first imitates the steering, then PPO goes on from there.

Trained on 3R2 and 4R2 (400,000 steps, 27 minutes; model `sim/runs/crawl/gait/fast3.zip`), most likely choice, 24 runs each:

| | 3R2 | slowest run | 4R2 | slowest run |
|---|---|---|---|---|
| Steering from the table | 19.3 cm/s | 17.2 | 17.0 | 9.8 |
| Network after imitation | 18.7 | 10.5 | 13.4 | 0.4 |
| Network after PPO | 18.6 | 15.0 | 17.6 | 14.3 |

- **PPO removes the weak runs of the imitation and reaches the table, but does not beat it.** The speed during training was still rising slowly at the end.
- **It finds no new kind of gait**: in all 12 runs checked it is back in the base shape after every fourth step, so it still makes full turns only.
- **It knows only its two shapes**: 4L2 6.8 cm/s, 3L2 and 5R2 2.2, 2R2 0.8. The table of a new shape takes about 3 minutes to measure in simulation.
- One training run. An attempt from one-joint turns on four shapes became slower than its start and was stopped after 120,000 steps.

### 4.19 Both together

The course of 4.17 with 2 m of open floor in front of the sill. Over the open floor the robot runs, at the sill it takes single
turns, behind it the planner takes over. 20 runs each:

| | Reached | Time | of it open floor | sill | wall and goal |
|---|---|---|---|---|---|
| 4R2, with pauses | 20 | 229 s | 53 s | 52 s | 125 s |
| 4R2, no pauses, one joint | 20 | 100 s | 20 s | 26 s | 54 s |
| 3L1-6L3-7R1-11L1-12L1, no pauses, one joint | 9 | | | | |
| 3L1-6L3-7R1-11L1-12L1 on the open floor, then changing into 4R2 | 20 | 85 s | 15 s | 22 s | 48 s |
| **4R2, no pauses, three joints on the open floor** | **20** | **77 s** | 10 s | 19 s | 48 s |
| 3R2, the same | 20 | 104 s | 10 s | 24 s | 70 s |

- **Running in the open and planning near obstacles works**: a third of the time, no failure.
- **With one joint at a time changing shape pays off for the first time** (85 s against 100 s). With three joints at once the V is fast itself and the change is no longer needed.
- Most of the time now goes into the planned part at the wall, which still turns one joint at a time.
- Everything here assumes exact positions and no errors (4.15). A servo has to turn 90° in 0.4 s, endlessly in one direction.

## 5. Benchmark harness

`crawl_steer.py` is the start of a shared evaluation: one scenario per task, a fixed seed, success rate, moves,
simulated time, failed macros by cause, rescues, and a recorded run for `src/snake6.html` (goal, walls and boxes
are drawn from the replay file). Object pushing (T3) can add a scenario there.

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
| 5 ✓ | Walls and obstacles: goals next to a wall, in a corner, behind a box (`--scenario wall/corner/box`, `Physics.obstacles`) | section 4.3: 20/20 each; a box needs waypoints |
| 5b ✓ | Other base shapes (L, U, C), folding on the floor, corner and gap tests (`crawl_shapes.py`) | section 4.4: U into a corner 15/20 (stick 0/20); compact shapes hard to steer with macros |
| 5c ✓ | Two joints at once in the crawling macros (`gait_simultaneous.py`) | section 4.5: same macros 1.6× faster, but a different motion |
| 6 | T3 push an object (a box on the floor) to a target, with the same macro idea | success rate, pushes per metre |
| 7 | T5 stand up / height (cheap, shows the torque margin) | highest reachable point and tipping margin per servo strength |
| 8 ✓ | T1 learned for compact shapes: single moves chosen from pose and goal, PPO with a goal-distance curriculum | section 4.6: open 50 cm 36/40 at 2.6 cm/s; 30 cm gap 8/40 |
| 8c ✓ | Same training for the stick (`--start "" --compact 0`) | section 4.7: from scratch no progress; from the C network 18/20, 1.4 cm/s |
| 8b ✓ | Gap: onboard sensors in the observation, trained on gaps | section 4.8: C through a 30 cm gap 32/40 (goal was 8/10); without sensors 30/40 |
| 8d ✓ | Find the gap without a map: only the goal is given | section 4.9: planner on the sensor map 63/80, no sensors 50/80 |
| 8e ✓ | Search for better base shapes (single-joint spins), robustness, steering without learning | section 4.10: 3L1-6L3-7R1-11L1-12L1, 7-8 cm/s, 40/40 goals |
| 8f ✓ | RL with full freedom, starting from the best new shapes | section 4.11: 39/40 at 50 cm but slower than the C; no new shapes discovered; spin table best at 1 m |
| 8g ✓ | New shapes at walls, gaps, corner and box, with planned spins | section 4.12: 2L3-2R1-7L3-... 40/40 at 30 and 25 cm, 35/40 at 20 cm, 80/80 with own sensors |
| 8h ✓ | Network taught by the planner, generalization to new obstacles and shapes | section 4.13: new obstacles as good as the planner; unseen shapes 40, 37, 29, 15 of 40 |
| 8i ✓ | One network for any base shape | section 4.14: 12 unseen shapes, 302/320 with a measurement of the shape, 237/320 without, planner 312/320 |
| 8j ✓ | Realistic errors | section 4.15: needs 1-2 mm between the wedges; then with all strong errors network 29/40, planner 14/40 |
| 8k ✓ | Network trained with errors, routine against jams | section 4.16: strong errors, 13 shapes: new network 230/300, old 182/300, planner 129/300 |
| 8l ✓ | Changing the base shape on the way | section 4.17: rescues an unsuited shape (13 to 37 of 40), but the V 4R2 does all of it without a change (39/40) |
| 8m ✓ | Fast gaits: no pauses, several joints at once | section 4.18: V shapes 17-19 cm/s in any direction, before 4 |
| 8n ✓ | Run in the open, plan near obstacles | section 4.19: sill and 13 cm gap 20/20 in 77 s, before 229 s |
| 9 | T4 gap/tunnel | to be specified after step 6 |

## 8. Decisions

- 2027-01-02 (Marcus): try whether changing the base shape on the way gains anything (section 4.17); train fast gaits with all joints free,
  then switch to planned single joints from a known shape near corners and gaps (sections 4.18, 4.19).
- 2026-12-31 (Marcus): teach a network with the planner and see how well it generalizes (section 4.13).
- 2027-01-01 (Marcus): one network for any base shape, with more shapes and with a short measurement (section 4.14).
- 2027-01-01 (Marcus): test with realistic errors (section 4.15), then train the network with them (section 4.16).
- 2026-12-30 (Marcus): the new shapes at walls and gaps next (section 4.12).
- 2026-12-29 (Marcus): search for better base shapes, including the named ones, then RL from the best (section 4.10).
- 2026-12-29 (Marcus): the robot has to find the gap by sensing (section 4.9).
- 2026-12-29 (Marcus): sense walls and pass gaps next, with physically plausible sensors (section 4.8).
- 2026-12-28 (Marcus): the same training for the stick next (section 4.7).
- 2026-12-27 (Marcus): learned move-by-move control next (section 4.6).
- 2026-12-27 (Marcus): shapes other than the stick next (section 4.4).
- 2026-12-27 (Marcus): walls and obstacles next after the crawl baseline.
- 2026-12-27 (Marcus): crawling first. A physical robot is the eventual goal, but for now the point is to
  experiment with the form factor: how easy it is to control and how to make it do things. The floor type does
  not matter much; the area should be bounded (hence the walled arena).

## 9. Open questions

- **Q1: Next?** Recommended: T3, pushing a box, with errors switched on, with the V 4R2, because getting around now works well enough to do
  something with it. Alternatives: the fast gaits with errors switched on; several joints at once for the planner at walls too; search for the base shape that copes best with errors; checking the wedge design for a real robot (space, servo size, weight).
