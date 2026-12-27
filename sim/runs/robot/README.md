# Robot on the floor, scripted controller (step A of docs/continuous-control.md)

`paths.json`: the paths of the stage 5 planner (`deadend`, most likely move, exact sweep) from the stick to the 139
shapes of `runs/deadend/eval` and Ball, Cobra, Snowflake (`node scripts/planner-paths.mjs > runs/robot/paths.json`;
137 of 142 reached, 3254 moves).

`summary.md` / `summary.json`: every move executed on the robot lying free on the floor (`robot_physics()`: 4 cm
cells, 50 g per wedge, gravity, floor friction 0.5, servos kp 30 N m/rad without holding spring) with the scripted
ramp of `PhysicalSnake.move`, for several stall torques. After a failed move the snake is put down afresh in the
shape after that move. `moves_1.5Nm.json` has every move at 1.5 N m (torques, roll, drift, wedges lifted).

    PYTHONPATH=. python train/robot_moves.py runs/robot/paths.json --torques 0.25 0.5 1 1.5 3 6 --out runs/robot

(the table was made in two runs, 1-6 N m and 0.25/0.5 N m; about 150 s each on 4 cores)

Causes: `torque` the joint stalled without wedge contact, `collision` stalled with wedge contact across the joint,
`drift` another joint was pushed more than 0.1 rad off, `settle` a joint was off after the snake settled.

## Step 4: the planner on the robot

`planner_eval.md` / `planner_eval.json`: the stage 5 network unchanged with `executor="robot"`
(`PYTHONPATH=. python train/robot_eval.py --out runs/robot`, 75 s on 4 cores): 141/142 shapes with the most likely
move, 142/142 best of 1+4 samples. Also writes the recorded motion of Ball, Cobra and Snowflake to
`src/replays/robot-*.json` for `src/snake6.html`.

`drift005/`: the same with `--max-drift 0.05 --no-replays` (139/142 most likely move, 142/142 best of 5; still 75 moves done that the exact sweep blocks).
