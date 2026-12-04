# Dead-end curriculum + greedy evaluation during training (2026-12-03)

Question: does a targeted curriculum of dead-end states help the most-likely-action (greedy) policy,
and does annealing entropy (0.01 -> 0.002) during training reduce the greedy/sampled gap?

- `bank.json`: 565 dead ends from `train/make_deadend_bank.py` (greedy blockmem on 4000 compact_walk targets,
  seed 900000+; state from the final loop that a sampled attempt can still solve). 40 held out for greedy eval.
- `deadend`: 600k steps from `runs/history/blockmem`, 30% of episodes start in a dead end (`--dead-end-share 0.3`),
  revisit + blocked memory, entropy annealed to 0.002, greedy eval every 25k steps (`greedy.csv`).
- `control`: identical with share 0.0. **Stopped at ~350k steps by a container restart**; its 350k checkpoint is evaluated.
- `run_night.sh` reproduces both runs and the evaluation.

## Greedy success during training (30 compact targets / 40 held-out dead ends)

| Steps | deadend compact | deadend dead ends | control compact | control dead ends |
|---|---|---|---|---|
| 0 | 0.93 | 0.30 | 0.93 | 0.30 |
| 100k | 0.93 | 0.68 | 0.93 | 0.58 |
| 200k | 0.97 | 0.80 | 0.90 | 0.38 |
| 350k | 1.00 | 0.90 | 0.90 | 0.65 |
| 600k | 0.97 | 0.93 | - | - |

## Evaluation on the 139 shapes (`eval/eval.md`, best of 4 samples at T=1)

| Run | compact40 | compact3d | far + flat | total greedy | per sample compact | moves/distance compact |
|---|---|---|---|---|---|---|
| blockmem (start) | 33/40 | 19/20 | 79/79 | 131/139 | 99% / 99% | 1.39 / 1.61 |
| control (350k) | 34/40 | 17/20 | 78/79 | 129/139 | 100% / 100% | 1.36 / 1.31 |
| **deadend (600k)** | **37/40** | **19/20** | 79/79 | **135/139** | 96% / 98% | 1.52 / 1.56 |

Best of 4 samples reaches all 139 for every run.

The dead-end curriculum lifts greedy from 131 to 135/139 (compact 52 -> 56 of 60). The remaining 4 failures all end
1 move from the target. The cost is slightly longer detours on compact shapes and a slightly lower per-sample rate
(96-98%), i.e. the policy became more decisive rather than more accurate under sampling. The control shows that
training longer with entropy annealing alone does not explain the gain (dead ends 0.65 vs 0.90 at the same step).
