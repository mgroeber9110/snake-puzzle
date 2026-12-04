# Stage 5: blocked memory + dead-end curriculum

The network used by default in `src/snake5.html` (`src/models/deadend.json`). `run.sh` reproduces it from stage 4.

Two changes against stage 4, both found in the experiments of PR #10 (branch `claude/joint-history-deadends`,
which keeps all variants tried, including a joint-move history and attention, which did not help):

1. **Blocked memory** (`--blocked-memory`): the `blocked` observation flags are kept per shape for the whole
   episode instead of being cleared whenever the shape changes. Stage 4's failures were loops 1-2 moves from the
   target in which the network came back to a shape and tried the same blocked move again; now it sees at once
   that the move was blocked there. The observation layout is unchanged, only its content.
2. **Dead-end curriculum** (`--dead-ends`, `train/make_deadend_bank.py`): states where the network loops with the
   most likely action, from 4000 generated compact targets, kept if a sampled attempt still reaches the target.
   565 dead ends (`bank.json`); 40 are held out, 30% of the training episodes start at one of the others. The
   entropy bonus is annealed from 0.01 to 0.002, and the most likely action is evaluated every 25k steps
   (`greedy.csv`: 30 compact targets from the stick / 40 held-out dead ends).

## Result (139 shapes: `runs/unseen` 99 + 40 further compact shapes, `eval/eval.md`)

| Network | compact40 | compact3d | far + flat | total (most likely action) | moves / distance compact |
|---|---|---|---|---|---|
| stage 4 | 31/40 | 16/20 | 79/79 | 126/139 | |
| blocked memory, 150k | 33/40 | 19/20 | 79/79 | 131/139 | 1.39 / 1.61 |
| **deadend** | **37/40** | **19/20** | 79/79 | **135/139** | 1.52 / 1.56 |

Best of 4 samples at T=1 reaches all 139. The 4 remaining failures end 1 move from the target. A control run
with the same settings but no dead-end starts was at 0.65 on the held-out dead ends after 350k steps, against
0.90 with them, so the gain comes from the curriculum, not from longer training or the lower entropy.
Cost: slightly longer detours on compact shapes; a single sample at T=1 succeeds 96-98% (before: 99%).
