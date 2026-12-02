# Joint-move history instead of `revisit`? (2026-12-01)

Question: do the dead ends of stage 4 get rarer if the `revisit` observation is replaced by a history of the
most recently turned joints, and does attention over that history help?

## What the dead ends of stage 4 are

All 4 compact3d shapes stage 4 misses (most likely action, runs/unseen) end in a limit cycle 1-2 quarter turns from
the target, driven by **blocked** moves: e.g. `13-` blocked, `9+`, `13-` blocked, `9-`, ... The `blocked` flags are
cleared when the shape changes, so on coming back to a shape the network does not know any more that `13-` is blocked
there and tries it again. In one case it repeats one blocked move 172 times although the flag is set.

## Variants (all from runs/stage4, 150k steps, same targets, reward incl. revisit penalty, lr 2e-4)

| Run | Observation instead of / besides `revisit` |
|---|---|
| revisit | unchanged (control: only more training) |
| hist8 | `history=8` replaces `revisit`: the last 8 move attempts scattered onto the joints (age, direction, blocked) |
| attn16 | `history_tokens=16` replaces `revisit`: the last 16 attempts as tokens, joints cross-attend to them (`HistoryAttention`) |
| blockmem | `revisit` + `blocked_memory`: blocked flags are kept per shape for the whole episode |

`run_all.sh` reproduces everything. Only `blockmem/model_final.zip` is kept.

## Results (from the stick, MuJoCo, 200 steps; most likely action, in brackets best of 4 samples)

| Run | compact40 (new set) | unseen compact3d | unseen far60+far100 | unseen flat18+flat24 | total | moves/distance compact |
|---|---|---|---|---|---|---|
| stage4 | 31/40 (40) | 16/20 (20) | 40/40 | 39/39 | 126/139 | 1.32 / 1.38 |
| revisit | 33/40 (40) | 15/20 (20) | 40/40 | 39/39 | 127/139 | 1.31 / 1.39 |
| hist8 | 27/40 (40) | 11/20 (19) | 34/40 | 35/39 | 107/139 | 1.15 / 1.24 |
| attn16 | 20/40 (37) | 12/20 (20) | 37/40 | 36/39 | 105/139 | 1.08 / 1.25 |
| **blockmem** | **33/40** (40) | **19/20** (20) | 40/40 | 39/39 | **131/139** | 1.39 / 1.61 |

Training success rate at the end: revisit 0.99, hist8 0.98, attn16 0.95, blockmem 0.99.
stage4 evaluated with `blocked_memory` but not retrained: unchanged (31/40, 16/20), the network has to learn to use it.

Full tables: `compact40/eval.md`, `unseen/eval.md`.

## Follow-up (2026-12-02): attention with a shared position embedding

`--attn-tied`: joint queries and history tokens use the same position embedding and the key projection starts equal
to the query projection, so each joint attends to its own past moves from the first step (checked at init).
`run_tied.sh` reproduces it; tables in `compact40_tied/eval.md`, `unseen_tied/eval.md`.

| Run | compact40 | unseen compact3d | unseen far60+far100 | unseen flat18+flat24 | total | moves/distance compact |
|---|---|---|---|---|---|---|
| attn16tied (replaces revisit) | 20/40 (37) | 7/20 (20) | 34/40 | 36/39 | 97/139 | 1.17 / 1.33 |
| attn16tied + revisit + blocked memory | 35/40 (40) | 17/20 (20) | 39/40 | 39/39 | 130/139 | 1.81 / 1.59 |

Tied positions do not rescue attention as a replacement for `revisit` (97 vs 105 untied). On top of revisit and
blocked memory it changes nothing beyond noise (130 vs 131) and makes the detours longer.
