#!/bin/bash
# Follow-up: attention with a position embedding shared by joint queries and history tokens.
set -x
cd "$(dirname "$0")/../.."
COMMON="--steps 150000 --envs 4 --target-kind mix --mix near=0.2,flat=0.15,compact=0.5,named=0.15 --init runs/stage4/model_final.zip --lr 2e-4"
python train/ppo_masked.py $COMMON --out runs/history/attn16tied --history-tokens 16 --attn-tied --revisit-penalty > runs/history/attn16tied.log 2>&1
python train/ppo_masked.py $COMMON --out runs/history/attn16tied_blockmem --history-tokens 16 --attn-tied --revisit --blocked-memory > runs/history/attn16tied_blockmem.log 2>&1
M="runs/history/attn16tied/model_final.zip runs/history/attn16tied_blockmem/model_final.zip"
python train/evaluate_unseen.py $M --shapes runs/history/compact40/shapes.json --samples 4 --out runs/history/compact40_tied > runs/history/eval_compact40_tied.log 2>&1
python train/evaluate_unseen.py $M --shapes runs/unseen/shapes.json --samples 4 --out runs/history/unseen_tied > runs/history/eval_unseen_tied.log 2>&1
echo done
