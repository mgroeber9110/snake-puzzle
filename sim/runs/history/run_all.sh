#!/bin/bash
# Comparison of loop-avoiding observations, all warm-started from stage4 with the same
# targets, reward (incl. revisit penalty), learning rate and number of steps.
set -x
cd "$(dirname "$0")/../.."
COMMON="--steps 150000 --envs 4 --target-kind mix --mix near=0.2,flat=0.15,compact=0.5,named=0.15 --init runs/stage4/model_final.zip --lr 2e-4"
python train/ppo_masked.py $COMMON --out runs/history/revisit --revisit > runs/history/revisit.log 2>&1
python train/ppo_masked.py $COMMON --out runs/history/hist8 --history 8 --revisit-penalty > runs/history/hist8.log 2>&1
python train/ppo_masked.py $COMMON --out runs/history/attn16 --history-tokens 16 --revisit-penalty > runs/history/attn16.log 2>&1
python train/ppo_masked.py $COMMON --out runs/history/blockmem --revisit --blocked-memory > runs/history/blockmem.log 2>&1
M="runs/stage4/model_final.zip runs/history/revisit/model_final.zip runs/history/hist8/model_final.zip runs/history/attn16/model_final.zip runs/history/blockmem/model_final.zip"
python train/evaluate_unseen.py $M --shapes runs/history/compact40/shapes.json --samples 4 > runs/history/eval_compact40.log 2>&1
python train/evaluate_unseen.py $M --shapes runs/unseen/shapes.json --samples 4 --out runs/history/unseen > runs/history/eval_unseen.log 2>&1
echo done
