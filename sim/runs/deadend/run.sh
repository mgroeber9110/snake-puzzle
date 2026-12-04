#!/bin/bash
# Stage 5 (dead-end network): reproduces runs/deadend from runs/stage4.
#  1. blockmem: 150k steps from stage4, revisit + blocked flags kept per shape (blocked memory)
#  2. bank: states where blockmem loops with the most likely action, that sampling can still solve
#  3. deadend: 600k steps from blockmem, 30% of episodes start at a dead end, entropy annealed to 0.002
#  4. evaluation on 139 shapes (unseen 99 + compact40), most likely action + 4 samples at T=1
set -ex
cd "$(dirname "$0")/../.."
MIX="--envs 4 --target-kind mix --mix near=0.2,flat=0.15,compact=0.5,named=0.15 --lr 2e-4 --revisit --blocked-memory"
python train/ppo_masked.py $MIX --steps 150000 --init runs/stage4/model_final.zip --out runs/deadend/blockmem
python train/make_deadend_bank.py runs/deadend/blockmem/model_final.zip --targets 4000 --out runs/deadend/bank.json
python train/ppo_masked.py $MIX --steps 600000 --init runs/deadend/blockmem/model_final.zip \
    --dead-ends runs/deadend/bank.json --dead-end-share 0.3 --greedy-eval 25000 --ent-end 0.002 --out runs/deadend
python train/evaluate_unseen.py runs/stage4/model_final.zip runs/deadend/model_final.zip \
    --shapes runs/deadend/eval/shapes.json --samples 4 --temperature 1.0 --out runs/deadend/eval
