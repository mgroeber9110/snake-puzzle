#!/bin/bash
# Overnight: targeted dead-end curriculum + greedy evaluation + entropy annealing, and a
# control with entropy annealing only. Both from runs/history/blockmem, 600k steps.
set -x
cd "$(dirname "$0")/../.."
while pgrep -f make_deadend_bank.py >/dev/null; do sleep 30; done
COMMON="--steps 600000 --envs 4 --target-kind mix --mix near=0.2,flat=0.15,compact=0.5,named=0.15 --init runs/history/blockmem/model_final.zip --lr 2e-4 --revisit --blocked-memory --dead-ends runs/deadends/bank.json --greedy-eval 25000 --ent-end 0.002"
python train/ppo_masked.py $COMMON --dead-end-share 0.3 --out runs/deadends/deadend > runs/deadends/deadend.log 2>&1
python train/ppo_masked.py $COMMON --dead-end-share 0.0 --out runs/deadends/control > runs/deadends/control.log 2>&1
M="runs/deadends/deadend/model_final.zip runs/deadends/control/model_final.zip"
python train/evaluate_unseen.py $M --shapes runs/temperature/shapes.json --samples 4 --temperature 1.0 --out runs/deadends/eval > runs/deadends/eval.log 2>&1
echo done
