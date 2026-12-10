#!/usr/bin/env bash
# Weight-space remainder injection ("crunch") clamp sweep. Branch weight-space-remainder.
# Seed 7, digits, best cascade setup, sequential.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
V=/workspace/switchboard-vector-remainder/venv-torch/bin/python
V2=claude-v2/vector_cascade_v2_checked.py
B="--dataset digits --hidden 2048,1024 --row-cap 6 --epochs 15 --seed 7 --batch 64"
C="--mode cascade --cascade-from-input --inner-loops 3 --prune-band 1e-3 --neurogenesis --prune-every-step"
mkdir -p runs-weightsweep logs-weightsweep
run() { name=$1; shift; [ -f runs-weightsweep/$name.json ] && { echo "skip $name"; return; }; echo ">> $name $(date +%T)"; $V "$@" --out runs-weightsweep/$name.json > logs-weightsweep/$name.log 2>&1; }
# default-off checks: must equal 96.4/98.6 (lr 0.05) and 96.1/99.4 (lr 0.1, from remainder branch)
run defaultoff_cascade_best_lr0.05 $V2 $B $C --lr 0.05
run defaultoff_cascade_best_lr0.1 $V2 $B $C --lr 0.1
run defaultoff_cascade_best_lr0.1_guard $V2 $B $C --lr 0.1 --cascade-guard
CLAMPS="0.5 0.69 0.7 1.0 1.48 1.5 0"
for c in $CLAMPS; do run ws_c${c}_lr0.1 $V2 $B $C --lr 0.1 --weight-remainder --remainder-clamp $c; done
for c in $CLAMPS; do run ws_c${c}_lr0.1_guard $V2 $B $C --lr 0.1 --weight-remainder --remainder-clamp $c --cascade-guard; done
# control: clamp>=1 should equal plain SGD at lr 0.1+0.1=0.2 (r = exact CE gradient wrt logits)
run control_cascade_best_lr0.2 $V2 $B $C --lr 0.2
# secondary: output-layer-only injection, and lr 0.05 (the lr the 96.4 baseline used)
for c in $CLAMPS; do run wsout_c${c}_lr0.1 $V2 $B $C --lr 0.1 --weight-remainder --remainder-clamp $c --crunch-layers out; done
for c in $CLAMPS; do run ws_c${c}_lr0.05 $V2 $B $C --lr 0.05 --weight-remainder --remainder-clamp $c; done
echo ALL_DONE
