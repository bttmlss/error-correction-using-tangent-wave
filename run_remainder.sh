#!/usr/bin/env bash
# Remainder-append variant runs (branch remainder-append). Seed 7, digits, sequential.
set -e
export OMP_WAIT_POLICY=PASSIVE  # same 8 threads (bit-identical results), avoids spin-wait stalls when the box is shared
cd "$(dirname "$0")"
V=./venv-torch/bin/python
V2=claude-v2/vector_cascade_v2_checked.py
B="--dataset digits --hidden 2048,1024 --row-cap 6 --epochs 15 --seed 7 --batch 64"
C="--mode cascade --cascade-from-input --inner-loops 3 --prune-band 1e-3 --neurogenesis --prune-every-step"
mkdir -p runs-remainder logs
run() { name=$1; shift; [ -f runs-remainder/$name.json ] && { echo "skip $name"; return; }; echo ">> $name"; $V "$@" --out runs-remainder/$name.json > logs/$name.log 2>&1; }
# default-off check on the patched file (must equal 96.4 / 98.6)
run patched_defaultoff_cascade_best_lr0.05 $V2 $B $C --lr 0.05
# baselines at lr 0.1 (not in ledger for float nets)
run cascade_best_lr0.1 $V2 $B $C --lr 0.1
run plain_n3_lr0.1 $V2 $B --mode plain --inner-loops 3 --lr 0.1
for LR in 0.1 0.05; do
  for T in label self; do
    run rem_${T}_cascade_best_lr$LR $V2 $B $C --lr $LR --remainder-append --remainder-target $T
    run rem_${T}_cascade_best_lr${LR}_guard $V2 $B $C --lr $LR --remainder-append --remainder-target $T --cascade-guard
    run rem_${T}_plain_n3_lr$LR $V2 $B --mode plain --inner-loops 3 --lr $LR --remainder-append --remainder-target $T
  done
done
run cascade_best_lr0.1_guard $V2 $B $C --lr 0.1 --cascade-guard
echo ALL_DONE
