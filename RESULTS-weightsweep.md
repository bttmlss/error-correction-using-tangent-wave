# Weight-space remainder injection ("crunch") — clamp sweep (branch weight-space-remainder)

Working copy of the shelved /workspace/switchboard-vector (shelved code untouched). Only
claude-v2/vector_cascade_v2_checked.py changed, adding default-off flags
`--weight-remainder --remainder-clamp C --crunch-lr --crunch-layers {all,out}`.

## What was implemented
"Crunch token" is not defined anywhere on the box or in the bttmlss GitHub repos, so this is the interpretation used.
Each inner SGD step:
1. Forward → logits o. Supervised tagging against the TRUE label: correct = argmax(o)==y (counted per epoch).
2. Remainder r = clamp(softmax(o) − onehot(y), −C, C) (C<=0 → unclamped). Same rule as the LLM tangent-wave clamp_remainder and remainder-append.
3. r is back-propagated through the net as the output error (grad of sum(o·r)/B wrt the 2-D weights, i.e. delta_L=r, delta_l=(W^T delta)⊙relu').
4. After opt.step(), every 2-D weight matrix gets W -= crunch_lr · mean_b(delta_l ⊗ a_(l-1)) (crunch_lr defaults to lr). Biases are left alone. Nothing is concatenated to inputs or activations, and nothing is applied at test time (no labels reach evaluation).
5. Then cascade → guard (if on) → prune/regrow, as before.
`--crunch-layers out` applies the correction to the output matrix only.

Key fact: on this net, softmax − onehot is always within [−1, 1] (max |raw r| seen 0.99995), and it equals dCE/dlogits exactly. So for C >= 1 the crunch is an extra SGD step with the same gradient, about equal to lr 0.1 + 0.1 = 0.2. Only C < 1 actually clips (0.3–1.1% of remainder entries).

## Setup
digits, seed 7, 2048×1024, 15 epochs, batch 64, row cap 6, --cascade-from-input, --inner-loops 3, --prune-band 1e-3 --neurogenesis --prune-every-step, lr 0.1 (main sweep).
All runs used OMP_NUM_THREADS=2 (the box was shared). Thread count changes the trajectory on this chaotic setup: unpatched shelved file at lr 0.05 with 2 threads = 96.4/98.5, 525 ignitions, versus the ledger's 96.4/98.6, 444. The patched file default-off is bit-identical to the unpatched file under the same threads (runs-check/).
| run | lr | clamp | layers | final test | peak test | final train | peak train | guard reverted | clipped entries | max|raw r| | tagged incorrect | ignitions | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control_cascade_best_lr0.2 | 0.2 | None | None | 96.4 (347/360) | 97.5 (ep 9) | 99.9 | 99.9 | - | - | - | - | 890 | 26.8 |
| defaultoff_cascade_best_lr0.05 | 0.05 | None | None | 96.4 (347/360) | 96.4 (ep 9) | 98.5 | 99.0 | - | - | - | - | 525 | 98.1 |
| defaultoff_cascade_best_lr0.1 | 0.1 | None | None | 96.4 (347/360) | 96.9 (ep 9) | 99.4 | 99.5 | - | - | - | - | 625 | 96.8 |
| defaultoff_cascade_best_lr0.1_guard | 0.1 | None | None | 95.8 (345/360) | 96.9 (ep 12) | 99.4 | 99.6 | 406/1035 (39.2%) | - | - | - | 240 | 111.1 |
| ws_c0.5_lr0.05 | 0.05 | 0.5 | all | 95.8 (345/360) | 96.4 (ep 12) | 99.1 | 99.2 | - | 7401/646650 | 1.0000 | 3631 | 666 | 32.1 |
| ws_c0.5_lr0.1 | 0.1 | 0.5 | all | 95.8 (345/360) | 97.5 (ep 9) | 99.9 | 99.9 | - | 4090/646650 | 0.9999 | 2235 | 915 | 104.7 |
| ws_c0.5_lr0.1_guard | 0.1 | 0.5 | all | 96.7 (348/360) | 97.5 (ep 9) | 99.9 | 99.9 | 312/1035 (30.1%) | 3933/646650 | 1.0000 | 2122 | 581 | 130.5 |
| ws_c0.69_lr0.05 | 0.05 | 0.69 | all | 96.4 (347/360) | 96.9 (ep 9) | 99.4 | 99.5 | - | 3153/646650 | 0.9953 | 2105 | 642 | 36.7 |
| ws_c0.69_lr0.1 | 0.1 | 0.69 | all | 96.4 (347/360) | 97.5 (ep 9) | 99.9 | 99.9 | - | 2000/646650 | 0.9994 | 1562 | 857 | 94.2 |
| ws_c0.69_lr0.1_guard | 0.1 | 0.69 | all | 96.4 (347/360) | 97.8 (ep 9) | 99.9 | 99.9 | 369/1035 (35.7%) | 1921/646650 | 0.9977 | 1539 | 434 | 63.2 |
| ws_c0.7_lr0.05 | 0.05 | 0.7 | all | 96.4 (347/360) | 96.9 (ep 12) | 99.4 | 99.6 | - | 3071/646650 | 0.9941 | 2133 | 575 | 35.8 |
| ws_c0.7_lr0.1 | 0.1 | 0.7 | all | 96.4 (347/360) | 97.8 (ep 9) | 99.9 | 99.9 | - | 1925/646650 | 0.9996 | 1555 | 803 | 105.2 |
| ws_c0.7_lr0.1_guard | 0.1 | 0.7 | all | 96.1 (346/360) | 97.8 (ep 9) | 99.9 | 99.9 | 377/1035 (36.4%) | 1857/646650 | 0.9995 | 1507 | 402 | 42.7 |
| ws_c0_lr0.05 | 0.05 | None | all | 96.1 (346/360) | 96.9 (ep 9) | 99.6 | 99.6 | - | 0/646650 | 0.9949 | 1979 | 716 | 30.6 |
| ws_c0_lr0.1 | 0.1 | None | all | 96.1 (346/360) | 97.5 (ep 9) | 99.9 | 99.9 | - | 0/646650 | 0.9999 | 1470 | 885 | 114.7 |
| ws_c0_lr0.1_guard | 0.1 | None | all | 96.4 (347/360) | 97.8 (ep 9) | 99.9 | 99.9 | 375/1035 (36.2%) | 0/646650 | 0.9999 | 1427 | 480 | 35.8 |
| ws_c1.0_lr0.05 | 0.05 | 1.0 | all | 96.1 (346/360) | 96.9 (ep 9) | 99.6 | 99.6 | - | 0/646650 | 0.9949 | 1979 | 716 | 40.0 |
| ws_c1.0_lr0.1 | 0.1 | 1.0 | all | 96.1 (346/360) | 97.5 (ep 9) | 99.9 | 99.9 | - | 0/646650 | 0.9999 | 1470 | 885 | 117.1 |
| ws_c1.0_lr0.1_guard | 0.1 | 1.0 | all | 96.4 (347/360) | 97.8 (ep 9) | 99.9 | 99.9 | 375/1035 (36.2%) | 0/646650 | 0.9999 | 1427 | 480 | 45.7 |
| ws_c1.48_lr0.05 | 0.05 | 1.48 | all | 96.1 (346/360) | 96.9 (ep 9) | 99.6 | 99.6 | - | 0/646650 | 0.9949 | 1979 | 716 | 34.1 |
| ws_c1.48_lr0.1 | 0.1 | 1.48 | all | 96.1 (346/360) | 97.5 (ep 9) | 99.9 | 99.9 | - | 0/646650 | 0.9999 | 1470 | 885 | 126.4 |
| ws_c1.48_lr0.1_guard | 0.1 | 1.48 | all | 96.4 (347/360) | 97.8 (ep 9) | 99.9 | 99.9 | 375/1035 (36.2%) | 0/646650 | 0.9999 | 1427 | 480 | 41.4 |
| ws_c1.5_lr0.05 | 0.05 | 1.5 | all | 96.1 (346/360) | 96.9 (ep 9) | 99.6 | 99.6 | - | 0/646650 | 0.9949 | 1979 | 716 | 30.9 |
| ws_c1.5_lr0.1 | 0.1 | 1.5 | all | 96.1 (346/360) | 97.5 (ep 9) | 99.9 | 99.9 | - | 0/646650 | 0.9999 | 1470 | 885 | 113.8 |
| ws_c1.5_lr0.1_guard | 0.1 | 1.5 | all | 96.4 (347/360) | 97.8 (ep 9) | 99.9 | 99.9 | 375/1035 (36.2%) | 0/646650 | 0.9999 | 1427 | 480 | 38.3 |
| wsout_c0.5_lr0.1 | 0.1 | 0.5 | out | 96.1 (346/360) | 97.5 (ep 9) | 99.7 | 99.8 | - | 4078/646650 | 0.9962 | 1776 | 676 | 30.5 |
| wsout_c0.69_lr0.1 | 0.1 | 0.69 | out | 96.1 (346/360) | 96.9 (ep 9) | 99.8 | 99.8 | - | 2477/646650 | 0.9960 | 1751 | 612 | 26.3 |
| wsout_c0.7_lr0.1 | 0.1 | 0.7 | out | 96.1 (346/360) | 97.5 (ep 9) | 99.8 | 99.8 | - | 2386/646650 | 0.9956 | 1742 | 654 | 28.1 |
| wsout_c0_lr0.1 | 0.1 | None | out | 96.7 (348/360) | 97.2 (ep 9) | 99.8 | 99.9 | - | 0/646650 | 0.9960 | 1698 | 607 | 29.5 |
| wsout_c1.0_lr0.1 | 0.1 | 1.0 | out | 96.7 (348/360) | 97.2 (ep 9) | 99.8 | 99.9 | - | 0/646650 | 0.9960 | 1698 | 607 | 26.6 |
| wsout_c1.48_lr0.1 | 0.1 | 1.48 | out | 96.7 (348/360) | 97.2 (ep 9) | 99.8 | 99.9 | - | 0/646650 | 0.9960 | 1698 | 607 | 29.1 |
| wsout_c1.5_lr0.1 | 0.1 | 1.5 | out | 96.7 (348/360) | 97.2 (ep 9) | 99.8 | 99.9 | - | 0/646650 | 0.9960 | 1698 | 607 | 27.2 |
