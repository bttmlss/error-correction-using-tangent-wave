"""Vector-switch cascade (Adrian's idea), same training setup as scale.py.

No per-parameter switchboard. Flip decisions happen only at the vector level.
A vector is one row of a 2-D weight matrix (one neuron's incoming weights).
Its signal is the row mean. Biases are never flipped.

Trigger: snapshot weights before opt.step. After the step, any row whose
mean changed sign (old mean != 0) is a vector switch. The switching row
is left as SGD made it.

Cascade (domino): a switch knocks over adjacent rows i-1 and i+1 in the
same matrix (no wrap). Knocked rows get row *= -1. Immediate neighbors
always fall (unless they are themselves a trigger this step, or already
flipped this step). Further propagation in the same direction continues
only while the next neighbor is "fragile": |row mean| < the layer's
median |row mean|, both computed from the pre-update snapshot (start of
the step). A knocked row only propagates if its own mean actually flipped
(mean was not 0). The chain stops at the first non-fragile row or the
edge. Each row flips at most once per step; trigger rows are never flipped
by a cascade. Cascades do not create new same-step triggers. No budget.
Triggers in a layer are processed in increasing row index.

These choices are the defined interpretation of Adrian's idea used here.

Plain mode is unmodified full-precision SGD (should match 86.9% test).


Datasets:
  - digits: sklearn 8x8 digits, built in, no download (local smoke test).
  - mnist: torchvision if present, else the official MNIST npz mirror
    (storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz).

Optional flags (default off, earlier runs stay reproducible):
  --prune-zeros: after cascade processing in any step where at least one
    cascade fired, sweep each 2-D weight matrix for exact zeros (w == 0.0)
    and prune them. row *= -1 never creates zeros, so the count may be 0.
    Also logs how many weights have |w| < 1e-6 and < 1e-4 at the end
    (context only; those are not pruned).
  --neurogenesis: immediately regrow every pruned weight from the layer's
    PyTorch default init, U(-1/sqrt(fan_in), 1/sqrt(fan_in)), using a
    separate torch.Generator seeded at seed+1000 so the main RNG stream
    is untouched. The layer keeps its full width. The row-cap count of
    the regrown weight's row is unchanged.
  --prune-band T: like --prune-zeros, but prune any 2-D weight with |w| < T
    (default off). The mask is taken once per sweep; a just-regrown value
    is checked again only at the next sweep. If both flags are set,
    --prune-band is used.
  --prune-layers I,J,...: restrict pruning/regrowth to the given 2-D weight
    matrices, indexed in module order starting at 0 (default: all 2-D
    layers, so earlier runs stay unchanged). Example: --prune-layers 1
    is the middle matrix of a 3-layer net (512→256 when --hidden 512,256).
    Cascades still run in every layer. Indices out of range are an error.
  --ignite-cap K: at most K rows across the whole net may start a cascade
    in one step (default 0 = off). Extra uncapped triggers are suppressed.
  --critical-mass K: an uncapped mean-sign-change row may ignite only if
    at least K of its individual weights also changed sign in that SGD
    step (default 0 = off). sign(0) = 0, so 0↔nonzero counts as a flip
    and 0→0 does not. Blocked rows keep their SGD update, start no
    cascade, and are not charged against the row cap.
  --prune-every-step: run the prune/grow sweep after every training step,
    not only after steps where a cascade fired (default off). Requires
    --prune-band or --prune-zeros. Earlier runs stay unchanged.
  --prune-persist N: a weight is pruned only after it has been inside the
    prune band (or exactly zero, if using --prune-zeros) for N consecutive
    training steps (default 0 = off). A per-weight counter increments
    when the weight is inside the rule after cascade processing, and
    resets when it leaves the band or is pruned/regrown. Requires
    --prune-band or --prune-zeros. Earlier runs stay unchanged.
  --regrow-grad: RigL-style regrowth (default off). Current neurogenesis
    replaces a pruned weight in place with a random draw, so "where to
    grow" is not a separate choice. This flag instead keeps pruned
    weights as a masked-zero pool (they are re-zeroed after each SGD
    step and stay out of the live net until unmasked). Each sweep, for
    every 2-D matrix, k newly pruned weights join the pool, then k pool
    members with the largest |gradient| from that step are unmasked and
    set to 0 so the next SGD step picks their sign. Ties break by
    smaller flat index. pruned = grown per matrix. Because the net
    starts dense, the pool after a sweep is typically empty again (the
    k just-pruned weights are the only candidates, so they are grown
    back as zeros). Persistent end-of-sweep sparsity would require
    growing fewer than we prune. Does not use the neurogenesis
    generator. Requires --prune-band or --prune-zeros. Earlier runs
    stay unchanged.
  --regrow-protect N: a weight that was just regrown cannot be pruned
    for the next N training steps (default 0 = off). A per-weight
    countdown is set to N on grow (random neurogenesis or --regrow-grad)
    and ticks down each subsequent SGD step. Protected weights still
    receive SGD updates and can still be flipped by cascades. Persist
    streaks do not increment while a weight is protected, so --prune-persist
    does not pre-charge during the protected window. Requires
    --prune-band or --prune-zeros and --neurogenesis or --regrow-grad.
    Earlier runs stay unchanged.
  --seed-row {first,out}: each step, after a full backward pass, apply
    the SGD update only to the single row in that layer with the largest
    gradient L2 norm (ties: smaller row index) and to that row's bias.
    All other weights and biases get no SGD update. In cascade mode
    that row is force-ignited: it bypasses the mean-sign-change and
    critical-mass tests, still respects --row-cap (if the top row is
    capped, use the next-largest uncapped row; if every row is capped,
    skip the update and the ignition). The cascade then follows the
    usual same-layer rules. `first` is layers.0.weight; `out` is the
    last 2-D matrix. Default off. Earlier runs stay unchanged.
  --seed-param {first,out}: like --seed-row, but SGD updates only the
    single weight in that layer with the largest |gradient| (ties:
    smaller flat / row-major index). No other weights or biases are
    updated. The row containing that weight is force-ignited, with the
    same cap fallback (largest-|grad| weight whose row is uncapped).
    Default off. Cannot be combined with --seed-row. Earlier runs stay
    unchanged.
  --cascade-from-input: only the first 2-D weight matrix (the layer next
    to the inputs, layers.0.weight) may ignite a cascade. Per-step
    order is unchanged: (1) forward pass, (2) regular full-net
    backprop + SGD, (3) cascade starting at the input-adjacent layer
    and processed in layer order toward the output, (4) prune/regrow
    sweep after the cascade, as before. The existing cascade is
    same-layer only (adjacent rows in one matrix, no wrap, no
    cross-layer knock), so this flag does not add later-layer spread:
    later layers still get their usual SGD updates, but a
    mean-sign-change there never starts a cascade. Within the first
    layer, neighbor knock-on is unchanged. Default off. Earlier runs
    stay unchanged.
  --inner-loops N (default 1): per batch repeat N times on the SAME batch:
    forward, backprop + SGD, then (cascade mode) the cascade. The
    prune/regrow sweep and persist/protect bookkeeping run once per batch,
    after the N repeats. Row-cap counts accumulate across repeats. In
    plain mode this is N SGD repeats per batch. n_steps in the JSON /
    prune_events counts SGD repeats; prune_by_step has one entry per
    batch. N=1 is the old behavior.
  --prune-noflip [W] (default off; bare flag means W=23, one epoch): a
    per-weight counter of consecutive SGD steps with no torch.sign
    change (0<->nonzero counts as a change; row-flips from the cascade
    count). A weight whose counter reaches W is pruned (set to 0) and,
    with --neurogenesis, immediately regrown from U(+-1/sqrt(fan_in)).
    The counter resets when the weight flips or is regrown (its stored
    sign becomes the regrown value's sign). With --prune-band the rule
    is the union (|w| < band OR no-flip for W steps). Requires
    --neurogenesis; not combinable with --prune-zeros, --prune-persist,
    --regrow-grad, --regrow-protect.
  --prune-stretch [FRAC] (default off; bare flag: FRAC=0.01) with
    --stretch-window W (default 23 = one epoch of optimizer batches):
    the opposite of the near-zero band. For each 2-D weight, accumulate
    sum |Δw| over every SGD update (inner-loop repeats included) plus
    cascade flips (a flip of w contributes |2w|). Every W optimizer-
    batch steps, prune the top FRAC of weights *per layer* by that
    accumulated movement (set to 0), regrow the same count with
    --neurogenesis, then reset all accumulators. Newly regrown weights
    start at 0 movement. Ties go to the smaller flat index. Requires
    --neurogenesis; not combinable with --prune-band, --prune-zeros,
    --prune-noflip, --prune-persist, --regrow-grad, --regrow-protect.
    Accuracy is logged immediately before each stretch sweep.
  --cascade-active-only [FRAC] (default off; bare flag: FRAC=0):
    requires --cascade-from-input. A hidden row is active if its
    post-ReLU activation was > 0 on at least FRAC of the examples in
    the forward pass that preceded this step's backprop (FRAC=0 means
    at least one example). Output rows (no ReLU) are always active.
    Triggers: layer-0 mean-sign-change AND the trigger row is active.
    Sideways knocks treat an inactive neighbour as a wall. Forward
    knocks (if --cascade-forward) pick top-K by |W[:, j]| among active
    eligible rows only (fallthrough, not the default strict skip).
  --cascade-forward [--forward-k K]: requires --cascade-from-input.
    Adds a forward jump to the input-start cascade. Triggers stay
    layer-0 only and the sideways domino in layer 0 is unchanged. Every
    layer-0 row that is a trigger or was knocked sideways this step
    knocks forward into layer 1: the K rows (default K=2) of layer 1
    with the largest |W1[:, j]| (j = that layer-0 row's index; row
    flips never change |W|, so this equals pre-cascade ranking). The
    K are taken strictly: a chosen row that already flipped this step
    or sits at the row cap is skipped, not replaced. Each remaining
    one gets row *= -1 (and counts one cap participation). A
    forward-knocked row whose mean was not 0 before the knock then
    knocks forward again the same way into the next layer using its
    own index as the column, down to the output layer. No sideways
    spread in layers 1+; forward knocks never trigger anything; every
    row flips at most once per step. Default off.

Usage:
  python vector_cascade.py --dataset digits --mode plain --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 3 --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 512,256 --prune-zeros --neurogenesis --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 512,256 --prune-band 1e-3 --neurogenesis --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 512,256 --prune-band 1e-3 --neurogenesis --prune-layers 1 --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 512,256 --ignite-cap 3 --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 512,256 --critical-mass 3 --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 1024,512 --critical-mass 3 --prune-band 1e-3 --neurogenesis \
      --prune-every-step --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 2048,1024 --prune-band 1e-3 --neurogenesis --prune-every-step \
      --prune-persist 5 --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 2048,1024 --prune-band 1e-3 --neurogenesis --prune-every-step \
      --regrow-grad --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 2048,1024 --prune-band 1e-3 --neurogenesis --prune-every-step \
      --regrow-protect 5 --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 2048,1024 --prune-band 1e-3 --neurogenesis --prune-every-step \
      --seed-row out --epochs 15
  python vector_cascade.py --dataset digits --mode cascade --row-cap 6 \
      --hidden 2048,1024 --cascade-from-input --epochs 15
Writes results JSON to --out (default vector_results_<dataset>_<mode>.json).
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn


def load_digits():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    d = load_digits()
    X = d.data.astype(np.float32) / 16.0
    y = d.target.astype(np.int64)
    return train_test_split(X, y, test_size=0.2, random_state=7)


def load_mnist():
    try:
        from torchvision import datasets

        tr = datasets.MNIST(root="./data", train=True, download=True)
        te = datasets.MNIST(root="./data", train=False, download=True)
        Xtr = tr.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
        ytr = tr.targets.numpy().astype(np.int64)
        Xte = te.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
        yte = te.targets.numpy().astype(np.int64)
        return Xtr, Xte, ytr, yte
    except Exception as e:
        print("torchvision path failed (%s), using npz mirror" % e)
        import urllib.request

        url = ("https://storage.googleapis.com/tensorflow/"
               "tf-keras-datasets/mnist.npz")
        urllib.request.urlretrieve(url, "./mnist.npz")
        z = np.load("./mnist.npz")
        Xtr = z["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
        ytr = z["y_train"].astype(np.int64)
        Xte = z["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
        yte = z["y_test"].astype(np.int64)
        return Xtr, Xte, ytr, yte


class Net(nn.Module):
    def __init__(self, in_dim, hidden=(128, 64), out_dim=10):
        super().__init__()
        sizes = [in_dim] + list(hidden) + [out_dim]
        self.layers = nn.ModuleList(
            nn.Linear(sizes[i], sizes[i + 1])
            for i in range(len(sizes) - 1))

    def forward(self, x, record_hidden=False):
        hidden = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
                if record_hidden:
                    hidden.append(x)
        if record_hidden:
            return x, hidden
        return x



def row_means(w):
    return w.mean(dim=1)


def hidden_activity_masks(model, hidden_acts, frac):
    """Post-ReLU activity masks for each 2-D weight matrix.

    A hidden-layer row is active if its post-ReLU value was > 0 on at
    least `frac` of the batch (`frac == 0` means at least one example,
    i.e. a strictly positive share). The output layer has no ReLU and
    is treated as entirely active.
    """
    names = [n for n, p in model.named_parameters() if p.ndim == 2]
    if len(hidden_acts) != len(names) - 1:
        raise ValueError("expected %d hidden activations, got %d"
                         % (len(names) - 1, len(hidden_acts)))
    masks, fracs = {}, {}
    with torch.no_grad():
        params = dict(model.named_parameters())
        for i, name in enumerate(names):
            n_rows = int(params[name].shape[0])
            if i == len(names) - 1:
                dev = hidden_acts[0].device if hidden_acts else "cpu"
                m = torch.ones(n_rows, dtype=torch.bool, device=dev)
            else:
                share = (hidden_acts[i] > 0).float().mean(dim=0)
                m = (share > 0) if frac <= 0 else (share >= frac)
                if int(m.numel()) != n_rows:
                    raise ValueError("activation width %d != %s rows %d"
                                     % (int(m.numel()), name, n_rows))
            masks[name] = m
            fracs[name] = float(m.float().mean().item())
    return masks, fracs


def apply_vector_cascade(model, before, counts=None, row_cap=0, ignite_cap=0,
                         critical_mass=0, force_ignite=None,
                         from_input=False, forward=False, forward_k=2,
                         active_masks=None):
    """Apply Adrian's vector-switch cascade. Returns a stats dict for this step.

    Interpretation (also in RESULTS.md):
      - Vector = one row; signal = row mean. Biases ignored.
      - Trigger if sign(mean) changed and old mean != 0. Trigger row is not flipped.
      - Median |row mean| and fragility use the pre-update snapshot.
      - Immediate neighbors i+/-1 always fall (no wrap), except trigger rows,
        rows already flipped this step, and rows that have already hit row_cap.
      - Further neighbors fall only if fragile: |snapshot mean| < layer median
        of |snapshot means|. Chain stops at first non-fragile row, the edge,
        or a capped row (a "wall"), including when that row is an immediate
        neighbour.
      - Propagation in a direction continues only if the just-knocked row's
        mean actually flipped (its mean was not 0 before the knock).
      - Each row flips at most once per step. Same-step cascade-induced mean
        flips are not new triggers. Triggers processed in increasing row
        index, layers in module order. No wrap.
      - Optional --row-cap N (default 0 = unlimited): each row may take part
        in at most N events (being a trigger, or being cascade-flipped).
        A trigger that would be the Nth event still counts and still fires.
        After that the row is frozen: later mean-sign changes are not
        switches, and the row cannot be knocked (it is a wall, including
        as an immediate neighbour). SGD still updates its weights.
      - Optional --ignite-cap K (default 0 = unlimited): at most K rows
        across the whole net (all layers combined) may start a cascade in
        one step. Uncapped SGD mean-sign-change rows are the candidates.
        If there are more than K, the K with the largest |post-SGD row mean|
        ignite (ties broken by layer order, then row index). The rest are
        suppressed: their SGD update stands, they start no cascade, and
        they do not count toward their row cap. They are also not knocked
        by an allowed cascade this step, so that update stands. Already-
        capped mean-sign changes are ignored as before and are not
        candidates. Rows flipped inside an allowed cascade are not
        ignitions and are not limited by this cap.
      - Optional --critical-mass K (default 0 = off): an uncapped row
        whose mean changed sign under SGD may ignite only if at least K
        of its individual weights also changed sign in that same SGD
        update. Signs are compared with torch.sign, so sign(0) = 0:
        0↔nonzero counts as a flip and 0→0 does not (zeros are a third
        sign state). A blocked row's SGD update stands, it starts no
        cascade, it is not charged against the row cap, and it is not
        knocked by an allowed cascade this step. Already-capped rows
        are ignored as before and are not candidates. Rows flipped
        inside a cascade are not gated. If both flags are set,
        critical-mass is applied first, then ignite-cap among the
        survivors.
      - Optional from_input (--cascade-from-input): only the first 2-D
        weight matrix may ignite. Later-layer mean-sign-changes are
        not candidates; they do not start a cascade and are not
        charged against the row cap. Cascades remain same-layer:
        a first-layer ignition still knocks adjacent first-layer
        rows, but never a later matrix.
      - Optional active_masks (--cascade-active-only FRAC): a hidden
        row is active if its post-ReLU activation was > 0 on at least
        FRAC of the examples in the forward pass that preceded this
        step's backprop (FRAC=0: at least one example). Output rows
        (no ReLU) are always active. A layer-0 mean-sign-change may
        ignite only if that row is active. Sideways knocks treat an
        inactive row as a wall (the chain stops; the row is not
        flipped). Forward knocks, when this is on, pick the top-K by
        |W[:, j]| among *active and eligible* rows only (not already
        flipped this step, not at the row cap) — a fallthrough to the
        next-best active eligible row, unlike the default strict skip.
    """
    stats = {
        "triggers": 0,          # ignitions allowed (start a cascade, or would)
        "cascades": 0,          # triggers that flipped at least one row
        "cascade_sizes": [],    # rows flipped per such cascade
        "rows_flipped": 0,
        "weights_flipped": 0,
        "ignored": 0,           # mean-sign changes ignored because row was already capped
        "cascades_hit_wall": 0, # cascades that stopped at a capped row in at least one direction
        "ignitions": 0,
        "suppressed": 0,        # uncapped triggers held back by ignite-cap
        "candidates": 0,        # uncapped SGD mean-sign changes this step
        "blocked_crit": 0,      # candidates blocked by critical-mass
        "sign_flip_counts": [], # per-candidate SGD weight sign-flip counts
        "zero_involved_sign_flips": 0,  # flips among candidates that touch 0
        "ignite_cap_bound": False,  # passed-crit candidates > ignite_cap
        "forced_ignitions": 0,  # 1 if force_ignite started an ignition
        "skipped_later_sign_changes": 0,  # later-layer SGD mean-sign-changes ignored by from_input
        "skipped_inactive_triggers": 0,
        "sideways_skipped_inactive": 0,
        "forward_skipped_inactive": 0,
        "layers": [],
    }

    def is_capped(name, j):
        return (row_cap > 0 and counts is not None
                and int(counts[name][j].item()) >= row_cap)

    # Phase 1: collect post-SGD candidates across all layers, before any
    # cap increments or cascade flips.
    packed = []
    candidates = []  # (abs_post_mean, layer_ord, row_i, name)
    with torch.no_grad():
        layer_ord = 0
        for name, p in model.named_parameters():
            if p.ndim != 2:
                continue
            old = before[name]
            old_mean = row_means(old)
            new_mean = row_means(p.data)
            abs_old = old_mean.abs()
            median = float(abs_old.median().item()) if old_mean.numel() else 0.0
            fragile = abs_old < median
            raw = (torch.sign(old_mean) != torch.sign(new_mean)) & (old_mean != 0)
            n_rows, fan_in = int(p.shape[0]), int(p.shape[1])
            ignored = 0
            cand_idx = []
            skipped_later = 0
            skipped_inactive = 0
            # sign(0)=0: 0↔nonzero is a flip, 0→0 is not.
            sign_old = torch.sign(old)
            sign_new = torch.sign(p.data)
            w_flips = (sign_old != sign_new).sum(dim=1)
            z_flips = (((old == 0) | (p.data == 0)) & (sign_old != sign_new)).sum(dim=1)
            for i in torch.where(raw)[0].tolist():
                if from_input and layer_ord > 0:
                    # Later layers may not ignite; SGD update stands.
                    skipped_later += 1
                    continue
                if (active_masks is not None
                        and not bool(active_masks[name][i].item())):
                    skipped_inactive += 1
                    continue
                if is_capped(name, i):
                    ignored += 1
                else:
                    cand_idx.append(i)
                    n_flips = int(w_flips[i].item())
                    candidates.append((
                        float(new_mean[i].abs().item()),
                        layer_ord,
                        i,
                        name,
                        n_flips,
                    ))
                    stats["sign_flip_counts"].append(n_flips)
                    stats["zero_involved_sign_flips"] += int(z_flips[i].item())
            stats["skipped_later_sign_changes"] += skipped_later
            stats["skipped_inactive_triggers"] += skipped_inactive
            packed.append({
                "name": name, "p": p, "n_rows": n_rows, "fan_in": fan_in,
                "median": median, "fragile": fragile, "ignored": ignored,
                "cand_idx": cand_idx, "layer_ord": layer_ord,
                "skipped_later": skipped_later,
                "skipped_inactive_triggers": skipped_inactive,
            })
            layer_ord += 1

        n_cand = len(candidates)
        if critical_mass > 0:
            passed = [t for t in candidates if t[4] >= critical_mass]
            blocked_keys = {(t[3], t[2]) for t in candidates if t[4] < critical_mass}
        else:
            passed = list(candidates)
            blocked_keys = set()
        if ignite_cap > 0 and len(passed) > ignite_cap:
            # Largest |post-SGD row mean| first; ties by layer then index.
            ranked = sorted(passed, key=lambda t: (-t[0], t[1], t[2]))
            allowed_keys = {(t[3], t[2]) for t in ranked[:ignite_cap]}
            stats["ignite_cap_bound"] = True
        else:
            allowed_keys = {(t[3], t[2]) for t in passed}

        if force_ignite is not None:
            fname, frow = force_ignite
            if (active_masks is not None
                    and not bool(active_masks[fname][frow].item())):
                pass  # inactive seed row: do not force-ignite
            elif not is_capped(fname, frow):
                key = (fname, frow)
                if key not in allowed_keys:
                    allowed_keys.add(key)
                    blocked_keys.discard(key)
                    for L0 in packed:
                        if L0["name"] == fname and frow not in L0["cand_idx"]:
                            L0["cand_idx"].append(frow)
                            break
                stats["forced_ignitions"] = 1

        # Phase 2: increment caps and run cascades for allowed ignitions only.
        for L in packed:
            name, p = L["name"], L["p"]
            n_rows, fan_in = L["n_rows"], L["fan_in"]
            fragile = L["fragile"]
            trig_idx = sorted(i for i in L["cand_idx"] if (name, i) in allowed_keys)
            blocked_idx = [i for i in L["cand_idx"] if (name, i) in blocked_keys]
            supp_idx = [i for i in L["cand_idx"]
                        if (name, i) not in allowed_keys
                        and (name, i) not in blocked_keys]
            # Nth participation as a trigger still counts and still fires.
            if counts is not None:
                for i in trig_idx:
                    counts[name][i] += 1
            # Protected: ignitions, ignite-cap-suppressed, and crit-blocked
            # (SGD update stands for the last two).
            protected = set(trig_idx) | set(supp_idx) | set(blocked_idx)
            trigger_set = set(trig_idx)
            flipped = set()
            layer_sizes = []
            n_hit_wall = 0
            n_skip_inact = [0]

            def knock(j, _name=name, _p=p):
                _p.data[j] *= -1.0
                flipped.add(j)
                if counts is not None:
                    counts[_name][j] += 1

            def is_inactive(_name, idx):
                return (active_masks is not None
                        and not bool(active_masks[_name][idx].item()))

            def cascade_dir(i, direction, _name=name, _p=p, _n=n_rows, _frag=fragile):
                knocked = []
                j = i + direction
                if j < 0 or j >= _n:
                    return knocked, False
                if is_inactive(_name, j):
                    n_skip_inact[0] += 1
                    return knocked, True
                if j in protected or j in flipped:
                    return knocked, is_capped(_name, j)
                if is_capped(_name, j):
                    return knocked, True
                mean_before = float(_p.data[j].mean().item())
                knock(j)
                knocked.append(j)
                if mean_before == 0.0:
                    return knocked, False
                while True:
                    nxt = j + direction
                    if nxt < 0 or nxt >= _n:
                        return knocked, False
                    if is_inactive(_name, nxt):
                        n_skip_inact[0] += 1
                        return knocked, True
                    if nxt in protected or nxt in flipped:
                        return knocked, is_capped(_name, nxt)
                    if is_capped(_name, nxt):
                        return knocked, True
                    if not bool(_frag[nxt]):
                        return knocked, False
                    mean_before = float(_p.data[nxt].mean().item())
                    knock(nxt)
                    knocked.append(nxt)
                    if mean_before == 0.0:
                        return knocked, False
                    j = nxt

            for i in trig_idx:
                left, wall_l = cascade_dir(i, -1)
                right, wall_r = cascade_dir(i, +1)
                size = len(left) + len(right)
                if size:
                    layer_sizes.append(size)
                    stats["cascade_sizes"].append(size)
                if wall_l or wall_r:
                    n_hit_wall += 1
            n_trig = len(trig_idx)
            n_supp = len(supp_idx)
            n_block = len(blocked_idx)
            n_casc = len(layer_sizes)
            n_rows_flipped = len(flipped)
            n_w = n_rows_flipped * fan_in
            stats["triggers"] += n_trig
            stats["ignitions"] += n_trig
            stats["suppressed"] += n_supp
            stats["blocked_crit"] += n_block
            stats["candidates"] += n_trig + n_supp + n_block
            stats["cascades"] += n_casc
            stats["rows_flipped"] += n_rows_flipped
            stats["weights_flipped"] += n_w
            stats["ignored"] += L["ignored"]
            stats["cascades_hit_wall"] += n_hit_wall
            stats["sideways_skipped_inactive"] += n_skip_inact[0]
            L["_trig"] = list(trig_idx)
            L["_flipped"] = sorted(flipped)
            stats["layers"].append({
                "name": name,
                "n_rows": n_rows,
                "fan_in": fan_in,
                "median_abs_mean": L["median"],
                "triggers": n_trig,
                "ignitions": n_trig,
                "suppressed": n_supp,
                "blocked_crit": n_block,
                "candidates": n_trig + n_supp + n_block,
                "cascades": n_casc,
                "rows_flipped": n_rows_flipped,
                "weights_flipped": n_w,
                "ignored": L["ignored"],
                "cascades_hit_wall": n_hit_wall,
                "cascade_sizes": layer_sizes,
                "skipped_later": L.get("skipped_later", 0),
                "skipped_inactive_triggers": L.get("skipped_inactive_triggers", 0),
                "sideways_skipped_inactive": n_skip_inact[0],
            })

        # Phase 3 (optional --cascade-forward): forward jumps, layer 0 ->
        # last layer. Uses |W| of the (row-flip-invariant) weights.
        if forward and len(packed) > 1:
            src = sorted(set(packed[0]["_trig"]) | set(packed[0]["_flipped"]))
            for li in range(1, len(packed)):
                Ln = packed[li]
                nname, np_ = Ln["name"], Ln["p"]
                ent = stats["layers"][li]
                fl_n = set()
                knocked_nonzero = []
                sk_cap = 0
                sk_flip = 0
                sk_inact = 0
                n_src = len(src)
                for j in src:
                    col = np_.data[:, j].abs()
                    order = torch.sort(col, descending=True, stable=True).indices.tolist()
                    chosen = order if active_masks is not None else order[:forward_k]
                    picked = 0
                    for r in chosen:
                        if active_masks is not None and picked >= forward_k:
                            break
                        if (active_masks is not None
                                and not bool(active_masks[nname][r].item())):
                            sk_inact += 1
                            continue
                        if r in fl_n:
                            sk_flip += 1
                            continue
                        if is_capped(nname, r):
                            sk_cap += 1
                            continue
                        mean_before = float(np_.data[r].mean().item())
                        np_.data[r] *= -1.0
                        fl_n.add(r)
                        picked += 1
                        if counts is not None:
                            counts[nname][r] += 1
                        if mean_before != 0.0:
                            knocked_nonzero.append(r)
                n_f = len(fl_n)
                ent["rows_flipped"] = n_f
                ent["weights_flipped"] = n_f * Ln["fan_in"]
                ent["forward_knocks"] = n_f
                ent["forward_sources"] = n_src
                ent["forward_skipped_capped"] = sk_cap
                ent["forward_skipped_flipped"] = sk_flip
                ent["forward_skipped_inactive"] = sk_inact
                ent["forward_rows"] = sorted(fl_n) if li == len(packed) - 1 else None
                stats["rows_flipped"] += n_f
                stats["weights_flipped"] += n_f * Ln["fan_in"]
                stats["forward_knocks"] = stats.get("forward_knocks", 0) + n_f
                stats["forward_skipped_capped"] = stats.get("forward_skipped_capped", 0) + sk_cap
                stats["forward_skipped_flipped"] = stats.get("forward_skipped_flipped", 0) + sk_flip
                stats["forward_skipped_inactive"] = stats.get("forward_skipped_inactive", 0) + sk_inact
                src = knocked_nonzero
    return stats


@torch.no_grad()
def accuracy(model, X, y, device, bs=1024):
    model.eval()
    correct = 0
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i:i + bs], device=device)
        yb = torch.tensor(y[i:i + bs], device=device)
        correct += int((model(xb).argmax(1) == yb).sum().item())
    model.train()
    return correct / len(X)

def count_near_zeros(model, thresholds=(1e-6, 1e-4)):
    """Context counts of exact zeros and |w| below thresholds. Biases skipped."""
    out = {"exact_zero": 0, "n_weights": 0, "by_layer": [],
           "abs_lt_1e-6": 0, "abs_lt_1e-4": 0}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim != 2:
                continue
            w = p.data
            n = int(w.numel())
            exact = int((w == 0.0).sum().item())
            lt1 = int((w.abs() < 1e-6).sum().item())
            lt2 = int((w.abs() < 1e-4).sum().item())
            out["n_weights"] += n
            out["exact_zero"] += exact
            out["abs_lt_1e-6"] += lt1
            out["abs_lt_1e-4"] += lt2
            out["by_layer"].append({
                "name": name, "n_weights": n, "exact_zero": exact,
                "abs_lt_1e-6": lt1, "abs_lt_1e-4": lt2,
            })
    return out


def resolve_seed_layer(model, which):
    """Map --seed-row/--seed-param {first,out} to a 2-D weight name."""
    names = [n for n, p in model.named_parameters() if p.ndim == 2]
    if not names:
        raise ValueError("no 2-D weight matrices to seed")
    if which == "first":
        return names[0]
    if which == "out":
        return names[-1]
    raise ValueError("seed layer must be 'first' or 'out', got %r" % (which,))


def select_seed_row(model, layer_name, counts=None, row_cap=0):
    """Row in `layer_name` with largest grad L2; ties go to smaller index.

    Rows already at row_cap are skipped. Returns a row index, or None if
    every row is capped or the layer has no gradient.
    """
    params = dict(model.named_parameters())
    p = params[layer_name]
    if p.grad is None:
        return None
    scores = p.grad.detach().norm(p=2, dim=1)
    elig = torch.ones(p.shape[0], dtype=torch.bool, device=scores.device)
    if row_cap > 0 and counts is not None:
        elig = counts[layer_name].to(device=scores.device) < row_cap
    if not bool(elig.any()):
        return None
    s = scores.clone()
    s[~elig] = float("-inf")
    return int(torch.argmax(s).item())


def select_seed_param(model, layer_name, counts=None, row_cap=0):
    """(row, col) of the largest |grad| in an uncapped row of `layer_name`.

    Ties go to the smaller flat (row-major) index. Returns None if every
    row is capped or the layer has no gradient.
    """
    params = dict(model.named_parameters())
    p = params[layer_name]
    if p.grad is None:
        return None
    abs_g = p.grad.detach().abs()
    elig = torch.ones(p.shape[0], dtype=torch.bool, device=abs_g.device)
    if row_cap > 0 and counts is not None:
        elig = counts[layer_name].to(device=abs_g.device) < row_cap
    if not bool(elig.any()):
        return None
    flat = abs_g.reshape(-1).clone()
    row_elig = elig.unsqueeze(1).expand_as(abs_g).reshape(-1)
    flat[~row_elig] = -1.0
    idx = int(torch.argmax(flat).item())
    return divmod(idx, int(p.shape[1]))


def restrict_grads_to_seed(model, layer_name, row, col=None):
    """Zero every gradient except the seed row (and its bias) or seed weight."""
    bias_name = (layer_name[:-7] + ".bias"
                 if layer_name.endswith(".weight") else None)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            if name == layer_name:
                if col is None:
                    keep = p.grad[row].clone()
                    p.grad.zero_()
                    p.grad[row] = keep
                else:
                    val = p.grad[row, col].clone()
                    p.grad.zero_()
                    p.grad[row, col] = val
            elif col is None and bias_name is not None and name == bias_name:
                val = p.grad[row].clone()
                p.grad.zero_()
                p.grad[row] = val
            else:
                p.grad.zero_()


def apply_pruned_masks(model, active_masks, only_names=None):
    """Re-zero still-masked weights after SGD so they cannot re-enter."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim != 2:
                continue
            if only_names is not None and name not in only_names:
                continue
            live = active_masks[name]
            if bool(live.all()):
                continue
            p.data[~live] = 0.0


def update_band_persist(model, threshold, counts, only_names=None,
                        active_masks=None, protect_counts=None):
    """Increment per-weight in-band streaks; reset when a weight leaves.

    `threshold` is the prune-band T, or None for the exact-zero rule.
    Already-masked weights (the RigL pool) are skipped and kept at 0.
    Weights with a --regrow-protect countdown also do not increment.
    """
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim != 2:
                continue
            if only_names is not None and name not in only_names:
                continue
            if threshold is None:
                in_rule = (p.data == 0.0)
            else:
                in_rule = p.data.abs() < threshold
            if active_masks is not None:
                in_rule = in_rule & active_masks[name]
            # Protected (just-regrown) weights do not accrue a persist
            # streak, so --prune-persist cannot pre-charge during the
            # --regrow-protect window.
            if protect_counts is not None:
                in_rule = in_rule & (protect_counts[name] == 0)
            c = counts[name]
            c[in_rule] += 1
            c[~in_rule] = 0


def accumulate_abs_delta(model, before, move, only_names=None):
    """Add |w - before[name]| into the per-weight movement tensor."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim != 2:
                continue
            if only_names is not None and name not in only_names:
                continue
            move[name] += (p.data - before[name]).abs()


def _layer_movement_stats(move, frac, only_names=None):
    """Median / mean / max / top-FRAC threshold per 2-D matrix."""
    out = []
    with torch.no_grad():
        for name, m in move.items():
            if only_names is not None and name not in only_names:
                continue
            flat = m.reshape(-1)
            n = int(flat.numel())
            k = int(round(frac * n)) if frac else 0
            if n == 0:
                continue
            rec = {
                "name": name, "n": n, "k_top": k,
                "median": float(flat.median().item()),
                "mean": float(flat.mean().item()),
                "max": float(flat.max().item()),
                "min": float(flat.min().item()),
                "top_frac_threshold": None,
            }
            if k > 0 and k <= n:
                rec["top_frac_threshold"] = float(
                    torch.kthvalue(flat, n - k + 1).values.item())
            out.append(rec)
    return out


def sweep_prune_stretch(model, move, frac, grow=True, generator=None,
                        hits=None, only_names=None):
    """Prune the top FRAC of each 2-D layer by accumulated |Δw|.

    Matching weights are zeroed then immediately replaced if grow is
    True. All movement accumulators in the swept layers are then
    reset to 0 (including unpruned weights).
    """
    events = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim != 2:
                continue
            if only_names is not None and name not in only_names:
                continue
            m = move[name]
            n = int(m.numel())
            k = int(round(frac * n)) if frac else 0
            if k <= 0:
                m.zero_()
                continue
            pick = _topk_eligible(m, torch.ones_like(m, dtype=torch.bool), k)
            n_pick = int(pick.sum().item())
            thresh = float(m[pick].min().item()) if n_pick else None
            if hits is not None and n_pick:
                hits[name][pick] += 1
            grown = 0
            if n_pick:
                if grow:
                    fresh = _random_init_values(
                        n_pick, int(p.shape[1]), generator,
                        p.data.device, p.data.dtype)
                    p.data[pick] = fresh
                    grown = n_pick
                else:
                    p.data[pick] = 0.0
            events.append({"name": name, "n": n_pick, "grown": grown,
                           "threshold": thresh})
            m.zero_()
    return events


def update_noflip(model, counts, last_sign, only_names=None):
    """Per-weight consecutive no-sign-change streak (torch.sign compare)."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim != 2:
                continue
            if only_names is not None and name not in only_names:
                continue
            s = torch.sign(p.data)
            flipped = s != last_sign[name]
            c = counts[name]
            c[flipped] = 0
            c[~flipped] += 1
            last_sign[name] = s


def sweep_prune_noflip(model, W, counts, last_sign, band=None, grow=True,
                       generator=None, hits=None, only_names=None):
    """Prune weights whose no-flip streak >= W (optionally OR |w| < band).

    Pruned weights are regrown randomly (grow=True), their streak resets
    to 0 and their stored sign becomes the regrown value's sign.
    """
    events = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim != 2:
                continue
            if only_names is not None and name not in only_names:
                continue
            nf = counts[name] >= W
            n_nf = int(nf.sum().item())
            eligible = nf
            if band is not None:
                eligible = nf | (p.data.abs() < band)
            n = int(eligible.sum().item())
            if n == 0:
                continue
            if hits is not None:
                hits[name][eligible] += 1
            if grow:
                fresh = _random_init_values(
                    n, int(p.shape[1]), generator, p.data.device, p.data.dtype)
                p.data[eligible] = fresh
                grown = n
            else:
                p.data[eligible] = 0.0
                grown = 0
            counts[name][eligible] = 0
            last_sign[name][eligible] = torch.sign(p.data[eligible])
            events.append({"name": name, "n": n, "grown": grown,
                           "noflip": n_nf})
    return events


def _topk_eligible(score, eligible, k):
    """Bool mask of k eligible positions with largest score.

    Ties break by smaller flat index (stable argsort).
    """
    flat_s = score.reshape(-1)
    flat_e = eligible.reshape(-1)
    n_elig = int(flat_e.sum().item())
    k = min(int(k), n_elig)
    out = torch.zeros_like(flat_e)
    if k <= 0:
        return out.view_as(eligible)
    if k == n_elig:
        return eligible.clone()
    s = flat_s.clone()
    s[~flat_e] = float("-inf")
    order = torch.argsort(s, descending=True, stable=True)
    out[order[:k]] = True
    return out.view_as(eligible)


def _random_init_values(n, fan_in, generator, device, dtype):
    if generator is None:
        raise ValueError("neurogenesis requires a torch.Generator")
    bound = 1.0 / math.sqrt(fan_in)
    # CPU draw so a CUDA default generator is never touched.
    fresh = (torch.rand(n, generator=generator, dtype=torch.float32) * 2.0 - 1.0) * bound
    if device.type != "cpu":
        fresh = fresh.to(device)
    return fresh.to(dtype=dtype)


def _sweep_prune(model, in_rule_fn, grow=False, generator=None, hits=None,
                 only_names=None, persist=0, persist_counts=None,
                 regrow_grad=False, active_masks=None,
                 protect_counts=None, grown_out=None):
    """Shared prune/grow body for band and exact-zero sweeps.

    Default path (persist=0, regrow_grad=False, no protect) matches the
    original in-place prune and optional random neurogenesis.
    --regrow-grad uses a masked-zero pool and grows k members with
    largest |grad|, init 0. --regrow-protect skips weights whose
    countdown is still > 0; grown positions are recorded in grown_out
    so the caller can start their countdown.
    """
    events = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim != 2:
                continue
            if only_names is not None and name not in only_names:
                continue
            eligible = in_rule_fn(p)
            if active_masks is not None:
                eligible = eligible & active_masks[name]
            if persist > 0:
                if persist_counts is None:
                    raise ValueError("--prune-persist requires persist counters")
                eligible = eligible & (persist_counts[name] >= persist)
            if protect_counts is not None:
                eligible = eligible & (protect_counts[name] == 0)
            n = int(eligible.sum().item())
            if n == 0:
                continue
            if hits is not None:
                hits[name][eligible] += 1
            if persist_counts is not None:
                persist_counts[name][eligible] = 0
            grown = 0
            if regrow_grad:
                if active_masks is None:
                    raise ValueError("--regrow-grad requires an active mask")
                active_masks[name][eligible] = False
                p.data[eligible] = 0.0
                pool = ~active_masks[name]
                if p.grad is None:
                    score = torch.zeros_like(p.data)
                else:
                    score = p.grad.abs()
                pick = _topk_eligible(score, pool, n)
                grown = int(pick.sum().item())
                p.data[pick] = 0.0
                active_masks[name][pick] = True
                if persist_counts is not None:
                    persist_counts[name][pick] = 0
            elif grow:
                fresh = _random_init_values(
                    n, int(p.shape[1]), generator, p.data.device, p.data.dtype)
                p.data[eligible] = fresh
                grown = n
            else:
                p.data[eligible] = 0.0
            if grown_out is not None and grown:
                if regrow_grad:
                    grown_out[name] = pick
                elif grow:
                    grown_out[name] = eligible
            events.append({"name": name, "n": n, "grown": grown})
    return events


def sweep_exact_zeros(model, grow=False, generator=None, only_names=None,
                      persist=0, persist_counts=None, regrow_grad=False,
                      active_masks=None, hits=None,
                      protect_counts=None, grown_out=None):
    """Prune exact zeros (w == 0.0) in each 2-D weight matrix.

    If grow is True, replace each pruned weight immediately with a draw from
    U(-1/sqrt(fan_in), 1/sqrt(fan_in)) using `generator` (a dedicated
    torch.Generator). Biases are never touched. Returns a list of
    {name, n} for layers that had at least one exact zero.
    """
    return _sweep_prune(
        model, lambda p: p.data == 0.0, grow=grow, generator=generator,
        hits=hits, only_names=only_names, persist=persist,
        persist_counts=persist_counts, regrow_grad=regrow_grad,
        active_masks=active_masks, protect_counts=protect_counts,
        grown_out=grown_out)


def sweep_prune_band(model, threshold, grow=False, generator=None, hits=None,
                     only_names=None, persist=0, persist_counts=None,
                     regrow_grad=False, active_masks=None,
                     protect_counts=None, grown_out=None):
    """Prune 2-D weights with |w| < threshold.

    The mask is computed once on the post-cascade weights. Matching weights
    are zeroed, then immediately replaced if grow is True, with a draw from
    U(-1/sqrt(fan_in), 1/sqrt(fan_in)) using `generator`. Fresh values are
    not re-tested in this call (they wait until the next sweep). Biases are
    never touched. If `hits` is a name->int tensor map, each pruned
    position is incremented. Returns a list of {name, n} for layers that
    had at least one hit.
    """
    return _sweep_prune(
        model, lambda p, t=threshold: p.data.abs() < t, grow=grow,
        generator=generator, hits=hits, only_names=only_names,
        persist=persist, persist_counts=persist_counts,
        regrow_grad=regrow_grad, active_masks=active_masks,
        protect_counts=protect_counts, grown_out=grown_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["digits", "mnist"], default="digits")
    ap.add_argument("--mode", choices=["plain", "cascade"], required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hidden", default="128,64",
                    help="hidden layer sizes, comma-separated")
    ap.add_argument("--row-cap", type=int, default=0,
                    help="max participations per row (trigger or cascade-flip) "
                         "over the whole run; 0 = unlimited")
    ap.add_argument("--out", default=None)
    ap.add_argument("--prune-zeros", action="store_true",
                    help="after any step where at least one cascade fired, "
                         "prune exact zeros (w == 0.0) in 2-D weight matrices")
    ap.add_argument("--neurogenesis", action="store_true",
                    help="immediately regrow each pruned weight from "
                         "U(-1/sqrt(fan_in), 1/sqrt(fan_in)) using a separate "
                         "torch.Generator seeded at seed+1000")
    ap.add_argument("--prune-band", type=float, default=None,
                    help="if set, after a cascade-firing step prune 2-D "
                         "weights with |w| < T (default: off)")
    ap.add_argument("--prune-layers", default=None,
                    help="comma-separated 0-based indices of 2-D weight "
                         "matrices to prune/regrow (default: all of them)")
    ap.add_argument("--ignite-cap", type=int, default=0,
                    help="max rows that may start a cascade in one step, "
                         "global across all layers; 0 = unlimited")
    ap.add_argument("--critical-mass", type=int, default=0,
                    help="min SGD weight sign-flips in a candidate row "
                         "to ignite a cascade; 0 = off")
    ap.add_argument("--prune-every-step", action="store_true",
                    help="run the prune/grow sweep after every training "
                         "step, not only after steps where a cascade fired "
                         "(default off; requires --prune-band or --prune-zeros)")
    ap.add_argument("--prune-persist", type=int, default=0,
                    help="prune a weight only after it has been inside the "
                         "band (or exactly zero) for N consecutive steps; "
                         "0 = off (requires --prune-band or --prune-zeros)")
    ap.add_argument("--regrow-grad", action="store_true",
                    help="RigL-style grow: pruned weights form a masked-zero "
                         "pool; each sweep unmask k pool members with largest "
                         "|grad| and init them to 0 (default off; requires "
                         "--prune-band or --prune-zeros)")
    ap.add_argument("--regrow-protect", type=int, default=0,
                    help="just-regrown weights cannot be pruned for N steps "
                         "(default 0 = off; requires --prune-band or "
                         "--prune-zeros, and --neurogenesis or --regrow-grad)")
    ap.add_argument("--seed-row", choices=["first", "out"], default=None,
                    help="SGD-update only the max-grad-L2 row of this layer "
                         "(first or out) and force-ignite it in cascade mode")
    ap.add_argument("--seed-param", choices=["first", "out"], default=None,
                    help="SGD-update only the max-|grad| weight of this layer "
                         "(first or out) and force-ignite its row in cascade mode")
    ap.add_argument("--cascade-from-input", action="store_true",
                    help="only the first 2-D weight matrix (input-adjacent) "
                         "may ignite a cascade; later layers never start one "
                         "(default off)")
    ap.add_argument("--inner-loops", type=int, default=1,
                    help="repeat forward+SGD(+cascade) N times on the same "
                         "batch, then prune/regrow once (default 1)")
    ap.add_argument("--prune-noflip", type=int, nargs="?", const=23, default=0,
                    help="prune weights with no torch.sign change for W "
                         "consecutive SGD steps (bare flag: W=23); needs "
                         "--neurogenesis (default off)")
    ap.add_argument("--prune-stretch", type=float, nargs="?", const=0.01,
                    default=None,
                    help="every --stretch-window batches, prune the top FRAC "
                         "of each 2-D layer by accumulated |Δw| (bare flag: "
                         "0.01); needs --neurogenesis (default off)")
    ap.add_argument("--stretch-window", type=int, default=23,
                    help="optimizer-batch window for --prune-stretch "
                         "(default 23 = one epoch)")
    ap.add_argument("--cascade-forward", action="store_true",
                    help="requires --cascade-from-input; every flipped/triggered "
                         "layer-0 row also knocks the top --forward-k rows of "
                         "the next layer by |W[:, j]|, continuing to the "
                         "output (default off)")
    ap.add_argument("--forward-k", type=int, default=2,
                    help="rows knocked forward per source row (default 2)")
    ap.add_argument("--cascade-active-only", type=float, nargs="?", const=0.0,
                    default=None,
                    help="restrict cascade flips to rows active in the "
                         "preceding forward pass; FRAC = share of the batch "
                         "with post-ReLU > 0 (bare flag / 0 = at least one "
                         "example). Requires --cascade-from-input. Default off.")
    ap.add_argument("--lr-schedule", choices=["const", "cosine"], default="const",
                    help="per-batch lr schedule; cosine decays args.lr to ~0 over the run. "
                         "Default const (old behavior).")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="L2 weight decay passed to SGD. Default 0 (old behavior).")
    ap.add_argument("--momentum", type=float, default=0.0,
                    help="SGD momentum. In cascade mode the momentum buffer of every "
                         "row the cascade flips is negated too, so a row flip stays a "
                         "pure sign change. Default 0 (old behavior).")
    ap.add_argument("--cascade-guard", action="store_true",
                    help="after each cascade, re-check the batch loss; if it is worse "
                         "than right after the SGD step, undo the cascade (weights and "
                         "row-cap counts). Cascade mode only. Default off.")
    ap.add_argument("--weight-remainder", action="store_true",
                    help="weight-space remainder injection ('crunch'): after each SGD "
                         "step, the clamped remainder r = clamp(softmax(o) - onehot(y), "
                         "-c, c) from that step's forward is back-propagated through the "
                         "net (output error = r) and the resulting outer-product "
                         "correction is subtracted from the 2-D weight matrices: "
                         "W -= crunch_lr * mean_b(delta_l x a_(l-1)). Nothing is "
                         "concatenated to inputs or activations. Default off.")
    ap.add_argument("--remainder-clamp", type=float, default=1.0,
                    help="symmetric clamp bound c for --weight-remainder; <= 0 = unclamped.")
    ap.add_argument("--crunch-lr", type=float, default=None,
                    help="scale of the weight-space correction (default = --lr).")
    ap.add_argument("--crunch-layers", choices=["all", "out"], default="all",
                    help="which 2-D weight matrices receive the correction.")
    args = ap.parse_args()
    if args.weight_remainder and args.cascade_active_only is not None:
        raise ValueError("--weight-remainder cannot be combined with --cascade-active-only")
    if args.weight_remainder and (args.seed_row or args.seed_param):
        raise ValueError("--weight-remainder cannot be combined with --seed-row/--seed-param")
    if args.cascade_guard and args.mode != "cascade":
        raise ValueError("--cascade-guard requires --mode cascade")
    hidden = tuple(int(h) for h in args.hidden.split(","))
    if (args.prune_every_step and args.prune_band is None
            and not args.prune_zeros and not args.prune_noflip):
        raise ValueError("--prune-every-step requires --prune-band, --prune-zeros or --prune-noflip")
    if args.prune_persist < 0:
        raise ValueError("--prune-persist must be >= 0")
    if args.prune_persist and args.prune_band is None and not args.prune_zeros:
        raise ValueError("--prune-persist requires --prune-band or --prune-zeros")
    if args.regrow_grad and args.prune_band is None and not args.prune_zeros:
        raise ValueError("--regrow-grad requires --prune-band or --prune-zeros")
    if args.regrow_protect < 0:
        raise ValueError("--regrow-protect must be >= 0")
    if args.regrow_protect and args.prune_band is None and not args.prune_zeros:
        raise ValueError("--regrow-protect requires --prune-band or --prune-zeros")
    if args.regrow_protect and not args.neurogenesis and not args.regrow_grad:
        raise ValueError("--regrow-protect requires --neurogenesis or --regrow-grad")
    if args.seed_row and args.seed_param:
        raise ValueError("use only one of --seed-row and --seed-param")
    if args.cascade_forward and not args.cascade_from_input:
        raise ValueError("--cascade-forward requires --cascade-from-input")
    if args.cascade_forward and (args.seed_row or args.seed_param):
        raise ValueError("--cascade-forward cannot be combined with --seed-row/--seed-param")
    if args.forward_k < 1:
        raise ValueError("--forward-k must be >= 1")
    if args.inner_loops < 1:
        raise ValueError("--inner-loops must be >= 1")
    if args.prune_noflip < 0:
        raise ValueError("--prune-noflip must be >= 1 (0 = off)")
    if args.prune_noflip:
        if not args.neurogenesis:
            raise ValueError("--prune-noflip requires --neurogenesis")
        if (args.prune_zeros or args.prune_persist or args.regrow_grad
                or args.regrow_protect):
            raise ValueError("--prune-noflip cannot be combined with "
                             "--prune-zeros/--prune-persist/--regrow-grad/"
                             "--regrow-protect")
    if args.stretch_window < 1:
        raise ValueError("--stretch-window must be >= 1")
    if args.cascade_active_only is not None:
        if args.mode != "cascade":
            raise ValueError("--cascade-active-only requires --mode cascade")
        if not args.cascade_from_input:
            raise ValueError("--cascade-active-only requires --cascade-from-input")
        if not (0.0 <= args.cascade_active_only <= 1.0):
            raise ValueError("--cascade-active-only FRAC must be in [0, 1]")
    if args.prune_stretch is not None:
        if not (0.0 < args.prune_stretch <= 1.0):
            raise ValueError("--prune-stretch FRAC must be in (0, 1]")
        if not args.neurogenesis:
            raise ValueError("--prune-stretch requires --neurogenesis")
        if (args.prune_band is not None or args.prune_zeros
                or args.prune_noflip or args.prune_persist
                or args.regrow_grad or args.regrow_protect):
            raise ValueError("--prune-stretch cannot be combined with "
                             "--prune-band/--prune-zeros/--prune-noflip/"
                             "--prune-persist/--regrow-grad/--regrow-protect")

    if not (0.0 <= args.momentum < 1.0):
        raise ValueError("--momentum must be in [0, 1)")
    if args.weight_decay < 0:
        raise ValueError("--weight-decay must be >= 0")
    _prune_flags = (args.prune_zeros or args.prune_band is not None or args.prune_noflip
                    or args.prune_stretch is not None or args.regrow_grad)
    if args.momentum > 0 and (_prune_flags or args.seed_row or args.seed_param):
        raise ValueError("--momentum cannot be combined with prune/regrow or "
                         "--seed-row/--seed-param (stale buffers would break their semantics)")
    if args.weight_decay > 0 and (args.seed_row or args.seed_param):
        raise ValueError("--weight-decay cannot be combined with --seed-row/--seed-param "
                         "(decay would update rows the seed rule excludes)")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| dataset:", args.dataset,
          "| mode:", args.mode, "| epochs:", args.epochs, "| lr:", args.lr,
          "| row_cap:", args.row_cap or "unlimited",
          "| prune_zeros:", args.prune_zeros,
          "| prune_band:", args.prune_band if args.prune_band is not None else "off",
          "| prune_layers:", args.prune_layers if args.prune_layers is not None else "all",
          "| neurogenesis:", args.neurogenesis,
          "| ignite_cap:", args.ignite_cap or "off",
          "| critical_mass:", args.critical_mass or "off",
          "| prune_every_step:", bool(args.prune_every_step),
          "| prune_persist:", args.prune_persist or "off",
          "| regrow_grad:", bool(args.regrow_grad),
          "| regrow_protect:", args.regrow_protect or "off",
          "| seed_row:", args.seed_row or "off",
          "| seed_param:", args.seed_param or "off",
          "| cascade_from_input:", bool(args.cascade_from_input),
          "| cascade_forward:", bool(args.cascade_forward),
          "| forward_k:", args.forward_k,
          "| inner_loops:", args.inner_loops,
          "| prune_noflip:", args.prune_noflip or "off",
          "| prune_stretch:",
          args.prune_stretch if args.prune_stretch is not None else "off",
          "| stretch_window:", args.stretch_window,
          "| cascade_active_only:",
          args.cascade_active_only if args.cascade_active_only is not None else "off",
          "| cascade_guard:", bool(args.cascade_guard),
          "| lr_schedule:", args.lr_schedule,
          "| momentum:", args.momentum,
          "| weight_decay:", args.weight_decay,
          "| weight_remainder:", bool(args.weight_remainder),
          "| remainder_clamp:", (args.remainder_clamp if args.remainder_clamp > 0 else "none")
          if args.weight_remainder else "off",
          "| crunch_lr:", (args.crunch_lr if args.crunch_lr is not None else args.lr)
          if args.weight_remainder else "off",
          "| crunch_layers:", args.crunch_layers if args.weight_remainder else "off")

    Xtr, Xte, ytr, yte = (load_digits() if args.dataset == "digits"
                          else load_mnist())
    print("train", Xtr.shape, "test", Xte.shape)

    torch.manual_seed(args.seed)
    model = Net(Xtr.shape[1], hidden=hidden).to(device)
    weight_names = [n for n, p in model.named_parameters() if p.ndim == 2]
    if args.prune_layers is None:
        prune_only = None  # all 2-D layers; earlier default
    else:
        idxs = [int(x.strip()) for x in args.prune_layers.split(",") if x.strip() != ""]
        if not idxs:
            raise ValueError("--prune-layers was set but no indices were given")
        bad = [i for i in idxs if i < 0 or i >= len(weight_names)]
        if bad:
            raise ValueError(
                "--prune-layers %s out of range; this net has %d 2-D matrices "
                "(%s)" % (bad, len(weight_names), ", ".join(weight_names)))
        prune_only = {weight_names[i] for i in idxs}
        print("prune/grow restricted to:",
              ", ".join(weight_names[i] for i in idxs))
    opt = torch.optim.SGD(model.parameters(), lr=args.lr,
                          momentum=args.momentum, weight_decay=args.weight_decay)
    total_batches = args.epochs * math.ceil(len(Xtr) / args.batch)
    loss_fn = nn.CrossEntropyLoss()
    crunch_lr = args.crunch_lr if args.crunch_lr is not None else args.lr
    _w2d = [(n, p) for n, p in model.named_parameters() if p.ndim == 2]
    crunch_params = _w2d if args.crunch_layers == "all" else _w2d[-1:]
    cr = {"steps": 0, "entries": 0, "clipped": 0, "raw_max": 0.0,
          "tag_correct": 0, "tag_incorrect": 0,
          "absr_correct": 0.0, "absr_incorrect": 0.0, "delta_norm_sum": 0.0}
    cr_epoch = []

    print("before: train acc %.4f test acc %.4f"
          % (accuracy(model, Xtr, ytr, device),
             accuracy(model, Xte, yte, device)))
    t0 = time.time()
    n_steps = 0
    guard_checked = 0
    guard_reverted = 0
    epoch_test = []
    total = {
        "triggers": 0, "cascades": 0, "cascade_sizes": [],
        "rows_flipped": 0, "weights_flipped": 0,
        "ignored": 0, "cascades_hit_wall": 0,
    }
    layer_acc = None
    row_counts = {n: torch.zeros(p.shape[0], dtype=torch.int32)
                  for n, p in model.named_parameters() if p.ndim == 2}
    # Dedicated RNG for neurogenesis; created only when the flag is on so
    # the default path does not allocate or seed an extra generator.
    grow_gen = None
    if args.neurogenesis:
        grow_gen = torch.Generator()  # CPU
        grow_gen.manual_seed(args.seed + 1000)
    prune_total = 0
    grow_total = 0
    prune_by_layer = {}
    prune_events = []  # one record per (step, layer) with n > 0
    prune_by_epoch = [0] * args.epochs
    prune_by_step = []
    n_sweeps = 0
    n_steps_with_prune = 0
    prune_hits = None
    ignite_total = 0
    suppressed_total = 0
    candidates_total = 0
    steps_ignite_bound = 0
    max_candidates = 0
    ignite_by_epoch = [0] * args.epochs
    suppressed_by_epoch = [0] * args.epochs
    candidates_by_epoch = [0] * args.epochs
    bound_by_epoch = [0] * args.epochs
    max_cand_by_epoch = [0] * args.epochs
    blocked_crit_total = 0
    blocked_by_epoch = [0] * args.epochs
    all_sign_flip_counts = []
    zero_involved_sign_flips = 0
    noflip_counts = None
    noflip_last_sign = None
    noflip_eligible_total = 0
    noflip_by_epoch = [0] * args.epochs
    if args.prune_noflip:
        noflip_counts = {n: torch.zeros(tuple(p.shape), dtype=torch.int32, device=p.device)
                         for n, p in model.named_parameters() if p.ndim == 2}
        noflip_last_sign = {n: torch.sign(p.data).clone()
                            for n, p in model.named_parameters() if p.ndim == 2}
    stretch_move = None
    stretch_pre_acc = []
    stretch_movement = []
    n_batches = 0
    if args.prune_stretch is not None:
        stretch_move = {n: torch.zeros(tuple(p.shape), dtype=p.data.dtype, device=p.device)
                        for n, p in model.named_parameters() if p.ndim == 2}
    if args.prune_band is not None or args.prune_zeros or args.prune_noflip or args.prune_stretch is not None:
        prune_hits = {n: torch.zeros(tuple(p.shape), dtype=torch.int32, device=p.device)
                      for n, p in model.named_parameters() if p.ndim == 2}
    persist_counts = None
    if args.prune_persist:
        persist_counts = {n: torch.zeros(tuple(p.shape), dtype=torch.int32, device=p.device)
                          for n, p in model.named_parameters() if p.ndim == 2}
    prune_masks = None  # True = live; False = masked-zero pool
    if args.regrow_grad:
        prune_masks = {n: torch.ones(tuple(p.shape), dtype=torch.bool, device=p.device)
                       for n, p in model.named_parameters() if p.ndim == 2}
    protect_counts = None
    if args.regrow_protect:
        protect_counts = {n: torch.zeros(tuple(p.shape), dtype=torch.int32, device=p.device)
                          for n, p in model.named_parameters() if p.ndim == 2}
    persist_rule_T = args.prune_band if args.prune_band is not None else None
    seed_which = args.seed_row or args.seed_param
    seed_layer_name = (resolve_seed_layer(model, seed_which)
                       if seed_which else None)
    seed_is_param = bool(args.seed_param)
    seed_chosen_steps = 0
    seed_skipped_steps = 0
    seed_forced_total = 0
    skipped_later_total = 0
    skipped_inactive_trig_total = 0
    sideways_skipped_inactive_total = 0
    forward_skipped_inactive_total = 0
    active_frac_sum = {}
    active_frac_n = 0
    active_frac_by_epoch = {}
    active_frac_n_by_epoch = [0] * args.epochs
    if args.cascade_active_only is not None:
        for _n, _p in model.named_parameters():
            if _p.ndim == 2:
                active_frac_by_epoch[_n] = [0.0] * args.epochs
    fwd_knocks_total = 0
    fwd_skip_cap_total = 0
    fwd_skip_flip_total = 0
    fwd_by_epoch = [0] * args.epochs
    out_knocks_by_step = []
    out_cap_step = {}
    out_all_capped_step = None
    seed_row_by_step = []
    seed_col_by_step = []
    for ep in range(args.epochs):
        perm = np.random.RandomState(args.seed + ep).permutation(len(Xtr))
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            xb = torch.tensor(Xtr[idx], device=device)
            yb = torch.tensor(ytr[idx], device=device)
            batch_cascades = 0
            if args.lr_schedule == "cosine":
                _lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * n_batches / total_batches))
                for _g in opt.param_groups:
                    _g["lr"] = _lr
            for _inner in range(args.inner_loops):
                before = {n: p.data.clone()
                          for n, p in model.named_parameters() if p.ndim == 2}
                opt.zero_grad()
                step_active_masks = None
                if args.cascade_active_only is not None:
                    logits, hidden_acts = model(xb, record_hidden=True)
                    loss = loss_fn(logits, yb)
                    step_active_masks, step_fracs = hidden_activity_masks(
                        model, hidden_acts, args.cascade_active_only)
                    for _n, _f in step_fracs.items():
                        active_frac_sum[_n] = active_frac_sum.get(_n, 0.0) + _f
                        active_frac_by_epoch[_n][ep] += _f
                    active_frac_n += 1
                    active_frac_n_by_epoch[ep] += 1
                else:
                    logits = model(xb)
                    loss = loss_fn(logits, yb)
                crunch_grads = None
                if args.weight_remainder:
                    # Supervised correct/incorrect tagging + remainder vs the TRUE
                    # label (training only; never used at test time).
                    with torch.no_grad():
                        _od = logits.detach()
                        _oh = torch.nn.functional.one_hot(yb, _od.shape[1]).to(_od.dtype)
                        _raw = torch.softmax(_od, dim=1) - _oh
                        _r = (_raw.clamp(-args.remainder_clamp, args.remainder_clamp)
                              if args.remainder_clamp > 0 else _raw)
                        _ok = _od.argmax(1) == yb
                        cr["tag_correct"] += int(_ok.sum().item())
                        cr["tag_incorrect"] += int((~_ok).sum().item())
                        _ar = _r.abs().sum(1)
                        cr["absr_correct"] += float(_ar[_ok].sum().item())
                        cr["absr_incorrect"] += float(_ar[~_ok].sum().item())
                        cr["entries"] += int(_raw.numel())
                        if args.remainder_clamp > 0:
                            cr["clipped"] += int((_raw.abs() > args.remainder_clamp).sum().item())
                        cr["raw_max"] = max(cr["raw_max"], float(_raw.abs().max().item()))
                    # Back-propagate r as the output error: d/dW of sum(o*r)/B.
                    crunch_grads = torch.autograd.grad(
                        (logits * _r).sum() / logits.shape[0],
                        [p for _, p in crunch_params], retain_graph=True)
                loss.backward()
                seed_choice = None
                if seed_layer_name is not None:
                    cap_for_seed = args.row_cap if args.mode == "cascade" else 0
                    if seed_is_param:
                        pair = select_seed_param(
                            model, seed_layer_name, counts=row_counts,
                            row_cap=cap_for_seed)
                        if pair is None:
                            seed_skipped_steps += 1
                            seed_row_by_step.append(None)
                            seed_col_by_step.append(None)
                            for _n, _p in model.named_parameters():
                                if _p.grad is not None:
                                    _p.grad.zero_()
                        else:
                            seed_choice = (seed_layer_name, pair[0], pair[1])
                            restrict_grads_to_seed(
                                model, seed_layer_name, pair[0], col=pair[1])
                            seed_chosen_steps += 1
                            seed_row_by_step.append(pair[0])
                            seed_col_by_step.append(pair[1])
                    else:
                        srow = select_seed_row(
                            model, seed_layer_name, counts=row_counts,
                            row_cap=cap_for_seed)
                        if srow is None:
                            seed_skipped_steps += 1
                            seed_row_by_step.append(None)
                            seed_col_by_step.append(None)
                            for _n, _p in model.named_parameters():
                                if _p.grad is not None:
                                    _p.grad.zero_()
                        else:
                            seed_choice = (seed_layer_name, srow, None)
                            restrict_grads_to_seed(
                                model, seed_layer_name, srow, col=None)
                            seed_chosen_steps += 1
                            seed_row_by_step.append(srow)
                            seed_col_by_step.append(None)
                opt.step()
                n_steps += 1
                if crunch_grads is not None:
                    # Weight-space injection: the remainder updates the weight
                    # matrices directly (after SGD, before cascade / guard).
                    with torch.no_grad():
                        for (_n, _p), _g in zip(crunch_params, crunch_grads):
                            _p.data.add_(_g, alpha=-crunch_lr)
                            cr["delta_norm_sum"] += float(_g.norm().item()) * crunch_lr
                    cr["steps"] += 1
                mid = None
                if stretch_move is not None:
                    accumulate_abs_delta(model, before, stretch_move,
                                         only_names=prune_only)
                    if args.mode == "cascade":
                        mid = {n: p.data.clone()
                               for n, p in model.named_parameters()
                               if p.ndim == 2}
                # Per-step order: (1) forward, (2) backprop + SGD above,
                # (3) cascade here, (4) prune/regrow after the cascade
                # below. With --cascade-from-input, only the first 2-D
                # matrix may ignite; layers are still visited in input-to-
                # output order, but there is no cross-layer knock.
                if args.mode == "cascade":
                    if prune_masks is not None:
                        apply_pruned_masks(model, prune_masks, only_names=prune_only)
                    force = None
                    if seed_choice is not None:
                        force = (seed_choice[0], seed_choice[1])
                    pre_casc = ({n: p.data.clone() for n, p in model.named_parameters()
                                 if p.ndim == 2} if args.momentum > 0 else None)
                    guard_snap = None
                    if args.cascade_guard:
                        # All params (weights + biases). Cascade only writes
                        # 2-D weights, but a full snapshot is the safe revert.
                        # Prune/persist/protect/noflip/stretch state is not
                        # snapshotted: those updates run after the guard, on
                        # the post-revert or post-cascade weights.
                        guard_snap = {n: p.data.clone()
                                      for n, p in model.named_parameters()}
                        guard_counts = {n: c.clone() for n, c in row_counts.items()}
                        # This net has no dropout / batch-norm, so train vs
                        # eval is the same forward. Keep train mode to match
                        # the step's own loss.
                        with torch.no_grad():
                            guard_loss0 = float(loss_fn(model(xb), yb).item())
                    st = apply_vector_cascade(
                        model, before, counts=row_counts, row_cap=args.row_cap,
                        ignite_cap=args.ignite_cap,
                        critical_mass=args.critical_mass,
                        force_ignite=force,
                        from_input=bool(args.cascade_from_input),
                        forward=bool(args.cascade_forward),
                        forward_k=args.forward_k,
                        active_masks=step_active_masks)
                    reverted = False
                    if guard_snap is not None:
                        with torch.no_grad():
                            guard_loss1 = float(loss_fn(model(xb), yb).item())
                        guard_checked += 1
                        if guard_loss1 > guard_loss0:
                            for _n, _p in model.named_parameters():
                                _p.data.copy_(guard_snap[_n])
                            for _n, _c in guard_counts.items():
                                row_counts[_n].copy_(_c)
                            guard_reverted += 1
                            reverted = True
                    if pre_casc is not None and not reverted:
                        # A flipped row equals -(its pre-cascade row). Negate its
                        # momentum buffer so the flip is a clean sign change.
                        for _n, _p in model.named_parameters():
                            if _p.ndim != 2:
                                continue
                            _buf = opt.state[_p].get("momentum_buffer")
                            if _buf is None:
                                continue
                            _pre = pre_casc[_n]
                            _fl = (_p.data == -_pre).all(dim=1) & (_pre != 0).any(dim=1)
                            _buf[_fl] *= -1.0
                    if reverted:
                        # Weights and row-cap counts already restored.
                        # Do not credit ignitions / flips, and do not treat
                        # this inner step as a cascade-firing prune trigger.
                        if layer_acc is None and st.get("layers"):
                            layer_acc = [{"name": L["name"], "n_rows": L["n_rows"],
                                          "fan_in": L["fan_in"], "triggers": 0,
                                          "ignitions": 0, "suppressed": 0,
                                          "blocked_crit": 0, "candidates": 0,
                                          "cascades": 0, "rows_flipped": 0,
                                          "weights_flipped": 0, "ignored": 0,
                                          "cascades_hit_wall": 0, "hit_cap": 0,
                                          "skipped_later": 0,
                                          "skipped_inactive_triggers": 0,
                                          "sideways_skipped_inactive": 0,
                                          "forward_skipped_inactive": 0}
                                         for L in st["layers"]]
                        st = {"cascades": 0}
                    if not reverted:
                        total["triggers"] += st["triggers"]
                        total["cascades"] += st["cascades"]
                        total["cascade_sizes"].extend(st["cascade_sizes"])
                        total["rows_flipped"] += st["rows_flipped"]
                        total["weights_flipped"] += st["weights_flipped"]
                        total["ignored"] += st["ignored"]
                        total["cascades_hit_wall"] += st["cascades_hit_wall"]
                        ignite_total += st["ignitions"]
                        suppressed_total += st["suppressed"]
                        candidates_total += st["candidates"]
                        if st["ignite_cap_bound"]:
                            steps_ignite_bound += 1
                            bound_by_epoch[ep] += 1
                        max_candidates = max(max_candidates, st["candidates"])
                        max_cand_by_epoch[ep] = max(max_cand_by_epoch[ep], st["candidates"])
                        ignite_by_epoch[ep] += st["ignitions"]
                        suppressed_by_epoch[ep] += st["suppressed"]
                        candidates_by_epoch[ep] += st["candidates"]
                        blocked_crit_total += st["blocked_crit"]
                        blocked_by_epoch[ep] += st["blocked_crit"]
                        all_sign_flip_counts.extend(st["sign_flip_counts"])
                        zero_involved_sign_flips += st["zero_involved_sign_flips"]
                        seed_forced_total += st.get("forced_ignitions", 0)
                        skipped_later_total += st.get("skipped_later_sign_changes", 0)
                        skipped_inactive_trig_total += st.get("skipped_inactive_triggers", 0)
                        sideways_skipped_inactive_total += st.get("sideways_skipped_inactive", 0)
                        forward_skipped_inactive_total += st.get("forward_skipped_inactive", 0)
                        if layer_acc is None:
                            layer_acc = [{"name": L["name"], "n_rows": L["n_rows"],
                                          "fan_in": L["fan_in"], "triggers": 0,
                                          "ignitions": 0, "suppressed": 0,
                                          "blocked_crit": 0, "candidates": 0,
                                          "cascades": 0, "rows_flipped": 0,
                                          "weights_flipped": 0, "ignored": 0,
                                          "cascades_hit_wall": 0, "hit_cap": 0,
                                          "skipped_later": 0,
                                          "skipped_inactive_triggers": 0,
                                          "sideways_skipped_inactive": 0,
                                          "forward_skipped_inactive": 0}
                                         for L in st["layers"]]
                        for acc, L in zip(layer_acc, st["layers"]):
                            acc["triggers"] += L["triggers"]
                            acc["ignitions"] += L["ignitions"]
                            acc["suppressed"] += L["suppressed"]
                            acc["blocked_crit"] += L["blocked_crit"]
                            acc["candidates"] += L["candidates"]
                            acc["cascades"] += L["cascades"]
                            acc["rows_flipped"] += L["rows_flipped"]
                            acc["weights_flipped"] += L["weights_flipped"]
                            acc["ignored"] += L["ignored"]
                            acc["cascades_hit_wall"] += L["cascades_hit_wall"]
                            acc["skipped_later"] = acc.get("skipped_later", 0) + L.get("skipped_later", 0)
                            acc["skipped_inactive_triggers"] = acc.get("skipped_inactive_triggers", 0) + L.get("skipped_inactive_triggers", 0)
                            acc["sideways_skipped_inactive"] = acc.get("sideways_skipped_inactive", 0) + L.get("sideways_skipped_inactive", 0)
                            for _k in ("forward_knocks", "forward_sources",
                                       "forward_skipped_capped", "forward_skipped_flipped",
                                       "forward_skipped_inactive"):
                                acc[_k] = acc.get(_k, 0) + L.get(_k, 0)
                        if args.cascade_forward:
                            fwd_knocks_total += st.get("forward_knocks", 0)
                            fwd_skip_cap_total += st.get("forward_skipped_capped", 0)
                            fwd_skip_flip_total += st.get("forward_skipped_flipped", 0)
                            fwd_by_epoch[ep] += st.get("forward_knocks", 0)
                            out_ent = st["layers"][-1]
                            out_knocks_by_step.append(out_ent.get("forward_knocks", 0))
                            cts = row_counts[out_ent["name"]]
                            for _r in range(cts.numel()):
                                if _r not in out_cap_step and int(cts[_r].item()) >= args.row_cap > 0:
                                    out_cap_step[_r] = n_steps
                            if len(out_cap_step) == cts.numel() and out_all_capped_step is None:
                                out_all_capped_step = n_steps
                    # Persist / prune / protect tick run below so plain
                    # --prune-every-step controls can share the same path.
                    _cascade_step_done = True
                else:
                    _cascade_step_done = False
                    st = {"cascades": 0}

                if mid is not None:
                    accumulate_abs_delta(model, mid, stretch_move,
                                         only_names=prune_only)
                batch_cascades += st["cascades"]
                if noflip_counts is not None:
                    update_noflip(model, noflip_counts, noflip_last_sign,
                                  only_names=prune_only)

            # Persist counters follow every training step (post-cascade),
            # not only sweep steps, so N means N consecutive SGD steps.
            if persist_counts is not None:
                update_band_persist(
                    model, persist_rule_T, persist_counts,
                    only_names=prune_only, active_masks=prune_masks,
                    protect_counts=protect_counts)
            # Sweep after a cascade-firing step, or after every step
            # if --prune-every-step is set (default off). Sweep every
            # selected 2-D matrix. --prune-band, if set, takes
            # precedence over --prune-zeros. Plain mode only sweeps
            # when --prune-every-step is on.
            n_batches += 1
            want_stretch = (stretch_move is not None
                            and n_batches % args.stretch_window == 0)
            want_sweep = (
                ((args.prune_band is not None or args.prune_zeros
                  or args.prune_noflip)
                 and (batch_cascades > 0 or args.prune_every_step))
                or want_stretch)
            did_sweep = False
            evs = []
            grown_out = {}
            grow_now = bool(args.neurogenesis or args.regrow_grad)
            if want_stretch:
                pre_tr = accuracy(model, Xtr, ytr, device)
                pre_te = accuracy(model, Xte, yte, device)
                move_stats = _layer_movement_stats(
                    stretch_move, args.prune_stretch, only_names=prune_only)
                stretch_pre_acc.append({
                    "batch": n_batches, "step": n_steps, "epoch": ep + 1,
                    "train_acc": float(pre_tr), "test_acc": float(pre_te),
                })
                stretch_movement.append({
                    "batch": n_batches, "step": n_steps, "epoch": ep + 1,
                    "layers": move_stats,
                })
                print("pre-stretch sweep batch %d (epoch %d): "
                      "train acc %.4f test acc %.4f"
                      % (n_batches, ep + 1, pre_tr, pre_te))
                did_sweep = True
                evs = sweep_prune_stretch(
                    model, stretch_move, args.prune_stretch,
                    grow=True, generator=grow_gen, hits=prune_hits,
                    only_names=prune_only)
            elif want_sweep and args.prune_noflip:
                did_sweep = True
                evs = sweep_prune_noflip(
                    model, args.prune_noflip, noflip_counts, noflip_last_sign,
                    band=args.prune_band, grow=True, generator=grow_gen,
                    hits=prune_hits, only_names=prune_only)
                _nf = sum(e["noflip"] for e in evs)
                noflip_eligible_total += _nf
                noflip_by_epoch[ep] += _nf
            elif want_sweep and args.prune_band is not None:
                did_sweep = True
                evs = sweep_prune_band(
                    model, args.prune_band, grow=args.neurogenesis,
                    generator=grow_gen, hits=prune_hits,
                    only_names=prune_only,
                    persist=args.prune_persist,
                    persist_counts=persist_counts,
                    regrow_grad=args.regrow_grad,
                    active_masks=prune_masks,
                    protect_counts=protect_counts,
                    grown_out=grown_out)
            elif want_sweep and args.prune_zeros:
                did_sweep = True
                evs = sweep_exact_zeros(
                    model, grow=args.neurogenesis, generator=grow_gen,
                    only_names=prune_only,
                    persist=args.prune_persist,
                    persist_counts=persist_counts,
                    regrow_grad=args.regrow_grad,
                    active_masks=prune_masks,
                    protect_counts=protect_counts,
                    grown_out=grown_out)
            if did_sweep:
                n_sweeps += 1
                step_n = 0
                for ev in evs:
                    prune_total += ev["n"]
                    step_n += ev["n"]
                    if grow_now:
                        grow_total += ev.get("grown", ev["n"])
                    prune_by_layer[ev["name"]] = (
                        prune_by_layer.get(ev["name"], 0) + ev["n"])
                    prune_by_epoch[ep] += ev["n"]
                    prune_events.append({
                        "step": n_steps, "epoch": ep + 1,
                        "name": ev["name"], "n": ev["n"],
                    })
                prune_by_step.append(step_n)
                if step_n:
                    n_steps_with_prune += 1
            elif (_cascade_step_done or want_sweep or args.prune_every_step
                  or stretch_move is not None):
                prune_by_step.append(0)
            if protect_counts is not None:
                for _name, _c in protect_counts.items():
                    _c.sub_(1)
                    _c.clamp_(min=0)
                    if _name in grown_out and args.regrow_protect:
                        _c[grown_out[_name]] = int(args.regrow_protect)
        te = accuracy(model, Xte, yte, device)
        tr = accuracy(model, Xtr, ytr, device)
        epoch_test.append(float(te))
        extra = ""
        if (args.prune_zeros or args.prune_band is not None
                or args.prune_noflip or args.prune_stretch is not None):
            extra = ", pruned %d, grown %d, sweeps %d" % (
                prune_total, grow_total, n_sweeps)
        if args.ignite_cap > 0:
            extra += ", ignite %d, suppressed %d, bound steps %d, max cand %d" % (
                ignite_total, suppressed_total, steps_ignite_bound, max_candidates)
        if args.critical_mass > 0:
            extra += ", crit ignite %d, blocked %d / %d cand" % (
                ignite_total, blocked_crit_total, candidates_total)
        if args.cascade_guard:
            extra += ", guard %d/%d reverted" % (guard_reverted, guard_checked)
        if args.weight_remainder:
            cr_epoch.append({k: cr[k] for k in ("steps", "clipped", "entries",
                                                "tag_correct", "tag_incorrect")})
            extra += ", crunch steps %d, clipped %d/%d, tagged incorrect %d" % (
                cr["steps"], cr["clipped"], cr["entries"], cr["tag_incorrect"])
        print("epoch %d: train acc %.4f test acc %.4f "
              "(%.0fs, switches %d, cascades %d, rows %d, weights %d, "
              "ignored %d, walls %d%s)"
              % (ep + 1, tr, te, time.time() - t0,
                 total["triggers"], total["cascades"],
                 total["rows_flipped"], total["weights_flipped"],
                 total["ignored"], total["cascades_hit_wall"], extra))
    if layer_acc:
        for acc in layer_acc:
            acc["hit_cap"] = int((row_counts[acc["name"]] >= args.row_cap).sum().item()) if args.row_cap > 0 else 0
            acc["participations"] = [int(x) for x in row_counts[acc["name"]].tolist()]
    sizes = total["cascade_sizes"]
    if sizes:
        xs = sorted(sizes)
        mid = len(xs) // 2
        med = (xs[mid] if len(xs) % 2 else 0.5 * (xs[mid - 1] + xs[mid]))
        hist = {}
        for s in xs:
            hist[str(s)] = hist.get(str(s), 0) + 1
        size_stats = {
            "n": len(xs), "mean": float(sum(xs) / len(xs)),
            "median": float(med), "max": int(xs[-1]), "min": int(xs[0]),
            "histogram": {k: hist[k] for k in sorted(hist, key=int)},
        }
    else:
        size_stats = {"n": 0, "mean": None, "median": None, "max": None,
                      "min": None, "histogram": {}}
    unique_pruned = 0
    unique_by_layer = {}
    prune_times_hist = {}
    weights_pruned_more_than_once = 0
    if prune_hits is not None:
        for name, h in prune_hits.items():
            nz = int((h > 0).sum().item())
            unique_pruned += nz
            unique_by_layer[name] = nz
            if nz:
                vals, counts = torch.unique(h[h > 0], return_counts=True)
                for t, c in zip(vals.tolist(), counts.tolist()):
                    key = str(int(t))
                    prune_times_hist[key] = prune_times_hist.get(key, 0) + int(c)
            weights_pruned_more_than_once += int((h > 1).sum().item())
        prune_times_hist = {k: prune_times_hist[k]
                            for k in sorted(prune_times_hist, key=int)}
    if all_sign_flip_counts:
        sxs = sorted(all_sign_flip_counts)
        mid = len(sxs) // 2
        flip_med = (sxs[mid] if len(sxs) % 2 else 0.5 * (sxs[mid - 1] + sxs[mid]))
        flip_hist = {}
        for v in sxs:
            flip_hist[str(v)] = flip_hist.get(str(v), 0) + 1
        candidate_sign_flips = {
            "n": len(sxs),
            "mean": float(sum(sxs) / len(sxs)),
            "median": float(flip_med),
            "min": int(sxs[0]),
            "max": int(sxs[-1]),
            "n_with_0": int(sum(1 for x in sxs if x == 0)),
            "n_with_1": int(sum(1 for x in sxs if x == 1)),
            "n_with_2": int(sum(1 for x in sxs if x == 2)),
            "histogram": {k: flip_hist[k] for k in sorted(flip_hist, key=int)},
        }
    else:
        candidate_sign_flips = {
            "n": 0, "mean": None, "median": None, "min": None, "max": None,
            "n_with_0": 0, "n_with_1": 0, "n_with_2": 0, "histogram": {},
        }
    masked_at_end = 0
    masked_by_layer = {}
    masked_sparsity = 0.0
    if prune_masks is not None:
        n_w = 0
        for name, p in model.named_parameters():
            if p.ndim != 2:
                continue
            n_w += int(p.numel())
            n_m = int((~prune_masks[name]).sum().item())
            masked_by_layer[name] = n_m
            masked_at_end += n_m
        masked_sparsity = (masked_at_end / n_w) if n_w else 0.0
    res = {
        "dataset": args.dataset, "mode": args.mode,
        "hidden": list(hidden),
        "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
        "cascade_guard": bool(args.cascade_guard),
        "guard_checked": guard_checked, "guard_reverted": guard_reverted,
        "guard_revert_rate": (guard_reverted / guard_checked if guard_checked else 0.0),
        "lr_schedule": args.lr_schedule, "weight_decay": args.weight_decay,
        "momentum": args.momentum,
        "seed": args.seed, "steps": n_steps,
        "row_cap": args.row_cap,
        "ignite_cap": args.ignite_cap,
        "vector_switches": total["triggers"],
        "triggered_cascades": total["cascades"],
        "ignored_capped_triggers": total["ignored"],
        "cascades_stopped_at_wall": total["cascades_hit_wall"],
        "ignitions": ignite_total,
        "suppressed": suppressed_total,
        "candidates": candidates_total,
        "steps_ignite_cap_bound": steps_ignite_bound,
        "max_candidates_in_a_step": max_candidates,
        "ignite_by_epoch": ignite_by_epoch,
        "suppressed_by_epoch": suppressed_by_epoch,
        "candidates_by_epoch": candidates_by_epoch,
        "bound_steps_by_epoch": bound_by_epoch,
        "max_candidates_by_epoch": max_cand_by_epoch,
        "share_triggers_suppressed": (
            (suppressed_total / (ignite_total + suppressed_total))
            if (ignite_total + suppressed_total) else 0.0),
        "critical_mass": args.critical_mass,
        "blocked_crit": blocked_crit_total,
        "blocked_crit_by_epoch": blocked_by_epoch,
        "share_candidates_blocked_crit": (
            (blocked_crit_total / candidates_total) if candidates_total else 0.0),
        "zero_involved_sign_flips": zero_involved_sign_flips,
        "candidate_sign_flips": candidate_sign_flips,
        "rows_hit_cap": (int(sum((v >= args.row_cap).sum().item() for v in row_counts.values()))
                         if args.row_cap > 0 else 0),
        "rows_total": int(sum(v.numel() for v in row_counts.values())),
        "cascade_size": size_stats,
        "rows_flipped": total["rows_flipped"],
        "weights_flipped": total["weights_flipped"],
        "layer_stats": layer_acc or [],
        "prune_zeros": bool(args.prune_zeros),
        "prune_band": args.prune_band,
        "prune_every_step": bool(args.prune_every_step),
        "prune_persist": args.prune_persist,
        "regrow_grad": bool(args.regrow_grad),
        "regrow_protect": args.regrow_protect,
        "seed_row": args.seed_row,
        "seed_param": args.seed_param,
        "seed_layer_name": seed_layer_name,
        "seed_chosen_steps": seed_chosen_steps,
        "seed_skipped_steps": seed_skipped_steps,
        "seed_forced_ignitions": seed_forced_total,
        "seed_row_by_step": seed_row_by_step,
        "seed_col_by_step": seed_col_by_step,
        "cascade_from_input": bool(args.cascade_from_input),
        "inner_loops": args.inner_loops,
        "sgd_steps": n_steps,
        "prune_noflip": args.prune_noflip,
        "noflip_eligible_total": noflip_eligible_total,
        "noflip_by_epoch": noflip_by_epoch,
        "prune_stretch": args.prune_stretch,
        "stretch_window": args.stretch_window,
        "n_batches": n_batches,
        "pre_sweep_acc": stretch_pre_acc,
        "stretch_movement": stretch_movement,
        "total_2d_weights": int(sum(p.numel() for p in model.parameters() if p.ndim == 2)),
        "cascade_forward": bool(args.cascade_forward),
        "forward_k": args.forward_k,
        "forward_knocks": fwd_knocks_total,
        "forward_skipped_capped": fwd_skip_cap_total,
        "forward_skipped_flipped": fwd_skip_flip_total,
        "forward_knocks_by_epoch": fwd_by_epoch,
        "output_knocks_by_step": out_knocks_by_step,
        "output_row_cap_step": {str(k): v for k, v in sorted(out_cap_step.items())},
        "output_all_capped_step": out_all_capped_step,
        "skipped_later_sign_changes": skipped_later_total,
        "cascade_active_only": args.cascade_active_only,
        "skipped_inactive_triggers": skipped_inactive_trig_total,
        "sideways_skipped_inactive": sideways_skipped_inactive_total,
        "forward_skipped_inactive": forward_skipped_inactive_total,
        "active_frac_mean_by_layer": (
            {n: (active_frac_sum[n] / active_frac_n) for n in active_frac_sum}
            if active_frac_n else {}),
        "active_frac_by_epoch": (
            {n: [v / active_frac_n_by_epoch[i] if active_frac_n_by_epoch[i] else 0.0
                 for i, v in enumerate(vs)]
             for n, vs in active_frac_by_epoch.items()}
            if active_frac_n else {}),
        "prune_layers": args.prune_layers,
        "prune_layer_names": (sorted(prune_only) if prune_only is not None
                              else [n for n, p in model.named_parameters() if p.ndim == 2]),
        "neurogenesis": bool(args.neurogenesis),
        "weights_pruned": prune_total,
        "weights_grown": grow_total,
        "prune_by_layer": prune_by_layer,
        "prune_by_epoch": prune_by_epoch,
        "prune_by_step": prune_by_step,
        "prune_events": prune_events,
        "steps_swept": n_sweeps,
        "steps_with_prune": n_steps_with_prune,
        "unique_weights_pruned": unique_pruned,
        "unique_by_layer": unique_by_layer,
        "repeat_prunes": prune_total - unique_pruned,
        "weights_pruned_more_than_once": weights_pruned_more_than_once,
        "prune_times_histogram": prune_times_hist,
        "near_zero_end": count_near_zeros(model),
        "masked_at_end": masked_at_end,
        "masked_by_layer": masked_by_layer,
        "masked_sparsity": masked_sparsity,
        "train_acc": accuracy(model, Xtr, ytr, device),
        "test_acc": accuracy(model, Xte, yte, device),
        "epoch_test_acc": epoch_test,
        "weight_remainder": bool(args.weight_remainder),
        "remainder_clamp": (args.remainder_clamp if args.remainder_clamp > 0 else None)
        if args.weight_remainder else None,
        "crunch_lr": crunch_lr if args.weight_remainder else None,
        "crunch_layers": args.crunch_layers if args.weight_remainder else None,
        "crunch_stats": dict(cr) if args.weight_remainder else None,
        "crunch_by_epoch": cr_epoch,
        "seconds": round(time.time() - t0, 1),
    }
    out = args.out or f"vector_results_{args.dataset}_{args.mode}.json"
    json.dump(res, open(out, "w"), indent=2)
    print("RESULT:", json.dumps(res))
    print("wrote", out)


if __name__ == "__main__":
    main()
