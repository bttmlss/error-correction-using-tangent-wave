import re
p='vector_cascade_v2_checked.py'
s=open(p).read()
def rep(old,new,count=1):
    global s
    assert s.count(old)==count,(old[:60],s.count(old))
    s=s.replace(old,new)

rep('''    args = ap.parse_args()
    if args.cascade_guard and args.mode != "cascade":''','''    ap.add_argument("--weight-remainder", action="store_true",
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
    if args.cascade_guard and args.mode != "cascade":''')

rep('''          "| weight_decay:", args.weight_decay)
''','''          "| weight_decay:", args.weight_decay,
          "| weight_remainder:", bool(args.weight_remainder),
          "| remainder_clamp:", (args.remainder_clamp if args.remainder_clamp > 0 else "none")
          if args.weight_remainder else "off",
          "| crunch_lr:", (args.crunch_lr if args.crunch_lr is not None else args.lr)
          if args.weight_remainder else "off",
          "| crunch_layers:", args.crunch_layers if args.weight_remainder else "off")
''')

rep('''    loss_fn = nn.CrossEntropyLoss()
''','''    loss_fn = nn.CrossEntropyLoss()
    crunch_lr = args.crunch_lr if args.crunch_lr is not None else args.lr
    _w2d = [(n, p) for n, p in model.named_parameters() if p.ndim == 2]
    crunch_params = _w2d if args.crunch_layers == "all" else _w2d[-1:]
    cr = {"steps": 0, "entries": 0, "clipped": 0, "raw_max": 0.0,
          "tag_correct": 0, "tag_incorrect": 0,
          "absr_correct": 0.0, "absr_incorrect": 0.0, "delta_norm_sum": 0.0}
    cr_epoch = []
''')

rep('''                else:
                    loss = loss_fn(model(xb), yb)
                loss.backward()
''','''                else:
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
''')

rep('''                opt.step()
                n_steps += 1
''','''                opt.step()
                n_steps += 1
                if crunch_grads is not None:
                    # Weight-space injection: the remainder updates the weight
                    # matrices directly (after SGD, before cascade / guard).
                    with torch.no_grad():
                        for (_n, _p), _g in zip(crunch_params, crunch_grads):
                            _p.data.add_(_g, alpha=-crunch_lr)
                            cr["delta_norm_sum"] += float(_g.norm().item()) * crunch_lr
                    cr["steps"] += 1
''')

rep('''        if args.cascade_guard:
            extra += ", guard %d/%d reverted" % (guard_reverted, guard_checked)
''','''        if args.cascade_guard:
            extra += ", guard %d/%d reverted" % (guard_reverted, guard_checked)
        if args.weight_remainder:
            cr_epoch.append({k: cr[k] for k in ("steps", "clipped", "entries",
                                                "tag_correct", "tag_incorrect")})
            extra += ", crunch steps %d, clipped %d/%d, tagged incorrect %d" % (
                cr["steps"], cr["clipped"], cr["entries"], cr["tag_incorrect"])
''')

rep('''        "seconds": round(time.time() - t0, 1),''','''        "weight_remainder": bool(args.weight_remainder),
        "remainder_clamp": (args.remainder_clamp if args.remainder_clamp > 0 else None)
        if args.weight_remainder else None,
        "crunch_lr": crunch_lr if args.weight_remainder else None,
        "crunch_layers": args.crunch_layers if args.weight_remainder else None,
        "crunch_stats": dict(cr) if args.weight_remainder else None,
        "crunch_by_epoch": cr_epoch,
        "seconds": round(time.time() - t0, 1),''')
open(p,'w').write(s)
