import json, glob, os, re
rows = []
for f in sorted(glob.glob("runs-weightsweep/*.json")):
    d = json.load(open(f)); n = os.path.basename(f)[:-5]
    log = open("logs-weightsweep/%s.log" % n).read()
    trs = [float(x) for x in re.findall(r"train acc ([0-9.]+)", log)]
    et = d["epoch_test_acc"]; pk = max(et); pe = et.index(pk) + 1
    cs = d.get("crunch_stats") or {}
    clip = ("%d/%d" % (cs["clipped"], cs["entries"])) if cs else "-"
    g = ("%d/%d (%.1f%%)" % (d["guard_reverted"], d["guard_checked"], 100 * d["guard_revert_rate"])) if d["cascade_guard"] else "-"
    rows.append((n, d["lr"], d.get("remainder_clamp"), d.get("crunch_layers"),
                 "%.1f (%d/360)" % (100 * d["test_acc"], round(d["test_acc"] * 360)),
                 "%.1f (ep %d)" % (100 * pk, pe), "%.1f" % (100 * d["train_acc"]),
                 "%.1f" % (100 * max(trs)) if trs else "-", g, clip,
                 "%.4f" % cs["raw_max"] if cs else "-",
                 cs.get("tag_incorrect", "-"), d.get("ignitions"), d["seconds"]))
hdr = ["run", "lr", "clamp", "layers", "final test", "peak test", "final train", "peak train", "guard reverted", "clipped entries", "max|raw r|", "tagged incorrect", "ignitions", "s"]
print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
for r in rows: print("| " + " | ".join(str(x) for x in r) + " |")
