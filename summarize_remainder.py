import json, glob, os
rows = []
for f in sorted(glob.glob("runs-remainder/*.json")):
    d = json.load(open(f)); n = os.path.basename(f)[:-5]
    et = d["epoch_test_acc"]; pk = max(et); pe = et.index(pk) + 1
    rem = d.get("remainder_by_epoch") or []
    raw = "%.1f" % (100*rem[-1]["raw_test"]) if rem else "-"
    orc = "%.1f" % (100*rem[-1]["oracle_test"]) if rem else "-"
    g = ("%d/%d (%.1f%%)" % (d["guard_reverted"], d["guard_checked"], 100*d["guard_revert_rate"])) if d.get("cascade_guard") else "-"
    print("| %s | %s | %.1f / %.1f | %.1f (%d) | %.1f | %s | %s | %s | %s | %s |" % (
        n, d["lr"], 100*d["test_acc"], 100*d["train_acc"], 100*pk, pe, 100*et[0], raw, orc, g,
        d.get("ignitions", "-"), d.get("seconds")))
