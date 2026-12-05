"""Append the 12 slope fits to fits.json (best epoch = epoch of the highest validation correlation in the log); check
the parse reproduces an existing entry first."""
import json, re, os, glob
B = os.path.expanduser("~/drift_bench_behav")
def parse(log):
    s = open(log).read().replace("\r", "\n")
    c = [float(x) for x in re.findall(r"^correlation ([-\d.]+)", s, re.M)]
    i = max(range(len(c)), key=c.__getitem__)
    return dict(best_epoch=i + 1, n_epochs=len(c), best_val_corr=round(c[i], 4))
m = json.load(open(f"{B}/fits.json"))
ref = [f for f in m["fits"] if f["behaviour"] == "ours" and f["mouse"] == "ROS-2357" and f["arm"] == "SR" and f["seed"] == 42][0]
print("check:", ref["best_epoch"], ref["n_epochs"], ref["best_val_corr"], parse(f"{B}/logs/behcmp_SR_packed_ours_ROS-2357_s42.log"))
m["fits"] = [f for f in m["fits"] if f["behaviour"] != "slope"]
for arm in ("SR", "DR"):
    for mouse in ("ROS-1881", "ROS-2356", "ROS-2357"):
        for seed in (0, 42):
            ck = glob.glob(f"{B}/dm/temp/models/cross_day_behcmp_{arm}_packed_slope/{mouse}/*seed_{seed}_*.config.json")[0]
            m["fits"].append(dict(mouse=mouse, arm=arm, behaviour="slope", seed=seed,
                                  **parse(f"{B}/logs/behcmp_{arm}_packed_slope_{mouse}_s{seed}.log"), checkpoint=os.path.basename(ck)))
m["trees"]["slope"] = "the 'ours' tree with behaviour column 2 (pupil-size change) replaced by the slope fitted through every camera frame of the window"
json.dump(m, open(f"{B}/fits.json", "w"), indent=1)
for f in m["fits"][-12:]: print(f["mouse"], f["arm"], f["seed"], f["best_epoch"], f["n_epochs"], f["best_val_corr"])
