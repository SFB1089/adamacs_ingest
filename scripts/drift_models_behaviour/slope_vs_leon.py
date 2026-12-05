"""Per recording: pupil-size change (behaviour column 2) as Leon stores it, as the export stores it (two-end value) and as
the slope fit (tree ours_slope); Pearson r over tracked-neuron trials between each pair. usage (BUGPU): slope_vs_leon.py OUT.csv"""
import os, sys, glob, csv
import numpy as np
L = "/mnt/data/leonk/inception_loops_input/split_data_pooledcentered"
O = os.path.expanduser("~/drift_bench_behav/trees/ours_pc"); S = os.path.expanduser("~/drift_bench_behav/trees/ours_slope")
def col2(root, mouse, rec):
    d = f"{root}/{mouse}/{rec}_global/data/behavior"
    n = len([f for f in os.listdir(d) if f.endswith(".npy")])
    return np.array([np.load(f"{d}/{i}.npy")[2] for i in range(n)], float)
def r(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 4)
with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mouse", "session", "scan", "r_leon_twoend", "r_leon_slope", "r_twoend_slope", "n_trials"])
    for mouse in ("ROS-1881", "ROS-2356", "ROS-2357"):
        recs = sorted(os.path.basename(p)[:-7] for p in glob.glob(f"{S}/{mouse}/*_global"))
        for si, rec in enumerate(recs, 1):
            a, b, c = col2(L, mouse, rec), col2(O, mouse, rec), col2(S, mouse, rec)
            w.writerow([mouse, si, rec.split("_")[-1], r(a, b), r(a, c), r(b, c), len(a)])
            print(mouse, si, r(a, b), r(a, c), r(b, c), flush=True)
