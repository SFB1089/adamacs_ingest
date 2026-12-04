"""Per recording and input column: Leon's centred tree vs ours (what the models see, before division by the SD).
Columns: 24 behaviour columns + pupil_center x/y. r = Pearson over trials; r_leon_i1_ours_i = r of Leon trial i+1 with ours i; r_leon_i_ours_i1 = Leon trial i with ours i+1
(his 2.5-s running box looks forward, so his trial i matches our i+1); sd_ratio = SD ours / SD Leon. usage: compare_inputs.py OUT.csv"""
import os, sys, glob, json, csv
import numpy as np
L = "/mnt/data/leonk/inception_loops_input/split_data_pooledcentered"; O = os.path.expanduser("~/drift_bench_behav/trees/ours_pc")
names = json.load(open(glob.glob("/mnt/data/leonk/inception_loops_input/ROS-2356_*/data/behavior/header.json")[0]))["fields"]
cols = [(("behavior", i), names[str(i)]) for i in range(24)] + [(("pupil_center", 0), "pupil_glint_x"), (("pupil_center", 1), "pupil_glint_y")]
def load(root, mouse, rec, kind):
    d = f"{root}/{mouse}/{rec}_global/data/{kind}"
    n = len([f for f in os.listdir(d) if f.endswith(".npy")])
    return np.stack([np.load(f"{d}/{i}.npy") for i in range(n)])
with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mouse", "session", "scan", "column", "name", "r", "r_leon_i1_ours_i", "r_leon_i_ours_i1", "sd_ratio", "n_trials"])
    for mouse in ("ROS-1881", "ROS-2356", "ROS-2357"):
        recs = sorted(os.path.basename(p)[:-7] for p in glob.glob(f"{O}/{mouse}/*_global"))
        for si, rec in enumerate(recs, 1):
            A = {k: load(L, mouse, rec, k) for k in ("behavior", "pupil_center")}
            B = {k: load(O, mouse, rec, k) for k in ("behavior", "pupil_center")}
            for (k, j), name in cols:
                a, b = A[k][:, j].astype(float), B[k][:, j].astype(float)
                ok = np.isfinite(a) & np.isfinite(b)
                r = np.corrcoef(a[ok], b[ok])[0, 1]
                ok1 = np.isfinite(a[1:]) & np.isfinite(b[:-1])
                r1 = np.corrcoef(a[1:][ok1], b[:-1][ok1])[0, 1]
                okp = np.isfinite(a[:-1]) & np.isfinite(b[1:])
                rp = np.corrcoef(a[:-1][okp], b[1:][okp])[0, 1]
                w.writerow([mouse, si, rec.split("_")[-1], f"{k}[{j}]", name, round(r, 4), round(r1, 4), round(rp, 4),
                            round(np.nanstd(b) / np.nanstd(a), 4), len(a)])
            print(mouse, rec, flush=True)
