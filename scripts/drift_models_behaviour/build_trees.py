"""Two split trees per mouse that differ only in behaviour and pupil: Leon's split_data (his behaviour) and a copy whose
data/behavior, data/pupil_center and meta/statistics/{behavior,pupil_center} come from the DB export (ours); every other
file is a symlink to Leon's split tree. Checks trial counts, responses and trial order first.
usage: build_trees.py MOUSE OURS_EXPORT_ROOT DST_ROOT"""
import os, sys, glob, shutil
import numpy as np
mouse, ours_root, dst = sys.argv[1:4]
LEON = "/mnt/data/leonk/inception_loops_input/split_data"
SWAP_DATA, SWAP_STATS = ("behavior", "pupil_center"), ("behavior", "pupil_center")
out = os.path.join(dst, "ours_split", mouse); os.makedirs(out, exist_ok=True)
for sd in sorted(glob.glob(f"{LEON}/{mouse}/*_global") + glob.glob(f"{LEON}/{mouse}/*_local")):
    name = os.path.basename(sd); rec = name.rsplit("_", 1)[0]
    od = os.path.join(ours_root, rec); assert os.path.isdir(od), od
    n_leon = len(os.listdir(f"{sd}/data/behavior")) - os.path.exists(f"{sd}/data/behavior/header.json")
    n_ours = len([f for f in os.listdir(f"{od}/data/behavior") if f.endswith(".npy")])
    tidx = np.load(f"{sd}/meta/trials/trial_idx.npy").astype(int)
    assert n_leon == n_ours == len(tidx) and (tidx == np.arange(n_leon)).all(), (name, n_leon, n_ours)
    if name.endswith("_global"):   # neural side must be identical (checked 117/117 in notebook 23): same tracked ids
        gl, go = np.load(f"{sd}/meta/neurons/global_unit_ids.npy"), np.load(f"{od}/meta/neurons/global_unit_ids.npy")
        assert set(gl.tolist()) <= set(go.tolist()), (name, "global ids")
    t = os.path.join(out, name); os.makedirs(t, exist_ok=True)
    for top in ("data", "meta"):
        os.makedirs(f"{t}/{top}", exist_ok=True)
    for e in os.listdir(sd):
        if e not in ("data", "meta"):
            os.symlink(os.path.realpath(f"{sd}/{e}"), f"{t}/{e}")
    for e in os.listdir(f"{sd}/data"):
        if e in SWAP_DATA:
            shutil.copytree(f"{od}/data/{e}", f"{t}/data/{e}")
        else:
            os.symlink(os.path.realpath(f"{sd}/data/{e}"), f"{t}/data/{e}")
    for e in os.listdir(f"{sd}/meta"):
        if e != "statistics":
            os.symlink(os.path.realpath(f"{sd}/meta/{e}"), f"{t}/meta/{e}")
    os.makedirs(f"{t}/meta/statistics", exist_ok=True)
    for e in os.listdir(f"{sd}/meta/statistics"):
        if e in SWAP_STATS:
            shutil.copytree(f"{od}/meta/statistics/{e}", f"{t}/meta/statistics/{e}")
        else:
            os.symlink(os.path.realpath(f"{sd}/meta/statistics/{e}"), f"{t}/meta/statistics/{e}")
    lb = np.stack([np.load(f"{sd}/data/behavior/{i}.npy") for i in range(0, n_leon, 50)])
    ob = np.stack([np.load(f"{t}/data/behavior/{i}.npy") for i in range(0, n_leon, 50)])
    r = [np.corrcoef(lb[:, c], ob[:, c])[0, 1] for c in (0, 1, 13, 23)]
    print(name, n_leon, "trials; r(leon, ours) running/pupil/motionSVD0/energy:", np.round(r, 2), flush=True)
