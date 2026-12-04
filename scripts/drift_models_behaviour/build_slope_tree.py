"""Tree "ours_slope": the pooled-centred "ours" tree with behaviour column 2 (pupil-size change) replaced by the slope of a
line fitted through every camera frame of the trial window (pupil_slope.py). Nothing else changes: column 2 is stored minus
its pooled median like before, and its std is scaled so the column keeps the input spread it had (std_new =
std_old x SD(slope) / SD(two-end value), pooled over the mouse's trials), so only the content of the column differs.
Checks first that the tree's column 2 is the recomputed two-end value minus one constant (r > 0.999 per session).
usage (BUGPU): build_slope_tree.py SLOPES.npz OURS_PC_ROOT OURS_SPLIT_ROOT DST_ROOT MOUSE [MOUSE ...]"""
import os, sys, glob, shutil
import numpy as np

npz, pc_root, split_root, dst_root, mice = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
z = np.load(npz)
for mouse in mice:
    sess = sorted(glob.glob(f"{pc_root}/{mouse}/*_global"))
    scans = [os.path.basename(s)[:-len("_global")].split("_")[-1] for s in sess]
    slope = {s: z[f"{mouse}/{s}/slope"] for s in scans}
    two_end = {s: z[f"{mouse}/{s}/diff_mean"] for s in scans}
    allv = lambda d: np.concatenate([d[s] for s in scans])
    sl, te = allv(slope), allv(two_end)
    med = np.nanmedian(sl)
    scale = np.nanstd(sl) / np.nanstd(te)
    print(f"{mouse}: {len(scans)} sessions, pooled median slope {med:.4g}, SD ratio slope/two-end {scale:.3f}, "
          f"r(slope, two-end) pooled {np.corrcoef(sl[np.isfinite(sl)], te[np.isfinite(sl)])[0, 1]:.3f}, "
          f"NaN slopes {int(np.isnan(sl).sum())}")
    for g in sess:
        rec = os.path.basename(g)[:-len("_global")]; s = rec.split("_")[-1]
        for part in ("_global", "_local"):
            src, dst = f"{pc_root}/{mouse}/{rec}{part}", f"{dst_root}/{mouse}/{rec}{part}"
            if not os.path.isdir(src):
                continue
            files = sorted(int(f[:-4]) for f in os.listdir(f"{src}/data/behavior") if f.endswith(".npy"))
            assert files == list(range(len(slope[s]))), (rec, part, len(files), len(slope[s]))
            old = np.stack([np.load(f"{src}/data/behavior/{i}.npy") for i in files])
            r = np.corrcoef(old[:, 2], two_end[s])[0, 1]
            assert r > 0.999, (rec, part, "column 2 is not the recomputed two-end value", r)
            os.makedirs(f"{dst}/data", exist_ok=True); os.makedirs(f"{dst}/meta/statistics", exist_ok=True)
            for e in os.listdir(src):
                if e not in ("data", "meta"):
                    os.symlink(os.path.realpath(f"{src}/{e}"), f"{dst}/{e}")
            for e in os.listdir(f"{src}/data"):
                if e != "behavior":
                    os.symlink(os.path.realpath(f"{src}/data/{e}"), f"{dst}/data/{e}")
            os.makedirs(f"{dst}/data/behavior")
            for e in os.listdir(f"{src}/data/behavior"):
                if not e.endswith(".npy"):
                    shutil.copy(f"{src}/data/behavior/{e}", f"{dst}/data/behavior/{e}")
            v = np.where(np.isfinite(slope[s]), slope[s] - med, 0.0)       # a window without 3 camera frames: the centre
            for i in files:
                b = old[i].copy(); b[2] = v[i]
                np.save(f"{dst}/data/behavior/{i}.npy", b.astype(old.dtype))
            meta = os.path.realpath(f"{src}/meta")
            for e in os.listdir(meta):
                if e != "statistics":
                    os.symlink(os.path.realpath(f"{meta}/{e}"), f"{dst}/meta/{e}")
            for e in os.listdir(f"{meta}/statistics"):
                if e != "behavior":
                    os.symlink(os.path.realpath(f"{meta}/statistics/{e}"), f"{dst}/meta/statistics/{e}")
            shutil.copytree(f"{meta}/statistics/behavior", f"{dst}/meta/statistics/behavior")
            for tier in ("all", "stimulus_frame"):
                p = f"{dst}/meta/statistics/behavior/{tier}/std.npy"
                st = np.load(p); st[2] = st[2] * scale; np.save(p, st)
            new = np.stack([np.load(f"{dst}/data/behavior/{i}.npy") for i in files])
            assert np.array_equal(np.delete(new, 2, 1), np.delete(old, 2, 1)), (rec, part, "other columns changed")
    print(f"  {mouse}: tree written to {dst_root}/{mouse}")
