"""Pupil-size change per trial as the slope of a line fitted through every camera frame of the behaviour window, next to
the exported value (mean of the frame-to-frame differences = (last - first) / n, set by the two window ends).
Both in camera px per camera frame. Read-only (notebook 23 DEF cells, nothing written to the database).
usage (TATCHU3, env datajoint): pupil_slope.py OUT.npz MOUSE [MOUSE ...]"""
import os, sys, json, time
import numpy as np
os.environ["DRIFT_WRITE_IMAGES"] = "0"
nb = os.environ.get("DRIFT_NB23", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../notebooks/23_drift_export_from_datajoint.ipynb"))
for c in json.load(open(nb))["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and s.startswith("# DEF"):
        exec(s)


def window_slopes(size, t, edges0, edges1):
    """Least-squares slope (size per second) of the samples with edges0[i] <= t < edges1[i], via cumulative sums."""
    good = np.isfinite(size) & np.isfinite(t)
    t, x = t[good], size[good]
    t0 = t[0]; tt = t - t0                                   # relative time keeps the sums well conditioned
    c = lambda v: np.r_[0.0, np.cumsum(v)]
    S1, St, Sx, Stt, Stx = c(np.ones_like(tt)), c(tt), c(x), c(tt * tt), c(tt * x)
    i0, i1 = np.searchsorted(t, edges0), np.searchsorted(t, edges1)
    n = S1[i1] - S1[i0]; st = St[i1] - St[i0]; sx = Sx[i1] - Sx[i0]
    stt = Stt[i1] - Stt[i0]; stx = Stx[i1] - Stx[i0]
    den = n * stt - st * st
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((n >= 3) & (den > 0), (n * stx - st * sx) / den, np.nan), n


out = {}
for mouse in sys.argv[2:]:
    for rec in recordings_of(mouse):
        if os.environ.get("SCANS") and rec["scan_id"] not in os.environ["SCANS"].split(","):
            continue
        t_start = time.time()
        ft = frame_times_2p(rec); tr = image_trials(rec, ft)
        n = int(tr.off_frame[0] - tr.on_frame[0] + 2)
        _, bwin, _, bdesc = windows(tr, ft, n)
        seg = face_segment(rec); _, video_t, _ = camera_times(seg)
        pf, _ = pupil_frames(rec)
        nv = min(len(pf["size"]), len(video_t)); vt = video_t[:nv]; size = pf["size"][:nv]
        diff_mean = to_2p(pf["size_derivative"][:nv], vt, ft)[bwin].mean(1)          # the exported column 2
        e0 = ft[bwin[:, 0]]; e1 = np.r_[ft, np.inf][bwin[:, -1] + 1]                 # to_2p bins: [ft[i], ft[i+1])
        slope_s, n_cam = window_slopes(size, vt, e0, e1)
        dt_cam = np.nanmedian(np.diff(vt))                                          # vt is NaN where a frame has no time
        key = f"{mouse}/{rec['scan_id']}"
        out[key + "/slope"] = slope_s * dt_cam                                       # px per camera frame
        out[key + "/diff_mean"] = diff_mean
        out[key + "/n_cam"] = n_cam
        print(key, len(tr), "trials", bdesc, f"median {np.median(n_cam):.0f} camera frames per window",
              f"r(slope, diff_mean) = {np.corrcoef(*[v[np.isfinite(slope_s)] for v in (slope_s, diff_mean)])[0, 1]:.2f}",
              f"{time.time() - t_start:.0f} s", flush=True)
np.savez_compressed(sys.argv[1], **out)
print("wrote", sys.argv[1], len(out) // 3, "recordings")
