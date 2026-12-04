"""Read-only. Notebook 23, section 14.1. Validate the three eye levels of the export for every natural-image recording of the given mice.
Per recording, per video frame (every 5th frame for the fits):
  L1-L2 consistency: (pupil_x - glint_x) - pupil_glint_x, on frames where pupil and glint are both measured, and overall
  L3 vs set-12 (eye3d) within the recording: r and slope (eye3d on level 3 would be ~1 if they agree)
  day medians: level-2 median (px) and level-3 median (deg) vs the set-12 offsets (deg)."""
import json, os, sys, numpy as np, pandas as pd
# usage: python scripts/validate_drift_eye_levels.py notebooks/23_drift_export_from_datajoint.ipynb ROS-1841 [ROS-1881 ...]
out_dir = os.path.expanduser(os.environ.get("EYE_VALIDATION_DIR", "~/drift_eye_validation")); os.makedirs(out_dir, exist_ok=True)
mice = sys.argv[2:]
nb = json.load(open(sys.argv[1])); g = {"__name__": "v"}
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and s.startswith("# DEF"): exec(compile(s, "nb23", "exec"), g)
pupil, np_ = g["pupil"], np
for mouse in mice:
    rows = []
    recs = g["recordings_of"](mouse)
    for rec in recs:
        row = dict(mouse=mouse, scan=rec["scan_id"])
        try:
            pf, info = g["pupil_frames"](rec)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"[:200]; rows.append(row); print(mouse, rec["scan_id"], row["error"], flush=True); continue
        ok_both = (pf["pupil_interpolated"] == 0) & (pf["glint_interpolated"] == 0)
        dx = (pf["pupil_x"] - pf["glint_x"]) - pf["gaze_x"]; dy = (pf["pupil_y"] - pf["glint_y"]) - pf["gaze_y"]
        row.update(n_frames=len(dx), frac_both_measured=float(ok_both.mean()),
                   l12_max_abs_px_measured=float(np.nanmax(np.abs(np.r_[dx[ok_both], dy[ok_both]]))) if ok_both.any() else np.nan,
                   l12_p99_abs_px_all=float(np.nanpercentile(np.abs(np.r_[dx, dy]), 99)),
                   radius_px=info.get("eye_radius_px"), off_az=info.get("eye3d_azimuth_offset_deg"), off_el=info.get("eye3d_elevation_offset_deg"),
                   ambiguity=info.get("eye3d_ambiguity"),
                   med_pg_x=float(np.nanmedian(pf["gaze_x"])), med_pg_y=float(np.nanmedian(pf["gaze_y"])))
        sub = slice(None, None, 5)
        gx, gy, az3, el3 = pf["gaze_x"][sub], pf["gaze_y"][sub], pf["azimuth"][sub], pf["elevation"][sub]
        row["_frames"] = (gx, gy, az3, el3)
        rows.append(row); print(mouse, rec["scan_id"], "ok", flush=True)
    R = float(np.nanmedian([r.get("radius_px", np.nan) for r in rows if r.get("radius_px") is not None]))
    # zero = median of the recordings' frame medians; the export uses the median of trial means. The two differ by a
    # constant per mouse, which changes no correlation or slope below.
    ref = np.array([np.nanmedian([r["med_pg_x"] for r in rows if "med_pg_x" in r]), np.nanmedian([r["med_pg_y"] for r in rows if "med_pg_y" in r])])
    for r in rows:
        if "_frames" not in r: continue
        gx, gy, az3, el3 = r.pop("_frames")
        az, el = g["eye_in_head"](gx, gy, R, ref)
        for name, a, b in (("az", az, az3), ("el", el, el3)):
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() > 100 and np.std(a[ok]) > 0:
                r[f"r_{name}"] = float(np.corrcoef(a[ok], b[ok])[0, 1])
                r[f"slope_{name}"] = float(np.polyfit(a[ok] - a[ok].mean(), b[ok] - b[ok].mean(), 1)[0])   # eye3d per level-3 degree
                r[f"sd_l3_{name}"] = float(np.std(a[ok])); r[f"sd_3d_{name}"] = float(np.std(b[ok]))
        r["l3_med_az"], r["l3_med_el"] = [float(x) for x in g["eye_in_head"](r["med_pg_x"], r["med_pg_y"], R, ref)]
        r["mouse_radius_px"] = R
    pd.DataFrame(rows).to_csv(f"{out_dir}/eye_{mouse}.csv", index=False)
    print("DONE", mouse, flush=True)
