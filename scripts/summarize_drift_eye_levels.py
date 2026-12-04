"""Summarise validate_drift_eye_levels.py output per mouse (notebook 23, section 14.1).

    python scripts/summarize_drift_eye_levels.py <output dir of validate_drift_eye_levels.py>
"""
import glob, os, sys, numpy as np, pandas as pd
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/drift_eye_validation")
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/eye_ROS-*.csv"))])
d.to_csv(f"{OUT}/eye_all.csv", index=False)
print("recordings", len(d), "| errors", int(d.get("error", pd.Series(dtype=str)).notna().sum()))
if "error" in d: print(d[d.error.notna()][["mouse", "scan", "error"]].to_string(index=False))
ok = d[d.get("error", pd.Series(index=d.index, dtype=str)).isna()]
rows = []
for m, g in ok.groupby("mouse"):
    def daycorr(a, b):
        x, y = g[a].to_numpy(float), g[b].to_numpy(float); k = np.isfinite(x) & np.isfinite(y)
        return (np.corrcoef(x[k], y[k])[0, 1] if k.sum() > 3 else np.nan), (np.polyfit(x[k], y[k], 1)[0] if k.sum() > 3 else np.nan)
    caz, saz = daycorr("l3_med_az", "off_az"); cel, sel = daycorr("l3_med_el", "off_el")
    rows.append(dict(mouse=m, n=len(g), R_px=g.mouse_radius_px.iloc[0], l12_max_px=g.l12_max_abs_px_measured.max(),
                     l12_p99_all_px=g.l12_p99_abs_px_all.median(),
                     r_az=f"{g.r_az.median():.2f} ({g.r_az.min():.2f})", slope_az=round(g.slope_az.median(), 2),
                     r_el=f"{g.r_el.median():.2f} ({g.r_el.min():.2f})", slope_el=round(g.slope_el.median(), 2),
                     sd_az_l3_vs_3d=f"{g.sd_l3_az.median():.1f}/{g.sd_3d_az.median():.1f}",
                     sd_el_l3_vs_3d=f"{g.sd_l3_el.median():.1f}/{g.sd_3d_el.median():.1f}",
                     days_sd_az_l3=round(g.l3_med_az.std(), 1), days_sd_az_off=round(g.off_az.std(), 1),
                     days_r_az=round(caz, 2), days_r_el=round(cel, 2), days_slope_az=round(saz, 2)))
t = pd.DataFrame(rows).set_index("mouse"); pd.set_option("display.width", 250)
print(t.to_string())
print("\nall: r_az median", round(ok.r_az.median(), 3), "| slope_az median", round(ok.slope_az.median(), 2),
      "| r_el median", round(ok.r_el.median(), 3), "| slope_el median", round(ok.slope_el.median(), 2))
print("l12 max on frames with both measured:", ok.l12_max_abs_px_measured.max())
