"""Dry run of roselab_event_correction on every drift-export recording (natural images and gratings), read-only.

Computes the rows EventCorrection.make would insert (adamacs.schemas.event_correction.compute, on virtual modules) and
checks them against the export (notebook 23's own functions):
  * logged_frame == the export's `on` for every event (nearest 2P frame of the logged onset);
  * onset_frame - (on + export offset): +3 for natural images and gratings; 0 means the corrected onset puts the
    window where the export does;
  * CameraClock: the chosen method and shift equal the export's camera rule (choose_sync_method of notebook 23).
Writes one row per recording (OUT.csv) and the per-event rows (OUT_events.csv.gz).
usage (TATCHU3, run from notebooks/, env datajoint): python ../scripts/validate_event_correction.py OUT.csv"""
import json, os, sys, time
import numpy as np, pandas as pd
os.environ["DRIFT_WRITE_IMAGES"] = "0"
for c in json.load(open("23_drift_export_from_datajoint.ipynb"))["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and s.startswith("# DEF"):
        exec(s)
sys.path.insert(0, os.path.abspath(".."))
from adamacs.schemas import event_correction as EC   # noqa: E402  (declares nothing)

P = EC._PARAMSETS["photodiode_v1"]
rows, evs = [], []
for mouse in SITES:
    for kind, recs, label, off in (("images", recordings_of(mouse), "images", RESPONSE_OFFSET),
                                   ("gratings", grating_recordings(mouse), "gratings", GRATING_OFFSET)):
        for rec in recs:
            t0 = time.time()
            key = {"session_id": rec["session_id"], "scan_id": rec["scan_id"], "correction_paramset": "photodiode_v1"}
            m, stim, cams = EC.compute(key, P, event=event, scan=scan, facemap=facemap)
            st = pd.DataFrame(stim)
            fam = "natural_images" if kind == "images" else "gratings"
            s = st[st.family == fam].sort_values("event_start_time")
            ft = frame_times_2p(rec)
            if kind == "images":
                on = image_trials(rec, ft).on_frame.to_numpy()
            else:
                on = grating_trials(rec, ft).on_frame.to_numpy()
            same_n = len(on) == len(s)
            lf = s.logged_frame.to_numpy()
            d = s.onset_frame.to_numpy().astype(float) - (lf + off)
            # the export's camera rule for the segment it reads
            seg = face_segment(rec, label)
            fs = {r["sync_method"]: r for r in (facemap.FrameSync & seg).fetch("sync_method", "count_status", "n_unsaved", as_dict=True)}
            exp_method = choose_sync_method(fs)
            mine = [c for c in cams if all(c.get(k) == v for k, v in seg.items() if k in c)]
            rows.append(dict(
                mouse=mouse, kind=kind, scan=rec["scan_id"], date=str(rec["session_datetime"])[:10],
                n_events=len(s), n_other_family_events=len(st) - len(s), events_match_export=same_n,
                logged_frame_eq_export_on=bool(same_n and np.array_equal(lf, on)),
                n_photodiode=int((s.onset_source == "photodiode").sum()), fallback=m["fallback_source"],
                latency_median_ms=None if m["latency_median_s"] is None else round(1000 * m["latency_median_s"], 1),
                latency_p5_ms=None if m["latency_p5_s"] is None else round(1000 * m["latency_p5_s"], 1),
                latency_p95_ms=None if m["latency_p95_s"] is None else round(1000 * m["latency_p95_s"], 1),
                n_shared=m["n_shared_pulses"], frame_ms=round(1000 * m["frame_period_s"], 2), n_depths=m["n_depths"],
                export_offset=off, frac_window_same=round(float((d == 0).mean()), 3),
                frac_window_m1=round(float((d == -1).mean()), 3), frac_window_p1=round(float((d == 1).mean()), 3),
                frac_window_other=round(float(((d < -1) | (d > 1)).mean()), 3),
                camera_segments=len(cams), camera_method=mine[0]["sync_method"] if mine else None,
                camera_method_eq_export=bool(mine and mine[0]["sync_method"] == exp_method),
                camera_shift_s=None if not mine or mine[0]["shift_vs_gate_rule_s"] is None else round(mine[0]["shift_vs_gate_rule_s"], 3),
                n_unsaved=mine[0]["n_unsaved"] if mine else None,
                facemap_row_offset=mine[0]["video_frame_offset"] if mine else None))
            s = s.assign(mouse=mouse, kind=kind, scan=rec["scan_id"], window_shift_frames=d)
            evs.append(s[["mouse", "kind", "scan", "event_start_time", "onset_s", "offset_s", "latency_s", "onset_source",
                          "logged_frame", "onset_frame", "window_shift_frames"]])
            print(mouse, kind, rec["scan_id"], rows[-1]["n_events"], rows[-1]["fallback"], rows[-1]["frac_window_same"],
                  rows[-1]["camera_method"], f"{time.time() - t0:.0f} s", flush=True)
out = sys.argv[1]
pd.DataFrame(rows).to_csv(out, index=False)
pd.concat(evs).to_csv(out.replace(".csv", "_events.csv.gz"), index=False)
print("wrote", out, len(rows), "recordings")
