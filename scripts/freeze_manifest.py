"""Freeze manifest of the drift dataset: one row per export recording with everything that fixes its content.
Read-only. Writes OUT_DIR/manifest.csv and prints a summary.

    python ../scripts/freeze_manifest.py OUT_DIR       (TATCHU3, from notebooks/, env datajoint)
"""
import json, os, subprocess, sys
import numpy as np, pandas as pd
os.environ["DRIFT_WRITE_IMAGES"] = "0"
for c in json.load(open("23_drift_export_from_datajoint.ipynb"))["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and s.startswith("# DEF"):
        exec(s)
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
rows = []
for m in SITES:
    ind = indicator((subject.Subject * subject.Line & {"subject": m}).fetch1("line_name"))
    for kind, recs, run, label, n in (("natural_images", recordings_of(m), cellreg_run(m), "images", WINDOW_FRAMES["images"]),
                                      ("gratings", grating_recordings(m), grating_cellreg_run(m), "gratings", WINDOW_FRAMES["gratings"])):
        for rec in recs:
            sk = {"session_id": rec["session_id"], "scan_id": rec["scan_id"]}; cur = curation_of(rec)
            try:
                seg = face_segment(rec, label); fs = {r["sync_method"]: r for r in (facemap.FrameSync & seg).fetch("sync_method", "count_status", "n_unsaved", as_dict=True)}
                cam = choose_sync_method(fs); off = int((facemap.FacemapProcessing.Segment & seg).fetch1("video_frame_offset"))
            except Exception:
                cam, off = "none", None
            pat = 'event_type LIKE "Natural Image%"' if kind == "natural_images" else 'event_type LIKE "Moving_Gratings:%"'
            n_tr = len(event.Event & sk & pat); n_pd = len(event.Event & sk & {"event_type": "aux_photodiode"})
            start_c = RESPONSE_OFFSET - CASCADE_LEAD[ind]
            rows.append(dict(mouse=m, indicator=ind, stimulus=kind, date=str(rec["session_datetime"])[:10], session_id=rec["session_id"],
                             scan_id=rec["scan_id"], paramset_idx=PARAMSET, curation_id=cur["curation_id"], cellreg_run_id=run,
                             camera_rule=cam, facemap_row_offset=off, n_trials=n_tr, aux_photodiode_events=n_pd,
                             window_frames=n, oasis_dff0_behaviour=f"[on+3, on+{3 + n})", cascade25=f"[on+{start_c}, on+{start_c + n})",
                             code_commit=commit))
M = pd.DataFrame(rows); M.to_csv(f"{OUT}/manifest.csv", index=False)
print(len(M), "recordings |", M.mouse.nunique(), "mice | commit", commit[:10])
print(M.groupby("stimulus").agg(recordings=("scan_id", "size"), with_photodiode=("aux_photodiode_events", lambda x: int((x > 0).sum())),
                                trials=("n_trials", "sum")).to_string())
print(M.groupby("camera_rule").size().to_string())
print(M.groupby(["mouse", "stimulus"]).cellreg_run_id.first().str[:12].unstack().to_string())
