"""Completeness of the final dataset state, read-only: per relevant curation (the drift export's curations and every
curation with a roselab_responsiveness task) the traces (OASIS, CASCADE 25 ms, dF/F0 set 2), ROI QC, and every
responsiveness table for the staged parts. usage (TATCHU3, from notebooks/): python ../scripts/completeness_audit.py OUT_DIR"""
import json, os, sys
import pandas as pd
os.environ["DRIFT_WRITE_IMAGES"] = "0"
for c in json.load(open("23_drift_export_from_datajoint.ipynb"))["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and s.startswith("# DEF"):
        exec(s)
resp = schema("responsiveness")
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
K = ["session_id", "scan_id", "paramset_idx", "curation_id"]
exp = [dict(curation_of(r), kind=k, mouse=m) for m in SITES for k, rs in (("images", recordings_of(m)), ("gratings", grating_recordings(m))) for r in rs]
task = pd.DataFrame((dj.U(*K) & resp.ResponseTask).fetch(as_dict=True)).assign(kind="responsiveness", mouse="")
cur = pd.concat([pd.DataFrame(exp), task]).drop_duplicates(K)
rows = []
for k in cur[K].to_dict("records"):
    r = dict(k, export=bool(any(all(e[a] == k[a] for a in K) for e in exp)))
    r["oasis"] = len(imaging.Activity & k & {"extraction_method": "suite2p_deconvolution"}) > 0
    r["cascade25"] = len(imaging.Activity & k & {"extraction_method": "cascade_inference_25ms_filter"}) > 0
    r["cascade25_task"] = len(imaging.ActivityCascadeTask & k & {"extraction_method": "cascade_inference_25ms_filter"}) > 0
    r["dff0_r2"] = len(imaging.Dff0 & k & {"dff_paramset_idx": 2}) > 0
    r["dff0_task"] = len(imaging.Dff0Task & k & {"dff_paramset_idx": 2}) > 0
    r["roiqc"] = len(imaging.RoiQC & k) > 0
    rows.append(r)
A = pd.DataFrame(rows)
# responsiveness: staged parts without results
parts = {"Readout": (resp.ResponseTask.Readout, resp.Readout), "Zeta": (resp.ResponseTask.Zeta, resp.Zeta), "DirectionTuning": (resp.ResponseTask.Tuning, resp.DirectionTuning)}
P = []
for name, (staged, done) in parts.items():
    s_ = staged.proj(); missing = len(s_ - done.proj())
    P.append(dict(table=name, staged=len(s_), missing=missing))
    for ro in (25, 26, 27, 28, 29, 30):
        P.append(dict(table=f"{name} read-out {ro}", staged=len(s_ & {"readout_idx": ro}), missing=len((s_ & {"readout_idx": ro}) - done.proj())))
for name, t in (("EventSet", resp.EventSet), ("ScreenTiming", resp.ScreenTiming), ("ScanQuality", resp.ScanQuality), ("Quality", resp.Quality), ("TraceQuality", resp.TraceQuality)):
    P.append(dict(table=name, staged=len(t.key_source) if hasattr(t, "key_source") else None, missing=len(t.key_source - t.proj()) if hasattr(t, "key_source") else None))
P = pd.DataFrame(P)
A.to_csv(f"{OUT}/traces_qc.csv", index=False); P.to_csv(f"{OUT}/responsiveness.csv", index=False)
print("curations:", len(A), "(export", int(A.export.sum()), ")")
for c in ("oasis", "cascade25", "dff0_r2", "roiqc"):
    print(f"  {c}: {int(A[c].sum())} of {len(A)}; export {int(A[A.export][c].sum())} of {int(A.export.sum())}")
print("  cascade25 missing but task staged:", int((~A.cascade25 & A.cascade25_task).sum()), "| missing, no task:", int((~A.cascade25 & ~A.cascade25_task).sum()))
print("  dff0 missing but task staged:", int((~A.dff0_r2 & A.dff0_task).sum()), "| missing, no task:", int((~A.dff0_r2 & ~A.dff0_task).sum()))
print(P.to_string(index=False))
