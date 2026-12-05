"""CONSEQUENCE CHECK ONLY (not used to choose any window): oracle of CASCADE 25 ms and OASIS image responses under
several windows, per drift-export natural-image recording. The CASCADE window is fixed by its measured offset to OASIS
(trace cross-correlation: GCaMP8s 2 frames, GCaMP6s 3 frames earlier) -> [on+1, on+1+n) / [on, on+n).
usage (TATCHU3, from notebooks/, env datajoint): python ../scripts/cascade_window_oracle.py OUT.csv"""
import json, os, sys, numpy as np, pandas as pd
os.environ["DRIFT_WRITE_IMAGES"] = "0"
for c in json.load(open("23_drift_export_from_datajoint.ipynb"))["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and s.startswith("# DEF"):
        exec(s)
def oracle(resp, image_id):
    "Leave-one-out oracle per neuron (notebook 23, section 6.1)."
    ids = np.asarray(image_id); u = np.unique(ids); k = min((ids == i).sum() for i in u)
    R = np.stack([resp[np.where(ids == i)[0][:k]] for i in u]); tot = R.sum(1); out = []
    for j in range(k):
        x = R[:, j] - R[:, j].mean(0); y = (tot - R[:, j]) / (k - 1); y = y - y.mean(0)
        out.append((x * y).sum(0) / np.sqrt((x * x).sum(0) * (y * y).sum(0)))
    return np.nanmean(out, 0)

subject_m = schema("subject")
line = dict(zip(*(subject_m.Subject * subject_m.Line).fetch("subject", "line_name")))
rows = []
for mouse in SITES:
    gc6 = "GCaMP6" in line[mouse]; cas_start = 0 if gc6 else 1
    for rec in recordings_of(mouse):
        cur = curation_of(rec); soma = soma_query(cur).proj()
        if not len(imaging.Activity & cur & {"extraction_method": "cascade_inference_25ms_filter"}):
            continue
        ft = frame_times_2p(rec); tr = image_trials(rec, ft); n = 17   # uniform window length for natural images (docs/WINDOW_RULES.md)
        test = (tr.tier == "test").to_numpy(); on = tr.on_frame.to_numpy()[test]; ids = tr.image_id.to_numpy()[test]
        tr_ = {}
        for name, em in (("oasis", TRACE), ("cascade", "cascade_inference_25ms_filter")):
            A = np.stack((imaging.Activity.Trace & soma & {"extraction_method": em}).fetch("activity_trace", order_by="mask")).astype(float)
            tr_[name] = np.nan_to_num(A)
        def orc(name, start, length):
            A = tr_[name]; w = np.clip(window_index(on, start, length), 0, A.shape[1] - 1)
            return float(np.nanmedian(oracle(A[:, w].mean(-1).T, ids)))
        row = dict(mouse=mouse, indicator="GCaMP6s" if gc6 else "GCaMP8s", scan=rec["scan_id"], n=n,
                   oasis_on3=orc("oasis", 3, n), cascade_new=orc("cascade", cas_start, n), cascade_on0=orc("cascade", 0, n),
                   cascade_on1=orc("cascade", 1, n), cascade_audit=orc("cascade", -1, 16), cascade_on3=orc("cascade", 3, n))
        for k in range(-3, 7):
            row[f"cascade_start{k:+d}"] = orc("cascade", k, n)
        rows.append(row); print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in row.items() if not a.startswith("cascade_start")}, flush=True)
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
