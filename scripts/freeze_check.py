"""Dataset-freeze check of the drift export: curations and CellReg runs, read-only.

Per export recording (natural images and gratings): the pinned curation (notebook 23) against the newest curation in the
database, and whether the CellReg run the export uses contains exactly the pinned curation. Per mouse and stimulus: the
run used, every run of the site with its date, and unresolved columns. Writes CSVs to OUT_DIR.

    python ../scripts/freeze_check.py OUT_DIR      (TATCHU3, from notebooks/, env datajoint)
"""
import json, os, sys
import numpy as np, pandas as pd
os.environ["DRIFT_WRITE_IMAGES"] = "0"
for c in json.load(open("23_drift_export_from_datajoint.ipynb"))["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and s.startswith("# DEF"):
        exec(s)
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
rec_rows, run_rows = [], []
for mouse in SITES:
    for kind, recs, run_id, label in (("images", recordings_of(mouse), cellreg_run(mouse), "Natural Images_CR"),
                                      ("gratings", grating_recordings(mouse), grating_cellreg_run(mouse), "Gratings_CR")):
        cols = pd.DataFrame((cellreg.CellRegRun.Session & {"cellreg_run_id": run_id}).fetch(
            "scan_id", "curation_id", "resolution_method", as_dict=True))
        unresolved = len(cellreg.CellRegRun.UnresolvedColumn & {"cellreg_run_id": run_id})
        site_runs = (cellreg.CellRegRun & {"subject": mouse} & f'result_file LIKE "%{SITES[mouse]}_{label}/%"').fetch(
            "cellreg_run_id", "result_file_mtime", "n_sessions", "n_registered_cells", order_by="result_file_mtime DESC", as_dict=True)
        run_rows.append(dict(mouse=mouse, kind=kind, run_used=run_id[:12],
                             run_mtime=str((cellreg.CellRegRun & {"cellreg_run_id": run_id}).fetch1("result_file_mtime")),
                             newest_run=site_runs[0]["cellreg_run_id"][:12] if site_runs else None,
                             used_is_newest=bool(site_runs) and site_runs[0]["cellreg_run_id"] == run_id,
                             n_runs_site=len(site_runs), run_sessions=len(cols), export_recordings=len(recs),
                             unresolved_columns=unresolved,
                             all_runs="; ".join(f"{r['cellreg_run_id'][:12]} {str(r['result_file_mtime'])[:10]} ({r['n_sessions']} s, {r['n_registered_cells']} cells)" for r in site_runs)))
        for rec in recs:
            cur = curation_of(rec); key = {"session_id": rec["session_id"], "scan_id": rec["scan_id"], "paramset_idx": PARAMSET}
            curs = pd.DataFrame((imaging.Curation & key).fetch("curation_id", "curation_time", "manual_curation", as_dict=True))
            newest = curs.sort_values("curation_time").iloc[-1]
            in_run = cols[cols.scan_id == rec["scan_id"]]
            rec_rows.append(dict(mouse=mouse, kind=kind, scan=rec["scan_id"], date=str(rec["session_datetime"])[:10],
                                 pinned=cur["curation_id"], newest_by_time=int(newest.curation_id), max_id=int(curs.curation_id.max()),
                                 pinned_time=str(curs[curs.curation_id == cur["curation_id"]].curation_time.iloc[0]),
                                 newer_curation_exists=bool((curs.curation_time > curs[curs.curation_id == cur["curation_id"]].curation_time.iloc[0]).any()),
                                 in_run=len(in_run) > 0, run_curation=int(in_run.curation_id.iloc[0]) if len(in_run) else None,
                                 run_resolution=in_run.resolution_method.iloc[0] if len(in_run) else None))
            r = rec_rows[-1]
            r["run_matches_pinned"] = r["in_run"] and r["run_curation"] == r["pinned"]
        print(mouse, kind, run_rows[-1]["run_used"], "newest" if run_rows[-1]["used_is_newest"] else "NOT NEWEST", flush=True)
R, U = pd.DataFrame(rec_rows), pd.DataFrame(run_rows)
R.to_csv(f"{OUT}/curations.csv", index=False); U.to_csv(f"{OUT}/cellreg_runs.csv", index=False)
print("\nrecordings:", len(R), "| pinned = newest curation:", int((R.pinned == R.newest_by_time).sum()),
      "| a newer curation exists:", int(R.newer_curation_exists.sum()), "| run contains the pinned curation:", int(R.run_matches_pinned.sum()))
print(R[~R.run_matches_pinned | R.newer_curation_exists][["mouse", "kind", "scan", "pinned", "newest_by_time", "max_id", "run_curation", "run_resolution"]].to_string(index=False))
print(U[["mouse", "kind", "run_used", "used_is_newest", "n_runs_site", "run_sessions", "export_recordings", "unresolved_columns"]].to_string(index=False))
