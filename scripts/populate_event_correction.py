"""Declare roselab_event_correction (if needed), stage CorrectionTask rows and populate EventCorrection.

Upstream schemas are used as virtual modules (no adamacs.pipeline import). Staged recordings: every scan with a
roselab_responsiveness EventSet of a stimulus selector (gratings, natural images, RF checkerboard), plus the given
extra scan keys (CSV with session_id, scan_id; e.g. the drift-export recordings).

    python populate_event_correction.py [--extra keys.csv] [--execute]      # without --execute: counts only
"""
import argparse
import os
import sys
import time

import datajoint as dj
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from adamacs.schemas import event_correction as EC        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--extra", default=None)
ap.add_argument("--execute", action="store_true")
ap.add_argument("--schema", default="roselab_event_correction")
a = ap.parse_args()
for _c in ("dj_local_conf.json", os.path.expanduser("~/adamacs/dj_local_conf.json")):
    if os.path.exists(_c):
        dj.config.load(_c)
        break
dj.logger.setLevel("WARNING")
vm = lambda n: dj.create_virtual_module(n, "roselab_" + n, create_schema=False, create_tables=False)
event, scan, facemap, resp = vm("event"), vm("scan"), vm("facemap"), vm("responsiveness")

sel = ["gratings", "nat_images_repeated", "nat_images", "rf_checkerboard", "moving_bars", "rf_classical"]
keys = pd.DataFrame((dj.U("session_id", "scan_id") & (resp.EventSet & [{"event_selector": s} for s in sel])).fetch(as_dict=True))
if a.extra:
    keys = pd.concat([keys, pd.read_csv(a.extra)[["session_id", "scan_id"]]]).drop_duplicates()
keys = keys[[len(event.BehaviorRecording & k) > 0 for k in keys.to_dict("records")]]
print(f"recordings to stage: {len(keys)}")
if not a.execute:
    print("dry run (pass --execute to declare, stage and populate)")
    sys.exit(0)

EC.activate(a.schema, event=event, scan=scan, facemap=facemap)
rows = EC.plan_tasks(keys.to_dict("records"), owner="tobiasr", insert=True)
print(f"CorrectionTask: {len(EC.CorrectionTask())} rows ({len(rows)} planned now)")
t0 = time.time()
errors = EC.EventCorrection.populate(display_progress=False, suppress_errors=True) or []
for e in errors[:20]:
    print("  error:", e)
print(f"EventCorrection {len(EC.EventCorrection())} | Stimulus {len(EC.EventCorrection.Stimulus())} | "
      f"CameraClock {len(EC.EventCorrection.CameraClock())} | {time.time() - t0:.0f} s")
missing = EC.CorrectionTask - EC.EventCorrection
print(f"tasks without a result: {len(missing)}")
