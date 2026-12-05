"""Replace the aux_photodiode events of recordings that already have them (the 56 natural-image recordings inserted
2026-12-01 with the older detector) by the staged events of the robust detector (scripts/stage_photodiode_events.py),
so that every aux_photodiode event comes from the same detector.

Per recording, in ONE transaction: delete its aux_photodiode rows in trial.TrialEvent and event.Event, insert the staged
rows, check the counts. Recordings without staged events are not touched. NEEDS the database owner's explicit approval
(it deletes rows).

    python replace_photodiode_events.py STAGE_DIR            # dry run: what would change
    python replace_photodiode_events.py STAGE_DIR --execute  # writes
"""
import os
import sys
from decimal import Decimal

import datajoint as dj
import numpy as np
import pandas as pd

D, EXECUTE = sys.argv[1], "--execute" in sys.argv
for _c in ("dj_local_conf.json", os.path.expanduser("~/adamacs/dj_local_conf.json")):
    if os.path.exists(_c):
        dj.config.load(_c)
        break
dj.logger.setLevel("WARNING")
if not EXECUTE:
    dj.conn().query("SET SESSION transaction_read_only = 1")
ev = dj.create_virtual_module("event", "roselab_event", create_schema=False, create_tables=False)
tr = dj.create_virtual_module("trial", "roselab_trial", create_schema=False, create_tables=False)
ET = {"event_type": "aux_photodiode"}

e = pd.read_csv(f"{D}/stage_event.csv", dtype={"event_start_time": str, "event_end_time": str})
t = pd.read_csv(f"{D}/stage_trialevent.csv", dtype={"event_start_time": str})
K = ["session_id", "scan_id"]
rows = []
for sid, scid in e[K].drop_duplicates().values:
    k = {"session_id": sid, "scan_id": scid}
    n_old = len(ev.Event & k & ET)
    if n_old == 0:
        continue
    old = np.sort((ev.Event & k & ET).fetch("event_start_time").astype(float))
    new = np.sort(e[(e.session_id == sid) & (e.scan_id == scid)].event_start_time.astype(float).to_numpy())
    j = np.clip(np.searchsorted(new, old), 1, len(new) - 1)
    d = np.minimum(np.abs(new[j] - old), np.abs(new[j - 1] - old)) * 1000
    if n_old == len(new) and (d < 0.01).all():
        continue                                   # already the staged events (e.g. inserted by insert_photodiode_events.py)
    rows.append(dict(session_id=sid, scan_id=scid, old_events=n_old, old_trialevents=len(tr.TrialEvent & k & ET),
                     new_events=len(new), within_2ms=float((d <= 2).mean()), within_20ms=float((d <= 20).mean())))
plan = pd.DataFrame(rows)
print(plan.to_string(index=False))
print(f"recordings to replace: {len(plan)} | delete event.Event {plan.old_events.sum()}, trial.TrialEvent {plan.old_trialevents.sum()} "
      f"| insert event.Event {plan.new_events.sum()}")
if not EXECUTE:
    print("dry run: nothing written (pass --execute)")
    sys.exit(0)

conn = dj.conn()
for r in plan.itertuples():
    k = {"session_id": r.session_id, "scan_id": r.scan_id}
    er = [dict(x, event_start_time=Decimal(x["event_start_time"]), event_end_time=Decimal(x["event_end_time"]))
          for x in e[(e.session_id == r.session_id) & (e.scan_id == r.scan_id)].to_dict("records")]
    trr = [dict(x, trial_id=int(x["trial_id"]), event_start_time=Decimal(x["event_start_time"]))
           for x in t[(t.session_id == r.session_id) & (t.scan_id == r.scan_id)].to_dict("records")]
    with conn.transaction:
        (tr.TrialEvent & k & ET).delete_quick()
        (ev.Event & k & ET).delete_quick()
        ev.Event.insert(er, allow_direct_insert=True)
        tr.TrialEvent.insert(trr, allow_direct_insert=True)
    assert len(ev.Event & k & ET) == len(er) and len(tr.TrialEvent & k & ET) == len(trr), k
    print(f"{r.scan_id}: replaced {r.old_events} -> {len(er)} events", flush=True)
print("done")
