"""Insert staged aux_photodiode events (scripts/stage_photodiode_events.py) into event.Event and trial.TrialEvent.

Only recordings WITHOUT any aux_photodiode event are written; recordings that already have them (the 56 natural-image
recordings staged 2026-12-01 with the older detector) are left untouched and listed. One transaction, skip_duplicates.
Requested by the database owner (Tobias Rose), 2026-12-05: "populate proper aux_photodiode events for all recordings
with photodiode".

    python insert_photodiode_events.py STAGE_DIR            # dry run: what would be written
    python insert_photodiode_events.py STAGE_DIR --execute  # writes
"""
import os
import sys
from decimal import Decimal

import datajoint as dj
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

e = pd.read_csv(f"{D}/stage_event.csv", dtype={"event_start_time": str, "event_end_time": str})
t = pd.read_csv(f"{D}/stage_trialevent.csv", dtype={"event_start_time": str})
assert (e.event_type == "aux_photodiode").all() and (t.event_type == "aux_photodiode").all()
K = ["session_id", "scan_id"]
keys = [dict(zip(K, k)) for k in e[K].drop_duplicates().values]
pre = {(k["session_id"], k["scan_id"]): len(ev.Event & k & {"event_type": "aux_photodiode"}) for k in keys}
new = {k for k, n in pre.items() if n == 0}
old = sorted(k for k, n in pre.items() if n > 0)
e_new = e[[(a, b) in new for a, b in zip(e.session_id, e.scan_id)]]
t_new = t[[(a, b) in new for a, b in zip(t.session_id, t.scan_id)]]
print(f"staged recordings: {len(keys)} | new (no aux_photodiode yet): {len(new)} | left untouched (already have events): {len(old)}")
print(f"rows to insert: event.Event {len(e_new)}, trial.TrialEvent {len(t_new)}")
if not EXECUTE:
    print("dry run: nothing written (pass --execute)")
    sys.exit(0)

er = [dict(r, event_start_time=Decimal(r["event_start_time"]), event_end_time=Decimal(r["event_end_time"]))
      for r in e_new.to_dict("records")]
trr = [dict(r, trial_id=int(r["trial_id"]), event_start_time=Decimal(r["event_start_time"])) for r in t_new.to_dict("records")]
conn = dj.conn()
with conn.transaction:
    for i in range(0, len(er), 20000):
        ev.Event.insert(er[i:i + 20000], skip_duplicates=True, allow_direct_insert=True)
    for i in range(0, len(trr), 20000):
        tr.TrialEvent.insert(trr[i:i + 20000], skip_duplicates=True, allow_direct_insert=True)
nk = [dict(zip(K, k)) for k in new]
n_e = sum(len(ev.Event & k & {"event_type": "aux_photodiode"}) for k in nk)
n_t = sum(len(tr.TrialEvent & k & {"event_type": "aux_photodiode"}) for k in nk)
print(f"inserted: event.Event {n_e} of {len(er)} | trial.TrialEvent {n_t} of {len(trr)}")
assert n_e == len(er) and n_t == len(trr)
