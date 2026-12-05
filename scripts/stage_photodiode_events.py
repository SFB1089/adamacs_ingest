"""Stage aux_photodiode events (physical stimulus on/off from the photodiode) for every recording with a photodiode.
READ-ONLY: writes CSVs; scripts/insert_photodiode_events.py inserts them.

Source: the 'Photodiode' channel of the scan's WaveSurfer aux .h5 (event.BehaviorRecording.File), read with
adamacs.responsiveness.photodiode.screen_times_robust. Onsets are matched to the logged stimulus events of every family
in adamacs.schemas.event_correction.FAMILIES (natural images, gratings, moving bars, RF checkerboard, classical RF).

A (recording, family) is USABLE when
  * >= 98 % of its logged onsets have a photodiode onset overall, and >= 95 % in every tenth of the recording (one
    missed grating trial in a tenth of 18-36 trials must not reject the recording);
  * the median latency of every tenth is within three display refreshes (~50 ms) of the overall median (a guard
    against detector failure; the rendering delay itself wanders by up to ~+-20 ms within a recording, e.g. ROS-2209
    gratings, which is what per-trial photodiode times correct);
  * at most 0.5 % of its onsets share a photodiode onset with another logged onset (any family); shared onsets are
    never valid.
Within a usable (recording, family), an onset is VALID when its latency is 0-250 ms, its dark plateau (offset - onset)
is 0.7-1.6 x the logged stimulus duration, the offset comes before the next logged onset of any family, and its
photodiode onset is not shared.
Valid onsets become
  event.Event      (session_id, scan_id, 'aux_photodiode', event_start_time=onset, event_end_time=offset)
  trial.TrialEvent (session_id, scan_id, trial_id containing the onset, 'aux_photodiode', onset)

    python stage_photodiode_events.py ENUMERATION.csv OUT_DIR
ENUMERATION.csv: one row per aux file with columns session_id, scan_id, file, has_photodiode (from the enumeration of
event.BehaviorRecording.File since 2025-10-01).
"""
import os
import sys

import datajoint as dj
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from adamacs.responsiveness import photodiode as PD          # noqa: E402
from adamacs.schemas.event_correction import FAMILIES        # noqa: E402  (declares nothing)

EVENT_TYPE = "aux_photodiode"
for _c in ("dj_local_conf.json", os.path.expanduser("~/adamacs/dj_local_conf.json")):
    if os.path.exists(_c):
        dj.config.load(_c)
        break
dj.logger.setLevel("WARNING")
dj.conn().query("SET SESSION transaction_read_only = 1")
assert dj.conn().query("SELECT @@transaction_read_only").fetchone()[0] == 1
event = dj.create_virtual_module("event", "roselab_event", create_schema=False, create_tables=False)
trial = dj.create_virtual_module("trial", "roselab_trial", create_schema=False, create_tables=False)

src, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
recs = pd.read_csv(src)
recs = recs[recs.has_photodiode.astype(bool)].drop_duplicates(["session_id", "scan_id"])
qc_rows, ev_rows, te_rows = [], [], []
for _, r in recs.iterrows():
    key = {"session_id": r.session_id, "scan_id": r.scan_id}
    fams = {}
    for fam, pat in FAMILIES.items():
        t_on, t_off = (event.Event & key & f'event_type LIKE "{pat}"').fetch(
            "event_start_time", "event_end_time", order_by="event_start_time")
        if len(t_on):
            fams[fam] = (t_on.astype(float), np.array([float(x) if x is not None else np.nan for x in t_off]))
    if not fams:
        continue
    existing = len(event.Event & key & {"event_type": EVENT_TYPE})
    all_on = np.sort(np.concatenate([v[0] for v in fams.values()]))
    res = {fam: PD.screen_times_robust(r.file, v[0]) for fam, v in fams.items()}
    T = 1.0 / next(iter(res.values()))["refresh_hz"]
    used = np.concatenate([x["on"][np.isfinite(x["on"])] for x in res.values()])
    u, cnt = np.unique(np.round(used, 5), return_counts=True)
    shared = set(u[cnt > 1])
    trials = (trial.Trial & key).fetch("trial_id", "trial_start_time", "trial_stop_time", as_dict=True)
    for fam, (t_on, t_off) in fams.items():
        on, off = res[fam]["on"], res[fam]["off"]
        lat = on - t_on; det = np.isfinite(on)
        tenth = [i for i in np.array_split(np.arange(len(t_on)), 10) if len(i)]
        det_t = [float(det[i].mean()) for i in tenth]
        med = float(np.nanmedian(lat)) if det.any() else np.nan
        lat_t = np.array([float(np.nanmedian(lat[i])) if det[i].any() else np.nan for i in tenth])
        drift = float(np.nanmax(np.abs(lat_t - med))) if det.any() else np.nan
        is_shared = np.array([np.isfinite(x) and np.round(x, 5) in shared for x in on])
        dup = int(is_shared.sum())
        L = np.nanmedian(t_off - t_on)
        nxt = all_on[np.searchsorted(all_on, t_on, side="right").clip(max=len(all_on) - 1)]
        nxt = np.where(nxt > t_on, nxt, np.inf)
        dur = off - on
        valid = det & ~is_shared & (lat >= 0) & (lat <= 0.25) & np.isfinite(dur) & (dur >= 0.7 * L) & (dur <= 1.6 * L) & (off < nxt)
        usable = bool(det.mean() >= 0.98 and min(det_t) >= 0.95 and drift <= 3 * T and dup <= 0.005 * len(t_on))
        reason = "" if usable else "; ".join(s for s, bad in (
            (f"detected {100 * det.mean():.1f}%", det.mean() < 0.98), (f"lowest tenth {100 * min(det_t):.1f}%", min(det_t) < 0.95),
            (f"latency drifts {1000 * drift:.0f} ms", not drift <= 3 * T), (f"{dup} shared onsets", dup > 0.005 * len(t_on))) if bad)
        qc_rows.append(dict(subject=r.subject, session_id=r.session_id, scan_id=r.scan_id, date=r.date, family=fam,
                            n_events=len(t_on), existing_aux_photodiode=existing, refresh_hz=1 / T, detected=float(det.mean()),
                            lowest_tenth=min(det_t), latency_med_ms=1000 * med,
                            latency_iqr_ms=1000 * float(np.subtract(*np.nanpercentile(lat, [75, 25]))) if det.any() else np.nan,
                            latency_drift_ms=1000 * drift, logged_dur_s=L, plateau_med_s=float(np.nanmedian(dur)) if det.any() else np.nan,
                            usable=usable, reason=reason, valid=int(valid.sum()), valid_frac=float(valid.mean())))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in qc_rows[-1].items()}, flush=True)
        if not usable:
            continue
        for a, b in zip(on[valid], off[valid]):
            ev_rows.append(dict(key, event_type=EVENT_TYPE, event_start_time=f"{a:.5f}", event_end_time=f"{b:.5f}"))
            tid = [t["trial_id"] for t in trials if float(t["trial_start_time"]) <= a <= float(t["trial_stop_time"])]
            if len(tid) == 1:
                te_rows.append(dict(key, trial_id=int(tid[0]), event_type=EVENT_TYPE, event_start_time=f"{a:.5f}"))
qc = pd.DataFrame(qc_rows)
qc.to_csv(f"{OUT}/photodiode_qc.csv", index=False)
pd.DataFrame(ev_rows).to_csv(f"{OUT}/stage_event.csv", index=False)
pd.DataFrame(te_rows).to_csv(f"{OUT}/stage_trialevent.csv", index=False)
print("usable (recording, family):", int(qc.usable.sum()), "of", len(qc), "| event rows:", len(ev_rows), "| trial-event rows:", len(te_rows))
