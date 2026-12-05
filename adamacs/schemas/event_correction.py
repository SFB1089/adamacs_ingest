"""Corrected event times: when each visual stimulus was physically on the screen, and which clock each face camera uses.

Design: docs/EVENT_CORRECTION.md. Nothing is declared on import; call activate().

``event.Event`` stays the raw log (the stimulus software's times, the DAQ's pulses). This schema stores, per staged
recording, the CORRECTED time of every stimulus event next to the raw event it corrects, with the source of the
correction, so every analysis reads the same numbers and can see how each was obtained.

Corrections
-----------
* **Stimulus onset / offset.** The image or grating appears on the screen 90-110 ms after the logged time
  (photodiode, v1-drift-audit notebook 04; the drift export's +3 2P frames). Per event, in this order:

  1. ``photodiode``: the first ``aux_photodiode`` onset within [-150, +400] ms of the logged onset, used by at most
     one event (the drift export's rule, ``photodiode_onsets``); offset = that pulse's end.
  2. ``recording_median``: an event without its own pulse in a recording where most events have one: logged time +
     the recording's median photodiode latency.
  3. ``assumed``: no photodiode in the recording: logged time + ``assumed_latency_s`` of the parameter set.

* **2P frames.** No correction (``bench2p_frames`` is the reference clock). Each event gets two frame indices into the
  recording's ``bench2p_frames`` events: ``logged_frame`` (nearest frame to the logged onset, the earlier on a tie: the
  drift export's ``on``) and ``onset_frame`` (first frame at or after the corrected onset).
* **Face camera.** Frame times are stored in ``facemap.FrameSync`` per method; ``CameraClock`` records which method
  applies to each facemap segment (``facemap.choose_sync_method``) and how far it is from the gate rule, without
  copying the times.

Key decisions
-------------
* Task-driven, like ``ResponseTask`` and ``FacemapTask``: staging a ``CorrectionTask`` row is the only way a recording
  is computed (``event.Event`` has 10^9 rows; a key source over stimulus event types would scan it on every populate).
* Every raw event is referenced by its full primary key (``-> event.Event``), so a corrected time can never lose the
  event it corrects.
* The parameter set is content-addressed (``params_hash``); new rules are new parameter sets, rows are never edited.
"""
from __future__ import annotations

import hashlib
import json

import datajoint as dj
import numpy as np

from adamacs.schemas.facemap import choose_sync_method      # pure function; importing declares nothing

schema = dj.Schema()
_UP = {}

PHOTODIODE_EVENT = "aux_photodiode"
FRAME_EVENT = "bench2p_frames"

# stimulus family -> event_type LIKE pattern (as responsiveness.EventSelector)
FAMILIES = {
    "natural_images": "Natural Image:%",
    "gratings": "Moving_Gratings:%",
    "moving_bars": "Moving_Bars:%",
    "rf_checkerboard": "Appearing_Checkerboard_Noise:%",
    "rf_classical": "Classical Receptive Field%",
}

_PARAMSETS = {
    "photodiode_v1": dict(
        photodiode_event=PHOTODIODE_EVENT, match_window_s=[-0.150, 0.400], assumed_latency_s=0.100,
        min_photodiode_fraction=0.5, families=FAMILIES,
        note="drift export rule (photodiode_onsets); assumed latency = measured 90-110 ms, v1-drift-audit nb04"),
}


def canonical_json(params: dict) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def params_hash(params: dict) -> str:
    return hashlib.sha1(canonical_json(params).encode()).hexdigest()


def activate(schema_name: str, *, event, scan, facemap, create_schema=True, create_tables=True):
    """Activate. ``event`` and ``scan`` are the lab's modules; ``facemap`` is adamacs.schemas.facemap, activated."""
    _UP.update(event=event, scan=scan, facemap=facemap)
    schema.activate(schema_name, create_schema=create_schema, create_tables=create_tables,
                    add_objects={"event": event, "scan": scan, "facemap": facemap})
    return schema


# ------------------------------------------------------------------------------------------------------
# Pure functions (tested without a database)
# ------------------------------------------------------------------------------------------------------

def match_photodiode(t_on, pd_on, pd_off, window=(-0.150, 0.400)):
    """Photodiode onset/offset per event: the first pulse onset in [t + window[0], t + window[1]]; a pulse is used by
    at most one event (the earlier one keeps it). Returns (on, off, n_shared) with NaN where none."""
    t_on = np.asarray(t_on, float); pd_on = np.asarray(pd_on, float); pd_off = np.asarray(pd_off, float)
    on, off = np.full(t_on.size, np.nan), np.full(t_on.size, np.nan)
    if pd_on.size == 0 or t_on.size == 0:
        return on, off, 0
    j = np.clip(np.searchsorted(pd_on, t_on + window[0]), 0, pd_on.size - 1)
    hit = (pd_on[j] >= t_on + window[0]) & (pd_on[j] <= t_on + window[1])
    order = np.argsort(t_on, kind="stable")
    used, shared = set(), 0
    for i in order:
        if hit[i]:
            if j[i] in used:
                shared += 1
                continue
            used.add(j[i]); on[i], off[i] = pd_on[j[i]], pd_off[j[i]]
    return on, off, shared


def correct_times(t_on, t_off, pd_on, pd_off, params):
    """Corrected onset/offset, latency and source per event (see the module docstring)."""
    t_on = np.asarray(t_on, float); t_off = np.asarray(t_off, float)
    don, doff, shared = match_photodiode(t_on, pd_on, pd_off, params["match_window_s"])
    has = np.isfinite(don)
    frac = float(has.mean()) if has.size else 0.0
    if frac >= params["min_photodiode_fraction"]:
        fallback, fb_name = float(np.median(don[has] - t_on[has])), "recording_median"
    else:
        fallback, fb_name = params["assumed_latency_s"], "assumed"
        has[:] = False                          # sparse stray pulses are not trusted
    lat = np.where(has, don - t_on, fallback)
    on = t_on + lat
    off = np.where(has & np.isfinite(doff) & (doff > don), doff, t_off + lat)
    source = np.where(has, "photodiode", fb_name)
    return dict(onset=on, offset=off, latency=lat, source=source, frac=frac, fallback=fallback,
                fallback_source=fb_name, n_shared=shared)


def nearest_frame(t, ft):
    """Nearest 2P frame (the earlier on a tie), as the drift export's nearest_frame / Leon's get_closest_timestamps."""
    i = np.clip(np.searchsorted(ft, t, side="left"), 1, len(ft) - 1)
    return np.where(ft[i] - t < t - ft[i - 1], i, i - 1)


def family_of(event_type: str):
    for fam, pat in FAMILIES.items():
        p = pat.rstrip("%")
        if event_type.startswith(p):
            return fam
    return None


# ------------------------------------------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------------------------------------------

@schema
class CorrectionParamSet(dj.Lookup):
    definition = """
    # How stimulus times are corrected. Content-addressed; never edited (a new rule is a new row).
    correction_paramset     : varchar(32)
    ---
    params                  : longblob
    params_hash             : char(40)
    params_json             : varchar(2000)
    unique index (params_hash)
    """
    contents = [(k, p, params_hash(p), canonical_json(p)) for k, p in _PARAMSETS.items()]


@schema
class CorrectionTask(dj.Manual):
    definition = """
    # Compute corrected times for this recording with this parameter set (staged by plan_tasks()).
    -> event.BehaviorRecording
    -> CorrectionParamSet
    ---
    task_owner              : varchar(32)
    """


@schema
class EventCorrection(dj.Computed):
    definition = """
    # Corrected stimulus times of one recording: summary
    -> CorrectionTask
    ---
    n_events                : int                       # stimulus events (all families)
    n_photodiode            : int                       # events with their own photodiode pulse
    n_photodiode_events     : int                       # aux_photodiode events in the recording
    n_shared_pulses         : int                       # events whose pulse was already taken by an earlier event
    fallback_source         : enum('recording_median','assumed')
    fallback_latency_s      : float                     # latency given to events without a pulse
    latency_median_s=null   : float                     # over events with a pulse
    latency_p5_s=null       : float
    latency_p95_s=null      : float
    n_frame_events          : int                       # bench2p_frames events (reference clock)
    frame_period_s=null     : float                     # median interval of bench2p_frames
    n_depths=null           : smallint                  # scan.ScanInfo.ndepths (>1: one frame event per plane)
    families                : varchar(255)              # families present, comma separated
    """

    class Stimulus(dj.Part):
        definition = """
        # One stimulus event: its corrected screen times
        -> master
        -> event.Event
        ---
        family                  : varchar(32)
        onset_s                 : decimal(11,5)         # corrected onset (DAQ s)
        offset_s=null           : decimal(11,5)         # corrected offset
        latency_s               : float                 # onset_s - logged onset
        onset_source            : enum('photodiode','recording_median','assumed')
        logged_frame=null       : int                   # nearest bench2p_frames event to the LOGGED onset (export's `on`)
        onset_frame=null        : int                   # first bench2p_frames event at or after the corrected onset
        """

    class CameraClock(dj.Part):
        definition = """
        # Which facemap.FrameSync method gives this facemap segment's frame times
        -> master
        -> facemap.FacemapProcessing.Segment
        ---
        -> facemap.SyncMethod
        n_unsaved=null          : int                   # in-gate camera triggers without a frame (~121 normally)
        video_frame_offset      : smallint              # facemap row r = video frame r + this
        shift_vs_gate_rule_s=null : float               # median(chosen - gate_rule) over frames; 0 when gate_rule
        """

    def make(self, key):
        master, stim, cams = compute(key, (CorrectionParamSet & key).fetch1("params"), **_UP)
        self.insert1(master)
        self.Stimulus.insert(stim)
        self.CameraClock.insert(cams)


def compute(key, params, event, scan, facemap):
    """(master row, Stimulus rows, CameraClock rows) of one recording. Reads only; works on virtual modules too."""
    sk = {"session_id": key["session_id"], "scan_id": key["scan_id"]}      # session_id + scan_id: fast on event.Event
    rec = event.Event & sk

    rows = []
    for fam, pat in params["families"].items():
        et, t0, t1 = (rec & f'event_type LIKE "{pat}"').fetch("event_type", "event_start_time", "event_end_time")
        rows += [(fam, e, a, b) for e, a, b in zip(et, t0, t1)]
    rows.sort(key=lambda r: float(r[2]))
    pon, poff = (rec & {"event_type": params["photodiode_event"]}).fetch(
        "event_start_time", "event_end_time", order_by="event_start_time")
    ft = (rec & {"event_type": FRAME_EVENT}).fetch("event_start_time", order_by="event_start_time").astype(float)
    t_on = np.array([float(r[2]) for r in rows])
    t_off = np.array([float(r[3]) if r[3] is not None else np.nan for r in rows])
    poff = np.array([float(x) if x is not None else np.nan for x in poff])
    c = correct_times(t_on, t_off, pon.astype(float), poff, params)
    has = c["source"] == "photodiode"
    lat = c["latency"][has]
    nd = (scan.ScanInfo & sk).fetch("ndepths")
    master = (dict(
        key, n_events=len(rows), n_photodiode=int(has.sum()), n_photodiode_events=len(pon),
        n_shared_pulses=int(c["n_shared"]), fallback_source=c["fallback_source"],
        fallback_latency_s=float(c["fallback"]),
        latency_median_s=float(np.median(lat)) if lat.size else None,
        latency_p5_s=float(np.percentile(lat, 5)) if lat.size else None,
        latency_p95_s=float(np.percentile(lat, 95)) if lat.size else None,
        n_frame_events=len(ft), frame_period_s=float(np.median(np.diff(ft))) if len(ft) > 1 else None,
        n_depths=int(nd[0]) if len(nd) else None,
        families=",".join(sorted({r[0] for r in rows}))))
    lf = nearest_frame(t_on, ft) if len(ft) > 1 else [None] * len(rows)
    of = np.searchsorted(ft, c["onset"], side="left") if len(ft) else [None] * len(rows)
    stim = [
        dict(key, event_type=r[1], event_start_time=r[2], family=r[0],
             onset_s=round(float(c["onset"][i]), 5),
             offset_s=None if not np.isfinite(c["offset"][i]) else round(float(c["offset"][i]), 5),
             latency_s=float(c["latency"][i]), onset_source=str(c["source"][i]),
             logged_frame=None if lf[i] is None else int(lf[i]),
             onset_frame=None if of[i] is None or of[i] >= len(ft) else int(of[i]))
        for i, r in enumerate(rows)]
    return master, stim, camera_clocks(key, facemap)


def camera_clocks(key, facemap):
    """CameraClock rows for every facemap segment of this recording's scan."""
    out = []
    sk = {"session_id": key["session_id"], "scan_id": key["scan_id"]}
    for seg in (facemap.FacemapProcessing.Segment & sk).fetch("KEY", "video_frame_offset", as_dict=True):
        segk = {k: v for k, v in seg.items() if k != "video_frame_offset"}
        fs = {r["sync_method"]: r for r in (facemap.FrameSync & segk).fetch(
            "sync_method", "count_status", "n_unsaved", "frame_times", as_dict=True)}
        if "camera_frames" not in fs or "gate_rule" not in fs:
            continue
        m = choose_sync_method(fs["camera_frames"]["count_status"], fs["gate_rule"]["n_unsaved"])
        shift = 0.0
        if m != "gate_rule" and fs[m]["frame_times"] is not None and fs["gate_rule"]["frame_times"] is not None:
            a, b = np.asarray(fs[m]["frame_times"], float), np.asarray(fs["gate_rule"]["frame_times"], float)
            k = min(a.size, b.size)
            shift = float(np.nanmedian(a[:k] - b[:k]))
        out.append(dict(key, **segk, sync_method=m, n_unsaved=fs["gate_rule"]["n_unsaved"],
                        video_frame_offset=int(seg["video_frame_offset"]),
                        shift_vs_gate_rule_s=None if not np.isfinite(shift) else shift))
    return out


def plan_tasks(scan_keys, paramset="photodiode_v1", owner="tobiasr", insert=False):
    """CorrectionTask rows for the BehaviorRecordings of these scans (dicts with session_id, scan_id)."""
    event = _UP["event"]
    rows = [dict(k, correction_paramset=paramset, task_owner=owner)
            for k in (event.BehaviorRecording & list(scan_keys)).fetch("KEY")]
    if insert:
        CorrectionTask.insert(rows, skip_duplicates=True)
    return rows
