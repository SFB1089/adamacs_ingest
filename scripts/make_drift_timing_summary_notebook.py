"""Build notebooks/27_drift_export_timing_summary.ipynb: every time source, correction and window of the drift export,
read from the database for every export recording (natural images and gratings).

The notebook runs the "# DEF" cells of notebook 23, so it uses exactly the export's own functions and constants, on a
read-only connection. Text version: docs/DRIFT_EXPORT_TIMING.md.

    python scripts/make_drift_timing_summary_notebook.py notebooks/27_drift_export_timing_summary.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/27_drift_export_timing_summary.ipynb
"""
import sys

import nbformat as nbf

C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Drift export: timing and offsets

**What this notebook is for.** One place that states which clock, correction and window the drift export uses for
every signal, and shows from the database how often each applies. Nothing here is a new analysis: the code below
calls the export's own functions (the `# DEF` cells of notebook 23) on a read-only connection.

**Terms.**
- **2P frame**: one two-photon imaging frame (~30 Hz). Trial windows are counted in 2P frames.
- **Logged onset**: the image or grating onset as the stimulus software wrote it to `event.Event`.
- **Photodiode onset**: when the image physically appeared on the screen, from a light sensor on the screen
  (`aux_photodiode` events; only some mice have it).
- **Camera clock**: the times of the eye/face video frames (`facemap.FrameSync`). Pupil, glint and FaceMap share it.
- **Gate**: the period the DAQ (data acquisition system) records camera triggers. Some triggers before saving starts
  are not saved; their usual count is 121.
""")

md(r"""
## 1. Setup
""")

code(r"""
import json, os
import numpy as np, pandas as pd
NB23 = "23_drift_export_from_datajoint.ipynb"
for c in json.load(open(NB23))["cells"]:
    src = "".join(c["source"])
    if c["cell_type"] == "code" and src.startswith("# DEF"):
        exec(src)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print("constants used by the export:")
print(f"  ONSET_SOURCE = {ONSET_SOURCE!r}   RESPONSE_OFFSET = {RESPONSE_OFFSET}   BEHAVIOR_OFFSET = {BEHAVIOR_OFFSET}")
print(f"  camera rule: UNSAVED_TRIGGERS = {UNSAVED_TRIGGERS} +- {UNSAVED_TOLERANCE}   FaceMap run: {FACEMAP_PARAMSET}")
print(f"  pupil fit: set {PUPIL_SET}   glint: set {GLINT_SET}   running: wheel x {WHEEL_CM_PER_DEG * 360:.2f} cm per turn")
print(f"  grating window offset: GRATING_OFFSET = {GRATING_OFFSET} frames (Leon's read-out, for reference: {GRATING_KEY})")
""")

md(r"""
## 2. The rules

**Time sources.**

| signal | clock | correction |
|---|---|---|
| 2P frames | `event.Event`, `bench2p_frames` | none |
| image / grating onset | `event.Event`, logged by the stimulus software | none; mapped to the nearest 2P frame (the earlier one on a tie) |
| photodiode | `event.Event`, `aux_photodiode` | **not used for windows** (`ONSET_SOURCE = "event"`); section 4 only measures it |
| running | wheel position, 2 kHz → 100 Hz | none: gradient → cm/s, not filtered, interpolated to 2P frame times |
| eye/face camera | `facemap.FrameSync`, one rule per video: 1. `camera_frames` if the frame count is exact; 2. else `start_anchored` if the unsaved trigger count is outside 121 ± 5; 3. else `gate_rule` (count from the gate end, Leon's rule) | section 3 lists where each rule applies |
| FaceMap row → video frame | `FacemapProcessing.Segment.video_frame_offset` | rows shifted by this many video frames where the FaceMap video was cut (section 3) |

Camera samples are averaged per 2P frame. A 2P frame without a sample takes the previous frame's value (Leon's
binning).

**Trial windows.** `n` = fixed per stimulus type in every session (natural images 17, gratings 92 2P frames; `docs/WINDOW_RULES.md`); `on` = 2P frame nearest the **logged** onset.

| export | responses | behaviour, pupil, eye | offset |
|---|---|---|---|
| natural images | `[on+3, on+3+n)` | `[on+3, on+3+n)`, the same window | +3 2P frames ≈ 0.1 s, the screen delay |
| gratings | OASIS `[on+3, on+3+n)` | `[on+3, on+3+n)` | +3 2P frames, as natural images (since 2026-12-05; Leon: 0) |

**Gratings get +3 too.** The screen delay is measured with the photodiode only, never chosen by responses or model fits.
The photodiode trace is in the raw aux `.h5` (`responsiveness.ScreenTiming`), for gratings as well as natural images
in 6 mice; both are on screen ≈ 3 2P frames after the logged onset (section 4 and `docs/DRIFT_EXPORT_TIMING.md`).
""")

md(r"""
## 3. Camera clock and FaceMap offset, per recording

For each export recording: the rule used, the unsaved trigger count, the FaceMap row offset, and how far the chosen
camera times are from Leon's rule (`gate_rule`): the median difference over all frames. A shift of 0 means our camera
times equal Leon's.
""")

code(r"""
def camera_row(mouse, rec, kind, label):
    seg = face_segment(rec, label)
    rows = {r["sync_method"]: r for r in (facemap.FrameSync & seg).fetch(as_dict=True)}
    method = choose_sync_method(rows)
    t_used = np.asarray(rows[method]["frame_times"], float)
    t_leon = np.asarray(rows["gate_rule"]["frame_times"], float)
    k = min(len(t_used), len(t_leon))
    shift = float(np.nanmedian(t_used[:k] - t_leon[:k])) if method != "gate_rule" else 0.0
    off = int((facemap.FacemapProcessing.Segment & seg).fetch1("video_frame_offset"))
    return dict(mouse=mouse, kind=kind, scan=rec["scan_id"], date=str(rec["session_datetime"])[:10], rule=method,
                n_unsaved=rows["gate_rule"]["n_unsaved"], count_status=rows["camera_frames"]["count_status"],
                shift_vs_leon_s=round(shift, 3), facemap_row_offset=off)

rows, failed = [], []
for mouse in SITES:
    for kind, recs, label in (("images", recordings_of(mouse), "images"), ("gratings", grating_recordings(mouse), "gratings")):
        for rec in recs:
            try:
                rows.append(camera_row(mouse, rec, kind, label))
            except Exception as e:                                   # listed below, not hidden
                failed.append((mouse, kind, rec["scan_id"], type(e).__name__, str(e)[:80]))
cam = pd.DataFrame(rows)
print(f"{len(cam)} recordings ({(cam.kind == 'images').sum()} natural images, {(cam.kind == 'gratings').sum()} gratings)")
if failed:
    print("no camera times for:"); [print("  ", f) for f in failed]
print("\nrule used:"); print(cam.groupby(["kind", "rule"]).size().to_string())
""")

code(r"""
cf = cam[cam.rule == "camera_frames"]
print(f"camera_frames (exact frame count) in {len(cf)} recordings; largest |shift| vs Leon's rule there: "
      f"{cf.shift_vs_leon_s.abs().max():.3f} s, i.e. the same times")
print("\nrecordings whose camera times differ from Leon's rule (|shift| > 1 ms):")
cam[cam.shift_vs_leon_s.abs() > 0.001][["mouse", "kind", "scan", "date", "rule", "n_unsaved", "count_status", "shift_vs_leon_s"]]
""")

code(r"""
print("FaceMap row offset (video frames) per mouse and stimulus:")
cam.pivot_table(index="mouse", columns="kind", values="facemap_row_offset", aggfunc=lambda v: ", ".join(f"{x}" for x in sorted(set(v))))
""")

md(r"""
## 4. Screen delay: logged onset vs photodiode

The export places windows on the **logged** onset, plus 3 frames for natural images. Where a photodiode records the
screen, the delay between logged and physical onset is measured here (median and 5–95 % range, in ms; a photodiode
onset counts if it falls within −150…+400 ms of the logged onset, as in notebook 23).
""")

code(r"""
def delay_row(mouse, rec, kind):
    q = event.Event & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]}
    q &= 'event_type LIKE "Natural Image%"' if kind == "images" else 'event_type LIKE "Moving_Gratings:%"'
    t_on = q.fetch("event_start_time", order_by="event_start_time").astype(float)
    don, _ = photodiode_onsets(rec, t_on)
    d = (don - t_on) * 1000; ok = np.isfinite(d)
    ft = frame_times_2p(rec)
    return dict(mouse=mouse, kind=kind, scan=rec["scan_id"], n_trials=len(t_on), frac_with_diode=round(ok.mean(), 3),
                delay_median_ms=round(float(np.median(d[ok])), 1) if ok.any() else np.nan,
                delay_p5_ms=round(float(np.percentile(d[ok], 5)), 1) if ok.any() else np.nan,
                delay_p95_ms=round(float(np.percentile(d[ok], 95)), 1) if ok.any() else np.nan,
                frame_ms=round(float(np.median(np.diff(ft))) * 1000, 2))

dl = []
for mouse in SITES:
    for kind, recs in (("images", recordings_of(mouse)), ("gratings", grating_recordings(mouse))):
        for rec in recs:
            dl.append(delay_row(mouse, rec, kind))
dl = pd.DataFrame(dl)
has = dl[dl.frac_with_diode > 0]
print(f"photodiode present in {len(has)} of {len(dl)} recordings; mice: {sorted(has.mouse.unique())}")
summary = has.groupby(["mouse", "kind"]).agg(recordings=("scan", "size"), frac_with_diode=("frac_with_diode", "median"),
                                             delay_median_ms=("delay_median_ms", "median"), delay_p5_ms=("delay_p5_ms", "min"),
                                             delay_p95_ms=("delay_p95_ms", "max"), frame_ms=("frame_ms", "median"))
summary["delay_in_2p_frames"] = (summary.delay_median_ms / summary.frame_ms).round(2)
summary
""")

md(r"""
## 5. Where Leon's values differ from the export

| column | Leon | export | consequence |
|---|---|---|---|
| running | 2.5-s box looking forward | unfiltered speed in the trial window | his trial *i* matches our trial *i + 1* |
| eye and face | his camera times (`gate_rule` everywhere) | `start_anchored` where the trigger count is off (section 3) | his values displaced by the shift in section 3 |
| natural-image behaviour window | `[on, on+n)` | `[on+3, on+3+n)` | 3 frames later |
| pupil size | DLC 8-marker ellipse (set 4) | rim fit (set 12) | agree where both exist; in ROS-1881 session 1 (scan9FPZHKKB) the DLC fit is valid in only 8 % of frames, so his values there rest on few frames |
| pupil-size change | mean of frame differences | mean of frame differences | both = (last − first) / n of the window, so set by two frames; they agree poorly (notebook 26, section 2) |
""")

md(r"""
## 6. Corrected events in the database (proposal, not done)

Keep `event.Event` as the raw log. Store corrected times in a **computed table** downstream of it: one row per event,
with the corrected time and its source (`photodiode`, `logged + assumed latency`, or `start_anchored camera`) and its
parameters.

- **Stimulus onsets:** the photodiode onset where it exists (section 4). Elsewhere, the logged onset plus a latency
  marked as *assumed*.
- **Camera frame times:** already in `facemap.FrameSync`. Reference them, do not copy.
- **Before any insert:** recomputing every export recording from the new table must reproduce today's windows
  exactly.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(C), "cells")
