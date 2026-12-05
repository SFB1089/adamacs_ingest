# Drift export: timing and offsets

This is what `scripts/make_drift_export_notebook.py` (notebook 23) uses as of 2026-12-04, after PR #56. All times are
DAQ seconds.

## 1. Time sources and corrections

| stream | time source | correction |
|---|---|---|
| 2P frames | `event.Event`, `event_type = "bench2p_frames"` | none |
| image on / off | `event.Event`, `Natural Image:*` (the stimulus software's log) | none; mapped to the nearest 2P frame (the earlier one on a tie) |
| photodiode | `event.Event`, `aux_photodiode` | **not used for the windows** (`ONSET_SOURCE = "event"`); read only for checks |
| running | `behavior.TreadmillRecording.Channel`, `wheel_pos`, 2 kHz → 100 Hz | none: gradient × 59.84/360 cm/s, **not filtered**, interpolated to 2P frame times |
| eye/face camera (pupil, glint, FaceMap) | `facemap.FrameSync`, one rule per segment: 1. `camera_frames` if `count_status = exact`; 2. else `start_anchored` if the unsaved in-gate triggers are outside 121 ± 5; 3. else `gate_rule` | `start_anchored` in **4 recordings**: ROS-1881 scan9FPZHKKB, ROS-1881 scan9FQ1UYJD, ROS-1912 scan9FQACAG8, ROS-2356 scan9G2HLHF1. Leon's camera times there are 0.72, 0.57, 0.32 and 0.13 s off. The other 113 recordings equal Leon's. |
| FaceMap row → video frame | `FacemapProcessing.Segment.video_frame_offset` | **+4 video frames** in 15 segments (ROS-1912, ROS-2356); 0 elsewhere. The pupil fit is per video frame, so video frame `r + offset` takes the time of FaceMap row `r`. |

Camera samples are averaged per 2P frame bin `[ft[i], ft[i+1])`. A 2P frame without a sample takes the previous frame's
value (Leon's binning).

## 2. Trial windows

`n` = fixed window length in 2P frames, the same in every session: natural images 17, gratings 92 (stimulus duration + 2 frames; docs/WINDOW_RULES.md). `on` = the 2P frame nearest the **logged** onset.

| export | responses | behaviour, pupil, eye | offset |
|---|---|---|---|
| natural images | `[on+3, on+3+n)` | `[on+3, on+3+n)`, the same window | **+3 2P frames** for the screen delay (`RESPONSE_OFFSET = BEHAVIOR_OFFSET = 3`) |
| gratings | OASIS `[on+3, on+3+n)`, computed from `imaging.Activity.Trace` | `[on+3, on+3+n)`, the same window | **+3 2P frames** (`GRATING_OFFSET = 3`; changed 2026-12-05, Leon: 0) |

**Screen delay, measured with the photodiode only** (never chosen by responses or model fits). The photodiode trace is
in the raw WaveSurfer aux `.h5`; since 2026-12-05 it is stored as `aux_photodiode` events (robust detector
`photodiode.screen_times_robust`, `scripts/stage_photodiode_events.py`) for 163 (recording, stimulus) pairs in 7 mice:
natural images, gratings and RF checkerboard. Median delay from logged to physical onset per mouse (IQR 13–24 ms):

| mice | gratings | natural images | RF checkerboard |
|---|---|---|---|
| ROS-2209, 2210 | 104 ms | 90 ms | 102–109 ms |
| ROS-2328 | 105 ms | 120 ms | 110 ms |
| ROS-2356, 2357, 2359 | 83 ms | 119 ms | 87 ms |

All within half a 2P frame of +3 (100 ms). Gratings and images share the display pipeline (Tobias, 2026-12-05), so
both get +3; for the other 5 mice the delay is assumed equal. `responsiveness.ScreenTiming` (older detector) misreads
the traces of ROS-2356/57/59 (its "~60 ms" for their gratings is wrong).

**Response traces.** OASIS and dF/F0 `[on+3, on+3+n)`; CASCADE 25 ms `[on+1, on+1+n)` (GCaMP8s) or `[on, on+n)`
(GCaMP6s: ROS-1841, 1907, 1912), i.e. the OASIS window minus CASCADE's lead over OASIS measured by trace
cross-correlation (2 / 3 frames in all 22 recordings tested). The oracle of these windows was checked afterwards only
(`scripts/cascade_window_oracle.py`): within 0.002 of the best start, and above the audit's `[on−1, on+15)` in 65 of 75
GCaMP8s recordings.

With offset 0 the grating responses reproduce Leon's read-out 2 (`roselab_responsiveness`, `get_t_activity`) and his
MG files to float32 precision.

## 3. How Leon's values differ

| column | Leon | export | effect |
|---|---|---|---|
| running | 2.5-s box looking forward | unfiltered speed in the behaviour window | Leon's trial *i* matches our trial *i + 1* (r 0.91–0.94 shifted, 0.67–0.85 unshifted) |
| eye and face | his camera times | corrected camera times in the 4 recordings above (all natural images; no grating recording is affected) | his values 0.13–0.72 s displaced there |
| behaviour window, natural images | `[on, on+n)` | `[on+3, on+3+n)` | 3 frames |
| pupil size | DLC 8-marker ellipse (set 4) | rim fit (set 12) | per frame r ≥ 0.9 where both exist. **ROS-1881 session 1 (scan9FPZHKKB): set 4 is valid in only 8% of frames** (set 12: 100%), so Leon's trial values there rest on few frames (trial-level r 0.44). |
| pupil-size change | mean of frame differences (his window, his fit) | mean of frame differences = (last − first)/n | both are set by the two window ends, so they agree poorly (r 0.04–0.69); see `scripts/drift_models_behaviour/pupil_slope.py` for the slope fit |

## 4. Corrected events in the database (proposal, not done)

**Recommendation:** keep `event.Event` as the raw log. Store corrected times in a computed table downstream of it:
one row per event, holding the corrected time and its source (`photodiode`, `event + assumed latency`, or
`start_anchored camera`) and parameters.

- **Stimulus onsets:** the photodiode onset where it exists. Elsewhere, the logged onset plus a latency marked as
  *assumed*.
- **Camera frame times:** already in `facemap.FrameSync`. Reference them, do not copy.
- **Before any insert:** recomputing all 117 export recordings from the new table must reproduce the current windows
  exactly.

This is a schema change and needs Tobias's OK.
