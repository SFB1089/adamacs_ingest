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

`n = off_frame − on_frame + 2` 2P frames. `on` = the 2P frame nearest the **logged** onset.

| export | responses | behaviour, pupil, eye | offset |
|---|---|---|---|
| natural images | `[on+3, on+3+n)` | `[on+3, on+3+n)`, the same window | **+3 2P frames** for the screen delay (`RESPONSE_OFFSET = BEHAVIOR_OFFSET = 3`) |
| gratings | OASIS, read-out 2, `[on, on+n)` | `[on, on+n)` | **none** (Leon's `get_t_activity`, offset 0) |

**Open:** the +3 applies to natural images but not to gratings. A photodiode records the screen in 56 of the 234
export recordings, all natural images, in 6 mice: ROS-2209, ROS-2210, ROS-2328, ROS-2356, ROS-2357 and ROS-2359. There the
median delay from logged to physical onset is 88–116 ms per mouse (2.6–3.5 2P frames), which supports the +3. For the
other 5 mice it is assumed, and no grating recording has a photodiode. The question to Leon is whether gratings should
get the +3 too. Per-recording numbers: notebook 27.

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
