# Trial window rules (since 2026-12-05)

The one reference for where a trial's response and behaviour windows lie, for every stimulus and trace type. Every table,
export and notebook uses these rules from 2026-12-05 on. Older results keep their own (documented) read-outs.

## The rule

All windows cover the **same physical period**: the stimulus as it is on the screen. Only the start frame differs, by
trace type.

- `on` = the 2P frame nearest the **logged** onset (`event.Event`; the earlier frame on a tie).
- `n` = `off − on + 2` 2P frames of the first trial (Leon's export convention).

| stimulus | OASIS | dF/F0 | CASCADE 25 ms, GCaMP8s | CASCADE 25 ms, GCaMP6s | behaviour, pupil, eye |
|---|---|---|---|---|---|
| natural images | `[on+3, on+3+n)` | `[on+3, on+3+n)` | `[on+1, on+1+n)` | `[on, on+n)` | `[on+3, on+3+n)` |
| gratings | `[on+3, on+3+n)` | `[on+3, on+3+n)` | `[on+1, on+1+n)` | `[on, on+n)` | `[on+3, on+3+n)` |
| grating baseline (tests only) | `[on−57, on−7)` | `[on−57, on−7)` | `[on−57, on−7)` | `[on−57, on−7)` | — |

GCaMP6s mice of the drift cohort: ROS-1841, ROS-1907, ROS-1912; all others GCaMP8s. Indicator =
`subject.Line.line_name`. Another indicator has no measured CASCADE lead and raises an error until it is measured.

## Where each number comes from

No number here was chosen by response quality, oracle or model performance (that would make every later analysis of
these responses circular). The oracle is reported only as a consequence check.

| number | evidence |
|---|---|
| +3 frames (screen delay) | photodiode (`aux_photodiode` events, raw aux `.h5`): the stimulus reaches the screen 83–120 ms after the logged onset, per mouse and stimulus, IQR 13–24 ms; within half a frame of 3 frames in all 6 mice with a photodiode. Gratings and natural images share the display pipeline. |
| dF/F0 = OASIS window | decision (Tobias, 2026-12-05) |
| CASCADE 2 / 3 frames earlier | cross-correlation of the CASCADE 25 ms and OASIS traces of the same neurons over whole recordings: CASCADE leads by 2 frames (GCaMP8s) and 3 frames (GCaMP6s), identical in all 22 recordings tested; no stimulus, behaviour or response used |
| grating baseline | 60 to 10 frames before the screen onset (`on+3`), as read-out 16 relative to the screen: after the previous stimulus' OFF response, before CASCADE's non-causal pre-onset rise (~7 frames) |
| consequence check | oracle of the CASCADE windows: within 0.002 of the best start; above the audit's `[on−1, on+15)` in 65 of 75 GCaMP8s recordings (`scripts/cascade_window_oracle.py`) |

## Where the rules live

| place | what |
|---|---|
| `roselab_responsiveness.ReadoutParamSet` | read-outs **20** (gratings, OASIS / dF/F0), **21** / **22** (gratings, CASCADE GCaMP8s / GCaMP6s), **23** / **24** (natural images, CASCADE GCaMP8s / GCaMP6s); natural images with OASIS / dF/F0 keep **3** (already `[on+3, on+3+n)`). `responsiveness.standard_readout(selector, trace, line_name)` picks one. |
| `roselab_responsiveness.CellRule` | `gratings_oasis_w2`, `gratings_cascade25_gc8_w2`, `gratings_cascade25_gc6_w2`, `images_cascade25_gc8_w2`, `images_cascade25_gc6_w2`, `images_oasis` (+ `_pos`); `responsiveness.standard_rule(...)` picks one. Same thresholds as the v7 rules. |
| `roselab_responsiveness.ScreenTiming` | photodiode delay per event set; robust detector since 2026-12-05 (`photodiode.screen_times_robust`). Rows made before used the older detector, wrong for ROS-2356/2357/2359. Read-outs 20–24 use event time and do not depend on it. |
| `event.Event` `aux_photodiode` | physical on/off of every stimulus with a usable photodiode (163 recording × stimulus pairs; robust detector; `scripts/stage_photodiode_events.py`) |
| `roselab_event_correction` | per stimulus event: corrected screen times (photodiode / recording median / assumed 100 ms), `logged_frame` (= `on`) and `onset_frame`; the camera rule per FaceMap segment. `docs/EVENT_CORRECTION.md` |
| drift export (`scripts/make_drift_export_notebook.py`, notebook 23) | OASIS, `responses_cascade25`, `responses_dff0` per trial; grating `MG_results[_cascade25/_dff0]`; behaviour windows as above |

## Superseded

| read-out / rule | window | status |
|---|---|---|
| 16 (gratings standard v7), rules `gratings_*` | screen time `[on, off)`, delay from `ScreenTiming` | superseded by 20–22 (no dependence on `ScreenTiming`) |
| 11 (images CASCADE v7), rule `images_cascade25` | `[on−1, on+15)`, chosen by oracle (audit q1) | superseded by 23 / 24 |
| 2 (Leon's grating export) | `[on, on+n)`, no screen delay | kept only to reproduce Leon's files |
| 7, 12, 13 | earlier CASCADE proposals | not used |

Related: `docs/DRIFT_EXPORT_TIMING.md` (camera clock, FaceMap offset, running), `docs/EVENT_CORRECTION.md`.
