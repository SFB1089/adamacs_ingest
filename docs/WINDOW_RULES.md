# Trial window rules (since 2026-12-05)

The one reference for where a trial's response and behaviour windows lie, for every stimulus and trace type. Every table,
export and notebook uses these rules from 2026-12-05 on. Older results keep their own (documented) read-outs.

## The rule

All windows cover the **same physical period**: the stimulus as it is on the screen. They are **uniform**: the same
length for every trial and every session. Only the start frame differs, by trace type.

- `on` = the 2P frame nearest the **logged** onset (`event.Event`; the earlier frame on a tie).
- `n` = window length, **fixed per stimulus type**: natural images **17** frames (0.57 s), gratings **92** frames (3.07 s),
  in every trial and every session (see below).

| stimulus | OASIS | dF/F0 | CASCADE 25 ms, GCaMP8s | CASCADE 25 ms, GCaMP6s | behaviour, pupil, eye |
|---|---|---|---|---|---|
| natural images | `[on+3, on+3+n)` | `[on+3, on+3+n)` | `[on+1, on+1+n)` | `[on, on+n)` | `[on+3, on+3+n)` |
| gratings | `[on+3, on+3+n)` | `[on+3, on+3+n)` | `[on+1, on+1+n)` | `[on, on+n)` | `[on+3, on+3+n)` |
| grating baseline (tests only) | `[on−57, on−7)` | `[on−57, on−7)` | `[on−57, on−7)` | `[on−57, on−7)` | — |

GCaMP6s mice of the drift cohort: ROS-1841, ROS-1907, ROS-1912; all others GCaMP8s. Indicator =
`subject.Line.line_name`. Another indicator has no measured CASCADE lead and raises an error until it is measured.

## The window length `n`

`n` = `off − on + 2` 2P frames, where `on` / `off` are the 2P frames nearest the logged stimulus onset / offset. One `n`
per recording; every trial of the recording uses it, so all trials are averaged over the same number of frames.

**Why this duration.** The window should cover the stimulus as long as it is on the screen. `off − on` is the stimulus
duration in frames; the `+ 2` (Leon's export convention, kept for comparability) adds about one frame at each end, so that
the window still covers the whole stimulus after both edges were rounded to the nearest frame (each by up to half a
frame), and it includes the first ~67 ms after the stimulus ends. For a 0.50-s image this is 17 frames (0.57 s); for a
3.01-s grating 92 frames (3.07 s).

**Fixed, not taken from the data (decided 2026-12-05: "windows need to be uniform throughout, especially across
sessions").** `n` is a constant per stimulus type, `responsiveness.WINDOW_FRAMES` / the export's `WINDOW_FRAMES`:
17 frames for natural images, 92 for gratings. Leon took `n` from each recording's **first** trial; the first grating
trial is cut short on the screen (photodiode 2.79 s vs 3.02 s; logged median 2.85 s), so his `n` was 80–91 instead of
92 in 113 of 117 grating recordings, and 16–18 for natural images, i.e. different from session to session. His rule is
kept only to reproduce his files (`leon_n()`, read-outs 2, 3). All recordings are 29.94–29.99 Hz, so a frame count is
the same duration everywhere; a recording at another frame rate would need its own constants.

## Full timing table

All values from the 234 drift-export recordings (117 natural images, 117 gratings, 11 mice); 2P frame = 33.36 ms
(29.94–29.98 Hz, regular: every frame interval 33.35 ms). Times relative to the **logged** onset; in brackets relative to
the **screen** onset (logged + 3 frames = +100 ms). `on` itself is the nearest frame, so ±17 ms.

| | natural images | gratings |
|---|---|---|
| stimulus duration, logged (median) | 0.502 s | 3.013 s |
| stimulus duration on screen (photodiode, median) | 0.514 s | 3.018 s (first trial 2.79 s) |
| onset-to-onset interval / gap between stimuli | 0.908 s / 0.406 s | 7.016 s / 4.004 s |
| trials per recording | 6000 (4900 in ROS-1841/1881/1907/1912/1985) | 180 (360 in ROS-2356/2357/2359) |
| screen delay (photodiode, per mouse) | 90–120 ms | 83–105 ms |
| `n` (fixed, every session) | 17 frames = 0.567 s | 92 frames = 3.069 s |
| `n` by Leon's first-trial rule (not used) | 16–18 | 80–93 (< 92 in 113 of 117) |
| OASIS / dF/F0 / behaviour, pupil, eye: `[on+3, on+3+n)` | +0.100 to +0.667 s (0 to +0.567 s) | +0.100 to +3.169 s (0 to +3.069 s) |
| CASCADE 25 ms GCaMP8s: `[on+1, on+1+n)` | +0.033 to +0.600 s | +0.033 to +3.102 s |
| CASCADE 25 ms GCaMP6s: `[on, on+n)` | 0 to +0.567 s | 0 to +3.069 s |
| grating baseline (tests only): `[on−57, on−7)` | — (images: no baseline) | −1.901 to −0.234 s (−2.001 to −0.334 s) |

The CASCADE rows are earlier in DAQ time but cover the same physical period: CASCADE places activity 2 (GCaMP8s) or 3
(GCaMP6s) frames earlier than OASIS.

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
| `roselab_responsiveness.ReadoutParamSet` | read-outs **25** / **26** / **27** (natural images: OASIS and dF/F0 `[on+3, on+20)`, CASCADE GCaMP8s `[on+1, on+18)`, GCaMP6s `[on, on+17)`) and **28** / **29** / **30** (gratings: `[on+3, on+95)`, `[on+1, on+93)`, `[on, on+92)`, baseline `[on−57, on−7)`); start and end both count from the onset frame, so every window has exactly `n` frames. `responsiveness.standard_readout(selector, trace, line_name)` picks one. |
| `roselab_responsiveness.CellRule` | `images_oasis_u`, `images_cascade25_gc8_u`, `images_cascade25_gc6_u`, `gratings_oasis_u`, `gratings_cascade25_gc8_u`, `gratings_cascade25_gc6_u` (+ `_pos`); `responsiveness.standard_rule(...)` picks one. Same thresholds as the v7 rules (the oracle nulls depend on conditions × repeats, not on the window). |
| `roselab_responsiveness.ScreenTiming` | photodiode delay per event set; robust detector since 2026-12-05 (`photodiode.screen_times_robust`). Rows made before used the older detector, wrong for ROS-2356/2357/2359. Read-outs 25–30 use event time and do not depend on it. |
| `event.Event` `aux_photodiode` | physical on/off of every stimulus with a usable photodiode (163 recording × stimulus pairs; robust detector; `scripts/stage_photodiode_events.py`) |
| `roselab_event_correction` | per stimulus event: corrected screen times (photodiode / recording median / assumed 100 ms), `logged_frame` (= `on`) and `onset_frame`; the camera rule per FaceMap segment. `docs/EVENT_CORRECTION.md` |
| drift export (`scripts/make_drift_export_notebook.py`, notebook 23) | OASIS, `responses_cascade25`, `responses_dff0` per trial; grating `MG_results[_cascade25/_dff0]`; behaviour windows as above; `WINDOW_FRAMES` |

## Superseded

| read-out / rule | window | status |
|---|---|---|
| 20–24, rules `*_w2` (2026-12-05, morning) | the same starts, but `n` from each recording's first trial | superseded by 25–30 / `*_u` the same day |
| 16 (gratings standard v7), rules `gratings_*` | screen time `[on, off)`, delay from `ScreenTiming` | superseded by 28–30 (no dependence on `ScreenTiming`) |
| 11 (images CASCADE v7), rule `images_cascade25` | `[on−1, on+15)`, chosen by oracle (audit q1) | superseded by 26 / 27 |
| 3 (images OASIS, Leon), rule `images_oasis` | `[on+3, on+3+n)`, `n` from the first trial | superseded by 25 (uniform `n` = 17); kept to reproduce Leon's files |
| 2 (Leon's grating export) | `[on, on+n)`, no screen delay | kept only to reproduce Leon's files |
| 7, 12, 13 | earlier CASCADE proposals | not used |

Related: `docs/DRIFT_EXPORT_TIMING.md` (camera clock, FaceMap offset, running), `docs/EVENT_CORRECTION.md`.
