# roselab_event_correction: corrected stimulus times and camera clocks

Code: `adamacs/schemas/event_correction.py`. Window rules: `docs/WINDOW_RULES.md`. Validation: `scripts/validate_event_correction.py`. Event plots and the
per-recording check: notebook 25, sections 7–8. Timing rules of the drift export: `docs/DRIFT_EXPORT_TIMING.md`.

## Why

`event.Event` is the raw log: the stimulus software's times and the DAQ's pulses. Two of its streams need a
correction before analysis, and every analysis has so far applied it itself:

- **Stimulus times.** The image or grating is on the screen 90–110 ms after the logged time (photodiode). The drift
  export compensates with +3 2P frames for natural images and not at all for gratings.
- **Face-camera frame times.** Not in `event.Event` for most recordings. `facemap.FrameSync` stores them by every rule;
  which rule applies is decided per segment by `facemap.choose_sync_method`.

This schema stores the corrected stimulus times once, next to the raw events, and records which camera rule applies.
`event.Event` is not changed.

## Tables

```
CorrectionParamSet (Lookup)     correction_paramset -> params (content-addressed; 'photodiode_v1')
CorrectionTask (Manual)         -> event.BehaviorRecording, -> CorrectionParamSet; task_owner
EventCorrection (Computed)      -> CorrectionTask; per-recording summary (events, pulses, latency, fallback)
  .Stimulus (Part)              -> master, -> event.Event; family, onset_s, offset_s, latency_s, onset_source,
                                   logged_frame, onset_frame
  .CameraClock (Part)           -> master, -> facemap.FacemapProcessing.Segment; -> facemap.SyncMethod (the rule used),
                                   n_unsaved, video_frame_offset, shift_vs_gate_rule_s
```

## Rules (`photodiode_v1`)

Stimulus families: natural images (`Natural Image:%`), gratings (`Moving_Gratings:%`), moving bars, RF checkerboard,
classical RF (the patterns of `responsiveness.EventSelector`).

| source | when | onset | offset |
|---|---|---|---|
| `photodiode` | the event has an `aux_photodiode` onset within [−150, +400] ms, not taken by an earlier event (events from the raw aux `.h5`, robust detector, since 2026-12-05 for all 163 usable recording × stimulus pairs) | the pulse onset | the pulse end |
| `recording_median` | no own pulse, but ≥ 50 % of the recording's events have one | logged + the recording's median latency | logged offset + same latency |
| `assumed` | < 50 % of events have a pulse | logged + 100 ms | logged offset + 100 ms |

Frame indices into the recording's `bench2p_frames` events (no correction of the 2P clock):

- `logged_frame`: nearest frame to the logged onset, the earlier one on a tie. This is the drift export's `on`; the
  export windows are `[logged_frame + 3, +n)` for natural images and gratings (docs/WINDOW_RULES.md).
- `onset_frame`: first frame at or after the corrected onset (the export's photodiode mode).

For a two-plane recording (`n_depths` > 1) there is one `bench2p_frames` event per plane.

## Decisions

- **Task-driven.** `event.Event` has ~10⁹ rows; a key source over stimulus event types would scan it on every
  populate. Recordings are staged with `plan_tasks()`.
- **Every corrected time references its raw event** (`-> event.Event`).
- **Camera times are not copied**; `CameraClock` points to the `FrameSync` row that applies.
- **New rules are new parameter sets**; rows are never edited.

## Before inserting

`validate_event_correction.py` computes every row read-only for the 117 drift-export recordings and checks that the
table gives the export's trials and onset frames exactly (`logged_frame == on`) and the export's camera rule. Results:
`notebooks/data/event_correction/validation.csv`, shown in notebook 25, section 9.
