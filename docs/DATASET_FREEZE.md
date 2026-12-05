# Drift dataset: final state (freeze, 2026-12-05)

What the drift dataset is, exactly, and where every piece lives in the database. Per-recording manifest:
`notebooks/data/freeze/manifest.csv` (`scripts/freeze_manifest.py`). Timing rules: `docs/WINDOW_RULES.md`. Corrected
events: `docs/EVENT_CORRECTION.md`. Figures: notebook 24.

## Content

| | natural images | gratings |
|---|---|---|
| mice | 11 (ROS-1841, 1881, 1907, 1912, 1985, 2209, 2210, 2328, 2356, 2357, 2359) | the same 11 |
| recordings | 117 (11 per mouse; 7 for ROS-1985) | 117 |
| trials | 645,895 (4,900 or 6,000 per recording) | 27,000 (180 or 360 per recording) |
| recordings with per-trial photodiode events | 63 | 62 |
| indicator | GCaMP6s: ROS-1841, 1907, 1912; GCaMP8s: the other 8 | |

## Fixed choices

| item | final setting | how it was decided |
|---|---|---|
| curation | the newest curation of every recording (`paramset_idx` 10) | where newer than Leon's export (11 recordings), identical to his: mask pixels, soma set, RoiQC, OASIS traces (`scripts/freeze_check.py`) |
| cross-session identity | CellReg run per mouse and stimulus (manifest): the single-stimulus run, except ROS-2210 (joint images + gratings run `7acb308a`) | the run that tracks more neurons with the same CellReg settings (Tobias: "use the run with more cells; judgement call"). ROS-2210: 255 vs 179 (images), 200 vs 165 (gratings); its ids differ from Leon's 2026 export of ROS-2210 |
| traces | OASIS (`suite2p_deconvolution`), CASCADE 25 ms (`cascade_inference_25ms_filter`), dF/F0 (`Dff0`, set 2) | all present for every curation (`scripts/completeness_audit.py`: 584 of 584) |
| ROI QC | `imaging.RoiQC`; flagged neurons kept with a flag | all 584 curations |
| window rules | `docs/WINDOW_RULES.md`: n fixed (images 17, gratings 92 frames); OASIS / dF/F0 / behaviour `[on+3, on+3+n)`; CASCADE `[on+1, …)` GCaMP8s, `[on, …)` GCaMP6s | photodiode and trace cross-correlation only; nothing chosen by responses or models |
| camera clock | `facemap.FrameSync` + `choose_sync_method`: stored frame events (174 recordings), gate rule (56), start anchor (4) | trigger counts, paw speed vs treadmill, pupil light response |
| photodiode | `event.Event` `aux_photodiode` (robust detector) for 163 recording × stimulus pairs; `responsiveness.ScreenTiming` recomputed with the same detector | raw aux `.h5`; checked on raw traces in every setup |

## Database state

| schema / table | state |
|---|---|
| `event.Event` `aux_photodiode`, `trial.TrialEvent` | 500,951 events each, all from `photodiode.screen_times_robust` (107 recordings inserted, 56 replaced, 2026-12-05) |
| `roselab_event_correction` | declared 2026-12-05; `EventCorrection` for 561 recordings (1,446,616 stimulus events, 294,525 camera-clock rows) |
| `roselab_responsiveness.ReadoutParamSet` | standard read-outs 25–30 (uniform windows); 20–24 deleted (superseded the same day); older read-outs kept for earlier results |
| `roselab_responsiveness.CellRule` | standard rules `*_u` (+ `_pos`); `standard_rule()` picks per paradigm, trace, indicator |
| `roselab_responsiveness.ResponseTask` | read-outs 25–30 staged on every task (1,721 read-out, 1,170 ZETA, 808 tuning parts); computed by the BUGPU workers |
| `roselab_responsiveness.ScreenTiming` | recomputed 2026-12-05 (561 event sets, 180 with a photodiode) |
| export | `scripts/run_drift_export.py` → natural images (OASIS, `responses_cascade25`, `responses_dff0`) and gratings (`MG_results`, `_cascade25`, `_dff0`, `_imgmatched`) |

## Not in the dataset

- ROS-2210 natural-image global ids from Leon's images-only run (replaced by the joint run, see above).
- Indicators without a measured CASCADE lead (e.g. `Gcamp6-Thy`, 2 grating tasks outside the drift cohort): no
  CASCADE read-out until the lead is measured.

Gratings: every direction shown is exported (12 in 30° steps; 24 in 15° steps for ROS-2356/2357/2359, whose 15°-offset
directions the 12-slot layout used to drop: half of their grating trials).
