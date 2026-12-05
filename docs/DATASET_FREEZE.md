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

## Registration quality (checked 2026-12-05)

Per CellReg run used: `notebooks/data/freeze/registration_qc.csv` (CellReg's own quality numbers, duplicate ROIs, and
the neurons that are tracked and soma in every session). Every run scores 0.76–0.97 (`avg_register_score`) except
**ROS-1985 gratings** (`4f4ebfda`, 0.24).

- **Why it is low.** Two of its seven grating curations hold many duplicate ROIs: 260 (2025-01-08) and 399
  (2025-01-18) ROIs with RoiQC `empty_f`, i.e. fully overlapped by another ROI, against 1–4 in the other five. A
  duplicate sits on top of a real cell, so CellReg finds a near-identical neighbour for almost every cell. Its
  true-negative score falls to 0.02 for cells tracked in all 7 sessions, and that pulls the run average down. The
  matches themselves are confident: median lowest p_same 0.70 and true-positive score 0.91, both higher than in the
  ROS-1985 natural-image run (0.97). The run's 7 empty columns are not the cause; the natural-image run has the same 7.
- **The same pattern, weaker:** ROS-2328 gratings (`ec11e89c`, 0.76; 498 duplicate ROIs in one recording). Grating
  curations carry far more duplicates than natural-image ones.
- **Effect on the data.** 38 of the 3,550 neurons tracked and soma in every session (5 of 108 in ROS-1985 gratings)
  include a duplicate ROI in at least one session; there their trace is neuropil only. The export flags them per
  session (`roi_qc_rejected`); no neuron is dropped. Exclude flagged entries in analyses.
- **Kept as is.** A new run without the duplicates would change identities in a dataset already handed out, for 5
  flagged neurons. Future CellReg exports should leave out RoiQC `empty_f` ROIs.

## Not in the dataset

- ROS-2210 natural-image global ids from Leon's images-only run (replaced by the joint run, see above).
- Indicators without a measured CASCADE lead (e.g. `Gcamp6-Thy`, 2 grating tasks outside the drift cohort): no
  CASCADE read-out until the lead is measured.

Gratings: every direction shown is exported (12 in 30° steps; 24 in 15° steps for ROS-2356/2357/2359, whose 15°-offset
directions the 12-slot layout used to drop: half of their grating trials).
