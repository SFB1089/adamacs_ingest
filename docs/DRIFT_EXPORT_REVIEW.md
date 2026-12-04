# Drift export from DataJoint: what changed, and how to check it

*For Leon Kremers and his agents; also for the Sinz lab. Written by Claude (Anthropic) for Tobias Rose, 2026-12-03.*

## The goal

This guide explains how the new drift export is built, what differs from Leon's export, and where to check each
difference. The drift export is the training data for the Sinz lab's drift models: per trial, the neurons' responses
to natural images plus the animal's behaviour and eye data.

- **Source.** The Sinz lab (Fabian Sinz and colleagues) builds the export **directly from the DataJoint database**
  (the lab's database of recordings and analysis results). It uses no intermediate files: no export trees, no cached
  pupil or FaceMap files, no `roi_group` snapshots.
- **Requirements.** The export follows **the Sinz lab's** export requirements:
  [`working-notes/rose-lab-export-requirements.md`](https://github.com/sinzlab/drift-models/blob/main/working-notes/rose-lab-export-requirements.md)
  in sinzlab/drift-models.
- **Recipe.** [`notebooks/23_drift_export_from_datajoint.ipynb`](../notebooks/23_drift_export_from_datajoint.ipynb).
  It uses plain DataJoint virtual modules (table access without this repository's code), a read-only session, and
  no code from this repository. Its output has the same folder layout and file names as Leon's
  `inception_loops_input`.
- **Result.** The neural data reproduce Leon's export exactly. Behaviour and eye data differ on purpose. Each
  difference is listed below and can be accepted or rejected.

## Where every exported array comes from

This table maps each exported array to the database table it is read from.

| Exported | Database source |
|---|---|
| sessions, recordings, dates | `session.Session`, `session.SessionSameSite`, `scan.Scan` |
| trials, image ids, tiers, onsets | `event.Event` (`Natural Image:*`, `bench2p_frames`; photodiode `aux_photodiode` where recorded) |
| neurons | `imaging.Segmentation.Mask` × `MaskClassification` (soma), Leon's curations; ROI QC flag from `imaging.RoiQC.Rejected` |
| responses | `imaging.Activity.Trace`, `suite2p_deconvolution` (OASIS), mean over 2P frames `[on+3, on+3+n)` |
| global ids across days | `cell_registration.CellRegResult.Member` of the CellReg run Leon exported from (**not** `roi_group`) |
| cortical coordinates | own ROI centre (`Segmentation.Mask`); registered centroid (`CellRegResult.Cell`) as `cell_motor_coordinates_aligned` |
| camera frame times | `facemap.FrameSync` |
| running | `behavior.TreadmillRecording.Channel` (`wheel_pos`) |
| pupil size and centre | `pupil_tracking.PupilEllipseFitting`, parameter set 12 (rim fit) |
| glint | `pupil_tracking.CorrectedGlint`, parameter set 3 |
| face motion | `facemap.FacialSignal.Trace` (Leon's site runs) |
| gratings | `roselab_responsiveness.Readout.Cell` (oasis / gratings / read-out 2) |
| not in the database | the stimulus image files (read from the server share), rig geometry (notebook 23, section 16) |

Terms used in the table and below:

- **ROI** (region of interest): the pixels that the cell-detection software (suite2p) assigns to one cell.
- **Curation**: one reviewed version of a recording's ROI set; a recording can have several.
- **ROI QC**: quality control that flags unusable ROIs (`imaging.RoiQC.Rejected`).
- **OASIS**: suite2p's deconvolution, which estimates spiking activity from the calcium trace.
- **CellReg**: software that matches the same neuron across recordings by position and shape. One CellReg run gives
  each matched neuron a global id.
- **on**, **n**: the 2P frame of image onset, and the window length in 2P frames.
- **Rim fit** (pupil set 12): an ellipse fitted to the pupil rim found in the camera image.
- **Glint**: the reflection of the infrared light on the cornea.
- **DLC** (DeepLabCut): a tool that tracks marked points in video; Leon's pupil and glint come from DLC markers.
- **FaceMap**: software that turns face video into motion signals.
- **Read-out**: the rule that turns a trace into one response value per trial (which frames, which baseline).

## Unchanged from Leon's export (checked in all 117 recordings)

- Neurons, unit ids, global ids.
- Responses (largest difference 0).
- Trial times, image ids and tiers.
- FaceMap values, except for the corrections in items 2 and 3.

## Changes: accept or reject each

Each row is one deliberate change, with the evidence for it.

- *Leon accepted all nine on 2026-12-03.*
- He also confirmed that the Natural Images runs are the identity for ROS-2356, 2357 and 2359. (The MEI-restim runs,
  re-stimulation with MEIs (most exciting inputs), only match MEI responses to cells.)

| # | Item | Leon (`inception_loops_input`, 2026-11-03) | This export | Evidence |
|---|---|---|---|---|
| 1 | Behaviour window | `[on, on+n)` | `[on+3, on+3+n)`, the same frames as the responses | The display shows the image 90–110 ms (≈ 3 frames) after the database onset (photodiode; v1-drift-audit notebook 04) |
| 2 | Camera clock | Frames counted from the gate end; above 150 unsaved triggers, from the gate start | The same, except where the unsaved count is outside 121 ± 5: there, frame i = trigger 121 + i after the gate opens. Applies to 4 recordings (scan9FPZHKKB, scan9FQ1UYJD, scan9FQACAG8, scan9G2HLHF1); Leon's times there are 0.72, 0.57, 0.32 and 0.13 s off. The other 113 are identical | Body-camera paw speed vs treadmill: start anchor within 0.05 s, gate end 0.35–0.73 s off. Pupil latency typical again. In 226 normal recordings the lag does not depend on the count (slope −0.02, 95% CI −0.11 to 0.07), so counting from the end is right there |
| 3 | FaceMap rows | His files | 15 segments (ROS-1912, ROS-2356) whose rows are 4 video frames off the video are corrected | Measured against the DLC face markers (`facemap.FacemapProcessing.Segment.video_frame_offset`) |
| 4 | Running | 2.5-s box ahead of each sample, deg/s: each trial's value describes running about 1.23 s (1.35 trials) later | Unfiltered wheel speed, cm/s, on time | His column matches the treadmill best one trial later (r 0.98–0.99) |
| 5 | Pupil size and centre | Ellipse through the DLC pupil markers, his outlier rejection | Rim fit on the image (set 12) with its acceptance tests; rejected frames interpolated, fraction per trial in `meta/export/pupil_flags.npz` | Same window and timing: rim fit vs his DLC fit r ≥ 0.92 in every session (median 0.97–0.99). Against his files r drops to 0.44 (ROS-1881) and 0.80 (ROS-2210), through the different window and, in ROS-1881, his camera timing |
| 6 | Glint | DLC `IR` marker | Glint detected in the image (set 3) | Glint jumps over 40 px: 18,338 frames → 36 (partly by construction: set 3 itself drops re-detections that jump more than 40 px). Gaze vs his: median r 0.97 (x), 0.83 (y); below 0.5 in some recordings of ROS-1881, 2210, 2356, 2359. Between-session gaze differences hardly depend on the glint method (audit: r 0.976); the gain is fewer outlier trials within a recording |
| 7 | Statistics | Per recording | Pooled per animal; columns 0–2 stored minus the animal's median (value in `data/behavior/header.json`) | Same input to `make_pooledcentered_tree.py` |
| 8 | Neuron coordinates | `cell_motor_coordinates` = registered CellReg centroid | `cell_motor_coordinates` = own ROI centre; his values in `cell_motor_coordinates_aligned` (within 0.0005 px) | As the Sinz requirements ask (item 6). **Models that read `cell_motor_coordinates` must be pointed at `_aligned` to train as before** |
| 9 | Added, optional | – | Eye data in three levels (below), the set-12 3D eye-model angles (`eye3d_*`), `behavior_physical`, `roi_qc_rejected`, `tracked_in_all_sessions`, `meta/export/provenance.json` | Nothing removed |

Notes on the table:

- **Gate** (item 2): the recording gate, the period in which the recording runs. The "unsaved count" is the number
  of camera triggers in it without a saved video frame.
- **Box** (item 4): a moving average over 2.5 s.

**Gratings.** Grating responses use Leon's layout: `<mouse>_MG_results.npy`, `_MG_behavior.npz`, and `_imgmatched`
(matched through the joint images-and-gratings CellReg run).

- They reproduce his files exactly (max diff 3e-5).
- Exception, by Leon's decision: ROS-1907 uses the January 2026 grating run (2026-12-03; 116 neurons; his July file used the 2024 run, 111).
- ROS-1841 uses Leon's new curations of 2026-12-02 for gratings too (run `3eeda6f6…`; read-outs computed 2026-12-03),
  so it no longer equals his July file either (74 neurons instead of 63).
- They are given for all 11 mice (notebook 23, section 15).

## Eye data: three levels

The export gives eye position at three levels of processing, so a model can use the raw positions, the
movement-corrected vector, or angles in degrees.

- All levels come from the corrected data: pupil = set-12 rim fit, glint = set 3, camera times from `FrameSync`.
- Values are per trial, over the behaviour window.
- The keys are the same in `meta/export/eye.npz` and in the grating behaviour files.

| Level | Keys | What it is |
|---|---|---|
| 1. Raw positions | `pupil_x_px`, `pupil_y_px`, `glint_x_px`, `glint_y_px` (+ `pupil_interp_frac`, `glint_interp_frac`) | where the pupil centre and the glint are in the camera image |
| 2. Pupil−glint vector | `pupil_glint_x_px`, `pupil_glint_y_px` | level 1 pupil minus glint; the glint cancels camera and head movement. Identical to `data/pupil_center`, the model input |
| 3. Degrees | `eye_azimuth_deg`, `eye_elevation_deg`, with `eye_radius_px`, `eye_reference_px` | level 2 turned into eye rotation: asin((v − mouse median) / R), R = the mouse's eye radius. 0° is the same on every day |

Do not confuse level 3 with `eye3d_azimuth_deg` and `eye3d_elevation_deg`. Those are the angles of the set-12 3D eye
model. They are relative to each recording; their offsets are in `eye3d_*_offset_deg`.

Checks across all 117 recordings (notebook 23, section 14.1):
- Level 1 → 2 is exact (0 px on all measured frames).
- Azimuth agrees with the 3D model within recordings (median over recordings r = 0.95). Level 3 is about 1.3× smaller, because the
  glint moves a little with the eye.
- Elevation agrees only moderately (median over recordings r = 0.64). Vertical movements are small (about 2° SD); treat with care.
- The 3D model's day offsets partly track real gaze changes. They are unreliable in ROS-1985 (9° SD, opposite to
  level 3).

## `roi_group` is not an identity

This section explains why the export does not take global neuron ids from `roi_group`.

- `imaging.Segmentation.Mask.roi_group` is overwritten in place whenever a CellReg run is imported.
- It lands on whichever curation is newest at that moment.
- No history is kept.

Today it holds:

- **ROS-2356 and ROS-2359:** the MEI-restim run of 2026-10-18. About 5% of masks are grouped differently from the
  Natural Images run that the export and Leon's models use.
- **ROS-1907 gratings:** the January 2026 re-run, which the export now uses too (Leon, 2026-12-03), not the 2024 run
  behind his July grating file.

The export therefore takes identities from `cell_registration` runs. A full copy of `roi_group` as of
2026-12-03 09:52 is in `cell_registration.RoiGroupSnapshot`, snapshot `965fa1570c08…`, 3,433,769 masks.

> The Sinz-lab note [`rose-lab-datajoint-access.md`](https://github.com/sinzlab/drift-models/blob/main/working-notes/rose-lab-datajoint-access.md)
> (2026-10-20) is out of date. It still points to `roi_group` for global ids. It lists corrected pupil and glint,
> FaceMap, pooled statistics, image-matched gratings and CellReg match quality as "not yet in the database". All of
> these are now in the database or computed by notebook 23 from it.

## How to check

This table points to the notebook or document that checks each part of the export.

| What | Where |
|---|---|
| Every array, his export vs this one, one mouse | notebook 23, section 13 (the cross-check function runs on any mouse) |
| All 117 recordings, summary | notebook 23, section 14; differences in one table: section 17 |
| Timing, his vs corrected | [`notebooks/25_drift_timing_leon_vs_corrected.ipynb`](../notebooks/25_drift_timing_leon_vs_corrected.ipynb) |
| Camera clock, all off-count recordings | v1-drift-audit [`docs/camera_timing_offcount_sessions.md`](https://github.com/trose-neuro/v1-drift-audit/blob/main/docs/camera_timing_offcount_sessions.md), [`notebooks/19_timing_sync_audit.ipynb`](https://github.com/trose-neuro/v1-drift-audit/blob/main/notebooks/19_timing_sync_audit.ipynb) |
| Pupil, glint, outliers, per animal | v1-drift-audit [`notebooks/qc/`](https://github.com/trose-neuro/v1-drift-audit/tree/main/notebooks/qc) (one notebook per animal), [`notebooks/21_fabian_export_and_improvements.ipynb`](https://github.com/trose-neuro/v1-drift-audit/blob/main/notebooks/21_fabian_export_and_improvements.ipynb), [`notebooks/16_pupil_and_glint_old_vs_new.ipynb`](https://github.com/trose-neuro/v1-drift-audit/blob/main/notebooks/16_pupil_and_glint_old_vs_new.ipynb) |
| Example figures from the export | [`notebooks/24_drift_example_figures.ipynb`](../notebooks/24_drift_example_figures.ipynb) |
| CellReg tables, how to query | [`notebooks/19_cell_registration_schema_tour.ipynb`](../notebooks/19_cell_registration_schema_tour.ipynb), [`notebooks/17_cell_registration_ingest.ipynb`](../notebooks/17_cell_registration_ingest.ipynb) |

**Models.**
- Leon's saved checkpoints load in the sinzlab drift-models code. They reproduce his own scores to 4 decimals
  (ROS-2357, seed 0).
- Loading needs one local change: his checkpoints name a recording `<mouse>-sess<id>-scan<id>`, while the current
  loader builds `<mouse>-<folder name>`.
- The fair comparison: train his configs (`restim_SR_*`, `restim_DR_*`) on his tree and on this one, with the same
  seeds, and compare per-neuron test correlations.
- A first run of the standard model on 3 recordings each of ROS-1841 and ROS-2359 gave +1.2% single-trial
  correlation with these inputs, and no change in the trial-averaged one.

## For an agent re-evaluating this

Follow these steps to re-check the export without changing the database.

1. Read the Sinz requirements first, then notebook 23 top to bottom. Every `# DEF` cell (a cell that defines
   functions) is self-contained.
2. Work read-only: `SET SESSION transaction_read_only = 1`, DataJoint virtual modules, no `import adamacs.pipeline`.
3. Restrict `event.Event` by `session_id` and `scan_id`, since it has about a billion rows. Restrict `paramset_idx` and
   `curation_id` explicitly at and below `imaging.Fluorescence`.
4. Do not take identities from `roi_group` (see above). Use `cell_registration.CellRegResult.Member` with an explicit
   `cellreg_run_id`.
5. To test an item, rebuild one recording with notebook 23 and change only that item. Compare against Leon's tree
   with notebook 23's `compare_with_leon`.
6. ROS-1841 uses Leon's new curations (re-curated 2026-12-02, re-exported 2026-12-03): natural images run
   `3f383e88…`, gratings run `3eeda6f6…`. Unit ids and global ids equal his re-export in all 11 recordings.
