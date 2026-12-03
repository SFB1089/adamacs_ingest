# Drift export from DataJoint: what changed, and how to check it

*For Leon Kremers and his agents; also for the Sinz lab. Written by Claude (Anthropic) for Tobias Rose, 2026-12-03.*

## The goal

The Sinz lab (Fabian Sinz and colleagues) builds the drift-model training data **from the DataJoint database
itself**. It does not use intermediate files: no export trees, no cached pupil or FaceMap files, no `roi_group`
snapshots. The export then follows **their** export requirements:
[`working-notes/rose-lab-export-requirements.md`](https://github.com/sinzlab/drift-models/blob/main/working-notes/rose-lab-export-requirements.md)
in sinzlab/drift-models.

The recipe is [`notebooks/23_drift_export_from_datajoint.ipynb`](../notebooks/23_drift_export_from_datajoint.ipynb).
It uses plain DataJoint virtual modules, a read-only session, and no code from this repository. Its output has
the same folder layout and file names as Leon's `inception_loops_input`.

The neural side reproduces Leon's export exactly. Where the behaviour and eye data differ, the difference is
deliberate and listed below; each item can be accepted or rejected.

## Where every exported array comes from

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

## Unchanged from Leon's export (checked in all 117 recordings)

Neurons, unit ids, global ids, responses (largest difference 0), trial times, image ids and tiers.
FaceMap values are identical except for the corrections in items 2 and 3.

## Changes: accept or reject each

| # | Item | Leon (`inception_loops_input`, 2026-11-03) | This export | Evidence |
|---|---|---|---|---|
| 1 | Behaviour window | `[on, on+n)` | `[on+3, on+3+n)`, the same frames as the responses | The display shows the image 90–110 ms (≈ 3 frames) after the database onset (photodiode; v1-drift-audit notebook 04) |
| 2 | Camera clock | Frames counted from the gate end; above 150 unsaved triggers, from the gate start | The same, except where the unsaved count is outside 121 ± 5: there, frame i = trigger 121 + i after the gate opens. Applies to 4 recordings (scan9FPZHKKB, scan9FQ1UYJD, scan9FQACAG8, scan9G2HLHF1); Leon's times there are 0.72, 0.57, 0.32 and 0.13 s off. The other 113 are identical | Body-camera paw speed vs treadmill: start anchor within 0.05 s, gate end 0.35–0.73 s off. Pupil latency typical again. In 226 normal recordings the lag does not depend on the count (slope −0.02, 95% CI −0.11 to 0.07), so counting from the end is right there |
| 3 | FaceMap rows | His files | 15 segments (ROS-1912, ROS-2356) whose rows are 4 video frames off the video are corrected | Measured against the DLC face markers (`facemap.FacemapProcessing.Segment.video_frame_offset`) |
| 4 | Running | 2.5-s box ahead of each sample, deg/s: 1.23 s (1.35 trials) late | Unfiltered wheel speed, cm/s, on time | His column matches the treadmill best one trial later (r 0.98–0.99) |
| 5 | Pupil size and centre | Ellipse through the DLC pupil markers, his outlier rejection | Rim fit on the image (set 12) with its acceptance tests; rejected frames interpolated, fraction per trial in `meta/export/pupil_flags.npz` | Pupil size r ≈ 0.97–0.99 vs his |
| 6 | Glint | DLC `IR` marker | Glint detected in the image (set 3) | Jumps over 40 px: 18,338 frames → 36. Gaze x median r 0.97, gaze y 0.83 vs his (below 0.5 in ROS-2210, 2356, 2359) |
| 7 | Statistics | Per recording | Pooled per animal; columns 0–2 stored minus the animal's median (value in `data/behavior/header.json`) | Same input to `make_pooledcentered_tree.py` |
| 8 | Neuron coordinates | `cell_motor_coordinates` = registered CellReg centroid | `cell_motor_coordinates` = own ROI centre; his values in `cell_motor_coordinates_aligned` (within 0.0005 px) | As the Sinz requirements ask (item 6). **Models that read `cell_motor_coordinates` must be pointed at `_aligned` to train as before** |
| 9 | Added, optional | – | Eye angles from the 3D eye model (`meta/export/eye.npz`), `roi_qc_rejected`, `tracked_in_all_sessions`, `meta/export/provenance.json` | Nothing removed |

Gratings use Leon's layout (`<mouse>_MG_results.npy`, `_MG_behavior.npz`, and `_imgmatched` through the joint
images-and-gratings CellReg run). They reproduce his files exactly (max diff 3e-5) and are given for all 11 mice
(notebook 23, section 15).

## `roi_group` is not an identity

`imaging.Segmentation.Mask.roi_group` is overwritten in place whenever a CellReg run is imported. It lands on
whichever curation is newest at that moment, and no history is kept. Today it holds:

- **ROS-2356 and ROS-2359:** the MEI-restim run of 2026-10-18. About 5% of masks are grouped differently from the
  Natural Images run that the export and Leon's models use.
- **ROS-1907 gratings:** the January 2026 re-run, not the 2024 run behind Leon's July grating file.

The export therefore takes identities from `cell_registration` runs. A full copy of `roi_group` as of
2026-12-03 09:52 is in `cell_registration.RoiGroupSnapshot`, snapshot `965fa1570c08…`, 3,433,769 masks.

> The Sinz-lab note [`rose-lab-datajoint-access.md`](https://github.com/sinzlab/drift-models/blob/main/working-notes/rose-lab-datajoint-access.md)
> (2026-10-20) still points to `roi_group` for global ids, and lists corrected pupil and glint, FaceMap, pooled
> statistics, image-matched gratings and CellReg match quality as "not yet in the database". All of these are now
> in the database or computed by notebook 23 from it.

## How to check

| What | Where |
|---|---|
| Every array, his export vs this one, one mouse | notebook 23, section 13 (the cross-check function runs on any mouse) |
| All 117 recordings, summary | notebook 23, section 14; differences in one table: section 17 |
| Timing, his vs corrected | [`notebooks/25_drift_timing_leon_vs_corrected.ipynb`](../notebooks/25_drift_timing_leon_vs_corrected.ipynb) |
| Camera clock, all off-count recordings | v1-drift-audit [`docs/camera_timing_offcount_sessions.md`](https://github.com/trose-neuro/v1-drift-audit/blob/main/docs/camera_timing_offcount_sessions.md), [`notebooks/19_timing_sync_audit.ipynb`](https://github.com/trose-neuro/v1-drift-audit/blob/main/notebooks/19_timing_sync_audit.ipynb) |
| Pupil, glint, outliers, per animal | v1-drift-audit [`notebooks/qc/`](https://github.com/trose-neuro/v1-drift-audit/tree/main/notebooks/qc) (one notebook per animal), [`notebooks/21_fabian_export_and_improvements.ipynb`](https://github.com/trose-neuro/v1-drift-audit/blob/main/notebooks/21_fabian_export_and_improvements.ipynb), [`notebooks/16_pupil_and_glint_old_vs_new.ipynb`](https://github.com/trose-neuro/v1-drift-audit/blob/main/notebooks/16_pupil_and_glint_old_vs_new.ipynb) |
| Example figures from the export | [`notebooks/24_drift_example_figures.ipynb`](../notebooks/24_drift_example_figures.ipynb) |
| CellReg tables, how to query | [`notebooks/19_cell_registration_schema_tour.ipynb`](../notebooks/19_cell_registration_schema_tour.ipynb), [`notebooks/17_cell_registration_ingest.ipynb`](../notebooks/17_cell_registration_ingest.ipynb) |

**Models.** Leon's saved checkpoints load in the sinzlab drift-models code and reproduce his own scores to 4
decimals (ROS-2357, seed 0). Loading needs one local change: his checkpoints name a recording `<mouse>-sess<id>-scan<id>`,
while the current loader builds `<mouse>-<folder name>`.

The fair comparison is to train his configs (`restim_SR_*`, `restim_DR_*`) on his tree and on this one, with the
same seeds, and compare per-neuron test correlations. A first run of the standard model on 3 recordings each of
ROS-1841 and ROS-2359 gave +1.2% single-trial correlation with these inputs, and no change in the trial-averaged one.

## For an agent re-evaluating this

1. Read the Sinz requirements first, then notebook 23 top to bottom. Every `# DEF` cell is self-contained.
2. Work read-only: `SET SESSION transaction_read_only = 1`, DataJoint virtual modules, no `import adamacs.pipeline`.
3. Restrict `event.Event` by `session_id` and `scan_id`, since it has about a billion rows. Restrict `paramset_idx` and
   `curation_id` explicitly at and below `imaging.Fluorescence`.
4. Do not take identities from `roi_group` (see above). Use `cell_registration.CellRegResult.Member` with an explicit
   `cellreg_run_id`.
5. To test an item, rebuild one recording with notebook 23 and change only that item. Compare against Leon's tree
   with notebook 23's `compare_with_leon`.
6. ROS-1841 is pending. Leon re-curated it and re-ran CellReg on 2026-12-02: natural images run `3f383e88…`, gratings
   run `3eeda6f6…`, both in the database, 22 of 22 columns matching his `roi_group`. The export switches once his own
   re-export exists to compare against.
