# SR/DR drift models on Leon's vs the database behaviour (notebook 26)

Run order (2026-12-03). Hosts: TATCHU3 for the database export, BUGPU for everything else (GPUs 1-3 only).

1. `export_beh.py MOUSE OUTROOT` (TATCHU3, env `datajoint`): database export of one mouse with notebook 23's code,
   images off. Copy `data/behavior`, `data/pupil_center`, `meta/statistics/{behavior,pupil_center}`,
   `meta/neurons/global_unit_ids.npy` of each recording to BUGPU `~/drift_bench_behav/ours_export/`.
2. `build_trees.py MOUSE ~/drift_bench_behav/ours_export ~/drift_bench_behav/trees`: Leon's split tree with only
   behaviour, pupil and their statistics replaced (checks trial count, trial order, tracked ids).
3. `make_pooledcentered_tree.py` (sinzlab/drift-models `analyses/`) on `trees/ours_split` -> `trees/ours_pc`.
   Leon's arm is his own centred tree `inception_loops_input/split_data_pooledcentered`.
4. `compare_inputs.py inputs_leon_vs_ours.csv`: input correlations per recording and column.
5. `launch.sh SEED` (seeds 42 and 0): 12 fits per seed. drift-models main 07993ac with one loader line changed
   (`load_splitted_mouse_data_all_neurons` and `build.data_key_for_scan`: data key from the last `_`-part of the
   scan name, as in Leon's fork). The running fits loaded only the first change, so their built-in post-training
   scoring fails after the checkpoint is saved; `score_neurons.py` does the scoring).
6. `score_neurons.py neuron_scores.csv` (one GPU): per-neuron test scores of every fit, plus Leon's own ROS-2357
   checkpoint. The CSVs go to `notebooks/data/drift_models_behaviour/`, which git ignores (repo rule: no data
   files); the copies of record (`inputs_leon_vs_ours.csv`, `neuron_scores.csv.gz`, `fits.json`) and all checkpoints
   stay on ibehaveGPU1 under `~/drift_bench_behav/`.
   `corr_fixed` replaces every trial's behaviour by the session mean. drift-models' `FixedBehavior` only does that
   when no behaviour is passed, and the scorer always passes it, so the script overrides the wrapper's forward;
   without that, `corr_fixed` equals `corr` and the behaviour gain is zero everywhere.

## Pupil-size change as a slope (notebook 26, section 7)

1. `pupil_slope.py OUT.npz MOUSE...` (TATCHU3, env datajoint, run from `notebooks/`): per trial, the slope of a line
   through every camera frame of the behaviour window, next to the exported two-end value.
2. `build_slope_tree.py SLOPES.npz OURS_PC OURS_SPLIT DST MOUSE...` (BUGPU): tree `ours_slope` = `ours_pc` with column 2
   replaced, centring and spread kept.
3. `launch_slope.sh MOUSE...`: the 12 SR/DR fits (seeds 0, 42; GPUs 1–3 only).
4. `score_neurons.py` (data key `slope`), then `slope_fits.py` (adds the fits to `fits.json`) and `slope_vs_leon.py`
   (`slope_vs_leon.csv`, per-session r of the three versions of column 2).
