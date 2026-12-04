"""Per-neuron test-tier scores of every behcmp fit (SR/DR x Leon/our behaviour), for notebook 26.
For each tracked (global) neuron and session: single-trial correlation with the recorded behaviour (corr), the same with
every trial's behaviour replaced by the session mean (corr_fixed; corr - corr_fixed = what behaviour adds), and the
correlation to the repeat-averaged response (corr_avg). Each fit is scored on its own tree.
usage (BUGPU, one GPU): score_neurons.py OUT.csv [checkpoint ...]   (default: all behcmp checkpoints)"""
import os, sys, glob, csv, json
import numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/drift_bench_behav/dm/src"))
from driftmodels.fitting import fits
from driftmodels.fitting.config import read_config
from driftmodels.metrics.correlations import correlations_all_neurons_one_scan

DATA = {"leon": "/mnt/data/leonk/inception_loops_input/split_data_pooledcentered/",
        "leon_own": "/mnt/data/leonk/inception_loops_input/split_data_pooledcentered/",
        "ours": os.path.expanduser("~/drift_bench_behav/trees/ours_pc/"),
        "slope": os.path.expanduser("~/drift_bench_behav/trees/ours_slope/")}
os.chdir(os.path.expanduser("~/drift_bench_behav/dm"))
out = sys.argv[1]
ckpts = sys.argv[2:] or sorted(p[:-len(".config.json")] for p in glob.glob("temp/models/cross_day_behcmp_*/*/*.config.json"))
done = set()
if os.path.exists(out):
    with open(out) as f:
        done = {r["checkpoint"] for r in csv.DictReader(f)}
dev = "cuda"
new = not os.path.exists(out)
with open(out, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["checkpoint", "mouse", "arm", "behaviour", "seed", "session", "scan", "global_id",
                    "corr", "corr_fixed", "corr_avg"])
    for ck in ckpts:
        if ck in done:
            continue
        if "drift_bench_leonmodels" in ck:   # Leon's own saved SR fit (section 6 of notebook 26), on his tree
            tag, arm, beh = "leon_own", "SR", "leon_own"
        else:
            tag = ck.split("/")[2].replace("cross_day_", "")          # behcmp_SR_packed_leon
            arm, beh = tag.split("_")[1], tag.split("_")[-1]
        cfg = read_config(ck + ".config.json")
        mouse, scans, seed = cfg["mouse_id"], cfg["scans"], cfg["seeds"][0]
        model = fits.load(ck, dev, data_path=DATA[beh]).eval()
        fixed = fits.load(ck, dev, data_path=DATA[beh], behavior="mean").eval()
        assert isinstance(fixed, fits.FixedBehavior), "model has no modulator"
        # FixedBehavior only fills in the mean when no behaviour is passed, but the scorer always passes each
        # trial's own; override it so every trial gets its session mean training-trial behaviour vector.
        _fwd = fixed.forward
        fixed.forward = lambda x, *a, behavior=None, **k: _fwd(x, *a, behavior=None, **k)
        for si, scan in enumerate(scans, 1):
            ids = np.load(f"{DATA[beh]}{mouse}/{scan}_global/meta/neurons/global_unit_ids.npy")
            with torch.no_grad():
                c, _, a, _ = correlations_all_neurons_one_scan(mouse, model, scan, DATA[beh], splitted_model=True, device=dev)
                cf, _, _, _ = correlations_all_neurons_one_scan(mouse, fixed, scan, DATA[beh], splitted_model=True, device=dev)
            assert len(c) == len(ids), (scan, len(c), len(ids))
            for g, x, xf, xa in zip(ids, c, cf, a):
                w.writerow([ck, mouse, arm, beh, seed, si, scan.split("_")[-1], int(g), x, xf, xa])
            f.flush()
        print(tag, mouse, seed, "scored", flush=True)
        del model, fixed; torch.cuda.empty_cache()
