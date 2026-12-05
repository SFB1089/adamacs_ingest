"""Build notebooks/26_drift_models_behaviour_leon_vs_db.ipynb: does the corrected behaviour change what the
drift models predict?

The current sinzlab/drift-models SR model (the standard model) and its DR counterpart are trained twice on each of
three mice: once on Leon Kremers' behaviour and once on the behaviour of the database export (notebook 23). Nothing
else differs. The notebook reads three small files in notebooks/data/drift_models_behaviour/ (written on BUGPU by
scripts/drift_models_behaviour/), so it needs no GPU and no database.

    python scripts/make_drift_models_behaviour_notebook.py notebooks/26_drift_models_behaviour_leon_vs_db.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/26_drift_models_behaviour_leon_vs_db.ipynb
"""
import sys

import nbformat as nbf

C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Drift models trained on Leon's behaviour and on the database behaviour

**Question.** The database export (notebook 23) corrects several behaviour channels: the camera clock, the pupil fit,
the glint, the running filter and FaceMap timing. Does that change how well the drift models predict the neurons?

**Answer in short.** See section 8. The rest of the notebook shows how it was measured.

**What was compared.** The two models of the Sinz lab's restimulation experiment
(`sinzlab/drift-models`, `RESTIM_MODEL.md`):

- **SR (shared readout features).** Every neuron has one set of readout features for all days. Only a few per-day
  numbers are free (each day's readout scale and bias, and its eye calibration). Since 2026-10-18 this is the Sinz
  lab's standard model.
- **DR (per-day readout features).** The same model, except that every neuron gets new readout features on every
  day. DR can absorb day-to-day change ("drift"); SR cannot. The SR–DR difference is the quantity the drift project
  is about.

Both use the `CoreFiLMShared` behaviour modulator: one small network, shared by all days, that turns the trial's
behaviour (24 numbers) into a gain on the core's feature channels.

**What differs between the two trainings: only the behaviour.** For each mouse there are two data trees:

| | images, responses, neurons, coordinates, splits | behaviour (24 columns) and pupil–glint position |
|---|---|---|
| **Leon** | Leon's tree (`inception_loops_input/split_data_pooledcentered`, his export of 2026-11-03) | Leon's |
| **ours** | the same files (links to Leon's tree) | from the database export (notebook 23), centred the same way |

The 24 behaviour columns are, in both: running speed, pupil size, pupil-size change, 10 FaceMap face-movie
components, 10 face-motion components and motion energy. The pupil–glint position (`pupil_center`) drives the
model's eye calibration.

**Terms.**
- **Single-trial correlation**: correlation, over the test trials, between a neuron's recorded and predicted
  response. This is what behaviour can improve, because behaviour mostly explains trial-to-trial variability.
- **Correlation to average**: the same, against the neuron's response averaged over the repeats of each test image.
  It measures the stimulus part of the prediction.
- **Behaviour gain**: single-trial correlation with each trial's own behaviour, minus the same model fed the session's
  mean behaviour on every trial. It is what the behaviour data adds to the prediction.
- **Seed**: the random start of a training run. Two runs that differ only in seed differ by about 0.002–0.006 per session in mean
  correlation, so a difference smaller than that is noise.
""")

md(r"""
## 1. Setup

**Mice.** Three of the eleven export mice:

- **ROS-1881**: the largest corrections. Two recordings use the start-anchored camera clock (Leon's times are 0.6–0.7 s
  off), and its pupil and glint differ most from Leon's.
- **ROS-2356**: the vertical pupil–glint position differs most; one recording is start-anchored.
- **ROS-2357**: Leon's most recent animal. His own saved SR model of it gives a reference score (section 6).

**Training.** Current `sinzlab/drift-models` main (commit in the table below), the spec files
`configs/training/restim_SR_CoreFiLMShared_top10pc.json` and `restim_DR_CoreFiLMShared_top10pc.json`, with two
settings that make them read Leon's tree as his own models do:

- `behavior_components 0…23`: the 24 columns are stored packed, one after the other;
- `coordinate_source cell_motor_coordinates`: in Leon's tree this array already holds the registered centroids.

Everything else is the standard setting: up to 600 epochs with early stopping, the same for every fit. Each
(mouse, model, behaviour) was trained with seeds 42 and 0: 3 × 2 × 2 × 2 = 24 fits, on BUGPU GPUs 1–3. One loader line
was changed so the code builds data keys from Leon's folder names (`ROS-2357_2026-10-10_scan9G2MZC26` →
`ROS-2357-sess9G2MZC26-scan9G2MZC26`), as in Leon's fork; it applies to every fit alike.

**Scores.** Every fit was re-scored on the test tier for each tracked neuron and session, with the drift-models
scoring code (`correlations_all_neurons_one_scan`; behaviour gain via `fits.load(..., behavior="mean")`). Only
tracked neurons (`_global`) are scored: they are the same cells on every day and in both trees.
""")

code(r"""
import os, json
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from scipy import stats

D = os.environ.get("DRIFT_MODELS_BEHAVIOUR_DATA", "data/drift_models_behaviour")
inputs = pd.read_csv(f"{D}/inputs_leon_vs_ours.csv")
scores = pd.read_csv(f"{D}/neuron_scores.csv.gz")
meta = json.load(open(f"{D}/fits.json"))
scores["gain"] = scores["corr"] - scores["corr_fixed"]
ses = (scores.groupby(["mouse", "arm", "behaviour", "seed", "session"])[["corr", "corr_avg", "gain"]].mean().reset_index())
scores_all = scores.copy()                                   # all fits, including the slope test (section 7)
scores = scores[scores.behaviour.isin(["leon", "ours"])]   # Leon's own fit is used only in section 6

mpl.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "legend.fontsize": 6, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.5, "lines.linewidth": 0.8, "figure.dpi": 150})
COL = {"leon": "#D55E00", "ours": "#0072B2", "slope": "#E69F00", "SR": "#009E73", "DR": "#CC79A7"}   # Okabe-Ito
MICE = sorted(scores["mouse"].unique())

pd.DataFrame(meta["fits"]).set_index(["mouse", "arm", "behaviour", "seed"])[["best_epoch", "checkpoint"]]
""")

code(r"""
print("drift-models commit:", meta["commit"], "| loader change:", meta["patch"])
print("trees:", json.dumps(meta["trees"], indent=1))
""")

md(r"""
## 2. How different are the inputs?

Before the models: how much do Leon's and our behaviour actually differ, trial by trial? The heat map shows, for every
recording (column) and input (row), the correlation over trials between Leon's value and ours. 1 means the same up to
scale and offset, which the model does not care about: it divides every column by its spread.

Running is shown twice: as stored, and with Leon's trial *i* against our trial *i + 1*. His 2.5-s running window
reaches forward into the next trial, so his value matches our next trial much better (notebook 25).
""")

code(r"""
show = ["running_speed", "pupil_size", "pupil_size_derivative", "face_movie_SVD_component_0", "face_movie_SVD_component_1",
        "face_motion_SVD_component_0", "face_motion_SVD_component_1", "face_motion_energy", "pupil_glint_x", "pupil_glint_y"]
lab = {"running_speed": "running", "pupil_size": "pupil size", "pupil_size_derivative": "pupil size change",
       "face_movie_SVD_component_0": "face movie 0", "face_movie_SVD_component_1": "face movie 1",
       "face_motion_SVD_component_0": "face motion 0", "face_motion_SVD_component_1": "face motion 1",
       "face_motion_energy": "motion energy", "pupil_glint_x": "pupil–glint x", "pupil_glint_y": "pupil–glint y"}
fig, axs = plt.subplots(1, len(MICE), figsize=(7.2, 2.6), sharey=True)
for ax, m in zip(axs, MICE):
    d = inputs[inputs.mouse == m]
    piv = d.pivot(index="name", columns="session", values="r").loc[show]
    run_next = d[d.name == "running_speed"].set_index("session")["r_leon_i_ours_i1"]
    piv = pd.concat([piv.iloc[:1], run_next.to_frame("running, Leon i vs ours i+1").T, piv.iloc[1:]])
    im = ax.imshow(piv.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns); ax.set_xlabel("session (day order)")
    ax.set_yticks(range(len(piv))); ax.set_yticklabels([lab.get(i, i) for i in piv.index]); ax.set_title(m, loc="left")
    for (i, j), v in np.ndenumerate(piv.values):
        if v < 0.8:
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=4.5, color="w")
fig.colorbar(im, ax=axs, shrink=0.8, label="r (Leon, ours) over trials")
plt.show()

t = (inputs[inputs.name.isin(show)].groupby(["name", "mouse"])[["r", "r_leon_i_ours_i1"]].median().unstack("mouse").round(2))
t.index = [lab[i] for i in t.index]
t
""")

md(r"""
**Reading the inputs.**

- **Pupil size and FaceMap agree closely** (r ≈ 0.96–1.00) except where the camera clock differs (ROS-1881 session 1,
  ROS-2356 session 5): there Leon's values are shifted in time.
- **Running agrees at r 0.67–0.85 as stored, 0.91–0.94 one trial apart**: the same signal, offset by Leon's
  forward-looking window. The remaining difference is the window shape (his 2.5-s box, our unfiltered speed in the
  response window).
- **Pupil-size change differs most** (r 0.3–0.65). It is a derivative, so the small timing and fit differences of
  pupil size are amplified.
- **Pupil–glint position**: x agrees (r ≈ 0.95–0.98); y differs, most in ROS-2356 (median r ≈ 0.5) and ROS-1881
  (≈ 0.75), where the corrected glint replaces a noisy DLC glint (notebook 23, section 8).
""")

md(r"""
## 3. Prediction scores, session by session

Each line joins Leon's behaviour (left) to ours (right) for one session, for the same model and seed. Upward lines mean
the database behaviour predicts better. The thick line is the mean over sessions.
""")

code(r"""
def paired(metric, ylabel):
    fig, axs = plt.subplots(2, len(MICE), figsize=(7.2, 4.0), sharey="row")
    for r, arm in enumerate(["SR", "DR"]):
        for c, m in enumerate(MICE):
            ax = axs[r, c]
            for seed, ls in ((42, "-"), (0, "--")):
                d = ses[(ses.mouse == m) & (ses.arm == arm) & (ses.seed == seed)].pivot(index="session", columns="behaviour", values=metric)
                for _, row in d.iterrows():
                    ax.plot([0, 1], [row["leon"], row["ours"]], color="0.6", lw=0.4, ls=ls)
                ax.plot([0, 1], [d["leon"].mean(), d["ours"].mean()], color=COL[arm], lw=2, ls=ls, label=f"seed {seed}")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Leon", "ours"]); ax.set_xlim(-0.3, 1.3)
            ax.set_title(f"{m}  {arm}", loc="left")
            if c == 0:
                ax.set_ylabel(ylabel)
    axs[0, -1].legend(loc="lower right")
    plt.tight_layout(); plt.show()
paired("corr", "single-trial correlation")
""")

md(r"""
## 4. Statistics

For every mouse and model the table gives:

- **Δ mean**: mean single-trial correlation with our behaviour minus with Leon's, over tracked neurons, sessions and
  both seeds.
- **sessions better**: in how many (session, seed) pairs ours scores higher, out of all.
- **Wilcoxon p**: signed-rank test over neurons on the per-neuron Δ (averaged over sessions and seeds). With hundreds of
  neurons this test detects even tiny differences, so read it together with the size.
- **seed noise**: the mean absolute difference between seed 42 and seed 0 of the same setting, per session. A Δ
  smaller than this is within what a second training run alone would change.
""")

code(r"""
def contrast(metric, a="leon", b="ours", df=None):
    rows = []
    df = scores if df is None else df[df.behaviour.isin([a, b])]
    for (m, arm), g in df.groupby(["mouse", "arm"]):
        per = g.pivot_table(index=["seed", "session", "global_id"], columns="behaviour", values=metric)
        dn = (per[b] - per[a]).groupby("global_id").mean()
        ds = (per[b] - per[a]).groupby(["seed", "session"]).mean()
        sm = g.groupby(["behaviour", "seed", "session"])[metric].mean().unstack("seed")
        noise = (sm[42] - sm[0]).abs().mean()
        rows.append(dict(mouse=m, model=arm, **{a: per[a].mean(), b: per[b].mean()}, delta=dn.mean(),
                         sessions_better=f"{(ds > 0).sum()}/{len(ds)}", wilcoxon_p=stats.wilcoxon(dn).pvalue,
                         seed_noise=noise, n_neurons=len(dn)))
    t = pd.DataFrame(rows).set_index(["mouse", "model"])
    return t.style.format({a: "{:.4f}", b: "{:.4f}", "delta": "{:+.4f}", "wilcoxon_p": "{:.1e}", "seed_noise": "{:.4f}"})
contrast("corr")
""")

code(r"""
fig, axs = plt.subplots(1, len(MICE), figsize=(7.2, 1.9), sharey=True)
for ax, m in zip(axs, MICE):
    for arm in ("SR", "DR"):
        g = scores[(scores.mouse == m) & (scores.arm == arm)]
        per = g.pivot_table(index=["seed", "session", "global_id"], columns="behaviour", values="corr")
        dn = (per["ours"] - per["leon"]).groupby("global_id").mean()
        ax.hist(dn, bins=np.linspace(-0.06, 0.06, 49), histtype="step", color=COL[arm], label=arm)
    ax.axvline(0, color="0.5", lw=0.5); ax.set_title(m, loc="left"); ax.set_xlabel("Δ single-trial corr. per neuron (ours − Leon)")
axs[0].set_ylabel("neurons"); axs[-1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 5. What the behaviour adds, and the stimulus part

**Behaviour gain** (first table below): how much each model's prediction improves from feeding it each trial's
own behaviour instead of the session mean. If our behaviour is more accurate, this gain should be larger with it.

**Correlation to average** (second table): the stimulus part. Behaviour should change it little; a large change here would
point to something other than behaviour, such as the eye calibration fed by the pupil–glint position.
""")

code(r"""
contrast("gain")
""")

code(r"""
contrast("corr_avg")
""")

md(r"""
**SR against DR under each behaviour.** The drift question is how much DR (per-day features) gains over SR. If the
behaviour correction changed that gain, it would change the drift conclusion; this table shows DR − SR with each
behaviour.
""")

code(r"""
rows = []
for (m, beh), g in scores.groupby(["mouse", "behaviour"]):
    per = g.pivot_table(index=["seed", "session", "global_id"], columns="arm", values="corr")
    d = (per["DR"] - per["SR"])
    rows.append(dict(mouse=m, behaviour=beh, DR_minus_SR=d.mean(),
                     sessions_DR_better=f"{(d.groupby(['seed', 'session']).mean() > 0).sum()}/{d.groupby(['seed', 'session']).ngroups}"))
pd.DataFrame(rows).pivot(index="mouse", columns="behaviour", values=["DR_minus_SR", "sessions_DR_better"])
""")

md(r"""
## 6. Sanity check against Leon's own model

Leon trained the SR model on ROS-2357 himself (seed 0, checkpoint copied to BUGPU, scored with the same code). Our
"Leon" SR fit, seed 0, should score about the same, within seed noise. If it did not, the comparison above would not
be comparing like with like.
""")

code(r"""
own = ses[(ses.mouse == "ROS-2357") & (ses.behaviour == "leon_own")]["corr"].mean()
refit = ses[(ses.mouse == "ROS-2357") & (ses.arm == "SR") & (ses.behaviour == "leon")].groupby("seed")["corr"].mean()
print(f"Leon's own SR fit, ROS-2357 seed 0:  {own:.4f}  (test tier, tracked neurons, mean over sessions)")
for seed, v in refit.items():
    print(f"our refit on his tree, seed {seed:>2}:     {v:.4f}  (difference {v - own:+.4f})")
""")

md(r"""
## 7. Pupil-size change as a slope

**Why test this.** Column 2, *pupil-size change*, is the mean of the frame-to-frame differences of pupil size over the
trial window. That mean equals (last frame − first frame) / n, so it is set by the two frames at the window ends and
carries their noise. This explains why Leon's and our values agree poorly (section 2) even where pupil size agrees.
The Sensorium benchmark defines the column the same way (a central difference averaged over the window), so it has
the same weakness.

**The test.** A third tree, *slope*, is the "ours" tree with column 2 replaced by the slope of a straight line fitted
through every camera frame of the window (`scripts/drift_models_behaviour/pupil_slope.py`, `build_slope_tree.py`).
Nothing else changes: the column keeps its centring and its spread. The same 12 SR/DR fits (3 mice × 2 models × 2 seeds)
were trained and scored on it.

First, how the three versions of the column relate, per session (r over trials):
""")

code(r"""
sv = pd.read_csv(f"{D}/slope_vs_leon.csv")
print(sv.groupby("mouse")[["r_leon_twoend", "r_leon_slope", "r_twoend_slope"]].median().round(2).to_string())
fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.2))
for m in MICE:
    d = sv[sv.mouse == m]
    axs[0].scatter(d.r_leon_twoend, d.r_leon_slope, s=8, label=m)
    axs[1].plot(d.session, d.r_twoend_slope, marker="o", ms=2, label=m)
axs[0].plot([0, 1], [0, 1], color="0.6", lw=0.5); axs[0].set_xlabel("r (Leon, two-end)"); axs[0].set_ylabel("r (Leon, slope)")
axs[0].set_title("agreement with Leon's column", loc="left"); axs[0].legend()
axs[1].set_xlabel("session"); axs[1].set_ylabel("r (two-end, slope)"); axs[1].set_ylim(0, 1); axs[1].set_title("two-end vs slope", loc="left")
plt.tight_layout(); plt.show()
""")

md(r"""
**Prediction with the slope.** Δ = slope tree − "ours" tree (two-end value); everything else as in section 4.
""")

code(r"""
contrast("corr", "ours", "slope", scores_all)
""")

code(r"""
contrast("gain", "ours", "slope", scores_all)
""")

code(r"""
contrast("corr", "leon", "slope", scores_all)
""")

md(r"""
**Reading the slope test.**

| mouse | single-trial Δ (slope − two-end) SR / DR | behaviour gain Δ SR / DR | correlation to average Δ SR / DR |
|---|---|---|---|
| ROS-1881 | **+0.009** (22/22) / −0.001 (5/22) | +0.001 / −0.002 | **+0.015** / −0.001 |
| ROS-2356 | **+0.005** (21/22) / +0.000 (11/22) | −0.001 / +0.000 | **+0.007** / +0.000 |
| ROS-2357 | −0.002 / −0.001 (within seed noise) | −0.000 / +0.001 | −0.002 / −0.001 |

- **The column carries no more usable information as a slope.** The behaviour gain (trial behaviour vs session mean)
  is unchanged in every mouse and model (|Δ| ≤ 0.002, about seed noise). If the slope were a better measurement, the
  gain is where it would show.
- **SR improves in ROS-1881 and ROS-2356, but through the stimulus part.** The correlation to average rises as much as
  the single-trial correlation, and DR does not change. So the SR gain is a different training outcome with an
  otherwise identical input, not a better pupil signal; both seeds agree, so it is not one unlucky run.
- **Agreement with Leon does not improve** (first table): the poor match of column 2 with Leon's is not mainly the
  end-point noise of our value. His column, from his fit and window, has its own noise.
- **Consequence for the drift reading.** With the slope, ROS-1881 SR reaches DR (DR − SR ≈ −0.002), so the ROS-1881 DR
  advantage seen with the two-end value (+0.008) is not robust to this one column. Drift conclusions in single mice
  should not rest on DR − SR differences of this size.
- **Recommendation:** keep the export's definition (it matches Leon's and the Sensorium benchmark), and do not switch
  to the slope for model inputs.
""")

md(r"""
## 8. Verdict

**The database behaviour predicts at least as well as Leon's, and clearly better where the two differ most.**

| mouse | single-trial Δ (ours − Leon) | sessions better | reading |
|---|---|---|---|
| ROS-1881 | SR +0.020, DR +0.028 | 20/22, 22/22 | clearly better, 4–6 × seed noise |
| ROS-2356 | SR +0.003, DR +0.009 | 17/22, 21/22 | slightly better; DR beyond seed noise |
| ROS-2357 | SR +0.001, DR −0.002 | 11/22, 8/22 | no difference (p ≈ 0.3, within seed noise) |

- **Where the gain comes from.** In ROS-1881 the behaviour gain (trial behaviour vs session mean) rises by about
  0.01 with ours, so the behaviour columns themselves carry more usable information. The stimulus part (correlation to
  average) also rises in DR (+0.025), which points to the eye inputs (corrected pupil–glint position) as well as
  behaviour. In ROS-2357 the behaviour gain is slightly lower with ours (DR −0.003, p = 0.003, close to seed noise);
  the prediction itself does not change.
- **Drift conclusion.** DR gains over SR with both behaviours in ROS-2356 and ROS-2357 (+0.014 to +0.020). In
  ROS-1881 the DR advantage appears only with our behaviour (+0.008, 18/22 sessions vs −0.001, 9/22 with Leon's).
  Behaviour inputs can therefore change the SR-vs-DR reading in single mice. Replacing only the pupil-size change
  by its slope (section 7) removes that ROS-1881 DR advantage again, so differences of this size are not a robust
  drift signal in one mouse.
- **Pupil-size change as a slope** (section 7) adds no behavioural information (behaviour gain unchanged); keep the
  export's definition.
- **The comparison is fair.** Our refit on Leon's tree reproduces his own saved SR model within 0.003–0.007
  (section 6), i.e. within seed noise; the trees differ only in behaviour, pupil centre and their statistics.

**Limits.** Three mice, two seeds, one model family (CoreFiLMShared, top 10 %). Running is compared as each side
defines it (his window looks 2.5 s forward); the comparison tests the inputs as delivered, not each column alone.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(C), "cells")
