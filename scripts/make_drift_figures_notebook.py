"""Build notebooks/24_drift_example_figures.ipynb: the drift dataset in figures, from the database.

One mouse (ROS-2359, GCaMP8s; gratings in 24 directions) and one day, plus the same neurons across all its days.
Every timing decision of the dataset is shown on real data: screen delay (photodiode), the camera clock, the window
length n, the windows per trace type (OASIS, CASCADE 25 ms, dF/F0), behaviour windows. OASIS and CASCADE are shown side
by side throughout. Reuses the "# DEF" cells of notebook 23 (read-only).

    python scripts/make_drift_figures_notebook.py notebooks/24_drift_example_figures.ipynb
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 \
        notebooks/24_drift_example_figures.ipynb
"""
import sys

import nbformat as nbf

C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# The drift dataset in figures

This notebook shows, from the database, what one mouse's data look like and how every number of the dataset is timed.
One day of ROS-2359 (CaMK2a-tTA × tetO-GCaMP8s): a natural-image recording and a drifting-grating recording with 24
directions in 15° steps, and then the same neurons across all 11 days. Figures are drawn at journal size (183 mm, 5–7 pt type) and saved as PDF and PNG.

**Trace types.** Three estimates of each neuron's activity are shown side by side:
- **dF/F0**: the calcium signal, fluorescence change relative to baseline (`imaging.Dff0`, parameter set 2);
- **OASIS**: deconvolved activity from suite2p (`suite2p_deconvolution`), the drift export's response trace;
- **CASCADE 25 ms**: spike rate inferred by a network trained on ground-truth recordings (`cascade_inference_25ms_filter`).

## Every decision and timing

All windows cover the same physical period, the stimulus on the screen, and are uniform across trials and sessions.
`on` = the 2P frame nearest the logged onset (±17 ms); 2P frame = 33.4 ms (29.9–30.0 Hz). The full reference is
`docs/WINDOW_RULES.md`.

| item | rule | evidence (never neural responses or model fits) |
|---|---|---|
| reference clock | 2P frame triggers (`bench2p_frames`), regular to 0.1 ms | DAQ |
| stimulus onset | logged by the stimulus software, mapped to the nearest 2P frame `on` | `event.Event` |
| screen delay | +3 frames (100 ms) | photodiode: 83–120 ms per mouse and stimulus (`aux_photodiode`, figure 1) |
| window length `n` | fixed: natural images 17 frames (0.57 s), gratings 92 frames (3.07 s) | stimulus duration + 2 frames; the first grating trial is cut short on the screen, so `n` is never taken from a trial |
| OASIS, dF/F0, behaviour, pupil, eye | `[on+3, on+3+n)` | screen delay |
| CASCADE 25 ms | GCaMP8s `[on+1, on+1+n)`, GCaMP6s `[on, on+n)` | CASCADE places activity 2 (GCaMP8s) / 3 (GCaMP6s) frames earlier than OASIS: trace cross-correlation (figure 1) |
| grating baseline (tests only) | `[on−57, on−7)` = 2.0–0.33 s before the screen onset | after the previous stimulus' OFF response, before CASCADE's pre-onset rise |
| camera clock (face, pupil, gaze) | stored frame events if exact; else start anchor if the camera did not skip 121 ± 5 triggers; else gate rule | trigger counts; paw speed vs treadmill; pupil light response |
| FaceMap rows | +4 video frames in 15 recordings (ROS-1912, ROS-2356) | FaceMap motion vs DLC face markers |
| running | unfiltered wheel speed (cm/s), averaged over the behaviour window | DAQ |
| pupil size | rim fit (set 12), rejected frames interpolated | outlier frames of the DLC-marker ellipse |
| curation | the newest curation of each recording (identical to Leon's where both exist) | `scripts/freeze_check.py` |
| cross-session identity | CellReg runs in `roselab_cell_registration` (natural images; gratings; images + gratings) | Leon's runs |
""")

code(r"""
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.ndimage import gaussian_filter1d

for _c in json.load(open("23_drift_export_from_datajoint.ipynb"))["cells"]:
    _s = "".join(_c["source"])
    if _c["cell_type"] == "code" and _s.startswith("# DEF"):
        exec(_s)
evc = schema("event_correction")

MM = 1 / 25.4; W2 = 183 * MM
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6, "axes.titlesize": 6.5, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
    "legend.fontsize": 5.5, "legend.frameon": False, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "lines.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 220, "savefig.dpi": 600, "pdf.fonttype": 42, "axes.titlepad": 3, "image.interpolation": "nearest"})
# Okabe-Ito (colour-blind safe); OASIS blue, CASCADE vermillion, dF/F0 black throughout
COL = dict(dff="#000000", oasis="#0072B2", cascade="#D55E00", run="#009E73", pupil="#CC79A7", face="#E69F00",
           gaze="#56B4E9", stim="#BBBBBB", test="#F0E442", diode="#009E73", grey="#888888")
TRACE_LABEL = {"dff0": "dF/F0", "oasis": "OASIS", "cascade25": "CASCADE 25 ms"}
TRACE_COL = {"dff0": COL["dff"], "oasis": COL["oasis"], "cascade25": COL["cascade"]}

def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")

def clean(ax):
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

def bar(ax, x, y, dx=None, dy=None, lx="", ly="", lw=0.7):
    if dx: ax.plot([x, x + dx], [y, y], color="k", lw=lw, clip_on=False, solid_capstyle="butt"); ax.text(x + dx / 2, y, lx, ha="center", va="top", fontsize=5.5)
    if dy: ax.plot([x, x], [y, y + dy], color="k", lw=lw, clip_on=False, solid_capstyle="butt"); ax.text(x, y + dy / 2, ly + " ", ha="right", va="center", fontsize=5.5)

FIGDIR = os.path.expanduser(os.environ.get("DRIFT_FIG_DIR", "~/drift_example_figures")); os.makedirs(FIGDIR, exist_ok=True)
def save(fig, name):
    fig.savefig(f"{FIGDIR}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{FIGDIR}/{name}.png", bbox_inches="tight", dpi=300)

def oracle(resp, image_id):
    "Leave-one-out oracle per neuron from trial responses (trials x neurons) of repeated images."
    ids = np.asarray(image_id); u = np.unique(ids); k = min((ids == i).sum() for i in u)
    R = np.stack([resp[np.where(ids == i)[0][:k]] for i in u]); tot = R.sum(1); out = []
    for j in range(k):
        x = R[:, j] - R[:, j].mean(0); y = (tot - R[:, j]) / (k - 1); y = y - y.mean(0)
        out.append((x * y).sum(0) / np.sqrt((x * x).sum(0) * (y * y).sum(0)))
    return np.nanmean(out, 0)
""")

md(r"""
## The day

This cell loads the day's two recordings and all three trace types of every soma ROI, and the window start of each trace
type from the rules above.
""")

code(r"""
MOUSE, DAY = "ROS-2359", "2026-09-29"
line_name = (subject.Subject * subject.Line & {"subject": MOUSE}).fetch1("line_name"); IND = indicator(line_name)
NI = next(r for r in recordings_of(MOUSE) if str(r["session_datetime"])[:10] == DAY)
GR = next(r for r in grating_recordings(MOUSE) if str(r["session_datetime"])[:10] == DAY)
cur_n, cur_g = curation_of(NI), curation_of(GR)
START = {"oasis": RESPONSE_OFFSET, "dff0": RESPONSE_OFFSET, "cascade25": RESPONSE_OFFSET - CASCADE_LEAD[IND]}   # window starts (frames from on)
N_IM, N_GR = WINDOW_FRAMES["images"], WINDOW_FRAMES["gratings"]

ft_n, ft_g = frame_times_2p(NI), frame_times_2p(GR)
tr_n, tr_g = image_trials(NI, ft_n), grating_trials(GR, ft_g)
cells_n = cells_of(cur_n)
X = {k: trace_matrix(cur_n, k) for k in ("oasis", "cascade25", "dff0")}            # soma ROIs x frames, mask order
XG = {k: trace_matrix(cur_g, k) for k in ("oasis", "cascade25", "dff0")}
for k in X: X[k] = np.nan_to_num(X[k]); XG[k] = np.nan_to_num(XG[k])
on_n, on_g = tr_n.on_frame.to_numpy(), tr_g.on_frame.to_numpy()
fps = 1 / np.median(np.diff(ft_n))
print(f"{MOUSE} {line_name} ({IND}) | {DAY} | images {NI['scan_id']} (curation {cur_n['curation_id']}), gratings {GR['scan_id']} (curation {cur_g['curation_id']})")
print(f"{X['oasis'].shape[0]} soma ROIs (images), {XG['oasis'].shape[0]} (gratings) | {len(tr_n)} image trials, {len(tr_g)} grating trials | {fps:.2f} Hz")
print("window starts (frames from on):", START, "| n:", N_IM, "images,", N_GR, "gratings")
""")

code(r"""
# trial responses with the window rules, per trace type
def responses(Xk, on, start, n):
    w = np.clip(window_index(on, start, n), 0, Xk.shape[1] - 1)
    return Xk[:, w].mean(-1).T                                             # trials x neurons
RN = {k: responses(X[k], on_n, START[k], N_IM) for k in X}
RG = {k: responses(XG[k], on_g, START[k] + GRATING_OFFSET - RESPONSE_OFFSET, N_GR) for k in XG}
test = (tr_n.tier == "test").to_numpy()
ORC = {k: oracle(RN[k][test], tr_n.image_id.to_numpy()[test]) for k in RN}
print({TRACE_LABEL[k]: round(float(np.nanmedian(v)), 3) for k, v in ORC.items()}, "median oracle (test images, 10 repeats)")
""")

# ------------------------------------------------------------------------------------------------------------------
md(r"""
## Figure 1 · Timing: from logged events to the trial window

- **a**, One natural-image trial as events on the DAQ clock: 2P frames, the logged image (stimulus software), the
  photodiode on the screen corner (physical image), face-camera frames, and the windows of each trace type. Times are
  relative to the logged onset; the dashed line marks the screen onset.
- **b**, Screen delay of every trial of this recording (photodiode − logged onset), and the median per recording of all
  mice with a photodiode (`roselab_event_correction`). Dashed: the +3-frame rule.
- **c**, Cross-correlation of the CASCADE and OASIS traces of the same neurons over the whole recording (mean over soma
  ROIs). CASCADE peaks 2 frames earlier (GCaMP8s): its window starts 2 frames earlier, so both cover the same activity.
  No stimulus or response is involved in this measurement.
- **d**, Stimulus duration on the screen per trial (photodiode), gratings and natural images. The first grating trial is
  cut short, which is why `n` is a constant (stimulus duration + 2 frames) and never taken from a trial.
- **e**, The resulting windows in frames, for each trace type and stimulus.
""")

code(r"""
sk_n = {"session_id": NI["session_id"], "scan_id": NI["scan_id"]}; sk_g = {"session_id": GR["session_id"], "scan_id": GR["scan_id"]}
pd_on, pd_off = [x.astype(float) for x in (event.Event & sk_n & {"event_type": "aux_photodiode"}).fetch("event_start_time", "event_end_time", order_by="event_start_time")]
seg_n = face_segment(NI); row_t, video_t, cam_n = camera_times(seg_n)

fig = plt.figure(figsize=(W2, 0.62 * W2))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.55, wspace=0.42)
# a: one trial as events
ax = fig.add_subplot(gs[0, :]); panel(ax, "a", x=-0.05)
i = 200; t0 = tr_n.t_on.iloc[i]; lo, hi = t0 - 0.25, t0 + 0.95
rows = []
def ev_row(y, times, label, color, lw=0.5, h=0.6):
    tt = times[(times >= lo) & (times <= hi)] - t0
    ax.vlines(tt * 1000, y - h / 2, y + h / 2, color=color, lw=lw); rows.append((y, label))
ev_row(7, ft_n, "2P frames", "0.45")
ax.broken_barh([((tr_n.t_on.iloc[i] - t0) * 1000, (tr_n.t_off.iloc[i] - tr_n.t_on.iloc[i]) * 1000)], (5.7, 0.6), color="k"); rows.append((6, "logged image"))
j = np.searchsorted(pd_on, t0 - 0.15); scr = pd_on[j] if j < len(pd_on) and pd_on[j] < t0 + 0.4 else np.nan
if np.isfinite(scr):
    ax.broken_barh([((scr - t0) * 1000, (pd_off[j] - scr) * 1000)], (4.7, 0.6), color=COL["diode"]); rows.append((5, "photodiode (screen)"))
ev_row(4, video_t[np.isfinite(video_t)], "face camera", COL["face"], lw=0.4)
on_i = on_n[i]
for y, k, lab in ((3, "dff0", "dF/F0 window"), (2, "oasis", "OASIS window"), (1, "cascade25", "CASCADE window")):
    a = ft_n[on_i + START[k]]; b = ft_n[on_i + START[k] + N_IM]
    ax.broken_barh([((a - t0) * 1000, (b - a) * 1000)], (y - 0.3, 0.6), color=TRACE_COL[k], alpha=0.85); rows.append((y, lab))
a = ft_n[on_i + RESPONSE_OFFSET]; b = ft_n[on_i + RESPONSE_OFFSET + N_IM]
ax.broken_barh([((a - t0) * 1000, (b - a) * 1000)], (-0.3, 0.6), color=COL["run"], alpha=0.85); rows.append((0, "behaviour window"))
ax.axvline((ft_n[on_i] - t0) * 1000, color="0.3", lw=0.5, ls=":"); ax.text((ft_n[on_i] - t0) * 1000, -0.95, "on", ha="center", va="top", fontsize=5.5)
if np.isfinite(scr):
    ax.axvline((scr - t0) * 1000, color=COL["diode"], lw=0.6, ls="--")
    ax.annotate("", xy=((scr - t0) * 1000, 7.6), xytext=(0, 7.6), arrowprops=dict(arrowstyle="<->", lw=0.5, color=COL["diode"], shrinkA=0, shrinkB=0))
    ax.text((scr - t0) * 1000 + 8, 7.6, f"screen delay {1000 * (scr - t0):.0f} ms", ha="left", va="center", fontsize=5.5, color=COL["diode"])
ax.set_yticks([r[0] for r in rows]); ax.set_yticklabels([r[1] for r in rows]); ax.set_ylim(-1.3, 8.1)
ax.set_xlim((lo - t0) * 1000, (hi - t0) * 1000); ax.set_xlabel("time from the logged onset (ms)"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
# b: screen delay
ax = fig.add_subplot(gs[1, 0]); panel(ax, "b", x=-0.25)
jj = np.clip(np.searchsorted(pd_on, tr_n.t_on.to_numpy() - 0.15), 0, len(pd_on) - 1)
lat = (pd_on[jj] - tr_n.t_on.to_numpy()) * 1000; lat = lat[(lat > -150) & (lat < 400)]
ax.hist(lat, bins=np.arange(40, 180, 4), color=COL["diode"], alpha=0.7, label=f"this recording ({len(lat)} trials)")
ec = pd.DataFrame((evc.EventCorrection * session.Session.proj("subject") & "n_photodiode > 1000").fetch("subject", "latency_median_s", "families", as_dict=True))
ax.axvline(3000 / fps, color="k", ls="--", lw=0.6); ax.text(3000 / fps + 2, ax.get_ylim()[1] * 0.97, "+3 frames", fontsize=5.5, va="top")
ax.set_ylabel("trials"); ax.tick_params(labelbottom=False); ax.set_title(f"this recording, {len(lat)} trials", loc="left", fontsize=5.5)
rug = ax.inset_axes([0, -0.42, 1, 0.3], sharex=ax)
mice_ = sorted(ec.subject.unique()); pal = mpl.cm.tab10(np.linspace(0, 1, 10))
for q, m_ in enumerate(mice_):
    v = ec[ec.subject == m_].latency_median_s * 1000; rug.plot(v, np.full(len(v), q), "|", ms=3, color=pal[q % 10], mew=0.8)
rug.set_yticks(range(len(mice_))); rug.set_yticklabels([m_.replace("ROS-", "") for m_ in mice_], fontsize=4.5); rug.axvline(3000 / fps, color="k", ls="--", lw=0.6)
rug.set_xlabel("photodiode − logged onset (ms)"); rug.set_ylim(-0.7, len(mice_) - 0.3); rug.tick_params(axis="y", length=0)
rug.text(1.0, 1.02, f"median per recording ({len(ec)})", transform=rug.transAxes, ha="right", fontsize=5)
# c: CASCADE vs OASIS cross-correlation
ax = fig.add_subplot(gs[1, 1]); panel(ax, "c", x=-0.25)
L = np.arange(-10, 11)
def zs(a): return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-12)
A, B = zs(X["oasis"]), zs(X["cascade25"]); nT = A.shape[1]
xc = np.array([np.mean(A[:, max(0, -l):nT - max(0, l)] * B[:, max(0, l):nT + min(0, l)]) for l in L])
ax.plot(L, xc, "o-", ms=2, color=COL["cascade"]); ax.axvline(0, color="0.6", lw=0.4)
ax.axvline(L[np.argmax(xc)], color=COL["cascade"], ls="--", lw=0.5)
ax.text(L[np.argmax(xc)] - 0.5, xc.max(), f"peak {L[np.argmax(xc)]} frames", ha="right", fontsize=5.5, color=COL["cascade"])
ax.set_xlabel("lag of CASCADE vs OASIS (frames)"); ax.set_ylabel("correlation (mean over ROIs)")
# d: stimulus duration on screen
ax = fig.add_subplot(gs[1, 2]); panel(ax, "d", x=-0.25)
gp_on, gp_off = [x.astype(float) for x in (event.Event & sk_g & {"event_type": "aux_photodiode"}).fetch("event_start_time", "event_end_time", order_by="event_start_time")]
dur_g = gp_off - gp_on
ax.plot(np.arange(1, len(dur_g) + 1), dur_g, ".", ms=2, color=COL["grey"]); ax.plot(1, dur_g[0], "o", ms=3.5, mfc="none", mec=COL["cascade"], mew=0.8)
ax.axhline(np.median(dur_g), color="k", lw=0.5, ls=":"); ax.text(len(dur_g), np.median(dur_g) + 0.01, f"median {np.median(dur_g):.2f} s", ha="right", va="bottom", fontsize=5.5)
ax.annotate(f"first trial {dur_g[0]:.2f} s", xy=(1, dur_g[0]), xytext=(25, dur_g[0] + 0.02), fontsize=5.5, color=COL["cascade"], arrowprops=dict(arrowstyle="-", lw=0.4, color=COL["cascade"]))
ax.set_xlabel("grating trial"); ax.set_ylabel("on screen (s, photodiode)"); ax.set_ylim(dur_g.min() - 0.05, dur_g.max() + 0.08)
save(fig, "fig1_timing"); plt.show()
""")

code(r"""
# e: the windows in frames (text table under figure 1)
rows = []
for stim, n in (("natural images", N_IM), ("gratings", N_GR)):
    for k in ("oasis", "dff0", "cascade25"):
        s = START[k]
        rows.append(dict(stimulus=stim, trace=TRACE_LABEL[k], window=f"[on+{s}, on+{s + n})", frames=n,
                         start_ms_after_logged=round(1000 * s / fps), end_ms_after_logged=round(1000 * (s + n) / fps)))
pd.DataFrame(rows)
""")

# ------------------------------------------------------------------------------------------------------------------
md(r"""
## Figure 2 · The recording

- **a**, Mean two-photon image with every soma ROI, coloured by its natural-image reliability (oracle, CASCADE).
- **b**, The same with OASIS: the reliable neurons are the same ones.
- **c**, One face-camera frame around the eye: the rim fit of the pupil (set 12, blue), the glint (set 3, yellow) and the
  pupil − glint vector, the gaze signal of the export.
- **d**, FaceMap: mean face frame and the first three motion masks (red / blue = opposite signs).
""")

code(r"""
import cv2
fig = plt.figure(figsize=(W2, 0.33 * W2)); gs = fig.add_gridspec(1, 4, wspace=0.12, width_ratios=[1, 1, 1.05, 1.1])
avg = (imaging.MotionCorrection.Summary & cur_n).fetch("average_image")[0]; vlo, vhi = np.percentile(avg, [1, 99.7])
xpix, ypix = (imaging.Segmentation.Mask & cur_n & [{"mask": int(m)} for m in cells_n["mask"]]).fetch("mask_xpix", "mask_ypix", order_by="mask")
for p, (k, lab) in enumerate((("cascade25", "CASCADE"), ("oasis", "OASIS"))):
    ax = fig.add_subplot(gs[0, p]); panel(ax, "ab"[p], x=-0.08, y=1.1)
    ax.imshow(avg, cmap="gray", vmin=vlo, vmax=vhi)
    rgba = np.zeros(avg.shape + (4,)); cmap = mpl.cm.magma
    o = np.clip(ORC[k], 0, 0.6) / 0.6
    for x_, y_, v in zip(xpix, ypix, o):
        rgba[y_, x_] = cmap(0.15 + 0.85 * v)[:3] + (0.75,)
    ax.imshow(rgba); clean(ax); ax.set_title(f"reliability, {lab}", loc="left")
cax = fig.add_axes([0.06, 0.08, 0.18, 0.025]); cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 0.6), cmap=mpl.cm.magma), cax=cax, orientation="horizontal")
cb.set_label("oracle r (test images)", fontsize=5.5); cb.ax.tick_params(labelsize=5)
# c: eye frame
pk = (pupil.PupilEllipseFitting & sk_n & {"parameter_id": PUPIL_SET, "model_name": EYE_MODEL} & 'recording_id LIKE "%face%"').fetch1("KEY")
ell = (pupil.PupilEllipseFitting & pk).fetch1("ellipse_dict")
gk = {k: v for k, v in pk.items() if k != "parameter_id"}
gx, gy, gsrc = (pupil.CorrectedGlint & gk & {"glint_param_id": GLINT_SET}).fetch1("glint_x", "glint_y", "glint_source")
video = (pupil.PupilEllipseFitting.ImageFit & pk).fetch1("video_file")
acc = np.array([bool(e and e.get("accepted")) for e in ell]); good_i = np.where(acc & (np.asarray(gsrc) == 1))[0]; fi = int(good_i[len(good_i) // 2])
cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read(); cap.release()
e = ell[fi]; cx, cy = e["X0+ir"], e["Y0+ir"]; x0, y0 = int(cx) - 100, int(cy) - 70
ax = fig.add_subplot(gs[0, 2]); panel(ax, "c", x=-0.08, y=1.1)
ax.imshow(fr[max(y0, 0):y0 + 140, max(x0, 0):x0 + 200, 0], cmap="gray", extent=(x0, x0 + 200, y0 + 140, y0), vmin=0, vmax=255)
ax.add_patch(Ellipse((cx, cy), 2 * e["long_axis"], 2 * e["short_axis"], angle=np.degrees(e["angle_to_x"]), fill=False, ec="#56B4E9", lw=0.9))
ax.plot(gx[fi], gy[fi], "o", ms=3.5, mfc="none", mec="#F0E442", mew=0.8)
ax.annotate("", xy=(cx, cy), xytext=(gx[fi], gy[fi]), arrowprops=dict(arrowstyle="-|>", color="#F0E442", lw=0.7, mutation_scale=5))
ax.set_xlim(x0, x0 + 200); ax.set_ylim(y0 + 140, y0); clean(ax); ax.set_title("eye: rim fit, glint, gaze vector", loc="left")
# d: FaceMap
fm_key = {"facemap_task_id": seg_n["facemap_task_id"], "roi_no": 0}
avg_face = (facemap.FacialSignal.Summary & {"facemap_task_id": seg_n["facemap_task_id"]}).fetch1("avg_frame")
bases = {b["svd"]: b for b in (facemap.FacialSignal.Basis & fm_key).fetch(as_dict=True)}
mot = bases.get("mot", list(bases.values())[-1])["masks"]
sub = gs[0, 3].subgridspec(2, 2, wspace=0.05, hspace=0.18)
axf = fig.add_subplot(sub[0, 0]); panel(axf, "d", x=-0.15, y=1.15); axf.imshow(avg_face, cmap="gray"); clean(axf); axf.set_title("mean face", fontsize=5.5)
for jx, s_ in enumerate([(0, 1), (1, 0), (1, 1)]):
    a_ = fig.add_subplot(sub[s_]); m_ = mot[:, :, jx]; v_ = np.percentile(np.abs(m_), 99.5)
    a_.imshow(m_, cmap="RdBu_r", vmin=-v_, vmax=v_); clean(a_); a_.set_title(f"motion {jx}", fontsize=5.5)
save(fig, "fig2_recording"); plt.show()
""")

# ------------------------------------------------------------------------------------------------------------------
md(r"""
## Figure 3 · The population, OASIS and CASCADE, with behaviour

Five minutes of all soma ROIs. Neurons are sorted by the correlation of their CASCADE activity with running over the
whole recording (top: suppressed during running; bottom: driven by running); the same order is used for OASIS. Each row
is the mean of 8 neighbouring neurons ("superneuron"), smoothed over 200 ms in time and over 3 neighbours in the sorted
order, z-scored; for display only. Below: the stimulus (grey: images, yellow: test images), running speed, pupil size and face motion energy on the
2P clock (camera clock as in the table above).
""")

code(r"""
run_n = running_speed(NI, ft_n)
pf_n, pinfo_n = pupil_frames(NI); fm_n = face_frames(seg_n)
nv = min(len(pf_n["size"]), len(video_t)); vt = video_t[:nv]
pup2 = to_2p(pf_n["size"][:nv], vt, ft_n); en2 = to_2p(fm_n["energy"], row_t, ft_n)
T = int(300 * fps); s0 = int(np.argmax(np.convolve(np.abs(run_n), np.ones(T), "valid")[: len(ft_n) - T]))   # 5 min with the most running
sl = slice(s0, s0 + T)
def smooth_z(a, sig):
    a = gaussian_filter1d(a, sig, axis=1); return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
# order: correlation of each neuron's smoothed CASCADE trace with running speed over the whole recording (display only)
full = gaussian_filter1d(X["cascade25"], 15, axis=1)
rs_ = np.array([np.corrcoef(f_[::10], run_n[::10])[0, 1] for f_ in full]); order = np.argsort(np.nan_to_num(rs_))
NS = 8
def superneurons(Xk):
    a = Xk[order][:, sl]; a = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
    a = gaussian_filter1d(gaussian_filter1d(a, 6, axis=1), 3, axis=0)       # 200 ms in time, 3 neighbours in the sorted order
    m = (a.shape[0] // NS) * NS; a = a[:m].reshape(-1, NS, a.shape[1]).mean(1)
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
Zo, Zc = superneurons(X["oasis"]), superneurons(X["cascade25"])
fig = plt.figure(figsize=(W2, 0.75 * W2))
gs = fig.add_gridspec(6, 1, height_ratios=[0.25, 3, 3, 0.6, 0.6, 0.6], hspace=0.12)
tt = ft_n[sl] - ft_n[s0]
ax = fig.add_subplot(gs[0]); panel(ax, "a", x=-0.07, y=0.2)
for _, r in tr_n[(tr_n.t_on >= ft_n[s0]) & (tr_n.t_on < ft_n[s0 + T - 1])].iterrows():
    ax.axvspan(r.t_on - ft_n[s0], r.t_off - ft_n[s0], color=COL["test"] if r.tier == "test" else COL["stim"], lw=0)
ax.set_xlim(0, tt[-1]); clean(ax); ax.text(-0.01, 0.5, "images", transform=ax.transAxes, ha="right", va="center")
for p, (Z, k) in enumerate(((Zo, "oasis"), (Zc, "cascade25"))):
    ax = fig.add_subplot(gs[1 + p]); panel(ax, "bc"[p], x=-0.07, y=0.95)
    ax.imshow(Z, aspect="auto", cmap="gray_r", vmin=-0.5, vmax=1.8, extent=(0, tt[-1], Z.shape[0] * NS, 0))
    ax.set_ylabel(f"{TRACE_LABEL[k]}\nneurons (sorted)", color=TRACE_COL[k]); ax.set_xticks([]); ax.tick_params(axis="y", length=0)
    ax.set_yticks([]); ax.text(1.005, 0.98, "running −", transform=ax.transAxes, fontsize=5, va="top"); ax.text(1.005, 0.02, "running +", transform=ax.transAxes, fontsize=5, va="bottom")
for p, (y, lab, c, unit) in enumerate(((run_n[sl], "running", COL["run"], "cm/s"), (pup2[sl], "pupil", COL["pupil"], "px"), (en2[sl], "face motion", COL["face"], "a.u."))):
    ax = fig.add_subplot(gs[3 + p]); ax.plot(tt, y, color=c, lw=0.5); ax.set_xlim(0, tt[-1]); clean(ax)
    ax.text(-0.01, 0.5, lab, transform=ax.transAxes, ha="right", va="center", color=c)
    rng = np.nanpercentile(y, 99) - np.nanpercentile(y, 1); ax.set_ylim(np.nanpercentile(y, 0.5) - 0.05 * rng, np.nanpercentile(y, 99.8) + 0.05 * rng)
bar(ax, 0, ax.get_ylim()[0] - 0.15 * np.diff(ax.get_ylim())[0], dx=30, lx="30 s")
save(fig, "fig3_population"); plt.show()
""")

# ------------------------------------------------------------------------------------------------------------------
md(r"""
## Figure 4 · Three trace types of single neurons, and their windows

- **a**, Twenty seconds of three reliable neurons (highest CASCADE oracle): dF/F0 (black), OASIS (blue) and CASCADE
  (vermillion), each scaled to its own range. Grey bars: images.
- **b**, One trial of the first neuron at higher resolution, with each trace type's window. The CASCADE window starts 2
  frames earlier because CASCADE places the same activity 2 frames earlier; dF/F0 decays for seconds after the spikes.
""")

code(r"""
ex = np.argsort(-np.nan_to_num(ORC["cascade25"]))[:3]
fig = plt.figure(figsize=(W2, 0.5 * W2)); gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1], wspace=0.15)
sub = gs[0].subgridspec(3, 1, hspace=0.1); t_mid = tr_n.t_on.iloc[400]; win = (ft_n >= t_mid) & (ft_n < t_mid + 20)
for r_, c_ in enumerate(ex):
    ax = fig.add_subplot(sub[r_]); panel(ax, "a" if r_ == 0 else "", x=-0.05, y=0.9)
    for _, row in tr_n[(tr_n.t_on >= t_mid) & (tr_n.t_on < t_mid + 20)].iterrows():
        ax.axvspan(row.t_on - t_mid, row.t_off - t_mid, color=COL["test"] if row.tier == "test" else COL["stim"], alpha=0.5, lw=0)
    for k in ("dff0", "oasis", "cascade25"):
        y = X[k][c_, win]; y = (y - y.min()) / (np.ptp(y) + 1e-9)
        ax.plot(ft_n[win] - t_mid, y, color=TRACE_COL[k], lw=0.6 if k == "dff0" else 0.7, alpha=0.9 if k != "dff0" else 0.7)
    ax.set_xlim(0, 20); clean(ax); ax.text(-0.01, 0.5, f"neuron {int(cells_n['mask'].iloc[c_])}\noracle {ORC['cascade25'][c_]:.2f}", transform=ax.transAxes, ha="right", va="center")
bar(ax, 0, -0.1, dx=2, lx="2 s")
ax.legend(handles=[Line2D([], [], color=TRACE_COL[k], lw=0.9, label=TRACE_LABEL[k]) for k in ("dff0", "oasis", "cascade25")], loc="upper right", bbox_to_anchor=(1, -0.05), ncol=3)
# b: one trial with windows
ax = fig.add_subplot(gs[1]); panel(ax, "b", x=-0.1)
c_ = ex[0]; resp_trial = np.argmax(RN["cascade25"][:, c_]); oi = on_n[resp_trial]
fr_ = np.arange(oi - 8, oi + 28); tt_ = (fr_ - oi) * 1000 / fps
for y0_, k in ((2.4, "dff0"), (1.2, "oasis"), (0.0, "cascade25")):
    y = X[k][c_, fr_]; y = (y - y.min()) / (np.ptp(y) + 1e-9)
    ax.plot(tt_, y0_ + y, color=TRACE_COL[k], lw=0.8, drawstyle="steps-mid")
    ax.add_patch(Rectangle((1000 * START[k] / fps - 500 / fps, y0_ - 0.08), 1000 * N_IM / fps, 1.16, color=TRACE_COL[k], alpha=0.12, lw=0))
    ax.text(tt_[-1] + 15, y0_ + 0.5, TRACE_LABEL[k], color=TRACE_COL[k], fontsize=5.5, va="center")
ax.axvline(0, color="0.3", lw=0.5, ls=":"); ax.axvline(1000 * RESPONSE_OFFSET / fps, color=COL["diode"], lw=0.6, ls="--")
ax.text(1000 * RESPONSE_OFFSET / fps, 3.6, "screen", color=COL["diode"], ha="center", fontsize=5.5)
ax.set_xlabel("time from on (ms)"); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(tt_[0], tt_[-1] + 10)
save(fig, "fig4_traces"); plt.show()
""")

# ------------------------------------------------------------------------------------------------------------------
md(r"""
## Figure 5 · Responses to natural images

- **a**, Activity of the 50 most reliable neurons around the image onset (each neuron z-scored, then averaged over neurons
  and trials; aligned to the screen onset, `on+3`), per trace type; bars: each type's window. CASCADE rises 2 frames
  earlier than OASIS; dF/F0 rises later and decays slowly. Images come every 0.9 s, so the next response follows.
- **b**, Responses of the most reliable neuron to the 100 test images (columns, sorted by mean response) in each of 10
  repeats (rows), OASIS and CASCADE: the same images drive it in every repeat.
- **c**, Reliability of every neuron, OASIS against CASCADE.
- **d**, Distribution of reliability per trace type.
""")

code(r"""
top = np.argsort(-np.nan_to_num(ORC["cascade25"]))[:50]
fig = plt.figure(figsize=(W2, 0.38 * W2)); gs = fig.add_gridspec(1, 4, width_ratios=[1.2, 1.7, 0.9, 0.9], wspace=0.55)
ax = fig.add_subplot(gs[0]); panel(ax, "a", x=-0.25)
lags = np.arange(-10, 30)
for q, k in enumerate(("dff0", "oasis", "cascade25")):
    Z_ = X[k][top]; Z_ = (Z_ - Z_.mean(1, keepdims=True)) / (Z_.std(1, keepdims=True) + 1e-9)
    idx = np.clip(on_n[:, None] + RESPONSE_OFFSET + lags[None, :], 0, Z_.shape[1] - 1)
    m = Z_[:, idx].mean((0, 1))
    ax.plot(lags * 1000 / fps, m, color=TRACE_COL[k], label=TRACE_LABEL[k])
    y0 = -0.35 - 0.12 * q
    ax.plot([1000 * (START[k] - RESPONSE_OFFSET) / fps, 1000 * (START[k] - RESPONSE_OFFSET + N_IM) / fps], [y0, y0], color=TRACE_COL[k], lw=2, solid_capstyle="butt")
ax.set_ylabel("activity (z, mean of 50 neurons)")
ax.axvline(0, color=COL["diode"], ls="--", lw=0.6); ax.set_xlabel("time from screen onset (ms)"); ax.legend(loc="upper right")
# b: test-image repeat maps
ids = tr_n.image_id.to_numpy(); u = np.unique(ids[test]); c_ = top[0]
sub = gs[1].subgridspec(2, 1, hspace=0.35)
for p, k in enumerate(("oasis", "cascade25")):
    M = np.stack([RN[k][np.where(test & (ids == im))[0][:10], c_] for im in u], 1)
    o_ = np.argsort(-M.mean(0)); ax = fig.add_subplot(sub[p]); panel(ax, "b" if p == 0 else "", x=-0.12)
    ax.imshow(M[:, o_], aspect="auto", cmap="gray_r", vmin=0, vmax=np.percentile(M, 90)); ax.set_ylabel("repeat")
    ax.set_title(f"{TRACE_LABEL[k]} (oracle {ORC[k][c_]:.2f})", loc="left", color=TRACE_COL[k]); ax.set_yticks([0, 9]); ax.set_yticklabels(["1", "10"])
    if p == 1: ax.set_xlabel("test image (sorted by mean response)")
    else: ax.set_xticks([])
ax = fig.add_subplot(gs[2]); panel(ax, "c", x=-0.3)
ax.plot(ORC["oasis"], ORC["cascade25"], ".", ms=1.5, color="k", alpha=0.5); lim = [min(np.nanmin(ORC["oasis"]), np.nanmin(ORC["cascade25"])), 0.8]
ax.plot(lim, lim, color="0.6", lw=0.5); ax.set_xlabel("oracle, OASIS"); ax.set_ylabel("oracle, CASCADE"); ax.set_aspect("equal")
ax = fig.add_subplot(gs[3]); panel(ax, "d", x=-0.3)
for k in ("dff0", "oasis", "cascade25"):
    v = np.sort(np.nan_to_num(ORC[k])); ax.plot(v, 1 - np.arange(len(v)) / len(v), color=TRACE_COL[k], label=TRACE_LABEL[k])
ax.set_xlabel("oracle r"); ax.set_ylabel("fraction of neurons ≥ r"); ax.axvline(0.08, color="0.6", lw=0.4, ls=":"); ax.legend(loc="lower left")
save(fig, "fig5_images"); plt.show()
""")

# ------------------------------------------------------------------------------------------------------------------
md(r"""
## Figure 6 · Gratings

- **a**, Trial-averaged activity (15 repeats) of two tuned neurons for each of the 24 directions (columns, 15° steps),
  OASIS and CASCADE, with the 92-frame response window (shaded) and the test-only baseline (bar below).
- **b**, Their tuning curves (mean ± s.e.m. over repeats), OASIS and CASCADE.
- **c**, Global orientation and direction selectivity of every responsive neuron, OASIS against CASCADE.
""")

code(r"""
lab = tr_g.label.to_numpy(); dirs = np.unique(lab); onG = on_g
def tuning(R):
    return np.stack([R[lab == d].mean(0) for d in dirs]), np.stack([R[lab == d].std(0) / np.sqrt((lab == d).sum()) for d in dirs])
TU = {k: tuning(RG[k]) for k in RG}
theta = np.deg2rad((90 - dirs) % 360)
def gosi_gdsi(m):
    m = np.clip(m, 0, None); s = m.sum(0) + 1e-12
    return np.abs((m * np.exp(2j * theta[:, None])).sum(0)) / s, np.abs((m * np.exp(1j * theta[:, None])).sum(0)) / s
G = {k: gosi_gdsi(TU[k][0]) for k in RG}
resp_ok = (RG["cascade25"].mean(0) > np.percentile(RG["cascade25"].mean(0), 50))
cand = np.argsort(-(G["cascade25"][0] * resp_ok))[:2]
fig = plt.figure(figsize=(W2, 0.5 * W2)); gs = fig.add_gridspec(2, 3, width_ratios=[3, 1, 1], hspace=0.5, wspace=0.35)
lagsG = np.arange(-60, 110)
fig.text(0.02, 0.93, "a", fontsize=8, fontweight="bold")
for r_, c_ in enumerate(cand):
    sub = gs[r_, 0].subgridspec(2, len(dirs), wspace=0.05, hspace=0.05)
    for p, k in enumerate(("oasis", "cascade25")):
        idx = np.clip(onG[:, None] + lagsG[None, :], 0, XG[k].shape[1] - 1); tr = XG[k][c_][idx]
        top_ = np.max([tr[lab == d].mean(0).max() for d in dirs])
        for q, d in enumerate(dirs):
            ax = fig.add_subplot(sub[p, q]); m = tr[lab == d].mean(0)
            ax.axvspan(START[k] + GRATING_OFFSET - RESPONSE_OFFSET, START[k] + GRATING_OFFSET - RESPONSE_OFFSET + N_GR, color=TRACE_COL[k], alpha=0.1, lw=0)
            ax.plot(lagsG, m, color=TRACE_COL[k], lw=0.5); ax.set_ylim(-0.05 * top_, top_ * 1.05); clean(ax)
            if p == 0 and r_ == 0 and d % 45 == 0: ax.set_title(f"{d}°", fontsize=5)
            if p == 1: ax.plot([-57, -7], [-0.04 * top_] * 2, color="0.4", lw=1.2, solid_capstyle="butt", clip_on=False)
    fig.text(0.07, 0.75 - 0.43 * r_, f"neuron\n{int(cells_of(cur_g)['mask'].iloc[c_])}", fontsize=5.5, ha="right", va="center")
    ax = fig.add_subplot(gs[r_, 1], projection="polar"); panel(ax, "b" if r_ == 0 else "", x=-0.3, y=1.05)
    for k in ("oasis", "cascade25"):
        m, se = TU[k][0][:, c_], TU[k][1][:, c_]; nm = m.max() + 1e-12
        ax.plot(np.r_[theta, theta[0]], np.r_[m, m[0]] / nm, color=TRACE_COL[k], lw=0.8)
        ax.fill_between(np.r_[theta, theta[0]], np.r_[m - se, (m - se)[0]] / nm, np.r_[m + se, (m + se)[0]] / nm, color=TRACE_COL[k], alpha=0.15, lw=0)
    ax.set_xticks(np.deg2rad([0, 90, 180, 270])); ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=5); ax.set_yticks([]); ax.grid(lw=0.3)
for p, (name, gi) in enumerate((("orientation (gOSI)", 0), ("direction (gDSI)", 1))):
    ax = fig.add_subplot(gs[p, 2]); panel(ax, "c" if p == 0 else "", x=-0.3)
    ax.plot(G["oasis"][gi][resp_ok], G["cascade25"][gi][resp_ok], ".", ms=1.5, color="k", alpha=0.5); ax.plot([0, 1], [0, 1], color="0.6", lw=0.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xlabel(f"{name}, OASIS", fontsize=5.5); ax.set_ylabel("CASCADE", fontsize=5.5)
save(fig, "fig6_gratings"); plt.show()
""")

# ------------------------------------------------------------------------------------------------------------------
md(r"""
## Figure 7 · Behaviour in the trial window

- **a**, Twelve seconds of running speed and pupil size with each trial's behaviour window `[on+3, on+3+n)` (grey: the
  same frames as the OASIS and dF/F0 responses) and the trial's value (black: the mean over the window, as exported).
- **b**, Trial-by-trial population response (mean over neurons) against running speed in the behaviour window, OASIS
  and CASCADE.
- **c**, Correlation of each neuron's trial responses with running, OASIS against CASCADE.
""")

code(r"""
fig = plt.figure(figsize=(W2, 0.3 * W2)); gs = fig.add_gridspec(1, 4, width_ratios=[1.3, 1, 1, 1], wspace=0.5)
beh_w0 = window_index(on_n, RESPONSE_OFFSET, N_IM)
t_mid = tr_n.t_on.iloc[int(np.argmax(np.convolve(np.abs(np.diff(run_n[on_n])), np.ones(20), "same")))]; wv = (ft_n >= t_mid) & (ft_n < t_mid + 12)
sub = gs[0].subgridspec(2, 1, hspace=0.15)
for p, (y, lab_, c) in enumerate(((run_n, "running (cm/s)", COL["run"]), (pup2, "pupil (px)", COL["pupil"]))):
    ax = fig.add_subplot(sub[p]); panel(ax, "a" if p == 0 else "", x=-0.25)
    ax.plot(ft_n[wv] - t_mid, y[wv], color=c, lw=0.5)
    for ti in np.where((tr_n.t_on >= t_mid) & (tr_n.t_on < t_mid + 12))[0]:
        w_ = beh_w0[ti]; a_, b_ = ft_n[w_[0]] - t_mid, ft_n[min(w_[-1] + 1, len(ft_n) - 1)] - t_mid
        ax.axvspan(a_, b_, color="0.9", lw=0, zorder=0); ax.plot([a_, b_], [np.nanmean(y[w_])] * 2, color="k", lw=1.0, solid_capstyle="butt")
    ax.set_ylabel(lab_); ax.set_xlim(0, 12)
    if p == 0: ax.set_xticks([])
    else: ax.set_xlabel("time (s)")
beh_w = window_index(on_n, RESPONSE_OFFSET, N_IM); run_tr = run_n[np.clip(beh_w, 0, len(run_n) - 1)].mean(1)
for p, k in enumerate(("oasis", "cascade25")):
    ax = fig.add_subplot(gs[1 + p]); panel(ax, "b" if p == 0 else "", x=-0.3)
    popr = RN[k].mean(1); ax.plot(run_tr, popr, ".", ms=0.8, color=TRACE_COL[k], alpha=0.3)
    ax.set_xlabel("running in window (cm/s)"); ax.set_ylabel(f"population, {TRACE_LABEL[k]}"); ax.set_title(f"r = {np.corrcoef(run_tr, popr)[0, 1]:.2f}", loc="left")
ax = fig.add_subplot(gs[3]); panel(ax, "c", x=-0.3)
rr = {k: np.array([np.corrcoef(run_tr, RN[k][:, j])[0, 1] for j in range(RN[k].shape[1])]) for k in ("oasis", "cascade25")}
ax.plot(rr["oasis"], rr["cascade25"], ".", ms=1.5, color="k", alpha=0.5); l_ = [np.nanmin(list(rr.values())), np.nanmax(list(rr.values()))]
ax.plot(l_, l_, color="0.6", lw=0.5); ax.axhline(0, color="0.8", lw=0.4); ax.axvline(0, color="0.8", lw=0.4)
ax.set_xlabel("r(response, running), OASIS"); ax.set_ylabel("CASCADE"); ax.set_aspect("equal")
save(fig, "fig7_behaviour"); plt.show()
""")

# ------------------------------------------------------------------------------------------------------------------
md(r"""
## Figure 8 · The same neurons across days

All 11 natural-image recordings of ROS-2359, registered by CellReg (its natural-image run, the run used by the export).

- **a**, Footprints of three tracked neurons on each day (ROI outlines on that day's mean image).
- **b**, Reliability (CASCADE oracle) of every neuron tracked on all days, per day (rows sorted by mean reliability).
- **c**, Similarity of the population response to the 100 test images between days (correlation of the neuron × image
  response matrices), OASIS (lower triangle) and CASCADE (upper triangle).
""")

code(r"""
run = cellreg_run(MOUSE); recs = recordings_of(MOUSE)
per_day = []
for rec in recs:
    cur = curation_of(rec); cells = cells_of(cur); gid, aligned, src = global_ids(run, cur, cells)
    ft = frame_times_2p(rec); tr = image_trials(rec, ft); te = (tr.tier == "test").to_numpy(); on = tr.on_frame.to_numpy()
    d = dict(date=str(rec["session_datetime"])[:10], cur=cur, cells=cells, gid=np.asarray(gid), avg=(imaging.MotionCorrection.Summary & cur).fetch("average_image")[0])
    for k in ("oasis", "cascade25"):
        Xk = trace_matrix(cur, k)
        if Xk is None:
            d[k] = None; continue
        R_ = responses(np.nan_to_num(Xk), on, START[k], N_IM)
        ids_ = tr.image_id.to_numpy()[te]; u_ = np.unique(ids_)
        d[k] = dict(orc=oracle(R_[te], ids_), mean=np.stack([R_[te][ids_ == i].mean(0) for i in u_], 1), u=u_)
        del Xk
    per_day.append(d); print(d["date"], len(cells), "soma ROIs", flush=True)
common = sorted(set.intersection(*[set(d["gid"][d["gid"] >= 0]) for d in per_day]))
print(len(common), "neurons tracked on all", len(per_day), "days")
""")

code(r"""
fig = plt.figure(figsize=(W2, 0.55 * W2)); gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.2], width_ratios=[1.6, 1], hspace=0.35, wspace=0.25)
# a: footprints across days
pos = {d["date"]: {g: i for i, g in enumerate(d["gid"]) if g >= 0} for d in per_day}
mean_rel = np.nanmean([[d["cascade25"]["orc"][pos[d["date"]][g]] if d["cascade25"] else np.nan for d in per_day] for g in common], 1)
show = [common[i] for i in np.argsort(-mean_rel)[:3]]
sub = gs[0, :].subgridspec(3, len(per_day), wspace=0.03, hspace=0.05)
for r_, g in enumerate(show):
    for q, d in enumerate(per_day):
        ax = fig.add_subplot(sub[r_, q]); i_ = pos[d["date"]][g]; m_ = int(d["cells"]["mask"].iloc[i_])
        xp, yp = (imaging.Segmentation.Mask & dict(d["cur"], mask=m_)).fetch1("mask_xpix", "mask_ypix"); cy, cx = int(np.mean(yp)), int(np.mean(xp))
        crop = d["avg"][max(cy - 20, 0):cy + 20, max(cx - 20, 0):cx + 20]; ax.imshow(crop, cmap="gray", vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.5))
        img = np.zeros(d["avg"].shape, bool); img[yp, xp] = True
        ax.contour(img[max(cy - 20, 0):cy + 20, max(cx - 20, 0):cx + 20], levels=[0.5], colors=[COL["cascade"]], linewidths=0.6); clean(ax)
        if r_ == 0: ax.set_title(f"day {q + 1}", fontsize=5)
        if q == 0: ax.text(-0.1, 0.5, f"cell {g}", transform=ax.transAxes, ha="right", va="center", fontsize=5.5)
        if r_ == 0 and q == 0: panel(ax, "a", x=-1.2, y=1.2)
# b: reliability per day
ax = fig.add_subplot(gs[1, 0]); panel(ax, "b", x=-0.08)
Rel = np.array([[d["cascade25"]["orc"][pos[d["date"]][g]] if d["cascade25"] else np.nan for d in per_day] for g in common])
o_ = np.argsort(-np.nanmean(Rel, 1)); im_ = ax.imshow(Rel[o_], aspect="auto", cmap="magma", vmin=0, vmax=0.6)
ax.set_xticks(range(len(per_day))); ax.set_xticklabels([str(i + 1) for i in range(len(per_day))]); ax.set_xlabel("day"); ax.set_ylabel(f"{len(common)} tracked neurons")
cb = fig.colorbar(im_, ax=ax, fraction=0.03, pad=0.01); cb.set_label("oracle r, CASCADE", fontsize=5.5); cb.ax.tick_params(labelsize=5)
# c: day-to-day similarity of test-image responses
ax = fig.add_subplot(gs[1, 1]); panel(ax, "c", x=-0.15)
def sim(k):
    S = np.full((len(per_day), len(per_day)), np.nan)
    vec = []
    for d in per_day:
        if d[k] is None: vec.append(None); continue
        M = d[k]["mean"][[pos[d["date"]][g] for g in common]]; M = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9); vec.append(M.ravel())
    for a in range(len(per_day)):
        for b in range(len(per_day)):
            if vec[a] is not None and vec[b] is not None:
                S[a, b] = np.corrcoef(vec[a], vec[b])[0, 1]
    return S
So, Sc = sim("oasis"), sim("cascade25"); Sm = np.where(np.tri(len(per_day), k=-1, dtype=bool), So, Sc); np.fill_diagonal(Sm, np.nan)
im2 = ax.imshow(Sm, cmap="viridis", vmin=np.nanmin(Sm), vmax=np.nanmax(Sm)); ax.set_xticks(range(len(per_day))); ax.set_yticks(range(len(per_day)))
ax.set_xticklabels([str(i + 1) for i in range(len(per_day))], fontsize=5); ax.set_yticklabels([str(i + 1) for i in range(len(per_day))], fontsize=5)
ax.set_xlabel("day"); ax.set_ylabel("day"); ax.text(0.0, 1.02, "upper: CASCADE", transform=ax.transAxes, fontsize=5.5, color=COL["cascade"]); ax.text(1.0, 1.02, "lower: OASIS", transform=ax.transAxes, ha="right", fontsize=5.5, color=COL["oasis"])
cb = fig.colorbar(im2, ax=ax, fraction=0.045, pad=0.02); cb.set_label("similarity of test-image responses (r)", fontsize=5.5); cb.ax.tick_params(labelsize=5)
save(fig, "fig8_across_days"); plt.show()
""")

# ------------------------------------------------------------------------------------------------------------------
md(r"""
## Figure 9 · The dataset at a glance

All 11 mice of the drift dataset, from the database.

- **a**, Every recording by day (columns: recording order). Upper marker: natural images; lower: gratings. Filled: the
  recording has `aux_photodiode` events (screen onset measured per trial); open: screen delay assumed (+3 frames).
  Colour: where the camera frame times come from. **Blue and gray are the same timing** (the gate rule): blue = the
  gate-rule times were computed earlier and stored as `bench2p_face_frames` events, gray = computed from the trigger
  pulses at export. **Orange** = start anchor, the correction for 4 recordings. Figure 10 shows the rules, figure 11 how the start anchor
  was found and tested.
- **b**, Neurons tracked across all sessions of each stimulus, with the CellReg run used (single-stimulus run, or the
  joint images + gratings run where it tracks more neurons: ROS-2210).
- **c**, Indicator and CASCADE window per mouse.
""")

code(r"""
rows = []
for m in SITES:
    ind = indicator((subject.Subject * subject.Line & {"subject": m}).fetch1("line_name"))
    for kind, recs, label in (("images", recordings_of(m), "images"), ("gratings", grating_recordings(m), "gratings")):
        for q, rec in enumerate(recs):
            sk = {"session_id": rec["session_id"], "scan_id": rec["scan_id"]}
            try:
                seg = face_segment(rec, label); fs = {r["sync_method"]: r for r in (facemap.FrameSync & seg).fetch("sync_method", "count_status", "n_unsaved", as_dict=True)}
                rule = choose_sync_method(fs)
            except Exception:
                rule = "none"
            rows.append(dict(mouse=m, indicator=ind, kind=kind, day=q + 1, scan=rec["scan_id"], curation=curation_of(rec)["curation_id"],
                             photodiode=len(event.Event & sk & {"event_type": "aux_photodiode"}) > 0, camera=rule))
DS = pd.DataFrame(rows)
reg = []
for m in SITES:
    for kind, recs, run_ in (("images", recordings_of(m), cellreg_run(m)), ("gratings", grating_recordings(m), grating_cellreg_run(m))):
        scans = [r["scan_id"] for r in recs]
        mem = pd.DataFrame((cellreg.CellRegResult.Member & {"cellreg_run_id": run_} & [{"scan_id": x} for x in scans]).fetch("cell_index", "scan_id", as_dict=True))
        label = {"Natural Images": "images run", "Gratings": "gratings run", "ImagesAndGratings": "joint run"}.get(
            (cellreg.CellRegRun & {"cellreg_run_id": run_}).fetch1("result_file").split("_CR/")[0].split("_")[-1], "run")
        reg.append(dict(mouse=m, kind=kind, tracked=int((mem.groupby("cell_index").scan_id.nunique() == len(scans)).sum()), run=label))
REG = pd.DataFrame(reg)
CAMC = {"camera_frames": "#0072B2", "gate_rule": "#999999", "start_anchored": "#D55E00", "none": "#FFFFFF"}
mice = list(SITES)
fig = plt.figure(figsize=(W2, 0.42 * W2)); gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 1.35, 0.75], wspace=0.12)
ax = fig.add_subplot(gs[0]); panel(ax, "a", x=-0.13)
for yi, m in enumerate(mice):
    for _, r in DS[DS.mouse == m].iterrows():
        y = yi - 0.18 if r.kind == "images" else yi + 0.18
        ax.plot(r.day, y, "s" if r.kind == "images" else "o", ms=4, mfc=CAMC[r.camera] if r.photodiode else "white", mec=CAMC[r.camera], mew=0.8)
ax.set_yticks(range(len(mice))); ax.set_yticklabels(mice); ax.set_ylim(len(mice) - 0.4, -0.6); ax.set_xticks(range(1, 12)); ax.set_xlabel("recording (day order)")
ax.legend(handles=[Line2D([], [], marker="s", ls="", mfc="k", mec="k", ms=4, label="natural images"), Line2D([], [], marker="o", ls="", mfc="k", mec="k", ms=4, label="gratings"),
                   Line2D([], [], marker="s", ls="", mfc="white", mec="k", ms=4, label="no photodiode")]
          + [Line2D([], [], marker="s", ls="", mfc=c, mec=c, ms=4, label=k.replace("_", " ")) for k, c in CAMC.items() if k != "none"],
          loc="upper left", bbox_to_anchor=(0, 1.17), ncol=6, fontsize=5, handletextpad=0.2, columnspacing=0.8)
ax = fig.add_subplot(gs[1]); panel(ax, "b", x=-0.08)
for yi, m in enumerate(mice):
    for dy, kind, c in ((-0.18, "images", "0.25"), (0.18, "gratings", "0.65")):
        r = REG[(REG.mouse == m) & (REG.kind == kind)].iloc[0]
        ax.barh(yi + dy, r.tracked, height=0.34, color=c); ax.text(r.tracked + 6, yi + dy, f"{r.tracked}, {r.run}", va="center", fontsize=4.5)
ax.set_ylim(len(mice) - 0.4, -0.6); ax.set_yticks([]); ax.set_xlim(0, 760); ax.set_xlabel("neurons tracked in all sessions"); ax.spines["left"].set_visible(False)
ax.set_title("dark: natural images · light: gratings", loc="left", fontsize=5.5)
ax = fig.add_subplot(gs[2]); panel(ax, "c", x=-0.05); clean(ax)
for yi, m in enumerate(mice):
    ind_ = DS[DS.mouse == m].indicator.iloc[0]; st = RESPONSE_OFFSET - CASCADE_LEAD[ind_]
    ax.text(0, yi, f"{ind_}  CASCADE [on+{st}, +n)" if st else f"{ind_}  CASCADE [on, +n)", va="center", fontsize=5)
ax.set_ylim(len(mice) - 0.4, -0.6); ax.set_xlim(0, 1)
save(fig, "fig9_dataset"); plt.show()
print(DS.groupby(["kind"]).agg(recordings=("scan", "size"), with_photodiode=("photodiode", "sum")).to_string())
print(DS.groupby(["camera"]).size().to_string())
""")

# ------------------------------------------------------------------------------------------------------------------
md(r"""
## Figure 10 · The camera clock: one rule, stored or computed, and its four exceptions

The face video has no time stamps. The DAQ records one trigger pulse (`aux_cam`, 60 Hz) per camera frame while the
recording gate (`main_track_gate`) is open, but the camera does not save the first ~121 triggered frames. So each saved
video frame must be matched to its pulse:

- **Gate rule:** with `N` pulses in the gate and `n` video frames, frame `i` gets pulse `N − n + i`, i.e. the frames are
  counted back from the gate end. The number of unsaved pulses is `N − n`; normally ≈ 121, and then this is the same as
  skipping 121 pulses and counting forward (frame `i` = pulse `121 + i`).
- **Stored frame events** (`event.Event` `bench2p_face_frames`): the camera-timing check of the v1-drift-audit computed
  exactly these gate-rule times and stored them, for the recordings it covered. Used when their count equals the
  video's frames. **Same numbers as the gate rule** (panel b).
- **Start anchor** (frame `i` = pulse `121 + i`, counted from the gate opening): used only when the unsaved count is not
  121 ± 5. Then the video ran on past the gate end, and counting back from the gate end shifts every frame by
  (121 − unsaved) / 60 s. **How this rule was found and tested: figure 11.**

Panels:
- **a**, A normal recording (blue in figure 9) at the gate opening and at the gate end: trigger pulses (grey ticks),
  the first saved frame, and the frame times from the stored events and from the gate rule: the same ticks.
- **b**, Largest difference between the stored frame times and the gate rule, for every blue recording.
- **c**, Unsaved pulses (`N − n`) of every recording; band: 121 ± 5. The four outside it use the start anchor.
- **d**, An orange recording: the video runs past the gate end; the gate rule (grey) places every frame too early; the
  start anchor (orange, used) does not.
""")

code(r"""
def clock_rows(rec, label):
    seg = face_segment(rec, label)
    rows = {r["sync_method"]: r for r in (facemap.FrameSync & seg).fetch(as_dict=True)}
    sk = {"session_id": rec["session_id"], "scan_id": rec["scan_id"]}
    aux = (event.Event & sk & {"event_type": "aux_cam"}).fetch("event_start_time", order_by="event_start_time").astype(float)
    g0, g1 = [float(x[0]) for x in (event.Event & sk & {"event_type": "main_track_gate"}).fetch("event_start_time", "event_end_time", order_by="event_start_time")]
    return rows, aux, g0, g1

CL = []
for m in SITES:
    for kind, recs, label in (("images", recordings_of(m), "images"), ("gratings", grating_recordings(m), "gratings")):
        for rec in recs:
            try:
                rows = {r["sync_method"]: r for r in (facemap.FrameSync & face_segment(rec, label)).fetch(as_dict=True)}
            except Exception:
                continue
            rule = choose_sync_method(rows); d = np.nan
            if rows["camera_frames"]["count_status"] == "exact" and rows["gate_rule"]["frame_times"] is not None:
                a, b = np.asarray(rows["camera_frames"]["frame_times"], float), np.asarray(rows["gate_rule"]["frame_times"], float)
                k = min(a.size, b.size); d = float(np.nanmax(np.abs(a[:k] - b[:k]))) * 1000
            CL.append(dict(mouse=m, kind=kind, scan=rec["scan_id"], rule=rule, unsaved=rows["gate_rule"]["n_unsaved"], stored_vs_gate_ms=d, rec=rec, label=label))
CL = pd.DataFrame(CL)
print(CL.groupby("rule").size().to_string()); print("stored vs gate rule, largest difference over all blue recordings:", f"{CL.stored_vs_gate_ms.max():.3f} ms")
""")

code(r"""
def clock_panel(axL, axR, rec, label, methods, cols, names):
    rows, aux, g0, g1 = clock_rows(rec, label)
    for ax, ref, (lo, hi), xl in ((axL, g0, (g0 - 0.2, g0 + 2.6), "s from gate opening"), (axR, g1, (g1 - 1.0, g1 + 0.6), "s from gate end")):
        ax.axvspan(max(lo, g0) - ref, min(hi, g1) - ref, color="0.94", lw=0, zorder=0)
        a = aux[(aux >= lo) & (aux <= hi)] - ref
        ax.vlines(a, 2.6, 3.4, color="0.55", lw=0.4)
        for y, m_, c in zip((1.5, 0.5), methods, cols):
            t = np.asarray(rows[m_]["frame_times"], float); w = (t >= lo) & (t <= hi)
            ax.vlines(t[w] - ref, y - 0.35, y + 0.35, color=c, lw=0.5)
            if ax is axL and w.any():
                ax.plot(t[w][0] - ref, y + 0.55, "v", ms=3, color=c)
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_xlim(lo - ref, hi - ref); ax.set_ylim(-0.1, 3.8); ax.set_yticks([3, 1.5, 0.5]); ax.set_xlabel(xl)
    axL.set_yticklabels(["trigger pulses", names[0], names[1]]); axR.set_yticklabels([])
    axL.text(0.0, 3.55, "gate opens", fontsize=5, ha="left"); axR.text(0.0, 3.55, "gate closes", fontsize=5, ha="right")
    return rows

fig = plt.figure(figsize=(W2, 0.62 * W2)); gs = fig.add_gridspec(2, 3, width_ratios=[1.6, 1.0, 1.1], hspace=0.75, wspace=0.35)
ex_blue = CL[(CL.rule == "camera_frames")].iloc[0]; ex_or = CL[CL.rule == "start_anchored"].sort_values("unsaved").iloc[0]
sub = gs[0, 0].subgridspec(1, 2, wspace=0.12)
a1, a2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1]); panel(a1, "a", x=-0.55, y=1.1)
r_ = clock_panel(a1, a2, ex_blue.rec, ex_blue.label, ("camera_frames", "gate_rule"), ("#0072B2", "#999999"), ("stored frame events", "gate rule"))
a1.text(0.0, 1.10, f"normal: {ex_blue.mouse} {ex_blue.scan}, {int(ex_blue.unsaved)} unsaved pulses\n▼ = first saved frame; blue and gray coincide", transform=a1.transAxes, fontsize=5.5)
ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", x=-0.32, y=1.06)
v = CL.stored_vs_gate_ms.dropna(); ax.hist(v, bins=np.linspace(0, 1, 21), color="#0072B2")
ax.set_xlabel("max |stored − gate rule| (ms)"); ax.set_ylabel("recordings"); ax.set_title(f"{len(v)} blue recordings: all {v.max():.1f} ms", loc="left", fontsize=5.5)
ax = fig.add_subplot(gs[0:, 2]); panel(ax, "c", x=-0.25)
mice = list(SITES); CAMC_ = {"camera_frames": "#0072B2", "gate_rule": "#999999", "start_anchored": "#D55E00"}
ax.axvspan(116, 126, color="0.9", lw=0)
for yi, m in enumerate(mice):
    d = CL[CL.mouse == m]
    ax.scatter(d.unsaved.astype(float), np.full(len(d), yi) + np.random.default_rng(yi).uniform(-0.25, 0.25, len(d)), s=5, c=[CAMC_[r] for r in d.rule], lw=0)
ax.set_yticks(range(len(mice))); ax.set_yticklabels(mice, fontsize=5); ax.set_ylim(len(mice) - 0.4, -0.6)
ax.set_xlabel("unsaved pulses (N − n)"); ax.set_xlim(60, 160); ax.text(121, -0.9, "121 ± 5", ha="center", fontsize=5)
sub = gs[1, 0:2].subgridspec(1, 2, wspace=0.12)
d1, d2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1]); panel(d1, "d", x=-0.3, y=1.1)
r2 = clock_panel(d1, d2, ex_or.rec, ex_or.label, ("gate_rule", "start_anchored"), ("#999999", "#D55E00"), ("gate rule (wrong here)", "start anchor (used)"))
tg, ts_ = np.asarray(r2["gate_rule"]["frame_times"], float), np.asarray(r2["start_anchored"]["frame_times"], float); k = min(tg.size, ts_.size)
d1.text(0.0, 1.10, f"orange: {ex_or.mouse} {ex_or.scan}, {int(ex_or.unsaved)} unsaved pulses (outside 121 ± 5)\ngate rule − start anchor = {np.nanmedian(tg[:k] - ts_[:k]):+.2f} s: the video runs past the gate end", transform=d1.transAxes, fontsize=5.5)
save(fig, "fig10_camera_clock"); plt.show()
""")

md(r"""
## Figure 11 · How the start anchor (orange) was found, and why it is the right fix

**Step 1 · What is certain.** The camera never saves its first ~121 triggered frames (a warm-up). In 230 of the 234
recordings the unsaved count `N − n` is 116–125 (median 122; figure 10c). So the **start** of every video is known: the first
saved frame belongs to pulse ≈ 121 after the gate opens.

**Step 2 · What the gate rule adds.** The gate rule also assumes that the **last** saved frame belongs to the last
pulse before the gate closes. When `N − n` ≈ 121 the two ends agree, and counting from the start or from the end gives
the same frame times (panel a, top).

**Step 3 · Where the two ends disagree.** In 4 recordings `N − n` is 78, 87, 140 and 129. Then the warm-up and the gate
end cannot both be right: one end has to be trusted. Counting from the end instead of from the start moves every
frame by (121 − (`N − n`)) / 60 s: +0.72, +0.57, −0.32 and −0.13 s. With 78 unsaved, the video went on for 43 frames
(0.72 s) after the gate closed; the gate rule squeezes those 43 frames back into the gate and puts every frame 0.72 s
too early (panel a, bottom).

**Step 4 · Which end is right: two physical tests.** Neither uses neural data or a model.
- **Paws vs treadmill (panel b).** The body camera runs on the same trigger line. Its paw speed must rise and fall with
  the treadmill belt speed recorded by the DAQ. We measure how far the paw trace must be shifted to match the belt,
  with frames timed by the gate rule. If the gate rule were right the shift would be 0; if the start anchor were right
  it would be the predicted shift (121 − unsaved) / 60 s. Normal recordings sit at 0 (both rules agree there; a constant
  −25 ms in all of them). The 4 odd recordings lie on the start-anchor line, 2–54 ms from it, and 0.35–0.72 s away from
  the gate rule.
- **Pupil after the image (panels c, d).** Every natural image makes the pupil react twice: it constricts after the
  image appears and reacts again when the image goes off at 0.5 s. The curve in panel c shows, for each delay after
  image onset, how reproducibly the pupil changes across repeats of the same image: one peak at ≈ 0.55 s (image on) and
  one at ≈ 1.0 s (image off). The curve has the same shape in every recording of a mouse, so where it lies in time is a
  clock check for the face camera: we shift each recording's curve until it matches the mouse's other recordings
  (correlation of the whole curve, −0.2 to 1.6 s). Normal recordings: shift 0 (68 recordings with a clear curve, robust
  SD 19 ms). The 4 odd recordings, timed by the gate rule, are shifted by −0.73, −0.55, +0.31 and +0.14 s: the predicted
  amount with the opposite sign. With the start anchor all 4 are within 18 ms of 0 (panel d). The dashed curve in panel
  c is ROS-2356 scan9G2HLHF1 timed by the gate rule, 0.13 s late; the orange curve is the same recording with the start
  anchor, on top of the others.
- **Panel e** sums up both tests per recording: the error of the gate rule (grey) and of the start anchor (orange);
  shaded: less than one 2P frame (33 ms).

**Why the curve, not its highest point.** The two peaks are almost equally high, so the delay of the highest point
jumps between ≈ 0.55 s and ≈ 1.0 s from recording to recording without any change in timing. In 12 normal recordings
(ROS-2356, 2357, 2359; pink in panels c, d) the highest point is the second peak, which looks like a pupil reacting
after 1 s. Their curves are not shifted (−23 to +16 ms against the mouse's other recordings), and their paw test is
normal (−49 to −11 ms): their camera timing is right. In 45 recordings of the first 8 mice the pupil curve is too weak
to match by shape (peak reliability ≈ 0.2); their timing rests on the paw test (−53 to +32 ms, within the normal range).

The body camera has its own frame count (in ROS-1912 scan9FQACAG8 and ROS-2356 scan9G2HLHF1: 97 unsaved, the face
camera 140 and 129). Each camera is anchored by its own count: the paw test checks the body camera's start anchor, the
pupil test the face camera's.

**Step 5 · The fix.** For a recording whose unsaved count is outside 121 ± 5, frame `i` gets trigger pulse `121 + i`
after the gate opens (the start anchor). The camera keeps receiving trigger pulses after the gate closes, so frames
past the gate end still get their pulse; only frames after the very last pulse get no time (20 and 22 frames at the
end of the two ROS-1881 recordings). The rule is chosen by the count, not from a list of recordings
(`facemap.choose_sync_method`, `FrameSync` method `start_anchored`), and the export uses it. Leon's camera times in
these 4 recordings are off by 0.72, 0.57, 0.32 and 0.13 s; in all other recordings they equal ours.

Data: per-recording test results of the v1-drift-audit (`figures_fable/tables/behaviour/sync_summary.csv`, scripts
`b10_sync_frame.py`, `b11_sync_summary.py`), copied to `data/event_correction/camera_sync_evidence.csv`.
""")

code(r"""
EV = pd.read_csv("data/event_correction/camera_sync_evidence.csv")
EV["odd"] = (EV.unsaved_in_gate - 121).abs() > 5
norm, odd = EV[~EV.odd], EV[EV.odd]
print(f"normal recordings: {len(norm)} | unsaved {norm.unsaved_in_gate.min()}-{norm.unsaved_in_gate.max()}, median {norm.unsaved_in_gate.median():.0f}")
pn = norm[norm.A1_informative.astype(bool)]
print(f"paw - treadmill lag under the gate rule, normal recordings: median {pn.A1_delta_s.median()*1000:.0f} ms, robust SD {1.4826*(pn.A1_delta_s - pn.A1_delta_s.median()).abs().median()*1000:.0f} ms, range {pn.A1_delta_s.min()*1000:.0f} to {pn.A1_delta_s.max()*1000:.0f} ms (n = {len(pn)})")

# pupil: reliability curve (split-half reliability of the image-locked pupil-size derivative vs delay after image onset), natural images
PC = pd.read_csv("data/event_correction/pupil_reliability_curves.csv")
TAU = np.sort(PC.tau_s.unique()); DT = float(np.diff(TAU).mean())
CURVE = {sc: g.sort_values("tau_s").r.values for sc, g in PC.groupby("scan")}
WIN = (TAU >= -0.2) & (TAU <= 1.6)
def curve_lag(x, tmpl, maxlag=1.0):
    "shift (s) of curve x against template; > 0: x is later. Sub-sample by a parabola through the best 3 points."
    L = int(round(maxlag / DT)); cc = np.array([np.corrcoef(np.roll(x, -k)[WIN], tmpl[WIN])[0, 1] for k in range(-L, L + 1)]); i = int(np.argmax(cc))
    d = 0.5 * (cc[i - 1] - cc[i + 1]) / (cc[i - 1] - 2 * cc[i] + cc[i + 1]) if 0 < i < len(cc) - 1 else 0.0
    return (i - L + d) * DT, cc[i]
NI = EV[(EV.stim == "NI") & EV.scan.isin(CURVE)].copy(); rows = []
for a, g in NI.groupby("animal"):
    ref_ok = g[~g.odd].scan.tolist()
    for _, r in g.iterrows():
        tmpl = np.median([CURVE[s] for s in ref_ok if s != r.scan], 0)      # the mouse's other normal recordings
        lag, cr = curve_lag(CURVE[r.scan], tmpl)
        rows.append(dict(scan=r.scan, curve_lag_s=lag, curve_r=cr, curve_peak=float(CURVE[r.scan][(TAU > 0.3) & (TAU < 1.2)].max())))
NI = NI.merge(pd.DataFrame(rows), on="scan")
NI["matched"] = NI.curve_r >= 0.6                     # a clear curve that matches the mouse's other recordings in shape
NI["lag_start_s"] = NI.curve_lag_s + NI.predicted_start_anchor_offset_s
nn = NI[~NI.odd & NI.matched]; weak = NI[~NI.odd & ~NI.matched]; second = NI[~NI.odd & (NI.pupil_latency_s > 0.8)]
print(f"\npupil curve, normal recordings with a clear curve: {len(nn)} | shift median {nn.curve_lag_s.median()*1000:.0f} ms, robust SD {1.4826*(nn.curve_lag_s - nn.curve_lag_s.median()).abs().median()*1000:.0f} ms, largest |shift| {nn.curve_lag_s.abs().max()*1000:.0f} ms")
print(f"weak curves (shape match r < 0.6, peak reliability median {weak.curve_peak.median():.2f}): {len(weak)}, mice {sorted(weak.animal.unique())}; their paw test: {weak.A1_delta_s.min()*1000:.0f} to {weak.A1_delta_s.max()*1000:.0f} ms")
print(f"\nrecordings whose highest point is the second peak (~1 s): {len(second)}")
print(second[["animal", "scan", "unsaved_in_gate", "pupil_latency_s", "curve_lag_s", "curve_r", "A1_delta_s"]].round(3).to_string(index=False))
T = odd.merge(NI[["scan", "curve_lag_s", "lag_start_s", "curve_r"]], on="scan")
T = T.assign(paw_gate_ms=T.A1_delta_s * 1000, paw_start_ms=(T.A1_delta_s - T.predicted_start_anchor_offset_body_s) * 1000,
             pupil_gate_ms=T.curve_lag_s * 1000, pupil_start_ms=T.lag_start_s * 1000)
print("\nthe 4 odd recordings: error of each rule (ms)")
print(T[["animal", "scan", "unsaved_in_gate", "body_unsaved_in_gate", "paw_gate_ms", "paw_start_ms", "pupil_gate_ms", "pupil_start_ms", "curve_r"]].round(2).to_string(index=False))
""")

code(r"""
OR, GR = "#D55E00", "#999999"
fig = plt.figure(figsize=(W2, 1.0 * W2)); gs = fig.add_gridspec(3, 3, height_ratios=[0.85, 1.0, 1.0], hspace=0.5, wspace=0.5)
row3 = gs[2, :].subgridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.75)
# a: schematic, not to scale
ax = fig.add_subplot(gs[0, :]); panel(ax, "a", x=-0.02, y=1.0); ax.set_xlim(-1.2, 14.6); ax.set_ylim(-0.1, 9.6); ax.axis("off")
def strip(y0, title, video_end, note_gate, note_start, shift):
    ax.text(-1.2, y0 + 3.05, title, fontsize=6, fontweight="bold", va="bottom")
    ax.add_patch(plt.Rectangle((0, y0 + 2.0), 10, 0.75, color="0.93", lw=0)); ax.vlines(np.arange(0.1, 10, 0.2), y0 + 2.05, y0 + 2.7, color="0.55", lw=0.4)
    ax.vlines(np.arange(10.1, 11.6, 0.2), y0 + 2.05, y0 + 2.7, color="0.8", lw=0.4)
    ax.text(0, y0 + 2.8, "gate opens", fontsize=5); ax.text(10, y0 + 2.8, "gate closes", fontsize=5, ha="right"); ax.text(-0.15, y0 + 2.38, "trigger pulses", fontsize=5.5, ha="right", va="center")
    ax.add_patch(plt.Rectangle((0, y0 + 1.0), 2.0, 0.65, fc="white", ec="0.5", hatch="////", lw=0.4)); ax.text(1.0, y0 + 1.32, "warm-up\n121 not saved", fontsize=4.5, ha="center", va="center")
    ax.add_patch(plt.Rectangle((2.0, y0 + 1.0), video_end - 2.0, 0.65, color=COL["oasis"], alpha=0.35, lw=0)); ax.text(-0.15, y0 + 1.32, "saved video (true)", fontsize=5.5, ha="right", va="center")
    ax.add_patch(plt.Rectangle((2.0 - shift, y0 + 0.0), video_end - 2.0, 0.65, color=GR, alpha=0.6, lw=0)); ax.text(-0.15, y0 + 0.32, "gate rule", fontsize=5.5, ha="right", va="center")
    ax.add_patch(plt.Rectangle((2.0, y0 - 0.85), video_end - 2.0, 0.65, color=OR, alpha=0.6, lw=0)); ax.text(-0.15, y0 - 0.53, "start anchor", fontsize=5.5, ha="right", va="center")
    for x in (0, 10): ax.plot([x, x], [y0 - 0.9, y0 + 2.75], color="k", lw=0.4, ls=":")
    ax.text(video_end + 0.25, y0 + 0.32, note_gate, fontsize=5, va="center"); ax.text(video_end + 0.25, y0 - 0.53, note_start, fontsize=5, va="center")
strip(5.6, "normal (230 recordings): N − n ≈ 121", 10.0, "last frame on the last pulse: identical", "first frame on pulse 121: identical", 0.0)
strip(0.9, "ROS-1881 scan9FPZHKKB: N − n = 78 (the video runs 43 frames past the gate end)", 10.71, "← every frame 43 pulses (0.72 s) too early", "frames on the right pulses; the last 43\ntake the pulses after the gate end", 0.71)

# b: paw vs treadmill
ax = fig.add_subplot(gs[1, 0]); panel(ax, "b", x=-0.35)
d = EV[EV.A1_informative.astype(bool)]
lim = np.array([-0.45, 0.85]); ax.plot(lim, lim, color=OR, lw=0.8); ax.axhline(0, color=GR, lw=0.8)
ax.text(0.62, 0.70, "start anchor\nright", color=OR, fontsize=5, ha="right"); ax.text(0.84, 0.03, "gate rule right", color=GR, fontsize=5, ha="right", va="bottom")
dn = d[~d.odd]; ax.scatter(dn.predicted_start_anchor_offset_body_s, dn.A1_delta_s, s=4, color="0.35", lw=0, label=f"normal ({len(dn)})")
do = d[d.odd]; ax.errorbar(do.predicted_start_anchor_offset_body_s, do.A1_delta_s, yerr=[do.A1_delta_s - do.A1_lo_s, do.A1_hi_s - do.A1_delta_s], fmt="o", ms=3, color=OR, lw=0.6, label="the 4 odd recordings")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("shift predicted by the start anchor (s)\n(121 − unsaved) / 60"); ax.set_ylabel("paw-to-belt lag,\ngate-rule timing (s)")
ax.legend(frameon=False, fontsize=5, loc="upper left"); ax.set_title("body camera: paws vs treadmill", loc="left", fontsize=6)

# c: pupil reliability curves of one mouse: two peaks, the odd recording shifted
ax = fig.add_subplot(gs[1, 1:]); panel(ax, "c", x=-0.1)
m = "ROS-2356"; g = NI[NI.animal == m]
for _, r in g[~g.odd].iterrows():
    hi = r.pupil_latency_s > 0.8
    ax.plot(TAU, CURVE[r.scan], color=COL["pupil"] if hi else "0.75", lw=0.7 if hi else 0.5, zorder=2 if hi else 1)
r = g[g.odd].iloc[0]
ax.plot(TAU, CURVE[r.scan], color=GR, lw=1.0, ls="--", zorder=3)
ax.plot(TAU + r.predicted_start_anchor_offset_s, CURVE[r.scan], color=OR, lw=1.0, zorder=4)
ax.axvspan(0, 0.5, color=COL["stim"], alpha=0.25, lw=0); ax.text(0.25, 0.93, "image on", fontsize=5, ha="center")
ax.annotate("constriction\nafter image on", xy=(0.55, 0.80), xytext=(-0.45, 0.62), fontsize=5, arrowprops=dict(arrowstyle="-", lw=0.4))
ax.annotate("response to\nimage off", xy=(1.0, 0.80), xytext=(1.35, 0.62), fontsize=5, arrowprops=dict(arrowstyle="-", lw=0.4))
ax.set_xlim(-0.5, 2.0); ax.set_ylim(-0.2, 1.0); ax.set_xlabel("delay after image onset (s)"); ax.set_ylabel("pupil reliability across repeats")
ax.set_title(f"face camera, {m}: pupil response curve, same shape in every recording", loc="left", fontsize=6)
ax.text(1.98, 0.97, f"grey: normal recordings\npink: highest point on the 2nd peak\n--: {r.scan} ({int(r.unsaved_in_gate)} unsaved), gate rule\norange: same, start anchor", fontsize=4.5, ha="right", va="top")

# d: shift of each pupil curve against the mouse's other recordings
ax = fig.add_subplot(row3[0]); panel(ax, "d", x=-0.3)
ax.axhspan(-1 / 30, 1 / 30, color="0.93", lw=0)
x0 = np.random.default_rng(0).uniform(-0.25, 0.25, len(nn))
ax.scatter(x0, nn.curve_lag_s, s=5, c=np.where(nn.pupil_latency_s > 0.8, COL["pupil"], "0.35"), lw=0)
for k, (_, r) in enumerate(T.iterrows()):
    xx = 0.95 + k * 0.42
    ax.annotate("", xy=(xx, r.lag_start_s), xytext=(xx, r.curve_lag_s), arrowprops=dict(arrowstyle="->", lw=0.6, color="k"))
    ax.plot(xx, r.curve_lag_s, "o", ms=3, color=GR); ax.plot(xx, r.lag_start_s, "o", ms=3, color=OR)
    ax.text(xx, -0.98, f"{r.animal[4:]}\n{r.scan[-4:]}", fontsize=4, ha="center", va="bottom")
ax.set_xticks([0, 1.58]); ax.set_xticklabels([f"normal\n({len(nn)})", "the 4 odd"]); ax.set_xlim(-0.5, 2.4); ax.set_ylim(-1.0, 0.6)
ax.set_ylabel("shift of the pupil curve (s)"); ax.set_title("pupil curve vs the mouse's others", loc="left", fontsize=6)

# e: error of each rule
ax = fig.add_subplot(row3[1]); panel(ax, "e", x=-0.3)
labs = [f"{r.animal}\n{r.scan}" for _, r in T.iterrows()]; yy = np.arange(len(T))
for off, gcol, scol, mk in ((-0.15, "paw_gate_ms", "paw_start_ms", "s"), (0.15, "pupil_gate_ms", "pupil_start_ms", "o")):
    g_, s_ = np.abs(T[gcol].values) / 1000, np.abs(T[scol].values) / 1000
    for i in range(len(T)): ax.plot([s_[i], g_[i]], [yy[i] + off] * 2, color="0.8", lw=0.8, zorder=0)
    ax.scatter(g_, yy + off, marker=mk, s=10, color=GR, lw=0); ax.scatter(s_, yy + off, marker=mk, s=10, color=OR, lw=0)
ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=5); ax.invert_yaxis(); ax.set_xlim(-0.02, 0.8)
ax.axvspan(0, 1 / 30, color="0.93", lw=0, zorder=-1)
ax.set_xlabel("timing error (s)"); ax.set_title("error of each rule (■ paws, ● pupil curve; grey: gate rule, orange: start anchor)", loc="left", fontsize=6)
save(fig, "fig11_start_anchor"); plt.show()
""")

md(r"""
## Notes

- Everything is read from the database with notebook 23's functions; nothing is written except the figure files
  (`DRIFT_FIG_DIR`, default `~/drift_example_figures`).
- Oracle = leave-one-out repeat reliability over the 100 test images × 10 repeats; it is a description of the data
  here, never used to set a window.
- Sorting in figure 3 is for display only.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(C), "cells")
