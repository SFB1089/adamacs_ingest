"""Build notebooks/25_drift_timing_leon_vs_corrected.ipynb: is the timing of every behaviour channel sound?

Leon Kremers' drift export against the corrected export of notebook 23, channel by channel and animal by animal:
camera clock, face motion, pupil (DLC-marker ellipse, set 4, against the rim fit, set 12), running (Leon's box ahead
against the export's unfiltered speed). Timing is judged by tests that do not depend on either export: the pupil
light response, and which clock and filter reproduce Leon's own values. Face motion and population activity against
the treadmill are reported, but only descriptively (no clock test). Read-only; reuses the "# DEF" cells of notebook 23.

    python scripts/make_drift_timing_notebook.py notebooks/25_drift_timing_leon_vs_corrected.ipynb
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=36000 \
        notebooks/25_drift_timing_leon_vs_corrected.ipynb
    # DRIFT_TIMING_MICE=ROS-2359 restricts the run; DRIFT_TIMING_PUPIL_RECS (default 2) sets the recordings per
    # animal that get the pupil tests (the per-frame ellipses are slow to fetch).
"""
import sys

import nbformat as nbf

C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Timing of the behaviour channels: Leon's export against the corrected export

**Question.** Is every behaviour value in the drift export (running, face motion, pupil, gaze) taken at the right
time relative to the neurons and the images?

Each value has to be put on the clock of the two-photon microscope (the **2P clock**: the time of every imaging frame).
Leon's export (`inception_loops_input`) and the corrected export of notebook 23 do this differently. This notebook
compares both, for all 11 mice, with tests that depend on neither export. The answer is in section 9.

## What went wrong, and what the export does now

**Camera clock** (face motion, pupil and gaze all come from the face camera). The camera's video file has no time
stamps. The DAQ (data-acquisition system) records one pulse (`aux_cam`) per camera trigger, but the camera saves only
part of them: during the first ~2 s after the recording gate opens (about **121 pulses**) it is triggered but does not
save. Each frame must therefore be matched to its pulse. Four rules exist:

| rule | what it does | where it goes wrong |
|---|---|---|
| **first n pulses** (Leon's original code) | video frame *i* = pulse *i*, counting from the first pulse | always: the first pulses were never saved, so every frame gets a time **2.9–6.0 s too early**. Leon's code has used the gate rule since 30 Sept 2026. |
| **gate rule** (Leon's export) | count the *n* video frames back from the last pulse before the gate closes | when the camera did not skip exactly 121 pulses: off by (121 − skipped) / 60 s. **4 export recordings, 0.13–0.72 s.** |
| **start anchor** | skip 121 pulses after the gate opens, then frame *i* = the next pulse *i* | right when 121 pulses were skipped (then it equals the gate rule) and in recordings where the count differs, as body-camera paw speed against the treadmill shows (lag −0.03 to +0.04 s) |
| **stored frame events** | `event.Event` `bench2p_face_frames`, one time per saved frame, made by the camera-timing QC | only used where their number equals the video's frames exactly |

**The export uses**: stored frame events where they match exactly; otherwise the start anchor if the number of
skipped pulses is not 121 ± 5; otherwise the gate rule. In practice this equals Leon's camera times in 113 of 117
recordings and corrects the other 4.

**FaceMap rows.** In 15 recordings (ROS-1912, ROS-2356) Leon's FaceMap video starts 4 frames later than the camera
video, so FaceMap row *r* shows video frame *r* + 4. Leon gave row *r* the time of frame *r* (66 ms too early). The
export gives it the time of frame *r* + 4.

**Running.** Leon averaged the wheel speed over the **next** 2.5 s of each moment, so his value at a time describes
running about 1.25 s later, which is mostly the next trial. The export uses the unfiltered wheel speed in the trial
window.

**Pupil size.** Leon fitted an ellipse through 8 points that DeepLabCut tracks on the pupil edge (the **DLC-marker
ellipse**, database parameter set 4). In some recordings this fit has frames with absurd sizes, and in ROS-1881
session 1 it exists in only 8 % of frames. The export fits an ellipse to the dark pupil's edge in the image itself
(the **rim fit**, set 12), drops frames whose fit is implausible (0.2–3.5 % of frames) and fills them by interpolation.

**Behaviour window.** Leon took behaviour over `[on, on+n)` 2P frames from the image onset, the neurons' responses over
`[on+3, on+3+n)`. The export takes behaviour over the same window as the responses, `[on+3, on+3+n)`.

**Stimulus onset.** The image appears on the screen 90–110 ms (≈ 3 2P frames) after the time the stimulus software
logged. Natural-image and grating windows are moved by +3 frames for this (Leon moved only the natural images).

## How timing is tested

**Rule: no circular reasoning.** Timing is decided only by physical evidence that does not involve the neurons: the
camera pulses, the photodiode, the pupil's response to light, body-camera paw movement against the treadmill, and what
Leon's files contain. Anything computed from neural activity (or from model predictions, notebook 26) is analysed
*later* with this timing, so it is never used to choose it; where it appears here it is a consistency check only.

| test | what it measures | right timing gives | wrong timing gives | uses the neurons? |
|---|---|---|---|---|
| **1. Pupil light response** | over trials, the correlation of each image's brightness with how much the pupil shrinks in the following *τ* s | a clear negative correlation (bright image → smaller pupil) peaking 0.3–1.2 s after onset | a weak response, or a peak at the wrong time (before the image appeared) | no: **decisive** for the camera clock |
| **2. Neurons against face motion** | the lag at which population activity best follows face motion (both rise when the mouse moves) | a lag near 0 (0.1–0.2 s, because the deconvolved activity is a little late) | the lag moves by the clock error | **yes: consistency check only** |
| **3. Leon's numbers reproduced** | which clock, filter and pupil fit give exactly the values in Leon's files | identifies what his export did, instead of assuming it | — | no |
| **4. Trial shift** | our trial values against Leon's, shifted by −2 … +2 trials | best match at 0 | best match at ±1: his value belongs to a neighbouring trial | no |
| **Descriptive** | face motion against the treadmill; the lag of each running filter; the window sweep (behaviour vs the neurons' response) | — | — | the window sweep does; descriptive only |

**Sign convention.** A positive lag always means the second signal comes later.
""")

code(r"""
# DEF: setup (notebook 23's connection, tables and helpers)
import os, json
NB23 = os.environ.get("DRIFT_NB23", "23_drift_export_from_datajoint.ipynb")
for _c in json.load(open(NB23))["cells"]:
    _s = "".join(_c["source"])
    if _c["cell_type"] == "code" and _s.startswith("# DEF"):
        exec(_s)
import matplotlib as mpl
from matplotlib.patches import Ellipse
mpl.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "legend.fontsize": 6, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.5, "lines.linewidth": 0.8, "figure.dpi": 150})
# Okabe-Ito
COL = dict(ours="#0072B2", leon="#D55E00", orig="#999999", raw="#000000", ahead="#D55E00", centred="#009E73",
           set4="#D55E00", set12="#0072B2", neural="#CC79A7")
MICE = [m for m in os.environ.get("DRIFT_TIMING_MICE", " ".join(SITES)).split()]
N_PUPIL_RECS = int(os.environ.get("DRIFT_TIMING_PUPIL_RECS", "2"))
LEON_CLOCK, ORIGINAL_CLOCK = "gate_rule", "aux_cam_first_n"
LAGS = np.round(np.arange(-4, 4.0001, 0.05), 3)          # s
TAUS = np.round(np.arange(-1.0, 3.0001, 1 / 30), 4)      # s after image onset (PLR)
GRID_HZ = 20
print("mice:", MICE, "| pupil tests on", N_PUPIL_RECS, "recordings per animal")
""")

md(r"""
## 1. The signals and the lag function

The tests compare four signals. Each is loaded on its own clock:

| signal | source | clock |
|---|---|---|
| running speed | wheel position (2 kHz, read at 100 Hz), differentiated → cm/s | DAQ |
| face motion energy | FaceMap, one value per FaceMap row | camera, by each rule (stored events, gate rule, start anchor, first n pulses) |
| pupil size | long axis of the DLC-marker ellipse (Leon's) and of the rim fit (ours; rejected frames left empty) | camera |
| population activity | mean deconvolved activity (estimated spiking, OASIS) of all cell bodies | 2P |

For comparison with Leon's running, two smoothed versions of the speed are built with a 2.5-s moving average:
centred, and looking ahead (Leon's).

`lag_curve(a, b)` resamples both signals to 20 Hz and returns, for each lag *L*, the correlation of a(*t*) with
b(*t* + *L*).
""")

code(r"""
# DEF: signals
def clocks(seg):
    "Every FrameSync method: DAQ time per FaceMap row and per video frame (NaN = untimed)."
    rows = {r["sync_method"]: r for r in (facemap.FrameSync & seg).fetch(as_dict=True)}
    s = (facemap.FacemapProcessing.Segment & seg).fetch1()
    out = {}
    for m, r in rows.items():
        if r["frame_times"] is None:                   # e.g. camera_frames where no per-frame events exist
            continue
        row_t = np.asarray(r["frame_times"], float)
        video_t = np.full(int(s["n_frames_video"]), np.nan)
        v = np.arange(len(row_t)) + int(s["video_frame_offset"]); ok = (v >= 0) & (v < len(video_t))
        video_t[v[ok]] = row_t[ok]
        out[m] = dict(row_t=row_t, video_t=video_t, count_status=r["count_status"], n_unsaved=r["n_unsaved"])
    out["ours"] = dict(out[choose_sync_method(rows)], method=choose_sync_method(rows))
    out["leon"] = dict(out[LEON_CLOCK], method=LEON_CLOCK)
    out["video_frame_offset"] = int(s["video_frame_offset"])
    return out

def wheel(rec):
    "Raw running speed (cm/s) at 100 Hz on the DAQ clock: (t, v)."
    q = behavior.TreadmillRecording.Channel & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]} & {"channel_name": "wheel_pos"}
    t, raw = q.fetch1("time", "data"); t, raw = np.asarray(t, float).ravel(), np.asarray(raw, float).ravel()
    angle = np.abs(np.degrees(np.unwrap(np.radians((raw - raw.min()) / raw.max() * 360))))
    t100, a100 = t[::20], angle[::20]
    return t100, np.gradient(a100, t100) * WHEEL_CM_PER_DEG

RUNNING_BOX_S = 2.5     # Leon's box width (notebook 23 no longer smooths running)

def box(t, v, mode, width=RUNNING_BOX_S):
    "2.5-s box mean: 'centred' (the October release), 'ahead' (mean of the next 2.5 s), 'behind' (mean of the past 2.5 s)."
    k = int(round(width / np.median(np.diff(t)))) | 1; c = np.r_[0.0, np.cumsum(v)]; i = np.arange(len(v)); n = len(v)
    lo, hi = {"centred": (i - k // 2, i + k // 2 + 1), "ahead": (i, i + k), "behind": (i - k + 1, i + 1)}[mode]
    lo, hi = np.clip(lo, 0, n), np.clip(hi, 0, n)
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)

def motion_energy(seg):
    return np.asarray((facemap.FacialSignal.Trace & seg & {"roi_no": 0}).fetch1("motion_energy"), float).ravel()

def population(cur):
    "Mean deconvolved activity over all soma ROIs, per 2P frame."
    return activity(cur).mean(0)

def pupil_axes(rec):
    "Per video frame: long axis (px) of set 4 (DLC ellipse) and of set 12 (rim fit; NaN where rejected), and both centres."
    base = pupil.PupilEllipseFitting & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]} \
        & {"model_name": EYE_MODEL} & 'recording_id LIKE "%face%"'
    out = {}
    for pid in (4, PUPIL_SET):
        ell = (base & {"parameter_id": pid}).fetch1("ellipse_dict")
        la = np.array([e["long_axis"] if e else np.nan for e in ell], float)
        if pid == PUPIL_SET:
            la = np.where([bool(e and e.get("accepted")) for e in ell], la, np.nan)
        out[pid] = dict(long_axis=la, ell=ell)
    out["key"] = (base & {"parameter_id": PUPIL_SET}).fetch1("KEY")
    return out

def _grid(ta, tb, hz=GRID_HZ, pad=4.5):
    lo = max(np.nanmin(ta), np.nanmin(tb)) + pad; hi = min(np.nanmax(ta), np.nanmax(tb)) - pad
    return np.arange(lo, hi, 1 / hz)

def _interp(t, x, g):
    ok = np.isfinite(t) & np.isfinite(x)
    return np.interp(g, t[ok], x[ok])

def lag_curve(ta, a, tb, b, lags=LAGS):
    "r(L) = corr(a(t), b(t + L)) on a 20-Hz grid."
    g = _grid(ta, tb); A = _interp(ta, a, g); A = (A - A.mean()) / A.std()
    r = []
    for L in lags:
        B = _interp(tb, b, g + L); r.append(np.mean(A * (B - B.mean()) / B.std()))
    return np.array(r)

def peak(lags, r, sign=None):
    '''Lag of the maximum of sign * r (sign=None: of |r|, so an anticorrelation is found too; the returned r keeps its
    sign), refined by a parabola through the three points around it.'''
    r = np.asarray(r, float)
    if sign is None:
        sign = 1 if np.nanmax(r) >= -np.nanmin(r) else -1
    if not np.isfinite(r).any():
        return np.nan, np.nan
    i = int(np.nanargmax(sign * r))                    # NaN-safe: the PLR is undefined at tau = 0
    if 0 < i < len(r) - 1 and np.isfinite(r[i - 1]) and np.isfinite(r[i + 1]):
        y0, y1, y2 = sign * r[i - 1], sign * r[i], sign * r[i + 1]; d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        return float(lags[i] + d * (lags[1] - lags[0])), float(r[i])
    return float(lags[i]), float(r[i])
""")

md(r"""
## 2. Pupil light response and image brightness

- **Brightness** of an image = the mean of its pixels as shown on the screen.
- **`plr_curve`**: for each delay *τ* after the image onset, the correlation over trials between the image's
  brightness and the pupil's size change from onset to onset + *τ*.
- A bright image makes the pupil smaller, so the curve dips below 0; the time of the deepest dip is the latency of the
  constriction (typically 0.6–0.9 s here).
""")

code(r"""
# DEF: pupil light response
_LUM = {}
def luminance(ids):
    for k in set(int(i) for i in ids) - set(_LUM):
        _LUM[k] = float(load_image(k).mean())
    return np.array([_LUM[int(i)] for i in ids])

def plr_curve(t_on, lum, t_video, size, taus=TAUS):
    ok = np.isfinite(t_video) & np.isfinite(size)
    s0 = np.interp(t_on, t_video[ok], size[ok])
    out = []
    for tau in taus:
        d = np.interp(t_on + tau, t_video[ok], size[ok]) - s0
        out.append(np.corrcoef(lum, d)[0, 1])
    return np.array(out)
""")

md(r"""
## 3. One recording, every test

`timing_of(mouse, rec)` runs every test on one recording and keeps the curves for the figures. The pupil tests read
every video frame's ellipse and take about 2 minutes per fit, so they run only when asked (`with_pupil=True`).

**Leon's values** are read from his files (`inception_loops_input`), per trial: running (column 0), pupil size
(column 1), face motion energy (column 23) and gaze. Each candidate clock and filter is applied in his window
`[on, on+n)` to see which one reproduces his numbers exactly.
""")

code(r"""
# DEF: timing of one recording
def _trial_mean(series_t, series, ft, on_frame, offset, n):
    "Mean of a series (on its own clock) binned to 2P frames, over each trial's window [on+offset, on+offset+n)."
    s2p = to_2p(series, series_t, ft) if series_t is not None else series
    return s2p[window_index(on_frame, offset, n)].mean(1)

SHIFTS = (-2, -1, 0, 1, 2)
def trial_shift_r(x, y, s):
    "corr(x[i + s], y[i]): the delivered values of two exports, shifted by s trials."
    x, y = np.asarray(x, float), np.asarray(y, float)
    a, b = (x[s:], y[:len(y) - s]) if s >= 0 else (x[:len(x) + s], y[-s:])
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])

def leon_trials(mouse, rec, n_trials):
    date = str(rec["session_datetime"])[:10]
    d = os.path.join(LEON_EXPORT, f"{mouse}_{date}_{rec['scan_id']}")
    if not os.path.isdir(d):
        return None
    b = np.stack([np.load(f"{d}/data/behavior/{i}.npy") for i in range(n_trials)])
    p = np.stack([np.load(f"{d}/data/pupil_center/{i}.npy") for i in range(n_trials)])
    return dict(running=b[:, 0], pupil=b[:, 1], energy=b[:, 23], gaze_x=p[:, 0], gaze_y=p[:, 1])

def timing_of(mouse, rec, with_pupil=False):
    R = dict(mouse=mouse, scan=rec["scan_id"], date=str(rec["session_datetime"])[:10])
    cur = curation_of(rec); ft = frame_times_2p(rec); tr = image_trials(rec, ft)
    n, n_leon = WINDOW_FRAMES["images"], leon_n(tr); on = tr.on_frame.to_numpy(); t_on = tr.t_on.to_numpy()   # export n; Leon's n for his files
    seg = face_segment(rec); ck = clocks(seg); me = motion_energy(seg)
    tw, vw = wheel(rec); speed = np.abs(vw)
    pop = population(cur)
    R.update(sync_method=ck["ours"]["method"], n_unsaved=ck["gate_rule"]["n_unsaved"], video_frame_offset=ck["video_frame_offset"],
             offset_ours_minus_leon_s=float(np.nanmedian(ck["ours"]["row_t"] - ck["leon"]["row_t"])),
             offset_ours_minus_original_s=float(np.nanmedian(ck["ours"]["row_t"][:len(ck[ORIGINAL_CLOCK]["row_t"])]
                                                            - ck[ORIGINAL_CLOCK]["row_t"][:len(ck["ours"]["row_t"])])))
    curves = {}
    # 1. placement: face motion (camera clock) against treadmill speed (DAQ)
    sp = box(tw, speed, "centred", 0.25)
    for name in ("ours", "leon", ORIGINAL_CLOCK):
        r = lag_curve(tw, sp, ck[name]["row_t"], me); curves[f"place_{name}"] = r
        R[f"place_lag_{name}_s"], R[f"place_r_{name}"] = peak(LAGS, r)
    # 3. population against running (DAQ) and face motion (each clock)
    r = lag_curve(tw, sp, ft, pop); curves["neural_running"] = r
    R["neural_running_lag_s"], R["neural_running_r"] = peak(LAGS, r)
    for name in ("ours", "leon"):
        r = lag_curve(ck[name]["row_t"], me, ft, pop); curves[f"neural_motion_{name}"] = r
        R[f"neural_motion_lag_{name}_s"], R[f"neural_motion_r_{name}"] = peak(LAGS, r)
    # the same test with CASCADE 25 ms and dF/F0 (our clock): CASCADE should lead OASIS by its measured 2 (GCaMP8s) /
    # 3 (GCaMP6s) frames, dF/F0 lag it (calcium); a consistency check of the trace windows, not used to set them
    for kind in ("cascade25", "dff0"):
        X = trace_matrix(cur, kind)
        if X is not None:
            r = lag_curve(ck["ours"]["row_t"], me, ft, np.nanmean(X, 0)); curves[f"neural_motion_{kind}"] = r
            R[f"neural_motion_lag_{kind}_s"], R[f"neural_motion_r_{kind}"] = peak(LAGS, r)
    # running filters: lag of each smoothed version against the raw speed
    for mode in ("centred", "ahead"):
        r = lag_curve(tw, sp, tw, box(tw, vw, mode)); curves[f"filter_{mode}"] = r
        R[f"filter_lag_{mode}_s"] = peak(LAGS, r)[0]
    # 4. trial-window sweep against the population response [on+3, on+3+n)
    resp = pop[window_index(on, RESPONSE_OFFSET, n)].mean(1)
    run2p = np.interp(ft, tw, vw)                                   # raw running at 2P frames
    ks = np.arange(-60, 61, 2); keep = (on + ks.min() >= 0) & (on + ks.max() + n < len(ft))
    curves["sweep_k"] = ks
    curves["sweep_running"] = np.array([np.corrcoef(run2p[window_index(on[keep], k, n)].mean(1), resp[keep])[0, 1] for k in ks])
    me2p = to_2p(me, ck["ours"]["row_t"], ft)
    curves["sweep_motion"] = np.array([np.corrcoef(me2p[window_index(on[keep], k, n)].mean(1), resp[keep])[0, 1] for k in ks])
    R["sweep_running_peak_frames"] = int(ks[np.argmax(curves["sweep_running"])])
    # 5. Leon's files: which rule reproduces his values
    L = leon_trials(mouse, rec, len(tr))
    if L is not None:
        for name in ("ours", "leon", ORIGINAL_CLOCK):
            R[f"leon_energy_r_{name}"] = float(np.corrcoef(L["energy"], _trial_mean(ck[name]["row_t"], me, ft, on, 0, n_leon))[0, 1])
        for mode in ("ahead", "centred", "behind"):
            x = np.interp(ft, tw, box(tw, vw, mode) / WHEEL_CM_PER_DEG)[window_index(on, 0, n_leon)].mean(1)
            R[f"leon_running_r_{mode}"] = float(np.corrcoef(L["running"], x)[0, 1])
            R[f"leon_running_slope_{mode}"] = float(np.polyfit(x, L["running"], 1)[0])
        # trial shift: our delivered values against Leon's file, shifted by s trials (s > 0: ours later in the index)
        ours_run = np.interp(ft, tw, vw)[window_index(on, BEHAVIOR_OFFSET, n)].mean(1)      # the export: unfiltered
        ours_me = _trial_mean(ck["ours"]["row_t"], me, ft, on, BEHAVIOR_OFFSET, n)
        for lab, x, y in (("running", ours_run, L["running"]), ("energy", ours_me, L["energy"])):
            rs = {s_: trial_shift_r(x, y, s_) for s_ in SHIFTS}
            R[f"shift_best_{lab}"] = int(max(rs, key=rs.get)); R[f"shift_r0_{lab}"] = rs[0]
    # 2. pupil
    P = None
    if with_pupil and rec["scan_id"] not in EYE_EXCLUDED:
        P = pupil_axes(rec); s4, s12 = P[4]["long_axis"], P[PUPIL_SET]["long_axis"]
        ok = np.isfinite(s4) & np.isfinite(s12)
        R.update(pupil_r_set4_set12=float(np.corrcoef(s4[ok], s12[ok])[0, 1]), set12_rejected=float(np.mean(~np.isfinite(s12))),
                 set4_missing=float(np.mean(~np.isfinite(s4) | (s4 <= 0))),
                 set4_tail=float(np.nanstd(s4) / (1.4826 * np.nanmedian(np.abs(s4 - np.nanmedian(s4))))),
                 set12_tail=float(np.nanstd(s12) / (1.4826 * np.nanmedian(np.abs(s12 - np.nanmedian(s12))))))
        d4, d12 = np.diff(s4), np.diff(s12); okd = np.isfinite(d4) & np.isfinite(d12)
        fl = {k: np.corrcoef(d4[okd][max(k, 0):len(d4[okd]) + min(k, 0)], d12[okd][max(-k, 0):len(d12[okd]) + min(-k, 0)])[0, 1] for k in range(-3, 4)}
        R["set4_vs_set12_frame_lag"] = int(max(fl, key=fl.get))
        lum = luminance(tr.image_id.to_numpy())
        s12i = interpolate(s12, np.isfinite(s12))
        for label, clock, size in (("ours", "ours", s12i), ("leon", "leon", s4), ("ours_clock_set4", "ours", s4),
                                   ("original_set4", ORIGINAL_CLOCK, s4)):
            r = plr_curve(t_on, lum, ck[clock]["video_t"], size); curves[f"plr_{label}"] = r
            R[f"plr_latency_{label}_s"], R[f"plr_r_{label}"] = peak(TAUS, r, sign=-1)
        if L is not None:
            R["leon_pupil_r_set4_leonclock"] = float(np.corrcoef(L["pupil"], _trial_mean(ck["leon"]["video_t"], s4, ft, on, 0, n_leon))[0, 1])
        # the light response in the delivered trial values: image i's luminance against the pupil change to the next trial
        ours_trials = _trial_mean(ck["ours"]["video_t"], s12i, ft, on, BEHAVIOR_OFFSET, n)
        for label, p_ in (("ours", ours_trials), ("leon_file", None if L is None else L["pupil"])):
            if p_ is not None:
                curves[f"trial_plr_{label}"] = [float(np.corrcoef(lum[:-k], p_[k:] - p_[:-k])[0, 1]) for k in (1, 2, 3)]
                R[f"trial_plr_{label}"] = curves[f"trial_plr_{label}"][0]
                R[f"leak_{label}"] = float(np.corrcoef(lum, p_)[0, 1])     # the trial's own image in its pupil value
        R["leak_ours_response_window"] = float(np.corrcoef(lum, _trial_mean(ck["ours"]["video_t"], s12i, ft, on, RESPONSE_OFFSET, n))[0, 1])
        if L is not None:
            rs = {s_: trial_shift_r(ours_trials, L["pupil"], s_) for s_ in SHIFTS}
            R["shift_best_pupil"] = int(max(rs, key=rs.get)); R["shift_r0_pupil"] = rs[0]
    keep = dict(ft=ft, tr=tr, n=n, n_leon=n_leon, tw=tw, vw=vw, me=me, ck=ck, pop=pop, P=P, L=L, cur=cur)
    return R, curves, keep
""")

md(r"""
## 4. Per animal

For each mouse:

- the timing tests run on **all** its natural-image recordings;
- the pupil tests run on `N_PUPIL_RECS` of them (the first, and the one where our clock differs most from Leon's),
  plus any recording whose neurons-vs-face-motion lag is more than 0.15 s from the mouse's median;
- one example figure shows the recording where our clock differs most from Leon's.

**Example figure.**

* **a** One minute around a running bout. Top: running speed, unfiltered as in the export (black), centred 2.5-s
  average (green) and Leon's look-ahead average (red, dashed). Middle: face motion on our clock (blue) and Leon's (red).
  Bottom: pupil size, DLC-marker ellipse on Leon's clock (red) and rim fit on our clock (blue; gaps = rejected frames).
* **b** Behaviour windows on four image onsets (black lines): Leon's `[on, on+n)` (red) and the export's, which is the
  neurons' response window `[on+3, on+3+n)` (blue).
* **c** Face motion against running, as a function of lag, for every recording of the mouse (thin) and the example
  (thick), on our clock, Leon's gate rule and the original first-*n* rule. Descriptive only: face motion and running
  are related but not simultaneous, so the peak does not test the clock.
* **d** Neurons against running (DAQ clock) and against face motion on each camera clock (test 2).
* **e** Pupil light response (test 1): ours (rim fit, our clock), Leon's (DLC ellipse, gate rule), the DLC ellipse on
  our clock (dotted: separates the effect of the fit from that of the clock) and on the original clock (grey).
* **f** Window sweep: how well the trial's behaviour predicts the neurons' response as the window start moves.
  Marked: Leon's behaviour window start and the export's.
* **g** One video frame with both pupil fits: DLC-marker ellipse (red, dashed) and rim fit (blue).
""")

code(r"""
# DEF: per-animal figure
def eye_frame(ax, rec, P, i=None):
    import cv2
    video = (pupil.PupilEllipseFitting.ImageFit & P["key"]).fetch1("video_file")
    e12, e4 = P[PUPIL_SET]["ell"], P[4]["ell"]
    def drawable(e):  # an ellipse dict with finite axes, angle and centre (some set-4 frames carry NaN axes)
        return bool(e) and all(np.isfinite(float(e.get(k) if e.get(k) is not None else np.nan)) for k in ("long_axis", "short_axis", "angle_to_x", "X0_in", "Y0_in"))
    if i is None:
        good = [j for j in range(0, len(e12), 997) if e12[j] and e12[j].get("accepted") and drawable(e12[j]) and e12[j].get("X0+ir") is not None and drawable(e4[j])]
        if not good:
            ax.text(0.5, 0.5, "no frame with both ellipses", ha="center", transform=ax.transAxes); ax.axis("off"); return
        i = good[len(good) // 2]
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, fr = cap.read(); cap.release()
    if not ok:
        ax.text(0.5, 0.5, "video not readable", ha="center", transform=ax.transAxes); ax.axis("off"); return
    cx, cy = e12[i]["X0+ir"], e12[i]["Y0+ir"]; x0, y0 = int(cx) - 90, int(cy) - 60
    ax.imshow(fr[max(y0, 0):y0 + 120, max(x0, 0):x0 + 180, 0], cmap="gray", extent=(x0, x0 + 180, y0 + 120, y0), vmin=0, vmax=255)
    # set 4 of the older recordings has no image-frame centre ('X0+ir' missing or None); its 'X0_in' is in the frame of
    # set 12's 'X0_in', so the image offset of set 12 in the same frame places it
    off = (e12[i]["X0+ir"] - e12[i]["X0_in"], e12[i]["Y0+ir"] - e12[i]["Y0_in"])
    def centre(e):
        if e.get("X0+ir") is not None:
            return e["X0+ir"], e["Y0+ir"]
        return e["X0_in"] + off[0], e["Y0_in"] + off[1]
    for e, c, ls in ((e4[i], COL["set4"], "--"), (e12[i], COL["set12"], "-")):
        ax.add_patch(Ellipse(centre(e), 2 * e["long_axis"], 2 * e["short_axis"], angle=np.degrees(e["angle_to_x"]), fill=False, ec=c, ls=ls, lw=0.9))
    ax.set_xlim(x0, x0 + 180); ax.set_ylim(y0 + 120, y0); ax.axis("off")
    ax.set_title(f"g  frame {i}: DLC ellipse (dashed) {e4[i]['long_axis']:.0f} px, rim fit {e12[i]['long_axis']:.0f} px", loc="left")

def animal_figure(mouse, ex, rows, curves_all):
    R, cv, K = ex
    fig = plt.figure(figsize=(7.2, 8.0)); gs = fig.add_gridspec(4, 3, height_ratios=[1.7, 1, 1, 1.1], hspace=0.7, wspace=0.38)
    # a: 60 s traces around the strongest running bout
    tw, vw = K["tw"], K["vw"]; cen = box(tw, vw, "centred"); ahe = box(tw, vw, "ahead")
    t_mid = tw[np.argmax(np.convolve(np.abs(vw), np.ones(3000) / 3000, "same"))]; sel = (tw > t_mid - 30) & (tw < t_mid + 30)
    sub = gs[0, :].subgridspec(3, 1, hspace=0.35); a0 = fig.add_subplot(sub[0])
    a0.plot(tw[sel] - t_mid, vw[sel], color=COL["raw"], lw=0.3, label="raw = export"); a0.plot(tw[sel] - t_mid, cen[sel], color=COL["centred"], label="centred 2.5 s (Oct release)")
    a0.plot(tw[sel] - t_mid, ahe[sel], color=COL["ahead"], ls="--", label="ahead (Leon)"); a0.set_ylabel("running\n(cm/s)")
    a0.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 0.98), fontsize=5.5); a0.set_title(f"a  {mouse} {R['scan']} ({R['date']}): our clock = {R['sync_method']}, "
                                                      f"ours − Leon's = {R['offset_ours_minus_leon_s']:+.3f} s", loc="left")
    a1 = fig.add_subplot(sub[1], sharex=a0)
    for name, c in (("ours", COL["ours"]), ("leon", COL["leon"])):
        t = K["ck"][name]["row_t"]; s = (t > t_mid - 30) & (t < t_mid + 30)
        a1.plot(t[s] - t_mid, K["me"][s] / np.nanpercentile(K["me"], 99), color=c, lw=0.5, label=f"{name} clock")
    a1.set_ylabel("face motion\n(norm.)"); a1.legend(loc="lower right", bbox_to_anchor=(1, 0.98), ncol=2, fontsize=5.5)
    a2 = fig.add_subplot(sub[2], sharex=a0)
    if K["P"] is not None:
        vt = K["ck"]["ours"]["video_t"]; vl = K["ck"]["leon"]["video_t"]
        s = (vt > t_mid - 30) & (vt < t_mid + 30); sl_ = (vl > t_mid - 30) & (vl < t_mid + 30)
        a2.plot(vl[sl_] - t_mid, K["P"][4]["long_axis"][sl_], color=COL["set4"], lw=0.5, label="DLC ellipse, Leon's clock")
        a2.plot(vt[s] - t_mid, K["P"][PUPIL_SET]["long_axis"][s], color=COL["set12"], lw=0.5, label="rim fit, our clock")
        a2.legend(loc="lower right", bbox_to_anchor=(1, 0.98), ncol=2, fontsize=5.5)
    a2.set_ylabel("pupil long\naxis (px)"); a2.set_xlabel("time from the bout (s)")
    for a in (a0, a1): plt.setp(a.get_xticklabels(), visible=False)
    # b: window zoom
    ax = fig.add_subplot(gs[1, 0]); ft, tr, n = K["ft"], K["tr"], K["n"]
    i0 = int(np.clip(np.searchsorted(tr.t_on.to_numpy(), t_mid), 0, len(tr) - 5)); onf = tr.on_frame.to_numpy()[i0:i0 + 4]; t0 = ft[onf[0]]
    for j, f0 in enumerate(onf):
        ax.axvline(ft[f0] - t0, color="k", lw=0.5)
        ax.add_patch(plt.Rectangle((ft[f0 + BEHAVIOR_OFFSET] - t0, 0.55), ft[f0 + BEHAVIOR_OFFSET + n] - ft[f0 + BEHAVIOR_OFFSET], 0.35, color=COL["ours"], alpha=0.5, lw=0))
        ax.add_patch(plt.Rectangle((ft[f0] - t0, 0.1), ft[f0 + K["n_leon"]] - ft[f0], 0.35, color=COL["leon"], alpha=0.5, lw=0))
    ax.set_xlim(-0.1, ft[onf[-1] + n + 4] - t0); ax.set_ylim(0, 1); ax.set_yticks([0.27, 0.72]); ax.set_yticklabels(["Leon's\nbehaviour", "export:\nbehaviour =\nresponse"])
    ax.set_xlabel("s from an onset (black lines)"); ax.set_title("b  behaviour windows", loc="left")
    # c: placement
    ax = fig.add_subplot(gs[1, 1])
    for name, c in (("ours", COL["ours"]), ("leon", COL["leon"]), (ORIGINAL_CLOCK, COL["orig"])):
        for cvx in curves_all:
            ax.plot(LAGS, cvx[f"place_{name}"], color=c, lw=0.3, alpha=0.5)
        ax.plot(LAGS, cv[f"place_{name}"], color=c, lw=1.2, label={"ours": "ours", "leon": "Leon (gate rule)", ORIGINAL_CLOCK: "original first n pulses"}[name])
    ax.axvline(0, color="k", lw=0.4, ls=":"); ax.set_xlabel("lag L of face motion (s)"); ax.set_ylabel("r(treadmill, motion)")
    ax.legend(loc="lower left"); ax.set_title("c  face motion vs treadmill (descriptive)", loc="left")
    # d: neural
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(LAGS, cv["neural_running"], color=COL["raw"], label="treadmill (DAQ)")
    ax.plot(LAGS, cv["neural_motion_ours"], color=COL["ours"], label="face motion, ours")
    ax.plot(LAGS, cv["neural_motion_leon"], color=COL["leon"], ls="--", label="face motion, Leon")
    ax.axvline(0, color="k", lw=0.4, ls=":"); ax.set_xlabel("lag of population activity (s)"); ax.set_ylabel("r")
    ax.legend(loc="lower left"); ax.set_title("d  population vs behaviour", loc="left")
    # e: PLR
    ax = fig.add_subplot(gs[2, 0])
    if "plr_ours" in cv:
        ax.plot(TAUS, cv["plr_ours"], color=COL["ours"], label="ours (rim fit, our clock)")
        ax.plot(TAUS, cv["plr_leon"], color=COL["leon"], label="Leon (DLC ellipse, gate rule)")
        ax.plot(TAUS, cv["plr_ours_clock_set4"], color=COL["set4"], ls=":", label="DLC ellipse, our clock")
        ax.plot(TAUS, cv[f"plr_original_set4"], color=COL["orig"], lw=0.6, label="DLC ellipse, original clock")
        ax.legend(loc="lower right", fontsize=5)
    ax.axvline(0, color="k", lw=0.4, ls=":"); ax.axhline(0, color="k", lw=0.3)
    ax.set_xlabel("τ after image onset (s)"); ax.set_ylabel("r(luminance, Δpupil)"); ax.set_title("e  pupil light response", loc="left")
    # f: window sweep
    ax = fig.add_subplot(gs[2, 1]); ks = cv["sweep_k"]; fps = 1 / np.median(np.diff(K["ft"]))
    ax.plot(ks / fps, cv["sweep_running"], color=COL["raw"], label="raw running"); ax.plot(ks / fps, cv["sweep_motion"], color=COL["ours"], label="face motion (ours)")
    ax.axvline(0, color=COL["leon"], lw=0.8, label="Leon's behaviour window start"); ax.axvline(BEHAVIOR_OFFSET / fps, color=COL["ours"], lw=0.8, label="export: behaviour = response window start")
    ax.axvline(RESPONSE_OFFSET / fps, color="k", lw=0.3, ls=":")
    ax.set_xlabel("window start from onset (s)"); ax.set_ylabel("r(behaviour, response)"); ax.legend(loc="lower left", fontsize=5)
    ax.set_title("f  trial-window sweep", loc="left")
    # trial-level: Leon's running against ours
    ax = fig.add_subplot(gs[2, 2])
    if K["L"] is not None:
        on = K["tr"].on_frame.to_numpy(); x = np.interp(K["ft"], tw, vw)[window_index(on, BEHAVIOR_OFFSET, n)].mean(1)
        ax.plot(x, K["L"]["running"], ".", ms=1, color="k", alpha=0.3)
        ax.set_xlabel("export: unfiltered, cm/s, [on+3, on+3+n)"); ax.set_ylabel("Leon's file: deg/s")
        ax.set_title(f"trial running: r = {np.corrcoef(x, K['L']['running'])[0, 1]:.2f}", loc="left")
    # g: eye frame
    ax = fig.add_subplot(gs[3, 0:2])
    if K["P"] is not None:
        eye_frame(ax, None, K["P"])
    else:
        ax.axis("off")
    # summary text
    ax = fig.add_subplot(gs[3, 2]); ax.axis("off")
    df = pd.DataFrame(rows)
    txt = [f"{mouse}: {len(df)} recordings",
           f"placement lag, ours: {df.place_lag_ours_s.median():+.2f} s (range {df.place_lag_ours_s.min():+.2f} to {df.place_lag_ours_s.max():+.2f})",
           f"placement lag, Leon: {df.place_lag_leon_s.median():+.2f} s (range {df.place_lag_leon_s.min():+.2f} to {df.place_lag_leon_s.max():+.2f})",
           f"neural vs treadmill: {df.neural_running_lag_s.median():+.2f} s",
           f"neural vs motion, ours / Leon: {df.neural_motion_lag_ours_s.median():+.2f} / {df.neural_motion_lag_leon_s.median():+.2f} s"]
    if "plr_latency_ours_s" in df:
        d = df.dropna(subset=["plr_latency_ours_s"])
        txt += [f"PLR latency, ours: {', '.join(f'{v:.2f}' for v in d.plr_latency_ours_s)} s",
                f"PLR latency, Leon: {', '.join(f'{v:.2f}' for v in d.plr_latency_leon_s)} s",
                f"rim fit rejected: {', '.join(f'{100 * v:.1f}%' for v in d.set12_rejected)}"]
    ax.text(0, 1, "\n".join(txt), va="top", fontsize=6, family="monospace", transform=ax.transAxes)
    plt.show()
""")

md(r"""
## 5. Run

For each mouse: all recordings without the pupil tests, then the pupil tests on the chosen ones, then the example
figure and the mouse's table (one row per recording). All 11 mice take several hours on TATCHU3.
""")

code(r"""
ALL_ROWS, ALL_CURVES = [], {}
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
SHOW = ["scan", "date", "sync_method", "offset_ours_minus_leon_s", "offset_ours_minus_original_s",
        "place_lag_ours_s", "place_lag_leon_s", f"place_lag_{ORIGINAL_CLOCK}_s", "place_r_ours",
        "neural_running_lag_s", "neural_motion_lag_ours_s", "neural_motion_lag_leon_s",
        "leon_energy_r_ours", "leon_energy_r_leon", "leon_running_r_ahead", "leon_running_r_centred",
        "plr_latency_ours_s", "plr_latency_leon_s", "plr_latency_ours_clock_set4_s", "plr_r_ours", "plr_r_leon",
        "pupil_r_set4_set12", "set12_rejected", "set4_tail", "set12_tail", "set4_vs_set12_frame_lag",
        "leon_pupil_r_set4_leonclock", "shift_best_running", "shift_best_energy", "shift_best_pupil", "leak_ours",
        "leak_ours_response_window", "leak_leon_file"]
for mouse in MICE:
    t0 = time.time(); recs = recordings_of(mouse); res = {}
    for rec in recs:
        try:
            res[rec["scan_id"]] = (rec, *timing_of(mouse, rec, with_pupil=False))
        except Exception as e:
            print(f"{mouse} {rec['scan_id']}: skipped ({type(e).__name__}: {e})")
    if not res:
        continue
    offs = {s: abs(v[1]["offset_ours_minus_leon_s"]) for s, v in res.items()}
    ex_scan = max(offs, key=offs.get) if max(offs.values()) > 0.01 else next(iter(res))
    pupil_scans = list(dict.fromkeys([ex_scan] + list(res)))[:N_PUPIL_RECS]
    # plus every recording whose camera-vs-2P lag is off the animal's median: the PLR decides whether its clock is wrong
    lags = pd.Series({s: v[1]["neural_motion_lag_ours_s"] for s, v in res.items() if abs(v[1]["neural_motion_r_ours"]) >= 0.05})
    pupil_scans += [s for s in lags.index if abs(lags[s] - lags.median()) > 0.15 and s not in pupil_scans]
    for s in pupil_scans:
        try:
            res[s] = (res[s][0], *timing_of(mouse, res[s][0], with_pupil=True))
        except Exception as e:
            print(f"{mouse} {s}: pupil tests skipped ({type(e).__name__}: {e})")
    rows = [v[1] for v in res.values()]; ALL_ROWS += rows; ALL_CURVES[mouse] = {s: v[2] for s, v in res.items()}
    print(f"{mouse}: {len(res)} recordings, {time.time() - t0:.0f} s")
    try:
        animal_figure(mouse, res[ex_scan][1:], rows, [v[2] for v in res.values()])
    except Exception as e:
        print(f"{mouse}: figure failed ({type(e).__name__}: {e}); the numbers below are complete")
    display(pd.DataFrame(rows)[[c for c in SHOW if c in pd.DataFrame(rows)]].set_index("scan").round(3))
    for v in res.values():
        v[3].clear()                                   # free the per-frame arrays
""")

md(r"""
## 6. The cohort

One row per recording is kept in `COH` (also written to `~/drift_timing_leon_vs_corrected.csv`); below, the median per
mouse. The figure of every metric and the verdict are in section 9.

| test | right timing | what a wrong clock does |
|---|---|---|
| pupil light response | the deepest dip at 0.3–1.2 s, r ≤ −0.05 | no dip, or at the wrong time |
| neurons vs face motion (only where r ≥ 0.05) | lag −0.1 to +0.3 s, within 0.15 s of the mouse's median | moves by the clock error (2–6 s for the first-*n* rule) |
| trial shift against Leon's file | best match at 0 | best match at ±1 |
| Leon's face motion reproduced | r = 1 for the clock he used | identifies his clock |
| Leon's running reproduced | r = 1 for the filter he used | identifies his filter |
| running filter against raw speed | centred: lag 0; look-ahead: −1.25 s (it describes running 1.25 s later) | — |
""")

code(r"""
COH = pd.DataFrame(ALL_ROWS)
COH.to_csv(os.path.expanduser(os.environ.get("DRIFT_TIMING_CSV", "~/drift_timing_leon_vs_corrected.csv")), index=False)
agg = {"scan": "size", "place_lag_ours_s": ["median", "min", "max"], "place_lag_leon_s": ["median", "min", "max"],
       f"place_lag_{ORIGINAL_CLOCK}_s": "median", "neural_running_lag_s": "median", "neural_motion_lag_ours_s": "median",
       "neural_motion_lag_leon_s": "median", "filter_lag_centred_s": "median", "filter_lag_ahead_s": "median",
       "leon_energy_r_leon": "min", "leon_energy_r_ours": "min", "leon_running_r_ahead": "median", "leon_running_r_centred": "median"}
for c in ("plr_latency_ours_s", "plr_latency_leon_s", "plr_latency_ours_clock_set4_s", "pupil_r_set4_set12", "set12_rejected",
          "leak_ours", "leak_ours_response_window", "leak_leon_file", "leon_pupil_r_set4_leonclock"):
    if c in COH:
        agg[c] = "median"
summary = COH.groupby("mouse").agg(agg).round(3)
NAMES = {"scan": "recordings", "place_lag_ours_s": "motion vs running lag, ours (s)", "place_lag_leon_s": "motion vs running lag, Leon (s)",
         f"place_lag_{ORIGINAL_CLOCK}_s": "motion vs running lag, first n (s)", "neural_running_lag_s": "neurons vs running lag (s)",
         "neural_motion_lag_ours_s": "neurons vs motion lag, ours (s)", "neural_motion_lag_leon_s": "neurons vs motion lag, Leon (s)",
         "filter_lag_centred_s": "centred filter lag (s)", "filter_lag_ahead_s": "look-ahead filter lag (s)",
         "leon_energy_r_leon": "Leon's motion by gate rule (r)", "leon_energy_r_ours": "Leon's motion by our clock (r)",
         "leon_running_r_ahead": "Leon's running by look-ahead (r)", "leon_running_r_centred": "Leon's running by centred (r)",
         "plr_latency_ours_s": "light response, ours (s)", "plr_latency_leon_s": "light response, Leon (s)",
         "plr_latency_ours_clock_set4_s": "light response, DLC on our clock (s)", "pupil_r_set4_set12": "DLC vs rim fit (r)",
         "set12_rejected": "rim fit rejected (fraction)", "leak_ours": "own-image brightness in pupil, ours (r)",
         "leak_ours_response_window": "same, response window (r)", "leak_leon_file": "same, Leon's file (r)",
         "leon_pupil_r_set4_leonclock": "DLC ellipse vs Leon's file (r)"}
summary.columns = [NAMES.get(a, a) + ("" if b in ("median", "size") else f" [{b}]") for a, b in summary.columns]
summary.T
""")

md(r"""
## 7. Every timing correction, as event plots

Each plot shows the raw events (as stored in `event.Event`) and what the corrections make of them, on a few seconds of
one example recording. The corrected stimulus times come from `adamacs.schemas.event_correction.compute`, the same
code that fills the proposed table `roselab_event_correction.EventCorrection` (computed here read-only, nothing stored).

| correction | applies to | plot |
|---|---|---|
| stimulus onset from the photodiode | recordings with `aux_photodiode` pulses | 7.1 |
| stimulus onset = logged + assumed 100 ms | recordings without a photodiode | 7.2 |
| export windows: images and gratings `[on+3, on+3+n)` | every recording | 7.1–7.3 |
| camera clock: `start_anchored` instead of the gate rule | recordings whose unsaved trigger count is not 121 ± 5 | 7.4 |
| FaceMap row → video frame offset (+4) | 15 segments of ROS-1912 and ROS-2356 | 7.5 |
""")

code(r"""
# DEF: event plots
import sys
sys.path.insert(0, os.path.abspath(".."))
from adamacs.schemas import event_correction as EC          # declares nothing
EC_PARAMS = EC._PARAMSETS["photodiode_v1"]
SRC_COL = {"photodiode": "#009E73", "recording_median": "#E69F00", "assumed": "#CC79A7"}

def corrected(rec):
    key = {"session_id": rec["session_id"], "scan_id": rec["scan_id"], "correction_paramset": "photodiode_v1"}
    m, stim, cams = EC.compute(key, EC_PARAMS, event=event, scan=scan, facemap=facemap)
    return m, pd.DataFrame(stim).sort_values("event_start_time").reset_index(drop=True), cams

def stimulus_eventplot(ax, rec, family, export_offset, t_from, span=4.0, title=""):
    "Rows: 2P frames, logged stimulus, photodiode pulses, corrected stimulus, export window, corrected-onset window."
    sk = {"session_id": rec["session_id"], "scan_id": rec["scan_id"]}
    m, st, _ = corrected(rec)
    st = st[st.family == family].reset_index(drop=True)
    ft = frame_times_2p(rec)
    t_log = st.event_start_time.astype(float).to_numpy()
    t_log_off = (event.Event & sk & f'event_type LIKE "{EC.FAMILIES[family]}"').fetch(
        "event_end_time", order_by="event_start_time").astype(float)
    pon, poff = (event.Event & sk & {"event_type": "aux_photodiode"}).fetch(
        "event_start_time", "event_end_time", order_by="event_start_time")
    pon, poff = pon.astype(float), poff.astype(float)
    t0 = t_log[t_from]; lo, hi = t0 - 0.3, t0 + span
    sel = (t_log >= lo - 2) & (t_log <= hi)
    fr = ft[(ft >= lo) & (ft <= hi)]
    ax.eventplot([fr - t0], lineoffsets=0, linelengths=0.6, colors="0.5", linewidths=0.4)
    for a, b in zip(t_log[sel], t_log_off[sel]):
        ax.broken_barh([(a - t0, b - a)], (0.7, 0.6), color="k")
    ps = (pon >= lo - 2) & (pon <= hi)
    for a, b in zip(pon[ps], poff[ps]):
        ax.broken_barh([(a - t0, b - a)], (1.7, 0.6), color=SRC_COL["photodiode"])
    for _, r in st[sel].iterrows():
        a, b = float(r.onset_s), float(r.offset_s) if r.offset_s is not None else np.nan
        ax.broken_barh([(a - t0, b - a)], (2.7, 0.6), color=SRC_COL[r.onset_source])
    # windows: n = off_frame - on_frame + 2 as the export
    nwin = WINDOW_FRAMES["images" if family == "natural_images" else "gratings"]   # uniform n (docs/WINDOW_RULES.md)
    for _, r in st[sel].iterrows():
        a = int(r.logged_frame) + export_offset
        if a + nwin < len(ft):
            ax.broken_barh([(ft[a] - t0, ft[a + nwin] - ft[a])], (3.7, 0.6), color="#0072B2", alpha=0.7)
        if r.onset_frame is not None and int(r.onset_frame) + nwin < len(ft):
            b = int(r.onset_frame)
            ax.broken_barh([(ft[b] - t0, ft[b + nwin] - ft[b])], (4.7, 0.6), color="#56B4E9", alpha=0.7)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_yticklabels(["2P frames", "logged stimulus", "photodiode", "corrected stimulus",
                        f"export window [on+{export_offset}, +n)", "window from corrected onset"])
    ax.set_xlim(lo - t0, hi - t0); ax.set_xlabel("s from a logged onset")
    lat = "none" if m["latency_median_s"] is None else f"{1000 * m['latency_median_s']:.0f} ms median"
    ax.set_title(f"{title}  ({m['n_photodiode']}/{m['n_events']} events with a pulse; latency {lat}; "
                 f"fallback {m['fallback_source']} {1000 * m['fallback_latency_s']:.0f} ms; n = {nwin} frames)", loc="left")
    return m, st

VAL = pd.read_csv("data/event_correction/validation.csv")
def first_rec(mouse, kind, scan_id=None):
    recs = recordings_of(mouse) if kind == "images" else grating_recordings(mouse)
    return next(r for r in recs if scan_id is None or r["scan_id"] == scan_id)
""")

md(r"""
### 7.1 Natural images with a photodiode

The photodiode pulse (green) starts ~0.1 s after the logged onset (black). The corrected stimulus takes the pulse's
times. The export window `[on+3, on+3+n)` (dark blue) and the window started at the corrected onset (light blue)
should cover nearly the same 2P frames: 3 frames ≈ 0.1 s is the measured screen delay.
""")

code(r"""
r81 = VAL[(VAL.kind == "images") & (VAL.fallback == "recording_median")].iloc[0]
fig, ax = plt.subplots(figsize=(7.2, 2.2))
stimulus_eventplot(ax, first_rec(r81.mouse, "images", r81.scan), "natural_images", RESPONSE_OFFSET, 20,
                   title=f"{r81.mouse} {r81.scan} images")
plt.tight_layout(); plt.show()
""")

md(r"""
### 7.2 Natural images without a photodiode

No pulses: the corrected stimulus is the logged one plus the assumed 100 ms (purple, marked `assumed` in the table).
""")

code(r"""
r82 = VAL[(VAL.kind == "images") & (VAL.fallback == "assumed")].iloc[0]
fig, ax = plt.subplots(figsize=(7.2, 2.2))
stimulus_eventplot(ax, first_rec(r82.mouse, "images", r82.scan), "natural_images", RESPONSE_OFFSET, 20,
                   title=f"{r82.mouse} {r82.scan} images")
plt.tight_layout(); plt.show()
""")

md(r"""
### 7.3 Gratings

Gratings, in a recording with a photodiode. The export window is `[on+3, on+3+n)` since 2026-12-05 (Leon used
`[on, on+n)`, 3 frames before the stimulus reached the screen); the photodiode pulse shows the screen delay directly.
""")

code(r"""
g83 = VAL[VAL.kind == "gratings"]
r83 = (g83[g83.fallback == "recording_median"] if (g83.fallback == "recording_median").any() else g83).iloc[0]
fig, ax = plt.subplots(figsize=(7.2, 2.2))
stimulus_eventplot(ax, first_rec(r83.mouse, "gratings", r83.scan), "gratings", GRATING_OFFSET, 5, span=8.0,
                   title=f"{r83.mouse} {r83.scan} gratings")
plt.tight_layout(); plt.show()
""")

md(r"""
### 7.4 Camera clock: start-anchored against the gate rule

Each camera frame is triggered by an `aux_cam` pulse; after the recording gate opens, about 121 pulses come before the
camera saves. The **gate rule** counts the frames back from the gate end; the **start anchor** counts 121 pulses on
from the gate opening. They agree when exactly 121 pulses are unsaved. Here they do not: the first saved frame (frame 0)
is placed on a different pulse by each rule, and every later frame moves by the same amount.
""")

code(r"""
def camera_eventplot(axs, rec, label="images"):
    sk = {"session_id": rec["session_id"], "scan_id": rec["scan_id"]}
    seg = face_segment(rec, label)
    rows = {r["sync_method"]: r for r in (facemap.FrameSync & seg).fetch(as_dict=True)}
    aux = (event.Event & sk & {"event_type": "aux_cam"}).fetch("event_start_time", order_by="event_start_time").astype(float)
    g0, g1 = [float(x[0]) for x in (event.Event & sk & {"event_type": "main_track_gate"}).fetch(
        "event_start_time", "event_end_time", order_by="event_start_time")]
    off = int((facemap.FacemapProcessing.Segment & seg).fetch1("video_frame_offset"))
    tg, ts = (np.asarray(rows[m]["frame_times"], float) for m in ("gate_rule", "start_anchored"))
    for ax, (lo, hi, title) in zip(axs, ((g0 - 0.3, g0 + 3.0, "gate opening"), (g1 - 1.0, g1 + 0.3, "gate end"))):
        a = aux[(aux >= lo) & (aux <= hi)]
        ax.eventplot([a - g0], lineoffsets=0, linelengths=0.6, colors="0.5", linewidths=0.4)
        ax.axvspan(max(lo, g0) - g0, min(hi, g1) - g0, color="0.93", zorder=0)
        for y, t, c in ((1, tg, COL["leon"]), (2, ts, COL["ours"])):
            w = (t >= lo) & (t <= hi)
            ax.eventplot([t[w] - g0], lineoffsets=y, linelengths=0.6, colors=c, linewidths=0.5)
            if w.any() and title == "gate opening":
                i = int(np.flatnonzero(w)[0]); ax.annotate(f"row {i}", (t[i] - g0, y + 0.35), fontsize=5, color=c)
        ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["aux_cam pulses", "frames, gate rule", "frames, start anchored"])
        ax.set_xlim(lo - g0, hi - g0); ax.set_title(title, loc="left"); ax.set_xlabel("s from gate opening")
    k = min(len(tg), len(ts))
    return rows["gate_rule"]["n_unsaved"], float(np.nanmedian(ts[:k] - tg[:k])), off

fig, axs = plt.subplots(1, 2, figsize=(7.2, 1.6), sharey=True)
r84 = VAL[VAL.camera_method == "start_anchored"].sort_values("camera_shift_s", key=abs, ascending=False).iloc[0]
nu, sh, _ = camera_eventplot(axs, first_rec(r84.mouse, "images", r84.scan))
fig.suptitle(f"{r84.mouse} {r84.scan}: {nu} unsaved pulses (121 expected): start anchor − gate rule = {sh:+.3f} s", x=0.01, ha="left", fontsize=7)
plt.tight_layout(); plt.show()
""")

md(r"""
### 7.5 FaceMap row offset

In 15 segments the FaceMap video was cut 4 frames after the camera video started, so FaceMap row *r* shows video frame
*r* + 4 (found by comparing motion energy with DLC face-marker speed). Each line joins a FaceMap row to the video frame,
and hence the camera time, it is given.
""")

code(r"""
def facemap_offset_plot(ax, rec, label="images", n_show=12):
    seg = face_segment(rec, label)
    row_t, video_t, info = camera_times(seg)
    t0 = video_t[0] if np.isfinite(video_t[0]) else np.nanmin(video_t)
    ax.eventplot([video_t[:n_show + info["video_frame_offset"]] - t0], lineoffsets=0, linelengths=0.5, colors="0.4", linewidths=0.6)
    ax.eventplot([row_t[:n_show] - t0], lineoffsets=1, linelengths=0.5, colors=COL["ours"], linewidths=0.6)
    for r in range(n_show):
        ax.plot([row_t[r] - t0] * 2, [0.25, 0.75], color=COL["ours"], lw=0.3, alpha=0.6)
        ax.annotate(str(r), (row_t[r] - t0, 1.3), fontsize=4.5, ha="center", color=COL["ours"])
        ax.annotate(str(r + info["video_frame_offset"]), (row_t[r] - t0, -0.55), fontsize=4.5, ha="center", color="0.4")
    for v in range(info["video_frame_offset"]):
        ax.annotate(str(v), (video_t[v] - t0, -0.55), fontsize=4.5, ha="center", color="0.7")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["video frames", "FaceMap rows"]); ax.set_ylim(-0.8, 1.6)
    ax.set_xlabel("s from the first saved video frame")
    ax.set_title(f"{rec['scan_id']}: video_frame_offset = {info['video_frame_offset']} ({info['sync_method']} clock)", loc="left")

r85 = VAL[VAL.facemap_row_offset != 0].iloc[0]
fig, ax = plt.subplots(figsize=(7.2, 1.3))
facemap_offset_plot(ax, first_rec(r85.mouse, "images", r85.scan))
plt.tight_layout(); plt.show()
""")

md(r"""
## 8. Per-recording check: what is applied, and does the table reproduce the export?

`scripts/validate_event_correction.py` computes the proposed `EventCorrection` rows for every export recording
(read-only) and compares them with notebook 23. One row per recording; checks:

- **events_match_export, logged_frame_eq_export_on**: the table has the export's trials and gives every trial the
  export's onset frame `on`. Both must be true everywhere; then the export windows can be rebuilt from the table.
- **frac_window_same / ±1 / other**: how often the window started at the corrected onset is the export window
  (images: `on+3`, gratings: `on`), one frame earlier or later, or further off.
- **camera_method_eq_export**: the camera rule recorded in `CameraClock` is the one the export uses.
""")

code(r"""
checks = ["events_match_export", "logged_frame_eq_export_on", "camera_method_eq_export"]
print(f"{len(VAL)} recordings ({(VAL.kind == 'images').sum()} images, {(VAL.kind == 'gratings').sum()} gratings)")
for c in checks:
    bad = VAL[~VAL[c].astype(bool)]
    print(f"  {c}: {len(VAL) - len(bad)} of {len(VAL)}" + ("" if bad.empty else "  FAILS: " + ", ".join(bad.mouse + " " + bad.scan)))
print("\nonset source per recording:"); print(VAL.groupby(["kind", "fallback"]).size().to_string())
print("\ncamera rule:"); print(VAL.groupby(["kind", "camera_method"]).size().to_string())
""")

code(r"""
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.0))
for ax, kind in zip(axs, ("images", "gratings")):
    d = VAL[VAL.kind == kind].reset_index(drop=True)
    bottom = np.zeros(len(d))
    for c, lab, col in (("frac_window_m1", "1 frame earlier", "#56B4E9"), ("frac_window_same", "same frames", "#009E73"),
                        ("frac_window_p1", "1 frame later", "#E69F00"), ("frac_window_other", "≥ 2 frames off", "#D55E00")):
        ax.bar(range(len(d)), d[c], bottom=bottom, color=col, width=1.0, label=lab); bottom += d[c].to_numpy()
    ax.set_xlim(-0.5, len(d) - 0.5); ax.set_ylim(0, 1); ax.set_xlabel(f"{kind} recordings (mouse order)")
    ax.set_title(f"{kind}: corrected-onset window vs export window" + (" [on+3]" if kind == "images" else " [on]"), loc="left")
axs[0].set_ylabel("fraction of trials"); axs[1].legend(fontsize=5, loc="lower right")
plt.tight_layout(); plt.show()
""")

code(r"""
cols = ["mouse", "kind", "scan", "date", "n_events", "fallback", "n_photodiode", "latency_median_ms", "latency_p5_ms",
        "latency_p95_ms", "frac_window_same", "camera_method", "n_unsaved", "camera_shift_s", "facemap_row_offset"] + checks
VAL[cols]
""")

md(r"""
## 9. Summary and verdict

### 9.1 Every timing metric, every recording

One dot per recording, grouped by mouse. Green bands mark the values expected if the timing is right.

- **a** How far Leon's camera times are from ours. 0 in 113 recordings; the 4 exceptions are where the camera did not
  skip exactly 121 pulses, so his gate rule is wrong there.
- **b, c** Pupil light response: when the pupil constricts most after a bright image (b) and how strong the
  constriction is (c, more negative = clearer). A wrong clock shifts the time (b) and blurs the response (c).
- **d** Lag of the neurons after face motion (recordings where they correlate, r ≥ 0.05). Near 0 on a right clock.
  The same with CASCADE 25 ms and dF/F0 on our clock: CASCADE should come 2–3 frames (67–100 ms) earlier than OASIS
  (its measured lead), dF/F0 later. This checks the trace-specific windows of the export; it does not set them.
- **e** Which camera clock reproduces Leon's face-motion values: his gate rule gives r = 1 except where we shift the
  FaceMap rows by 4 frames, or where his gate rule is wrong.
- **f** Which running filter reproduces Leon's running: the mean of the *next* 2.5 s gives r = 1.
- **g** The trial shift that best matches our values to Leon's: running +1 everywhere (his look-ahead filter), face
  motion and pupil 0 except where his camera clock is wrong.
- **h** Pupil size. The DLC-marker ellipse against the rim fit, per frame (light blue: recordings where the DLC ellipse
  has outlier frames, spread > 3 × its robust spread, which wreck the correlation); and the DLC ellipse against Leon's
  file, per trial (low where his file comes from another fit).
- **i** Screen delay of the stimulus, from the photodiode, against the export's +3 frames.
""")

code(r"""
# DEF: summary figure of every timing metric
def _strip(ax, df, series, band=None, ylabel="", title="", hline=None, ylim=None):
    "One column of dots per mouse; series = [(column, label, colour)], offset side by side."
    mice = list(dict.fromkeys(df.mouse)); k = len(series)
    if band is not None:
        ax.axhspan(*band, color="#009E73", alpha=0.10, lw=0, label="expected if timing is right")
    for j, (col, lab, c) in enumerate(series):
        if col not in df:
            continue
        for i, m in enumerate(mice):
            v = df.loc[df.mouse == m, col].dropna()
            ax.plot(np.full(len(v), i + (j - (k - 1) / 2) * 0.8 / k), v, "o", ms=1.8, color=c, alpha=0.8,
                    label=lab if i == 0 else None)
    if hline is not None:
        ax.axhline(hline, color="k", lw=0.4)
    ax.set_xticks(range(len(mice))); ax.set_xticklabels([m.replace("ROS-", "") for m in mice], rotation=90)
    ax.set_ylabel(ylabel); ax.set_title(title, loc="left")
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=5, loc="best")

def summary_figure(COH, VAL=None):
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 7.6))
    a = axs.ravel()
    COH = COH.assign(leon_minus_ours=-COH.offset_ours_minus_leon_s, original_minus_ours=-COH.offset_ours_minus_original_s,
                     nm_ours=COH.neural_motion_lag_ours_s.where(COH.neural_motion_r_ours >= 0.05),
                     nm_leon=COH.neural_motion_lag_leon_s.where(COH.neural_motion_r_leon >= 0.05),
                     **{f"nm_{k}": COH[f"neural_motion_lag_{k}_s"].where(COH[f"neural_motion_r_{k}"] >= 0.05)
                        for k in ("cascade25", "dff0") if f"neural_motion_lag_{k}_s" in COH})
    if "set4_tail" in COH:
        COH = COH.assign(r_clean=COH.pupil_r_set4_set12.where(COH.set4_tail <= 3),
                         r_outl=COH.pupil_r_set4_set12.where(COH.set4_tail > 3))
    _strip(a[0], COH, [("leon_minus_ours", "Leon's camera clock (gate rule)", COL["leon"])],
           ylabel="Leon's camera time − ours (s)", title="a  camera clock: Leon's against ours", hline=0, ylim=(-0.9, 0.5))
    lo, hi = COH.original_minus_ours.min(), COH.original_minus_ours.max()
    a[0].text(0.02, 0.04, f"Leon's original clock (first n pulses):\n{-hi:.1f}–{-lo:.1f} s early in every recording",
              transform=a[0].transAxes, fontsize=5.5, color=COL["orig"])
    _strip(a[1], COH, [("plr_latency_ours_s", "ours", COL["ours"]), ("plr_latency_leon_s", "Leon", COL["leon"]),
                  ("plr_latency_original_set4_s", "Leon's original clock", COL["orig"])],
           band=(0.3, 1.2), ylabel="time of strongest constriction (s)", title="b  pupil light response: when", hline=0)
    _strip(a[2], COH, [("plr_r_ours", "ours", COL["ours"]), ("plr_r_leon", "Leon", COL["leon"]),
                  ("plr_r_original_set4", "Leon's original clock", COL["orig"])],
           band=(-1, -0.05), ylabel="r (luminance, pupil change)", title="c  pupil light response: how clear", hline=0,
           ylim=(-0.5, 0.15))
    _strip(a[3], COH, [("nm_ours", "OASIS, our clock", COL["ours"]), ("nm_leon", "OASIS, Leon's clock", COL["leon"]),
                       ("nm_cascade25", "CASCADE 25 ms", "#009E73"), ("nm_dff0", "dF/F0", "#CC79A7")],
           band=(-0.1, 0.3), ylabel="lag of neurons after face motion (s)", title="d  neurons vs face motion (r ≥ 0.05)", hline=0,
           ylim=(-1, 1.5))
    _strip(a[4], COH, [("leon_energy_r_leon", "gate rule (no FaceMap offset)", COL["leon"]),
                  ("leon_energy_r_ours", "our clock", COL["ours"]),
                  ("leon_energy_r_aux_cam_first_n", "original first n", COL["orig"])],
           ylabel="r with Leon's face motion", title="e  which clock made Leon's face motion", ylim=(-0.1, 1.05))
    _strip(a[5], COH, [("leon_running_r_ahead", "next 2.5 s", COL["ahead"]), ("leon_running_r_centred", "centred 2.5 s", COL["centred"]),
                  ("leon_running_r_behind", "past 2.5 s", "#999999")],
           ylabel="r with Leon's running", title="f  which filter made Leon's running", ylim=(0.3, 1.05))
    ax = a[6]
    shifts = np.arange(-2, 3)
    for j, (col, lab, c) in enumerate((("shift_best_running", "running", COL["raw"]), ("shift_best_energy", "face motion", COL["ours"]),
                                       ("shift_best_pupil", "pupil size", COL["set12"]))):
        if col in COH:
            v = COH[col].dropna().astype(int)
            ax.bar(shifts + (j - 1) * 0.27, [(v == s).sum() for s in shifts], width=0.27, color=c, alpha=0.6 if j == 2 else 1, label=lab)
    ax.set_xticks(shifts); ax.set_xlabel("trials (Leon's i matches our i + this)"); ax.set_ylabel("recordings")
    ax.set_title("g  trial shift of Leon's values vs ours", loc="left"); ax.legend(fontsize=5)
    _strip(a[7], COH, [("r_clean", "DLC ellipse vs rim fit, per frame", COL["set12"]),
                  ("r_outl", "same, DLC ellipse with outlier frames", "#56B4E9"),
                  ("leon_pupil_r_set4_leonclock", "DLC ellipse vs Leon's file, per trial", COL["set4"])],
           ylabel="r", title="h  pupil size: the two fits and Leon's file", ylim=(-0.05, 1.05))
    ax = a[8]
    if VAL is not None and VAL.latency_median_ms.notna().any():
        d = VAL.dropna(subset=["latency_median_ms"]).reset_index(drop=True)
        ax.errorbar(range(len(d)), d.latency_median_ms, yerr=[d.latency_median_ms - d.latency_p5_ms, d.latency_p95_ms - d.latency_median_ms],
                    fmt="o", ms=1.8, lw=0.4, color="#009E73", label="photodiode delay (median, 5–95 %)")
        ax.axhline(3 * 1000 / 29.97, color="k", lw=0.5, ls="--", label="3 2P frames (export offset)")
        ax.set_xlabel(f"{len(d)} recordings with a photodiode (natural images, gratings; {d.mouse.nunique()} mice)")
        ax.set_ylabel("screen after logged onset (ms)"); ax.legend(fontsize=5); ax.set_ylim(0, 200)
    ax.set_title("i  stimulus: logged onset vs screen", loc="left")
    plt.tight_layout(); plt.show()

summary_figure(COH, VAL)
""")

md(r"""
### 9.2 Verdict
""")

code(r"""
from IPython.display import Markdown, display

def _names(df, col, n=4):
    "Short list of failing recordings: 'ROS-1881 scan9FPZHKKB (+0.19)', at most n, then '+ k more'."
    items = [f"{m} {s} ({v:+.2f})" for m, s, v in zip(df.mouse, df.scan, df[col])]
    return ", ".join(items[:n]) + (f", + {len(items) - n} more" if len(items) > n else "")

def verdict_tables(COH):
    p = COH.dropna(subset=["plr_latency_ours_s"])
    def plr_ok(lat, r):
        return p[lat].between(0.3, 1.2) & (p[r] <= -0.05)
    rows = []
    for lab, lat, r in (("ours", "plr_latency_ours_s", "plr_r_ours"), ("Leon", "plr_latency_leon_s", "plr_r_leon"),
                        ("Leon's original clock", "plr_latency_original_set4_s", "plr_r_original_set4")):
        ok = plr_ok(lat, r)
        rows.append((lab, f"{int(ok.sum())} / {len(p)}", f"{p[lat].median():.2f} s, r = {p[r].median():.2f}",
                     "–" if ok.all() else _names(p[~ok], lat)))
    t1 = pd.DataFrame(rows, columns=["timing", "recordings sound", "median latency, depth", "not sound (latency s)"])

    rows = []
    for lab, clock in (("ours", "ours"), ("Leon", "leon")):
        lag, r = COH[f"neural_motion_lag_{clock}_s"], COH[f"neural_motion_r_{clock}"]
        inf = r >= 0.05; med = COH[inf].groupby("mouse")[f"neural_motion_lag_{clock}_s"].transform("median")
        ok = lag[inf].between(-0.1, 0.3) & ((lag[inf] - med).abs() <= 0.15)
        rows.append((lab, f"{int(ok.sum())} / {int(inf.sum())}", f"{lag[inf].median():+.2f} s",
                     "–" if ok.all() else _names(COH[inf][~ok], f"neural_motion_lag_{clock}_s")))
    t2 = pd.DataFrame(rows, columns=["timing", "recordings sound", "median lag", "not sound (lag s)"])
    rows = []
    for lab, k in (("OASIS", "ours"), ("CASCADE 25 ms", "cascade25"), ("dF/F0", "dff0")):
        c = f"neural_motion_lag_{k}_s"
        if c in COH:
            inf = COH[f"neural_motion_r_{k}"] >= 0.05
            d_ = (COH[c] - COH["neural_motion_lag_ours_s"])[inf & (COH.neural_motion_r_ours >= 0.05)]
            rows.append((lab, int(inf.sum()), f"{COH[c][inf].median():+.3f} s", f"{d_.median() * 1000:+.0f} ms ({d_.median() * 29.97:+.1f} frames)"))
    t2b = pd.DataFrame(rows, columns=["trace", "recordings (r ≥ 0.05)", "median lag after face motion", "minus OASIS"])

    e = COH.leon_energy_r_leon; off = COH.video_frame_offset != 0
    run = {m: COH[f"leon_running_r_{m}"].median() for m in ("ahead", "centred", "behind")}
    sh = {c: COH[f"shift_best_{c}"].dropna().astype(int) for c in ("running", "energy", "pupil") if f"shift_best_{c}" in COH}
    pc = COH.dropna(subset=["leon_pupil_r_set4_leonclock"])
    t3 = pd.DataFrame([
        ("face motion: Leon's camera clock", f"r = 1.000 in {int((e > 0.999).sum())} of {len(COH)}",
         f"r ≈ 0.99 in the {int(off.sum())} recordings with the 4-frame FaceMap offset (he did not shift the rows); "
         f"lower where his gate rule is wrong: {_names(COH[(e < 0.95)], 'leon_energy_r_leon')}"),
        ("running: Leon's filter", f"mean of the next 2.5 s: median r = {run['ahead']:.3f}",
         f"centred {run['centred']:.2f}, past {run['behind']:.2f}: his running is the average of the 2.5 s after each sample"),
        ("trial index: running", f"best at +1 in {int((sh['running'] == 1).sum())} of {len(sh['running'])}",
         "his trial i holds running of our trial i + 1 (the look-ahead filter), not an index error"),
        ("trial index: face motion, pupil", f"best at 0 in {int((sh['energy'] == 0).sum())} of {len(sh['energy'])} and "
         f"{int((sh['pupil'] == 0).sum())} of {len(sh['pupil'])}" if "pupil" in sh else "",
         "the exceptions are the recordings where his camera clock is wrong by 0.6–0.7 s (most of a trial)"),
        ("pupil: DLC-marker ellipse as his source", f"r ≥ 0.95 in {int((pc.leon_pupil_r_set4_leonclock >= 0.95).sum())} of {len(pc)}",
         "his newer files (ROS-2209, 2210, 2328, 2356) come from a different fit; there the curves labelled Leon use the DLC "
         "ellipse only as a stand-in"),
    ], columns=["what was checked", "result", "meaning"])
    return t1, t2, t2b, t3

def show_verdict(COH):
    t1, t2, t2b, t3 = verdict_tables(COH)
    display(Markdown("**Test 1. Pupil light response** (camera clock against the stimulus clock). Sound = the pupil "
                     "constricts 0.3–1.2 s after bright images (trough r ≤ −0.05)."))
    display(Markdown(t1.to_markdown(index=False)))
    display(Markdown("**Test 2. Neurons against face motion** (camera clock against the 2P clock), recordings with "
                     "r ≥ 0.05. Sound = lag −0.1 to +0.3 s and within 0.15 s of the mouse's median. *Uses the neurons: "
                     "a consistency check, not a basis for any timing choice.*"))
    display(Markdown(t2.to_markdown(index=False)))
    display(Markdown("**Test 2 by trace type** (our clock). Expected: CASCADE 2–3 frames before OASIS (its lead measured by "
                     "trace cross-correlation, which sets its export window), dF/F0 after. *Uses the neurons: consistency check.*"))
    display(Markdown(t2b.to_markdown(index=False)))
    display(Markdown("**Test 3. What Leon's files contain** (which clock, filter and fit reproduce his numbers)."))
    display(Markdown(t3.to_markdown(index=False)))

show_verdict(COH)
""")

md(r"""
### 9.3 Conclusions

**What was wrong in Leon's timing**

1. **His original camera clock** (frame *i* = pulse *i*) put every face, pupil and gaze value 2.9–6.0 s too early. It
   fails the pupil light response in all 31 recordings tested (panel b). His export already uses the gate rule.
2. **His gate rule** is wrong by 0.13–0.72 s in the 4 recordings where the camera did not skip exactly 121 pulses
   (ROS-1881 scan9FPZHKKB +0.72 s and scan9FQ1UYJD +0.57 s, ROS-1912 scan9FQACAG8 −0.32 s, ROS-2356 scan9G2HLHF1
   −0.13 s; Leon's minus ours = −0.72, −0.57, +0.32, +0.13 s). There his face, pupil and gaze values are shifted by that
   much; in ROS-1881 the shift is most of a trial.
3. **FaceMap rows** were 4 frames (66 ms) early in 15 recordings of ROS-1912 and ROS-2356.
4. **His running** is the average of the next 2.5 s, so his trial *i* describes our trial *i* + 1.
5. **His pupil size** comes from the DLC-marker ellipse, which has outlier frames in several recordings and is almost
   absent in ROS-1881 session 1; his newer files (ROS-2209, 2210, 2328, 2356) match neither fit closely.
6. **His behaviour window** `[on, on+n)` is 3 frames earlier than the neurons' window.

**Which timing the export uses**

| signal | timing in the export |
|---|---|
| 2P frames | `bench2p_frames` events, no correction (the reference clock) |
| image onset | the logged onset, mapped to the nearest 2P frame `on`; windows `[on+3, on+3+n)` for responses and behaviour (+3 frames = the 90–110 ms screen delay) |
| grating onset | the logged onset, window `[on+3, on+3+n)` (screen delay, photodiode; Leon: no +3) |
| response traces | OASIS and dF/F0 `[on+3, on+3+n)`; CASCADE 25 ms `[on+1, on+1+n)` (GCaMP8s) or `[on, on+n)` (GCaMP6s): the same physical period, shifted by CASCADE's measured lead over OASIS |
| camera (face motion, pupil, gaze) | stored frame events where they match exactly, otherwise the start anchor if the camera did not skip 121 ± 5 pulses, otherwise the gate rule |
| FaceMap rows | shifted by +4 video frames in the 15 recordings where the FaceMap video was cut late |
| running | unfiltered wheel speed (cm/s), averaged over the trial window |
| pupil size | rim fit, implausible frames interpolated |

**Evidence behind each choice (none of it from neural activity or models)**

| choice | evidence |
|---|---|
| camera rule (start anchor where the skipped count is not 121) | pulse counts in the recording gate; body-camera paw speed against the treadmill (lag −0.03 to +0.04 s); pupil light response sound in all recordings tested (test 1) |
| FaceMap +4 rows | FaceMap motion energy against DLC face-marker speed, both from the same video |
| +3 frames for natural images and gratings | photodiode: screen 80–120 ms after the logged onset (panel i; gratings from the raw aux trace) |
| CASCADE window 2 / 3 frames before OASIS | cross-correlation of the CASCADE and OASIS traces of the same neurons, whole recordings (GCaMP8s 2, GCaMP6s 3 frames in all 22 recordings); no stimulus or response used |
| unfiltered running | Leon's look-ahead filter shifts running by 1.25 s (filter lag against the raw wheel speed) |
| rim fit for pupil size | outlier frames and missing frames of the DLC-marker ellipse (panel h) |

**Consistency (uses the neurons, not used for any choice):** neurons follow face motion at a lag near 0 in all but two
recordings of ROS-1907 (+0.39 s on both clocks alike, so not a camera-clock difference).

**Gratings.** The photodiode trace is in the raw aux `.h5` for gratings too (`responsiveness.ScreenTiming`; 69 grating
scans of 6 mice). Gratings appear 80–120 ms after the logged onset, like the natural images, and use the same display
pipeline, so since 2026-12-05 the grating windows are `[on+3, on+3+n)` as well (Leon: `[on, on+n)`).
""")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1], len(C), "cells")
