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

**Question.** Is every behaviour channel in the drift export placed at the right time?

Leon's export (`inception_loops_input`) and the corrected export of notebook 23 put each channel on the 2P clock (the
frame times of the two-photon microscope) in different ways. For each of the 11 mice, this notebook shows both
versions side by side. It measures their timing with tests that depend on neither export.

**Terms.**
- **Camera clock**: the time of each camera frame. The camera sends one trigger (`aux_cam`) per frame.
- **Gate**: the recording gate, the period in which the recording runs.
- **DLC** (DeepLabCut): a tool that tracks marked points in video.
- **FaceMap**: software that turns face video into motion signals; one value per FaceMap row.
- **Set 3 / 4 / 12**: parameter sets of the glint and pupil tables.
- **Box**: a moving average over 2.5 s.
- **DAQ**: the data-acquisition system that records the treadmill.
- In this notebook "ours" and "our clock" label the corrected export.

| channel | Leon's export | corrected export (notebook 23) |
|---|---|---|
| camera clock (face, eye) | `gate_rule`: the last *n* `aux_cam` triggers in the recording gate | `FrameSync` rule: stored per-frame events (`camera_frames`) where exact, else `start_anchored` or `gate_rule` by the trigger count |
| face motion (FaceMap) | the same FaceMap rows, on his clock | the same rows, on our clock; 4-frame row shift corrected in 15 segments |
| pupil size | ellipse through the 8 DLC pupil markers (`PupilEllipseFitting` set **4**) | rim fit (set **12**) with its outlier rejection; rejected frames interpolated |
| gaze | DLC ellipse centre − DLC `IR` glint | rim-fit centre − `CorrectedGlint` set 3 |
| running speed | 2.5-s box placed **ahead** of each sample (value at *t* = mean of the next 2.5 s), deg/s | unfiltered wheel speed, cm/s (no box) |
| trial window of behaviour | `[on, on+n)` | `[on+3, on+3+n)`: the neurons' response window, so behaviour and responses cover the same frames |

**Tests of timing.** Each test is independent of both exports.

1. **Pupil light response (PLR): camera clock against the stimulus clock.**
   - Brighter images constrict the pupil.
   - Over trials, correlate the image's mean luminance with the change of pupil size from onset to *τ* s after it.
   - On a sound clock the curve has a trough (negative r) a few hundred ms after onset. A trough at or before 0, or
     none at all, marks a wrong clock.
   - This is the decisive test: it is sharp and has a known physiological latency.
2. **Population against face motion: camera clock against the 2P clock.**
   - Mean deconvolved activity (estimated spiking) of all somata against face motion energy, as a function of lag.
   - Both follow the animal's state, so on a sound camera clock the peak sits near 0 (deconvolution adds ~0.1–0.2 s).
     A clock error *s* moves it by *s*.
   - Informative only where the correlation is real (|r| ≥ 0.05).
3. **The delivered numbers: trial shift and window content.**
   - Trial shift: our trial values against Leon's file, shifted by −2 … +2 trials. An index shift (such as the
     one-trial running shift suspected in Leon's new-cohort trees) shows up as a best match away from 0.
   - Window content: images come every 0.91 s, and the pupil starts to constrict ~0.3 s after an onset. So any trial
     window holds a little of the trial's **own** light response.
   - `leak_*` is the correlation of the trial's image luminance with its own pupil value: stimulus information inside
     a behaviour input. It grows if the window is moved later, as the export does (response window `[on+3, on+3+n)`,
     decided 2026-12-01 so that behaviour and responses cover the same frames). `leak_ours_response_window` measures
     it for the export's window.
4. **Reproducing Leon's numbers.** Find which clock and which running filter reproduce the values in his files. This
   identifies what his export did, rather than assuming it. It also checks the stand-in used for his pupil (set 4).
5. **Running filters and windows** (descriptive):
   - lag of each smoothed running trace against the raw speed;
   - the population against the treadmill. Both are on the DAQ, so no clock is tested. It shows the physiology; in
     some mice the population is anticorrelated with running;
   - face motion against the treadmill. Its peak is broad and asymmetric and moves with the smoothing, so it is no
     clock test;
   - the trial-window sweep.

**Leon's pupil.** His trial values came from an ellipse through the DLC pupil markers; set 4 is that fit in the
database.
- `leon_pupil_r_set4_leonclock` is set 4 in his window, against his file.
- Where it is below ~0.95, his file was made from a different fit. The curves labelled "Leon" then use set 4 only as
  a stand-in. Test 3 uses his file directly.

**Sign convention.** A positive lag always means "the second signal later".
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

This section loads the four signals that the tests compare and defines the lag function.

* **Treadmill**: `wheel_pos` at 2 kHz, read on a 100-Hz copy, differentiated: raw speed in cm/s on the DAQ clock.
  The export uses this raw speed as it is. For comparison, two smoothed versions are built with a 2.5-s box:
  centred (the October 2026 release) and ahead (Leon's).
* **Face motion energy**: `FacialSignal.Trace.motion_energy`, one value per FaceMap row, timed by each `FrameSync`
  method.
* **Pupil**: per video frame, `long_axis` of set 4 (Leon) and of set 12 (ours, accepted frames only).
* **Population activity**: the mean over all soma (cell-body) ROIs of `imaging.Activity.Trace`
  (`suite2p_deconvolution`), on the 2P frame clock.

`lag_curve` puts both signals on a common 20-Hz grid and returns r(*L*) = corr(a(*t*), b(*t* + *L*)).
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
## 2. Pupil light response and image luminance

This section computes each image's luminance and the pupil light response curve used by test 1.

- The luminance of an image is the mean of its pixels (the shown, warped file). Values are cached per image id.
- For a pupil trace *s* on a clock, `plr_curve` returns, for each *τ*, the correlation over trials of luminance with
  *s*(onset + *τ*) − *s*(onset).
- Brighter → smaller pupil, so the trough (most negative r) gives the latency of the constriction.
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

This section defines `timing_of`, which runs every test on one recording and keeps the curves for the figures.

- With `with_pupil=False` it skips the per-frame ellipses (the slow part: about 2 minutes per pupil set).

**Leon's values.** From his files (`inception_loops_input`), per trial: running (col 0), pupil size (col 1), face
motion energy (col 23) and gaze. They are compared with the values each candidate rule gives in his window
`[on, on+n)`. This finds the clock that reproduces his face motion, and the running filter that reproduces his running.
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
    n = int(tr.off_frame[0] - tr.on_frame[0] + 2); on = tr.on_frame.to_numpy(); t_on = tr.t_on.to_numpy()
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
            R[f"leon_energy_r_{name}"] = float(np.corrcoef(L["energy"], _trial_mean(ck[name]["row_t"], me, ft, on, 0, n))[0, 1])
        for mode in ("ahead", "centred", "behind"):
            x = np.interp(ft, tw, box(tw, vw, mode) / WHEEL_CM_PER_DEG)[window_index(on, 0, n)].mean(1)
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
            R["leon_pupil_r_set4_leonclock"] = float(np.corrcoef(L["pupil"], _trial_mean(ck["leon"]["video_t"], s4, ft, on, 0, n))[0, 1])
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
    keep = dict(ft=ft, tr=tr, n=n, tw=tw, vw=vw, me=me, ck=ck, pop=pop, P=P, L=L, cur=cur)
    return R, curves, keep
""")

md(r"""
## 4. Per animal

This section runs the tests animal by animal and draws one example figure per animal.

- **Timing tests**: on **all** natural-image recordings of the animal (placement, neural lags, Leon's numbers).
- **Pupil tests**: on `N_PUPIL_RECS` of them (the first, and the one with the largest clock change), plus every
  recording whose camera-vs-2P lag is more than 0.15 s off the animal's median.
- **Example figure**: one recording, the one with the largest difference between our clock and Leon's.

Panels of the example figure:

* **a** 60 s with a running bout: raw running speed = the export (black), the October release's centred 2.5-s box
  (green, for comparison), Leon's box ahead (red, dashed); face motion energy on our clock and on Leon's; pupil long axis, set 4 (red) and set 12 (blue; gaps =
  rejected frames).
* **b** 4 s zoom on image onsets: Leon's behaviour window `[on, on+n)` (red) and the export's behaviour window, which
  is the neural response window `[on+3, on+3+n)` (blue).
* **c** Placement test, every recording of the animal (thin) and the example (thick): our clock, Leon's
  `gate_rule`, and the original first-*n* rule.
* **d** Neural population against running (DAQ) and against face motion on each clock.
* **e** Pupil light response: ours (our clock, set 12) and Leon's (`gate_rule`, set 4). The dotted line (our clock,
  set 4) separates the effect of the fit from that of the clock.
* **f** Trial-window sweep: correlation of the trial's behaviour with the population response as the window start
  moves. The behaviour window start (both exports) and the response window start are marked.
* **g** One video frame with both pupil fits: set 4 (red, dashed) and set 12 (blue).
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
    ax.set_title(f"g  frame {i}: set 4 (dashed) {e4[i]['long_axis']:.0f} px, set 12 {e12[i]['long_axis']:.0f} px", loc="left")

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
        a2.plot(vl[sl_] - t_mid, K["P"][4]["long_axis"][sl_], color=COL["set4"], lw=0.5, label="set 4, Leon's clock")
        a2.plot(vt[s] - t_mid, K["P"][PUPIL_SET]["long_axis"][s], color=COL["set12"], lw=0.5, label="set 12, our clock")
        a2.legend(loc="lower right", bbox_to_anchor=(1, 0.98), ncol=2, fontsize=5.5)
    a2.set_ylabel("pupil long\naxis (px)"); a2.set_xlabel("time from the bout (s)")
    for a in (a0, a1): plt.setp(a.get_xticklabels(), visible=False)
    # b: window zoom
    ax = fig.add_subplot(gs[1, 0]); ft, tr, n = K["ft"], K["tr"], K["n"]
    i0 = int(np.clip(np.searchsorted(tr.t_on.to_numpy(), t_mid), 0, len(tr) - 5)); onf = tr.on_frame.to_numpy()[i0:i0 + 4]; t0 = ft[onf[0]]
    for j, f0 in enumerate(onf):
        ax.axvline(ft[f0] - t0, color="k", lw=0.5)
        ax.add_patch(plt.Rectangle((ft[f0 + BEHAVIOR_OFFSET] - t0, 0.55), ft[f0 + BEHAVIOR_OFFSET + n] - ft[f0 + BEHAVIOR_OFFSET], 0.35, color=COL["ours"], alpha=0.5, lw=0))
        ax.add_patch(plt.Rectangle((ft[f0] - t0, 0.1), ft[f0 + n] - ft[f0], 0.35, color=COL["leon"], alpha=0.5, lw=0))
    ax.set_xlim(-0.1, ft[onf[-1] + n + 4] - t0); ax.set_ylim(0, 1); ax.set_yticks([0.27, 0.72]); ax.set_yticklabels(["Leon's\nbehaviour", "export:\nbehaviour =\nresponse"])
    ax.set_xlabel("s from an onset (black lines)"); ax.set_title("b  behaviour windows", loc="left")
    # c: placement
    ax = fig.add_subplot(gs[1, 1])
    for name, c in (("ours", COL["ours"]), ("leon", COL["leon"]), (ORIGINAL_CLOCK, COL["orig"])):
        for cvx in curves_all:
            ax.plot(LAGS, cvx[f"place_{name}"], color=c, lw=0.3, alpha=0.5)
        ax.plot(LAGS, cv[f"place_{name}"], color=c, lw=1.2, label={"ours": "ours", "leon": "Leon (gate rule)", ORIGINAL_CLOCK: "original first n"}[name])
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
        ax.plot(TAUS, cv["plr_ours"], color=COL["ours"], label="ours (set 12, our clock)")
        ax.plot(TAUS, cv["plr_leon"], color=COL["leon"], label="Leon (set 4, gate rule)")
        ax.plot(TAUS, cv["plr_ours_clock_set4"], color=COL["set4"], ls=":", label="set 4, our clock")
        ax.plot(TAUS, cv[f"plr_original_set4"], color=COL["orig"], lw=0.6, label="set 4, original first n")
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
                f"set 12 rejected: {', '.join(f'{100 * v:.1f}%' for v in d.set12_rejected)}"]
    ax.text(0, 1, "\n".join(txt), va="top", fontsize=6, family="monospace", transform=ax.transAxes)
    plt.show()
""")

md(r"""
## 5. Run

This section runs everything. For each animal, in order:
1. all recordings without the pupil tests;
2. the pupil tests on the chosen recordings;
3. the example figure;
4. the animal's table.

The cohort table follows in section 6. With all 11 mice this takes several hours on TATCHU3.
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

This section lists one row per recording, then the summary per animal. The table below says what sound timing looks
like in each test.

| test | sound | what a wrong clock does |
|---|---|---|
| PLR trough (camera vs stimulus clock) | at 0.3–1.2 s with r ≤ −0.05 | none, or at the wrong latency |
| population vs face motion (camera vs 2P clock), where \|r\| ≥ 0.05 | lag within −0.1 to +0.3 s, and within ±0.15 s of the animal's median | moves by the clock error (2–6 s for the original first-*n* rule) |
| trial shift of the delivered values against Leon's file | best match at shift 0 | a one-trial shift shows up as a best match at ±1 |
| Leon's face motion reproduced | r = 1 under the clock his export used | identifies his clock |
| Leon's running reproduced | r = 1 under the filter his export used | identifies his filter |
| running filter lag vs raw | centred ≈ 0; ahead ≈ −1.25 s: it averages the next 2.5 s, so its value at a time describes running about 1.25 s later (the "1.35 trials late" of the review) | — |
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
summary = COH.groupby("mouse").agg(agg).round(3); summary
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
mice = list(dict.fromkeys(COH.mouse)); x = np.arange(len(mice))
for j, (col, c, lab) in enumerate((("place_lag_ours_s", COL["ours"], "ours"), ("place_lag_leon_s", COL["leon"], "Leon (gate rule)"))):
    for i, m in enumerate(mice):
        v = COH[COH.mouse == m][col]; ax[0].plot(np.full(len(v), i + (j - 0.5) * 0.25), v, "o", ms=2, color=c, label=lab if i == 0 else None)
ax[0].axhline(0, color="k", lw=0.4); ax[0].set_xticks(x); ax[0].set_xticklabels(mice, rotation=90); ax[0].set_ylabel("placement lag (s)"); ax[0].legend()
ax[0].set_title("face motion vs treadmill, every recording", loc="left")
for j, (col, c, lab) in enumerate((("neural_running_lag_s", COL["raw"], "treadmill"), ("neural_motion_lag_ours_s", COL["ours"], "motion, ours"),
                                   ("neural_motion_lag_leon_s", COL["leon"], "motion, Leon"))):
    for i, m in enumerate(mice):
        v = COH[COH.mouse == m][col]; ax[1].plot(np.full(len(v), i + (j - 1) * 0.22), v, "o", ms=2, color=c, label=lab if i == 0 else None)
ax[1].axhline(0, color="k", lw=0.4); ax[1].set_xticks(x); ax[1].set_xticklabels(mice, rotation=90); ax[1].set_ylabel("lag of population (s)"); ax[1].legend()
ax[1].set_title("population vs behaviour", loc="left")
if "plr_latency_ours_s" in COH:
    d = COH.dropna(subset=["plr_latency_ours_s"])
    for i, m in enumerate(mice):
        dm = d[d.mouse == m]
        ax[2].plot(np.full(len(dm), i - 0.12), dm.plr_latency_ours_s, "o", ms=2.5, color=COL["ours"], label="ours" if i == 0 else None)
        ax[2].plot(np.full(len(dm), i + 0.12), dm.plr_latency_leon_s, "o", ms=2.5, color=COL["leon"], label="Leon" if i == 0 else None)
    ax[2].axhline(0, color="k", lw=0.4); ax[2].set_xticks(x); ax[2].set_xticklabels(mice, rotation=90); ax[2].set_ylabel("PLR trough latency (s)"); ax[2].legend()
    ax[2].set_title("pupil light response", loc="left")
plt.tight_layout(); plt.show()
""")

md(r"""
## 7. Verdict

This section prints the verdict per test, computed from the numbers above. A criterion that fails names the
recordings.
""")

code(r"""
def verdict(COH):
    out = []
    def listing(df, col):
        return ", ".join(f"{m} {sc} ({v:+.2f})" for m, sc, v in zip(df.mouse, df.scan, df[col]))
    p = COH.dropna(subset=["plr_latency_ours_s"])
    for lab, lat, r in (("ours (set 12, our clock)", "plr_latency_ours_s", "plr_r_ours"), ("Leon (set 4, gate rule)", "plr_latency_leon_s", "plr_r_leon"),
                        ("set 4, original first-n clock", "plr_latency_original_set4_s", "plr_r_original_set4")):
        ok = p[lat].between(0.3, 1.2) & (p[r] <= -0.05)
        out.append(f"PLR, {lab}: {int(ok.sum())} of {len(p)} sound; latency median {p[lat].median():.2f} s, depth median r = {p[r].median():.2f}"
                   + ("" if ok.all() else "; not sound: " + listing(p[~ok], lat)))
    for clock in ("ours", "leon"):
        lag, r = COH[f"neural_motion_lag_{clock}_s"], COH[f"neural_motion_r_{clock}"]
        inf = r >= 0.05; med = COH[inf].groupby("mouse")[f"neural_motion_lag_{clock}_s"].transform("median")
        ok = lag[inf].between(-0.1, 0.3) & ((lag[inf] - med).abs() <= 0.15)
        bad = COH[inf][~ok]
        out.append(f"population vs face motion, {clock} clock: {int(ok.sum())} of {int(inf.sum())} informative recordings sound "
                   f"({int((~inf).sum())} uninformative: r < 0.05, or anticorrelated); median lag {lag[inf].median():+.2f} s"
                   + ("" if bad.empty else "; not sound: " + listing(bad, f"neural_motion_lag_{clock}_s")))
    for lab in ("running", "energy", "pupil"):
        c = f"shift_best_{lab}"
        if c in COH:
            q = COH.dropna(subset=[c])
            out.append(f"trial shift of our delivered {lab} against Leon's file: best at 0 in {int((q[c] == 0).sum())} of {len(q)}"
                       + ("" if (q[c] == 0).all() else "; elsewhere: " + listing(q[q[c] != 0], c)))
    if "leak_ours" in COH:
        q = COH.dropna(subset=["leak_ours"])
        out.append(f"luminance of the trial's own image in its pupil value (r, median): ours {q.leak_ours.median():+.3f}, "
                   f"same pupil moved to the response window [on+3, on+3+n) {q.leak_ours_response_window.median():+.3f}, "
                   f"Leon's file {q.leak_leon_file.median():+.3f}")
    out.append(f"Leon's face motion reproduced by his gate rule: r = 1.000 in {int((COH.leon_energy_r_leon > 0.999).sum())} of {len(COH)} "
               f"(the others: {listing(COH[COH.leon_energy_r_leon <= 0.999], 'leon_energy_r_leon')})")
    out.append(f"Leon's running reproduced: box ahead median r = {COH.leon_running_r_ahead.median():.3f}, centred {COH.leon_running_r_centred.median():.3f}, "
               f"behind {COH.leon_running_r_behind.median():.3f}")
    if "leon_pupil_r_set4_leonclock" in COH:
        q = COH.dropna(subset=["leon_pupil_r_set4_leonclock"])
        out.append(f"set 4 as stand-in for Leon's pupil: r >= 0.95 in {int((q.leon_pupil_r_set4_leonclock >= 0.95).sum())} of {len(q)}; below: "
                   + listing(q[q.leon_pupil_r_set4_leonclock < 0.95], "leon_pupil_r_set4_leonclock"))
    out.append(f"running filter lag against raw speed: centred {COH.filter_lag_centred_s.median():+.2f} s, ahead {COH.filter_lag_ahead_s.median():+.2f} s")
    out.append(f"population vs treadmill (DAQ, no camera): median r at its peak {COH.neural_running_r.median():+.3f}; anticorrelated in "
               f"{int((COH.neural_running_r < 0).sum())} of {len(COH)} recordings")
    return "\n".join(out)
print(verdict(COH))
""")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1], len(C), "cells")
