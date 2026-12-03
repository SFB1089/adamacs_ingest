"""Build notebooks/23_drift_export_from_datajoint.ipynb: the natural-image export for the drift model (Sinz lab,
drift-models format), read entirely from the ADAMACS DataJoint database with plain `datajoint` (virtual modules, no
adamacs install). Every step of Leon Kremers' export (adamacs helpers/pipeline_blocks.inception_export_v2) is redone
from the tables, with the camera-timing, pupil and glint fixes of November 2026, and checked against his files.

    python scripts/make_drift_export_notebook.py notebooks/23_drift_export_from_datajoint.ipynb
    DRIFT_WRITE_IMAGES=0 jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=7200 notebooks/23_drift_export_from_datajoint.ipynb

Code cells that define functions start with "# DEF"; scripts can exec exactly those cells.
"""
import sys

import nbformat as nbf

C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


# ----------------------------------------------------------------------------------------------------------------
md(r"""
# Natural-image export for the drift model, straight from the database

This notebook builds the **drift-model input** (the folder tree the Sinz-lab `drift-models` code reads, one folder per
recording) for **all 11 curated mice** of Leon Kremers' natural-image experiment. Everything comes from the lab's
DataJoint database. The only exception is the stimulus images, which are files (see section 9).

It repeats Leon's export step by step (`helpers/pipeline_blocks.inception_export_v2` in `LeonKremers/adamacs`, run from
`notebooks/62_Leon_NaturalImages_Export.ipynb`). Where the lab fixed something since his export, the notebook uses
the fix and says so:

| what | Leon's export | here |
|---|---|---|
| responses, trials, image ids, unit ids | DataJoint | the same tables, **identical values** (section 13) |
| cross-session ids (`global_unit_ids`) | `Segmentation.Mask.roi_group` at export time | the CellReg run in `roselab_cell_registration` that his export used (section 6) |
| camera frame times | gate rule (`aux_cam`, `main_track_gate`) | `roselab_facemap.FrameSync`: stored per-frame events, else the start anchor or gate rule chosen by the trigger count (section 7.2) |
| pupil size and centre | ellipse through the DLC pupil markers + set-10 outlier rejection | image rim fit `PupilEllipseFitting` set **12** (v4.1) with its outlier rejection; eye angles added |
| glint | DLC `IR` marker, likelihood ≥ 0.9 | `CorrectedGlint` set **3** (image detection, DLC fallback; re-detections excluded) |
| face motion | Leon's `*_face_cam_concatenate_proc.npy` files | `roselab_facemap.FacialSignal` (the same runs; 15 segments corrected by 4 frames) |
| running speed | 2.5-s box **ahead** of each sample, deg/s | **unfiltered** wheel speed, cm/s, straight from the database |
| behaviour window | stimulus frames `[on, on+n)` | the neurons' response window `[on+3, on+3+n)` (Leon's OASIS rule), so behaviour and responses cover the same frames |
| ROI QC | none | flag `roi_qc_rejected` per neuron (no neuron is dropped) |
| behaviour and pupil statistics | per recording | **pooled per animal**, identical in every recording; columns 0–2 stored centred (section 10) |

**Who this is for.** People who know Python and the drift model, but not our database. Every query is plain
DataJoint (restrict `&`, join `*`, `fetch`), and every table is introduced where it is first used.

**Contents**

1. Connect (only `pip install datajoint`)
2. The database in one picture
3. Which mice and recordings
4. Which cells: curation, soma masks, ROI QC
5. Trials: 2P frame clock, stimulus events, image ids, tiers
6. Responses
7. The same cell across days: CellReg
8. Behaviour: running, camera clock, pupil and glint, face motion
9. Stimulus images (files)
10. Statistics and the folder tree
11. Export one recording, step by step
12. Export a whole mouse; tracked neurons
13. Cross-check against Leon's export
14. Export all 11 mice
15. Moving gratings
16. What is not in the database
17. Differences from Leon's export, in one table
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 1. Connect

You need Python ≥ 3.9 and

```bash
pip install datajoint numpy pandas matplotlib pillow
```

No lab code is needed. DataJoint reads the connection from environment variables (or from a `dj_local_conf.json`
in the working directory):

```bash
export DJ_HOST=<database host>      # ask the Rose lab
export DJ_USER=<your user>
export DJ_PASS=<your password>
```

Two settings matter:

* **Virtual modules.** `dj.create_virtual_module(name, "roselab_<schema>")` builds Python classes for the tables that
  exist on the server. It never creates or changes anything. This is the simplest way to read any DataJoint database.
* **Read-only session.** `SET SESSION transaction_read_only = 1` makes the server refuse every write from this
  connection. Keep it; you only need to read.
""")

code(r"""
# DEF: connection and settings
import os, json, glob, time, logging, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import datajoint as dj
dj.logger.setLevel(logging.WARNING)            # after the import: keeps connection details out of printed output

for _c in ("dj_local_conf.json", "../dj_local_conf.json", os.path.expanduser("~/adamacs/dj_local_conf.json")):
    if os.path.exists(_c) and not os.environ.get("DJ_HOST"):
        dj.config.load(_c); break
dj.config["database.use_tls"] = os.environ.get("DJ_TLS", "0") == "1"
dj.config["display.limit"] = 6
dj.conn().query("SET SESSION transaction_read_only = 1")
assert dj.conn().query("SELECT @@transaction_read_only").fetchone()[0] == 1, "session must be read-only"

def schema(name):
    "A read-only Python module for one database schema (roselab_<name>)."
    return dj.create_virtual_module(name, "roselab_" + name, create_schema=False, create_tables=False)

subject, session, scan, imaging = schema("subject"), schema("session"), schema("scan"), schema("imaging")
event, behavior, pupil, facemap = schema("event"), schema("behavior"), schema("pupil_tracking"), schema("facemap")
cellreg = schema("cell_registration")
print("datajoint", dj.__version__, "| read-only session: yes")
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 2. The database in one picture

Every table is keyed by its parents' keys. The ones this export reads:

```
subject.Subject (subject)                                   the mouse, e.g. 'ROS-1841'
 └ session.Session (session_id)                             one imaging day;  session.SessionSameSite.same_site_id = the imaging site
    └ scan.Scan (session_id, scan_id)                       one recording;  scan_notes says the stimulus, e.g. 'Natural Images'
       ├ event.BehaviorRecording                            recording_notes says the behavioural stage, e.g. 'baseline'
       ├ event.Event (…, event_type, event_start_time)      every timed event: 2P frames, camera triggers, stimuli
       ├ behavior.TreadmillRecording.Channel                the running wheel ('wheel_pos')
       ├ imaging.Curation (paramset_idx, curation_id)       one suite2p segmentation (paramset 10) and its curation
       │  ├ imaging.Segmentation.Mask (mask)                each ROI: centre, pixels, roi_group
       │  ├ imaging.MaskClassification.MaskType             'soma' or not
       │  ├ imaging.RoiQC.Rejected                          ROIs that failed a QC criterion
       │  └ imaging.Activity.Trace (extraction_method)      deconvolved activity per ROI ('suite2p_deconvolution' = OASIS)
       ├ pupil_tracking.PupilEllipseFitting (parameter_id)  per-frame pupil ellipse of the eye camera
       ├ pupil_tracking.CorrectedGlint (glint_param_id)     per-frame corneal reflection
       └ facemap.FacemapTask.Video → FacialSignal.Trace     face-motion SVDs, FrameSync = camera frame times
cell_registration.CellRegRun → CellRegResult.Cell / .Member  CellReg across days: mask ↔ cell_index
```

You can print any table's columns with `.heading`, or look at a few rows by typing its name.
""")

code(r"""
imaging.Segmentation.Mask.heading
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 3. Which mice and recordings

The cohort is 11 mice, each imaged at one site (a `same_site_id`, the session id of the site's first day). Leon
selects a site's recordings with three text filters, and so do we:

* `scan_notes` contains `images` (natural-image recordings) and not `Do not use!`;
* `recording_notes` contains `baseline` (the behavioural stage of this experiment).

The list of the 11 sites is the only input that is not a database query: the database does not mark which mice form
the curated cohort.
""")

code(r"""
# DEF: cohort and recording selection
SITES = {                       # mouse -> imaging site (same_site_id), Leon's 62_Leon_NaturalImages_Export + ROS-2356/2357/2359
    "ROS-1841": "sess9FOTVMAL", "ROS-1881": "sess9FPXNI8U", "ROS-1907": "sess9FQ644X9", "ROS-1912": "sess9FQ64WDC",
    "ROS-1985": "sess9FS1DQX9", "ROS-2209": "sess9FXCKHW1", "ROS-2210": "sess9FXCJN0G", "ROS-2328": "sess9G1EB7EE",
    "ROS-2356": "sess9G2BR5GW", "ROS-2357": "sess9G2MHBXT", "ROS-2359": "sess9G2BRX9J",
}

def recordings_of(mouse):
    "The natural-image baseline recordings of one mouse's site, in recording order (one dict per recording)."
    site_sessions = session.SessionSameSite & {"same_site_id": SITES[mouse]}
    q = (session.Session * scan.Scan * event.BehaviorRecording & site_sessions
         & 'scan_notes LIKE "%images%"' & 'scan_notes NOT LIKE "%Do not use!%"'
         & 'recording_notes LIKE "%baseline%"')
    return q.fetch("session_id", "scan_id", "subject", "session_datetime", as_dict=True, order_by="session_datetime")
""")

code(r"""
rows = []
for m in SITES:
    recs = recordings_of(m)
    rows.append(dict(mouse=m, site=SITES[m], n_recordings=len(recs), first=str(recs[0]["session_datetime"])[:10],
                     last=str(recs[-1]["session_datetime"])[:10]))
cohort = pd.DataFrame(rows).set_index("mouse"); cohort
""")

md(r"""
ROS-1985 has 7 recordings; every other mouse has 11, one every second day. Each recording's key is
`(session_id, scan_id)`; we pass these dicts to every query below.
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 4. Which cells: curation, soma masks, ROI QC

**Curation.** A recording can be segmented more than once. `imaging.Curation` holds every result; `paramset_idx = 10`
is the lab's suite2p parameter set. Always restrict both `paramset_idx` and `curation_id`: below `Curation`, every
table holds rows of every curation.

**The export uses Leon's curation of each recording**, pinned in `LEON_CURATIONS`, not the latest one: a later
re-curation must not silently change the neurons. Leon's curation is the one whose soma masks, in mask order, equal the
`unit_ids` of his export; where two curations have the same soma set (14 recordings of ROS-2210, ROS-2328, ROS-2357 and
ROS-2359, where a curation 3 changed nothing in the soma set), the earlier one, from which his export was made, is
pinned. The CellReg runs registered those same curations, and `roselab_responsiveness` holds them. Checked against
his files on 2026-11-30: a match in 117 of 117 recordings.

**Cells.** A neuron is an ROI (`mask`) of that curation whose `MaskClassification.MaskType.mask_type` is `soma`.
They are ordered by `mask` id, and that order is the neuron axis of every array in the export.

**ROI QC.** `imaging.RoiQC.Rejected` lists ROIs that fail a quality criterion (`empty_f`: the ROI is fully overlapped
and has no own pixels, so its trace is neuropil; `second_channel`). Leon's export keeps them. We keep them too, so
that the neuron axis stays his, and add a flag `meta/neurons/roi_qc_rejected.npy`.
""")

code(r"""
# DEF: curation and cells
PARAMSET = 10

LEON_CURATIONS = {
    # ROS-1841
    "scan9FOWAIBH": 2, "scan9FOXK90S": 2, "scan9FOYO7M7": 2, "scan9FOZV4RF": 2, "scan9FP12UVN": 2, "scan9FP28QH0": 2, "scan9FP3GJAU": 2, "scan9FP4MQR4": 2, "scan9FP5TKME": 1, "scan9FP70H97": 1, "scan9FP874OV": 1,
    # ROS-1881
    "scan9FPZHKKB": 2, "scan9FQ0NVS3": 2, "scan9FQ1UYJD": 2, "scan9FQ31TM8": 2, "scan9FQ48PAL": 2, "scan9FQ5FVHB": 2, "scan9FQ6MJO2": 2, "scan9FQ7T8SV": 2, "scan9FQ8ZWWD": 2, "scan9FQA70LL": 2, "scan9FQBDT3L": 2,
    # ROS-1907
    "scan9FQ6Q1RR": 2, "scan9FQ7WXQ2": 2, "scan9FQ93FLP": 2, "scan9FQAAF5W": 2, "scan9FQBHINX": 2, "scan9FQCO6IA": 2, "scan9FQDV0CQ": 2, "scan9FQF21DP": 2, "scan9FQG8NO0": 2, "scan9FQHGOI3": 2, "scan9FQIMS2M": 2,
    # ROS-1912
    "scan9FQ6RW65": 2, "scan9FQ7YRWD": 2, "scan9FQ95HJ7": 2, "scan9FQACAG8": 2, "scan9FQBJFU7": 2, "scan9FQCR21N": 2, "scan9FQDWW8T": 2, "scan9FQF42BW": 2, "scan9FQGALK3": 2, "scan9FQHIHSR": 2, "scan9FQIOMIX": 2,
    # ROS-1985
    "scan9FS204TD": 7, "scan9FS3754E": 7, "scan9FS4E3YY": 7, "scan9FS5KNYT": 7, "scan9FS6T2WK": 7, "scan9FS7YFS0": 7, "scan9FS9553U": 7,
    # ROS-2209
    "scan9FXG08PJ": 2, "scan9FXH73GA": 2, "scan9FXIDV52": 2, "scan9FXJKSDL": 2, "scan9FXKRKP2": 2, "scan9FXLYHG6": 2, "scan9FXN5CW3": 2, "scan9FXOC6GA": 2, "scan9FXPJ7FD": 2, "scan9FXQPWW9": 2, "scan9FXRWPWM": 2,
    # ROS-2210
    "scan9FXG2QE1": 3, "scan9FXH9KOS": 3, "scan9FXIGDSE": 2, "scan9FXJNABY": 2, "scan9FXKU25C": 2, "scan9FXM0Z3V": 2, "scan9FXN7UFU": 2, "scan9FXOEPX1": 2, "scan9FXPLPAO": 2, "scan9FXQSGDM": 2, "scan9FXRZ7IQ": 2,
    # ROS-2328
    "scan9G1EWD9V": 2, "scan9G1G37WY": 3, "scan9G1HA8N7": 3, "scan9G1IGWBH": 3, "scan9G1JNS8Z": 3, "scan9G1KUNUJ": 3, "scan9G1M1JZG": 3, "scan9G1N8H67": 3, "scan9G1OFAV9": 2, "scan9G1PMH2S": 2, "scan9G1QT19K": 2,
    # ROS-2356
    "scan9G2CU04I": 2, "scan9G2E141Z": 2, "scan9G2F7UVD": 2, "scan9G2GEPV7": 2, "scan9G2HLHF1": 2, "scan9G2ISHXX": 3, "scan9G2JZAI6": 2, "scan9G2L66VU": 2, "scan9G2MD2O0": 2, "scan9G2NJVO2": 2, "scan9G2OQSVH": 2,
    # ROS-2357
    "scan9G2MZC26": 2, "scan9G2O67I0": 2, "scan9G2PD35D": 2, "scan9G2QJP25": 2, "scan9G2RQSSM": 2, "scan9G2SXO3R": 2, "scan9G2U4IZB": 2, "scan9G2VBE8E": 2, "scan9G2WHDT1": 2, "scan9G2XO952": 2, "scan9G2YV15T": 2,
    # ROS-2359
    "scan9G2CXG5Y": 2, "scan9G2E49TY": 2, "scan9G2FB3NH": 2, "scan9G2GI01R": 2, "scan9G2HOTG3": 2, "scan9G2IVPGQ": 3, "scan9G2K2LCY": 2, "scan9G2L9HHF": 2, "scan9G2MGARK": 2, "scan9G2NNB6X": 2, "scan9G2OU1XX": 2,
}

LEON_GRATING_CURATIONS = {
    # grating recordings (section 15). Pinned 2026-12-01; for ROS-1841/1881/1907/1912/2209/2210 these reproduce
    # Leon's MG files (2026-07-28) exactly; the other mice have no Leon grating file.
    # ROS-1841
    "scan9FOW97IH": 2, "scan9FOXFZU7": 2, "scan9FOYMXRV": 2, "scan9FOZTUXM": 2, "scan9FP10TG0": 2, "scan9FP27GRW": 2, "scan9FP3F7XZ": 2, "scan9FP4LGL7": 2, "scan9FP5SA53": 1, "scan9FP6Z78A": 2, "scan9FP85U47": 2,
    # ROS-1881
    "scan9FPZGABI": 2, "scan9FQ0MLVT": 2, "scan9FQ1TN3R": 2, "scan9FQ30DXR": 2, "scan9FQ47DOQ": 2, "scan9FQ5EL8J": 2, "scan9FQ6L935": 2, "scan9FQ7RT6T": 2, "scan9FQ8YMPQ": 2, "scan9FQA5Q0T": 2, "scan9FQBCJ7R": 2,
    # ROS-1907
    "scan9FQ6ORGR": 2, "scan9FQ7VNTV": 2, "scan9FQ924MO": 2, "scan9FQA94SV": 2, "scan9FQBG8LX": 2, "scan9FQCMVDU": 2, "scan9FQDTQ43": 2, "scan9FQF0QNN": 2, "scan9FQG7DLV": 2, "scan9FQHF2GA": 2, "scan9FQILHSU": 2,
    # ROS-1912
    "scan9FQ6QMCV": 2, "scan9FQ7XHLG": 2, "scan9FQ947NA": 2, "scan9FQAAZGR": 2, "scan9FQBI4JT": 2, "scan9FQCOQ9Z": 2, "scan9FQDVLB5": 2, "scan9FQF2SI8": 2, "scan9FQG9AK3": 2, "scan9FQHH7NI": 2, "scan9FQINCN2": 2,
    # ROS-1985
    "scan9FS1YUW8": 11, "scan9FS35TLD": 11, "scan9FS4CTLG": 11, "scan9FS5JBLE": 11, "scan9FS6RRU9": 11, "scan9FS7X4NO": 11, "scan9FS93TZW": 11,
    # ROS-2209
    "scan9FXFYEC8": 2, "scan9FXH590D": 2, "scan9FXIC1IY": 2, "scan9FXJIWMY": 2, "scan9FXKPQIF": 2, "scan9FXLWNPA": 2, "scan9FXN3IPQ": 2, "scan9FXOAC1L": 2, "scan9FXPHD1F": 2, "scan9FXQO1XV": 2, "scan9FXRUVU5": 2,
    # ROS-2210
    "scan9FXG0VVY": 3, "scan9FXH7Q7S": 3, "scan9FXIEJB0": 3, "scan9FXJLGRO": 3, "scan9FXKS97U": 3, "scan9FXLZ4E8": 3, "scan9FXN5ZMV": 3, "scan9FXOCW4E": 3, "scan9FXPJWQQ": 3, "scan9FXQQNJO": 3, "scan9FXRXCY7": 3,
    # ROS-2328
    "scan9G1EUK4K": 1, "scan9G1G1D9J": 1, "scan9G1H892U": 1, "scan9G1IF2CP": 1, "scan9G1JLXWQ": 1, "scan9G1KSSUJ": 1, "scan9G1LZPV1": 1, "scan9G1N6LH6": 1, "scan9G1ODG64": 1, "scan9G1PKB9H": 1, "scan9G1QR6NZ": 1,
    # ROS-2356
    "scan9G2CSFL5": 1, "scan9G2DZJ7Z": 1, "scan9G2F6ACO": 1, "scan9G2GD47Y": 1, "scan9G2HJV2L": 1, "scan9G2IQWCK": 1, "scan9G2JXONW": 1, "scan9G2L4KW0": 1, "scan9G2MBFMK": 1, "scan9G2NIAZK": 1, "scan9G2OP5CQ": 1,
    # ROS-2357
    "scan9G2MXQGZ": 1, "scan9G2O4MD5": 1, "scan9G2PBI5G": 1, "scan9G2QI45O": 1, "scan9G2RP6GW": 1, "scan9G2SW2NR": 1, "scan9G2U2WUN": 1, "scan9G2V9S5Q": 1, "scan9G2WFSJ6": 1, "scan9G2XMMSB": 1, "scan9G2YTG2U": 1,
    # ROS-2359
    "scan9G2CVV8W": 1, "scan9G2E2P6U": 1, "scan9G2F9IQG": 1, "scan9G2GGDYN": 1, "scan9G2HN855": 1, "scan9G2IU41B": 1, "scan9G2K0Z9S": 1, "scan9G2L7WCH": 1, "scan9G2MEPAW": 1, "scan9G2NLR18": 1, "scan9G2OSG3H": 1,
}

def curation_of(rec):
    "Key of the curation this export uses for one recording: Leon's (LEON_CURATIONS, LEON_GRATING_CURATIONS), never just the latest."
    key = {"session_id": rec["session_id"], "scan_id": rec["scan_id"]}
    cid = LEON_CURATIONS.get(rec["scan_id"], LEON_GRATING_CURATIONS.get(rec["scan_id"]))
    if cid is None:
        raise KeyError(f"{rec['scan_id']}: no pinned curation (add it to LEON_CURATIONS or LEON_GRATING_CURATIONS)")
    return dict(key, paramset_idx=PARAMSET, curation_id=int(cid))

def latest_curation(rec):
    "Key of the latest curation (highest curation_id) of paramset 10 for one recording (for comparison only)."
    key = {"session_id": rec["session_id"], "scan_id": rec["scan_id"]}
    cid = max((imaging.Curation & key & {"paramset_idx": PARAMSET}).fetch("curation_id"))
    return dict(key, paramset_idx=PARAMSET, curation_id=int(cid))

def soma_query(cur):
    return imaging.Segmentation.Mask * imaging.MaskClassification.MaskType & cur & 'mask_type = "soma"'

def cells_of(cur):
    "One row per soma ROI, ordered by mask id: mask, roi_group, ROI centre (px) and the ROI-QC flag."
    df = pd.DataFrame(soma_query(cur).fetch("mask", "roi_group", "mask_center_x", "mask_center_y",
                                            order_by="mask", as_dict=True))
    rejected = (dj.U("mask") & (imaging.RoiQC.Rejected & cur)).fetch("mask")
    df["roi_qc_rejected"] = df["mask"].isin(rejected)
    return df
""")

code(r"""
rec0 = recordings_of("ROS-1841")[0]
cur0 = curation_of(rec0); print(cur0, '| latest:', latest_curation(rec0)['curation_id'])
cells0 = cells_of(cur0)
print(len(imaging.Segmentation.Mask & cur0), "ROIs,", len(cells0), "soma,", int(cells0.roi_qc_rejected.sum()), "rejected by ROI QC")
cells0.head()
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 5. Trials: 2P frame clock, stimulus events, image ids, tiers

All times live on one clock, the DAQ clock of the recording, in seconds. `event.Event` holds every timed event of a
recording; its `event_type` says what it is.

* **2P frames**: `event_type = 'bench2p_frames'`; `event_start_time` of frame i.
* **Images**: `event_type` starts with `Natural Image`, with start (image on) and end (image off) times. The text
  carries the image: `Natural Image:2269;Natural Images;0;10;…` (older mice) or
  `Natural Image:LSVRC2012_test_00002519.jpg;…` (ROS-2328 on). The **image id** is `2269`, or the 8 digits before
  `.jpg`.

Always restrict `event.Event` by `session_id` **and** `scan_id`: the table has about a billion rows, and its index starts
with `session_id`.

**From times to frames.** Each image onset and offset goes to the **nearest 2P frame** (on a tie, the earlier one).
`n = offset_frame − onset_frame + 2` of the **first** trial is the window length for the whole recording (18 frames
≈ 0.6 s here).

**Tiers** follow the image id: `test` ≤ 100 (100 images shown 10× in every session), `validation` 101–623 (shown once in
every session), `train` > 623 (each shown once in the whole experiment).

**Photodiode.** The logged image event is when Bonsai *asked* for the image; the screen shows it 80–120 ms later. From
November 2025 a photodiode on the screen is recorded in the aux file. For every recording where it is robust throughout
(≥ 98 % of images detected overall and in every tenth of the recording, latency stable within one refresh), each valid
physical onset is in `event.Event` as `event_type = 'aux_photodiode'` (start = physical onset, end = physical offset) and
in `trial.TrialEvent`. `image_trials` matches them to the image events (onset within −0.15…+0.40 s of the event) as
`t_on_diode` / `t_off_diode`; NaN where there is no diode or no valid onset. They are used only when
`ONSET_SOURCE = "photodiode"` (section 6).
""")

code(r"""
# DEF: trials
def frame_times_2p(rec):
    "DAQ time (s) of every 2P frame."
    q = event.Event & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]} & {"event_type": "bench2p_frames"}
    return q.fetch("event_start_time", order_by="event_start_time").astype(float)

def image_number(frame_image_id):
    "'Natural Image:2269' -> 2269;  'Natural Image:LSVRC2012_test_00002519.jpg' -> 2519."
    s = frame_image_id.split(":", 1)[1]
    return int(s[-12:-4]) if s.endswith(".jpg") else int(s)

def nearest_frame(t, ft):
    "Index of the nearest 2P frame for each time t (the earlier frame on a tie; Leon's get_closest_timestamps)."
    i = np.clip(np.searchsorted(ft, t, side="left"), 1, len(ft) - 1)
    return np.where(ft[i] - t < t - ft[i - 1], i, i - 1)

def tier_of(image_id):
    return np.where(image_id <= 100, "test", np.where(image_id <= 623, "validation", "train"))

def image_trials(rec, ft):
    "One row per image presentation: id string, image number, tier, on/off time and frame."
    q = event.Event & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]} & 'event_type LIKE "Natural Image%"'
    etype, t_on, t_off = q.fetch("event_type", "event_start_time", "event_end_time", order_by="event_start_time")
    tr = pd.DataFrame({"frame_image_id": [s.split(";")[0] for s in etype],
                       "t_on": t_on.astype(float), "t_off": t_off.astype(float)})
    tr["image_id"] = [image_number(s) for s in tr.frame_image_id]
    tr["tier"] = tier_of(tr.image_id.to_numpy())
    tr["on_frame"], tr["off_frame"] = nearest_frame(tr.t_on.to_numpy(), ft), nearest_frame(tr.t_off.to_numpy(), ft)
    tr["t_on_diode"], tr["t_off_diode"] = photodiode_onsets(rec, tr.t_on.to_numpy())
    return tr

def photodiode_onsets(rec, t_on):
    "Physical on/off time (s) of each image from the 'aux_photodiode' events; NaN where there is none."
    q = event.Event & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]} & {"event_type": "aux_photodiode"}
    on, off = (np.asarray(x, float) for x in q.fetch("event_start_time", "event_end_time", order_by="event_start_time"))
    don, doff = np.full(len(t_on), np.nan), np.full(len(t_on), np.nan)
    if len(on):
        j = np.clip(np.searchsorted(on, t_on - 0.150), 0, len(on) - 1)
        hit = (on[j] >= t_on - 0.150) & (on[j] <= t_on + 0.400)
        don[hit], doff[hit] = on[j[hit]], off[j[hit]]
    return don, doff
""")

code(r"""
ft0 = frame_times_2p(rec0)
tr0 = image_trials(rec0, ft0)
n0 = int(tr0.off_frame[0] - tr0.on_frame[0] + 2)
print(f"{len(ft0)} 2P frames at {1/np.median(np.diff(ft0)):.2f} Hz | {len(tr0)} trials | window n = {n0} frames")
print(tr0.tier.value_counts().to_dict(), "| test images:", tr0[tr0.tier == "test"].image_id.nunique(),
      "shown", tr0[tr0.tier == "test"].image_id.value_counts().unique(), "times")
tr0.head()
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 6. Responses

The response of a neuron to one image is the **mean deconvolved activity over `n` frames, starting 3 frames after the
onset frame**: frames `[on+3, on+3+n)`. The 3-frame offset (0.1 s) skips the delay of the calcium signal. The trace is
`imaging.Activity.Trace` with `extraction_method = 'suite2p_deconvolution'` (suite2p's OASIS), one row per ROI, fetched
in mask order. The values are the deconvolved activity in arbitrary units, as Leon exported them.

**Onset source (switch).** `ONSET_SOURCE = "event"` (default) uses the logged image events, as above: response window
`[on+3, on+3+n)`, and the behaviour window is the same. `ONSET_SOURCE = "photodiode"` uses the physical screen onset instead:
both windows are the `n` frames starting with the first 2P frame at or after the photodiode onset; trials without one
fall back to the event + `DISPLAY_LATENCY_S` (0.1 s, the measured 80–120 ms). An oracle sweep over all 56 recordings
with a robust photodiode found the best response window on photodiode onsets starts at 0 s (0.47–0.6 s long) and
matches Leon's event window (median oracle −0.001); Leon's +3-frame offset on top of photodiode onsets is worse in 56 of
56 recordings (−0.052). Section 6.1 shows the comparison for one recording.
""")

code(r"""
# DEF: responses
TRACE = "suite2p_deconvolution"
RESPONSE_OFFSET = 3              # frames between image onset and the response window
BEHAVIOR_OFFSET = RESPONSE_OFFSET  # behaviour on the neurons' window (Leon's OASIS rule)
ONSET_SOURCE = "event"           # "event": Leon's windows on the logged events | "photodiode": physical screen onsets
DISPLAY_LATENCY_S = 0.1          # photodiode mode: event -> screen latency for trials without a photodiode onset

def activity(cur):
    "Deconvolved activity (n_neurons x n_frames) of the soma ROIs, in mask order."
    q = imaging.Activity.Trace & soma_query(cur).proj() & {"extraction_method": TRACE}
    return np.stack(q.fetch("activity_trace", order_by="mask")).astype(float)

def window_index(on_frame, offset, n):
    "Frame indices (n_trials x n) of each trial's window [on+offset, on+offset+n)."
    return np.asarray(on_frame)[:, None] + offset + np.arange(n)[None, :]

def windows(tr, ft, n, source=None):
    '''Response and behaviour windows (frame indices, n_trials x n) and their description, for ONSET_SOURCE.
    "event": [on+RESPONSE_OFFSET, +n) and [on+BEHAVIOR_OFFSET, +n), on = nearest frame of the logged event.
    "photodiode": both [p, p+n), p = first frame at or after the photodiode onset (else event + DISPLAY_LATENCY_S).'''
    source = source or ONSET_SOURCE
    if source == "event":
        return (window_index(tr.on_frame, RESPONSE_OFFSET, n), window_index(tr.on_frame, BEHAVIOR_OFFSET, n),
                f"[on+{RESPONSE_OFFSET}, on+{RESPONSE_OFFSET}+n)", f"[on+{BEHAVIOR_OFFSET}, on+{BEHAVIOR_OFFSET}+n)")
    if source != "photodiode":
        raise ValueError(source)
    t = np.where(np.isfinite(tr.t_on_diode), tr.t_on_diode, tr.t_on + DISPLAY_LATENCY_S)
    w = window_index(np.searchsorted(ft, t), 0, n)
    d = (f"[p, p+n), p = first 2P frame at/after the photodiode onset ({int(np.isfinite(tr.t_on_diode).sum())}/{len(tr)} trials;"
         f" others event + {DISPLAY_LATENCY_S} s)")
    return w, w, d, d
""")

code(r"""
act0 = activity(cur0)
resp0 = act0[:, window_index(tr0.on_frame, RESPONSE_OFFSET, n0)].mean(-1).T      # trials x neurons
print("activity", act0.shape, "| responses", resp0.shape, "| fraction of zero responses", round(float((resp0 == 0).mean()), 3))

fig, ax = plt.subplots(figsize=(10, 2.6))
t = tr0.iloc[50]; f = np.arange(t.on_frame - 15, t.on_frame + 40)
ax.plot(ft0[f] - t.t_on, act0[:, f].mean(0), color="k", label="mean activity of all soma ROIs")
ax.axvspan(0, t.t_off - t.t_on, color="0.85", label="image on screen")
w = window_index([t.on_frame], RESPONSE_OFFSET, n0)[0]
ax.axvspan(ft0[w[0]] - t.t_on, ft0[w[-1]] - t.t_on, color="tab:orange", alpha=0.3, label="response window [on+3, on+3+n)")
ax.set_xlabel("time from image onset (s)"); ax.legend(fontsize=8, loc="upper right"); ax.set_title("one trial")
plt.show()
""")

md(r"""
### 6.1 Example: switching to photodiode onsets

Any recording with `aux_photodiode` events can be built either way; set `ONSET_SOURCE = "photodiode"` before
`export_mouse` to export with physical onsets. Below, the first such recording of `SITES`: latency of the screen,
the two windows on one trial, and the image oracle (leave-one-out repeat reliability over the 100 test images × 10
repeats) of every neuron under both. The export itself stays on `"event"`.
""")

code(r"""
def oracle(resp, image_id):
    "Leave-one-out oracle per neuron from trial responses (trials x neurons) of repeated images."
    ids = np.asarray(image_id); u = np.unique(ids); k = min((ids == i).sum() for i in u)
    R = np.stack([resp[np.where(ids == i)[0][:k]] for i in u]); tot = R.sum(1); out = []
    for j in range(k):
        x = R[:, j] - R[:, j].mean(0); y = (tot - R[:, j]) / (k - 1); y = y - y.mean(0)
        out.append((x * y).sum(0) / np.sqrt((x * x).sum(0) * (y * y).sum(0)))
    return np.nanmean(out, 0)

rec_d = next((r for m in SITES for r in recordings_of(m)
              if len(event.Event & {"session_id": r["session_id"], "scan_id": r["scan_id"]} & {"event_type": "aux_photodiode"})), None)
if rec_d is None:
    print("no recording of SITES has photodiode events")
else:
    ft_d = frame_times_2p(rec_d); tr_d = image_trials(rec_d, ft_d); n_d = int(tr_d.off_frame[0] - tr_d.on_frame[0] + 2)
    act_d = activity(curation_of(rec_d)); test = (tr_d.tier == "test").to_numpy()
    lat = 1000 * (tr_d.t_on_diode - tr_d.t_on)
    print(f"{rec_d['scan_id']}: photodiode onset for {np.isfinite(lat).mean():.1%} of {len(tr_d)} images | "
          f"latency median {np.nanmedian(lat):.0f} ms, IQR {np.subtract(*np.nanpercentile(lat, [75, 25])):.0f} ms")
    o = {}
    for src in ("event", "photodiode"):
        rw, _, desc, _ = windows(tr_d, ft_d, n_d, src)
        o[src] = oracle(act_d[:, rw[test]].mean(-1).T, tr_d.image_id[test]); print(f"  {src:10s} {desc}: median oracle {np.nanmedian(o[src]):.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3))
    ax[0].hist(lat.dropna(), bins=40, color="0.4"); ax[0].set_xlabel("photodiode onset − event (ms)"); ax[0].set_title("screen latency")
    t = tr_d.iloc[50]; f = np.arange(t.on_frame - 15, t.on_frame + 40)
    ax[1].plot(ft_d[f] - t.t_on, act_d[:, f].mean(0), color="k")
    for src, col in (("event", "tab:orange"), ("photodiode", "tab:blue")):
        w = windows(tr_d.iloc[[50]].reset_index(drop=True), ft_d, n_d, src)[0][0]
        ax[1].axvspan(ft_d[w[0]] - t.t_on, ft_d[w[-1]] - t.t_on, color=col, alpha=0.25, label=f"{src} response window")
    ax[1].axvline(t.t_on_diode - t.t_on, color="tab:blue", lw=1); ax[1].set_xlabel("time from image event (s)"); ax[1].legend(fontsize=7)
    ax[2].scatter(o["event"], o["photodiode"], s=3, color="0.3"); lim = [np.nanmin([o["event"], o["photodiode"]]), np.nanmax([o["event"], o["photodiode"]])]
    ax[2].plot(lim, lim, color="tab:red", lw=0.8); ax[2].set_xlabel("oracle, event window"); ax[2].set_ylabel("oracle, photodiode window")
    plt.tight_layout(); plt.show()
    del act_d
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 7. The same cell across days: CellReg

suite2p segments every recording on its own, so mask 17 on day 1 and mask 17 on day 3 are unrelated. **CellReg**
(Sheintuch et al. 2017) matches ROIs across the recordings of a site. The lab's runs are in
`roselab_cell_registration`:

| table | one row per | what |
|---|---|---|
| `CellRegRun` | CellReg run | subject, result file, number of sessions |
| `CellRegRun.Session` | recording (column) of a run | which curation the column is |
| `CellRegRun.UnresolvedColumn` | column that could not be tied to a curation | the reason |
| `CellRegResult.Cell` | registered cell (`cell_index`) | registered centroid (one position in the site's common frame), number of sessions present |
| `CellRegResult.Member` | cell × recording | the `mask` of this cell in that recording's curation |

**`global_unit_ids` = `cell_index`** of the run. A neuron with the same `cell_index` in two recordings is the same
cell. **`cell_motor_coordinates_aligned`** = the cell's registered centroid (`CellRegResult.Cell`), the same on every
day. **`cell_motor_coordinates`** = the ROI centre in this recording's own image (`Segmentation.Mask`).

**Which run.** A site has several runs (natural images, gratings, combined, re-runs). The export uses the newest run
whose result folder is `<site>_Natural Images_CR`. That is the run Leon's export used, for all 11 mice.

**Another curation.** Sometimes the run registered an older curation, and a later one has pixel-identical ROIs (only the
soma classification changed). This holds for every recording of ROS-2209 and ROS-2210 (curations of June 2026) and for
the last recording of ROS-2356 and of ROS-2359. `run_members` checks the pixels in the database and then uses the
run's members of the registered curation.

**Unresolved columns.** For 2 natural-image recordings the database cannot tie the run's column to a curation of
paramset 10 (ROS-1841 scan9FP5TKME; ROS-1985 scan9FS3754E, which the run tied to paramset 111;
`CellRegRun.UnresolvedColumn` says why), so `CellRegResult.Member` has no rows for them. There the export falls back to
`Segmentation.Mask.roi_group`, the cross-session id stored on each ROI. It checks first that `roi_group` carries this
run's ids on the recordings where both exist (`global_id_source = 'roi_group'`). `roi_group` is a single column that
later runs can overwrite: for ROS-2356 and ROS-2359 it now holds the ids of a later run, so there the run membership
is the right source and `roi_group` is not. (On 2026-12-01, 17 columns of the ROS-1985 and ROS-2357 runs that had been
left unresolved were resolved in `roselab_cell_registration`: ROS-2357's by `roi_group_match`, ROS-1985's by the file's
own centroids, `resolution_method = 'manual'`. The ids did not change; they equal Leon's.)
""")

code(r"""
# DEF: CellReg
def cellreg_run(mouse):
    "The newest '<site>_Natural Images_CR' CellReg run of the mouse (the run Leon's export used)."
    q = cellreg.CellRegRun & {"subject": mouse} & f'result_file LIKE "%{SITES[mouse]}_Natural Images_CR/%"'
    return q.fetch("cellreg_run_id", order_by="result_file_mtime DESC", limit=1)[0]

def same_masks(cur_a, cur_b):
    "True if every ROI of curation cur_a exists in cur_b with the same mask id and exactly the same pixels."
    get = lambda c: {r["mask"]: (r["mask_xpix"], r["mask_ypix"]) for r in
                     (imaging.Segmentation.Mask & c).fetch("mask", "mask_xpix", "mask_ypix", as_dict=True)}
    a, b = get(cur_a), get(cur_b)
    return all(k in b and np.array_equal(v[0], b[k][0]) and np.array_equal(v[1], b[k][1]) for k, v in a.items())

def run_members(run_id, cur):
    '''(mask -> cell_index, source) of the run for this curation. If the run registered another curation of the same
    recording whose ROIs are pixel-identical (only the soma classification changed), its members are used.'''
    member = cellreg.CellRegResult.Member & {"cellreg_run_id": run_id} & cur
    if len(member):
        return dict(zip(*member.fetch("mask", "cell_index"))), "cellreg_member"
    rec = {k: cur[k] for k in ("session_id", "scan_id", "paramset_idx")}
    for c in (cellreg.CellRegRun.Session & {"cellreg_run_id": run_id} & rec).fetch("curation_id"):
        other = dict(rec, curation_id=int(c))
        if same_masks(cur, other):
            m = cellreg.CellRegResult.Member & {"cellreg_run_id": run_id} & other
            return dict(zip(*m.fetch("mask", "cell_index"))), f"cellreg_member (curation {int(c)}, identical ROIs)"
    return None, None

def global_ids(run_id, cur, cells, roi_group_verified=None):
    '''cell_index (global id) and registered centroid of every neuron, and where the id came from:
    'cellreg_member' (also of a pixel-identical curation), 'roi_group' (checked against the run's members) or
    'roi_group_unverified' (the run has no resolved column to check against). Neurons without a cell get -1 and NaN.'''
    lookup, source = run_members(run_id, cur)
    if lookup is not None:
        gid = np.array([lookup.get(k, -1) for k in cells["mask"]])
    else:                                   # unresolved column: fall back to roi_group
        if roi_group_verified is False:
            raise ValueError(f"{cur['scan_id']}: no CellReg members, and roi_group does not carry run {run_id[:12]}")
        gid = cells["roi_group"].to_numpy().astype(int)
        source = "roi_group" if roi_group_verified else "roi_group_unverified"
    cell = cellreg.CellRegResult.Cell & {"cellreg_run_id": run_id}
    ci, x, y = cell.fetch("cell_index", "centroid_x_registered", "centroid_y_registered")
    xy = dict(zip(ci, zip(x, y)))
    aligned = np.array([xy.get(g, (np.nan, np.nan)) for g in gid], float)
    return gid, aligned, source

def roi_group_carries_run(run_id, curations):
    '''True if roi_group == cell_index for every ROI of every curation where the run has members; False if any
    differs; None if the run has no members in these curations (nothing to check against).'''
    n_checked = 0
    for cur in curations:
        member = cellreg.CellRegResult.Member & {"cellreg_run_id": run_id} & cur
        if not len(member):
            continue
        m, ci = member.fetch("mask", "cell_index")
        rg = dict(zip(*(imaging.Segmentation.Mask & cur).fetch("mask", "roi_group")))
        if any(rg[a] != b for a, b in zip(m, ci)):
            return False
        n_checked += 1
    return True if n_checked else None
""")

code(r"""
run0 = cellreg_run("ROS-1841")
display((cellreg.CellRegRun & {"cellreg_run_id": run0}).proj("subject", "n_sessions", "result_file", "cellreg_paramset_id"))
display((cellreg.CellRegRun.UnresolvedColumn & {"cellreg_run_id": run0}).proj("n_masks_cellreg", "reason"))
gid0, aligned0, src0 = global_ids(run0, cur0, cells0)
print(f"{src0}: {int((gid0 >= 0).sum())} of {len(gid0)} neurons have a cell_index; first ids {gid0[:6]}")
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 8. Behaviour

The behaviour vector of a trial has 24 columns, in Leon's order. These are exactly the 24 columns the drift-models
standard model reads (`canonical_v2.json`, since 2026-10-18), packed together: in release v1.5's 1,027-column layout
they sat at 0–12, 503–512 and 1003. On this export set `behavior_components` to 0–23 (section 10).

| column | name | unit | source table | v1.5 column |
|---|---|---|---|---|
| 0 | `running_speed` | cm/s | `behavior.TreadmillRecording.Channel` (`wheel_pos`) | 0 |
| 1 | `pupil_size` | camera px | `pupil_tracking.PupilEllipseFitting` set 12 (`diameter`) | 1 |
| 2 | `pupil_size_derivative` | px per camera frame | the same, frame-to-frame difference | 2 |
| 3–12 | `face_movie_SVD_component_0` … `_9` | a.u. | `facemap.FacialSignal.Trace.mov_svd` | 3–12 |
| 13–22 | `face_motion_SVD_component_0` … `_9` | a.u. | `facemap.FacialSignal.Trace.mot_svd` | 503–512 |
| 23 | `face_motion_energy` | a.u. | `facemap.FacialSignal.Trace.motion_energy` | 1003 |

`pupil_center` holds the **pupil–glint vector** (x, y) in camera px, which the model uses for gaze.

Each signal has its own clock. The treadmill is sampled at 2 kHz on the DAQ clock; the eye/face camera runs at 60 Hz
and its frames must first be given DAQ times (8.2). Then every signal is averaged into 2P frames, and each trial takes
the mean over its window. **The behaviour window is the neurons' response window** `[on+3, on+3+n)` (decided
2026-12-01: "the response window for behavior and neuron needs to be the same; use Leon's rule for OASIS"). Behaviour
and responses of a trial therefore cover exactly the same 2P frames. Leon's own export averaged behaviour over the
stimulus frames `[on, on+n)`, 3 frames (0.1 s) earlier; `BEHAVIOR_OFFSET` in section 6 sets the offset. Note that the
pupil value of a trial now includes the start of that image's own pupil light response.

### 8.1 Running speed

`wheel_pos` is the wheel's angle sensor (a voltage). Angle = `(raw − min) / max × 360`°, unwrapped. Speed = the time
derivative (on a 100 Hz copy) × 59.84 cm / 360° (the wheel circumference), **not filtered** (decided 2026-12-01:
"our data needs to come fully out of database. Running should be not filtered"), read at each 2P frame time; the
trial value is the mean over the behaviour window `[on+3, on+3+n)`. Leon smoothed with a 2.5-s box placed ahead of each
sample: the value at *t* is the mean of the next 2.5 s, so his running looks 1.25 s into the future (it leads the raw speed by 1.25 s;
notebook 25 reproduces his values this way at r = 1.000). He reported deg/s (6.0× our cm/s). In his export this shows
as a **shift of one trial**: his running of trial i correlates with ours of trial i + 1 at r = 0.98–0.99, against
r = 0.81–0.94 for the same trial (ROS-1841, -1907, -2209, -2210, -2328; checked 2026-11-30, against a centred box). It
is in every mouse, not only in the new cohort where the audit first saw it, and it is a smoothing offset, not a
trial-indexing error. The export here is on time.
""")

code(r"""
# DEF: running
# BEHAVIOR_OFFSET (behaviour window [on+BEHAVIOR_OFFSET, +n)) is set in the responses cell (section 6).
WHEEL_CM_PER_DEG = 59.84 / 360.0

def running_speed(rec, ft):
    "Running speed (cm/s) at every 2P frame time: gradient of the 100-Hz wheel angle, not filtered."
    q = behavior.TreadmillRecording.Channel & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]} & {"channel_name": "wheel_pos"}
    t, raw = q.fetch1("time", "data")
    t, raw = np.asarray(t, float).ravel(), np.asarray(raw, float).ravel()
    angle = np.abs(np.degrees(np.unwrap(np.radians((raw - raw.min()) / raw.max() * 360))))
    t100, a100 = t[::20], angle[::20]                                   # 2 kHz -> 100 Hz
    v = np.gradient(a100, t100) * WHEEL_CM_PER_DEG
    return np.interp(ft, t100, v)
""")

md(r"""
### 8.2 Camera frame times

The face camera is triggered at 60 Hz (`event_type = 'aux_cam'`), from before the recording gate (`main_track_gate`)
opens until after it closes; the video saves only some of these triggers. `roselab_facemap.FrameSync` stores four ways
to give each video frame a DAQ time, one row per method and FaceMap segment:

| `sync_method` | rule |
|---|---|
| `camera_frames` | stored per-frame events (`bench2p_face_frames`), one per saved frame: exact, where they exist and match the video |
| `gate_rule` | the last *n* triggers inside the gate (the video ends at the gate end; about 121 triggers at the start are not saved) |
| `start_anchored` | frame *i* = trigger 121 + *i* after the gate opens |
| `aux_cam_first_n` | Leon's original rule (the first *n* triggers): 2.9–6 s early, for reproducing old results only |

**The rule:** `camera_frames` if its `count_status` is `exact`; else `start_anchored` if the number of unsaved in-gate
triggers (`n_unsaved` of the `gate_rule` row) is outside 121 ± 5; else `gate_rule`. Where the count is off, the
video does not end at the gate end and the gate rule is off by up to 0.72 s; this affects four recordings of the
export, all without stored frame events (scan9FPZHKKB 0.72 s, scan9FQ1UYJD 0.57 s, scan9FQACAG8 0.32 s,
scan9G2HLHF1 0.13 s). In the other 113 recordings the frame times equal Leon's (checked 2026-12-02).

`frame_times` are per FaceMap row. In 15 segments (ROS-1912, ROS-2356) Leon's FaceMap rows are shifted by 4 video
frames (`FacemapProcessing.Segment.video_frame_offset`, measured against DLC face markers); the FrameSync times
already include that shift. The pupil fit is per video frame, so for it we undo the shift: video frame
`r + video_frame_offset` has the time of row `r`.
""")

code(r"""
# DEF: camera clock
FACEMAP_PARAMSET, FACEMAP_LABEL = "leon_site_concat_2026", "images"   # Leon's site run (one SVD basis per site)
UNSAVED_TRIGGERS, UNSAVED_TOLERANCE = 121, 5

def face_segment(rec, label=FACEMAP_LABEL):
    "Key (facemap_task_id, segment_index) of this recording in Leon's site FaceMap run ('images' or 'gratings')."
    q = facemap.FacemapTask * facemap.FacemapTask.Video & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]} \
        & {"facemap_paramset": FACEMAP_PARAMSET, "task_label": label}
    return q.proj().fetch1()

def choose_sync_method(rows):
    if rows["camera_frames"]["count_status"] == "exact":
        return "camera_frames"
    n_unsaved = rows["gate_rule"]["n_unsaved"]
    if n_unsaved is None or abs(int(n_unsaved) - UNSAVED_TRIGGERS) > UNSAVED_TOLERANCE:
        return "start_anchored"
    return "gate_rule"

def camera_times(seg):
    "DAQ time of every FaceMap row and of every video frame, plus the method used (NaN = no time)."
    rows = {r["sync_method"]: r for r in (facemap.FrameSync & seg).fetch(as_dict=True)}
    method = choose_sync_method(rows)
    row_t = np.asarray(rows[method]["frame_times"], float)
    s = (facemap.FacemapProcessing.Segment & seg).fetch1()
    video_t = np.full(int(s["n_frames_video"]), np.nan)
    v = np.arange(len(row_t)) + int(s["video_frame_offset"])
    ok = (v >= 0) & (v < len(video_t)); video_t[v[ok]] = row_t[ok]
    info = dict(sync_method=method, n_unsaved=rows["gate_rule"]["n_unsaved"], video_frame_offset=int(s["video_frame_offset"]),
                facemap_task_id=seg["facemap_task_id"], segment_index=int(seg["segment_index"]))
    return row_t, video_t, info

def to_2p(x, t, ft):
    '''Mean of the camera samples x (n, or n x k) whose time t falls into each 2P frame [ft[i], ft[i+1]);
    2P frames without a sample take the previous frame's value (Leon's binning).'''
    x = np.asarray(x, float)
    good = np.isfinite(t) & (np.isfinite(x) if x.ndim == 1 else np.isfinite(x).all(1))
    b = np.searchsorted(ft, t[good], side="right") - 1
    inside = (b >= 0) & (b < len(ft)); b, xs = b[inside], x[good][inside]
    count = np.bincount(b, minlength=len(ft)); has = count > 0
    if not has.any():                                    # no usable sample at all (e.g. no glint): all NaN
        return np.full((len(ft),) + x.shape[1:], np.nan)
    src = np.maximum.accumulate(np.where(has, np.arange(len(ft)), -1)); src[src < 0] = np.argmax(has)
    if xs.ndim == 1:
        return (np.bincount(b, xs, len(ft)) / np.maximum(count, 1))[src]
    return np.stack([np.bincount(b, xs[:, j], len(ft)) / np.maximum(count, 1) for j in range(xs.shape[1])], 1)[src]
""")

code(r"""
seg0 = face_segment(rec0)
display(facemap.FrameSync & seg0)
row_t0, video_t0, cam0 = camera_times(seg0); print(cam0)
""")

md(r"""
### 8.3 Pupil and glint: the corrected eye data

The lab's rules for the eye data of the 11 drift mice (posted 2026-11-25 in #vc-lgn-representational-stability;
`v1audit.eye_rules` in the v1-drift-audit repository) are applied here exactly:

| rule | here |
|---|---|
| pupil = rim fit **set 12** (`PupilEllipseFitting`, `parameter_id = 12`); it replaces sets 4, 10 and 11 | `PUPIL_SET = 12` |
| a rejected frame is NaN (`diameter`, `theta`, `phi`); `ImageFit.frac_accepted` = fraction kept | rejected frames are never used: interpolated over, and flagged |
| glint = **set 3** (`CorrectedGlint`, `glint_param_id = 3`): use `glint_source` 1 (image) or 2 (DLC fallback); 3 = no glint, 0 = none | `GLINT_OK = (1, 2)` |
| exclude 6 short ROS-1985 recordings entirely | `EYE_EXCLUDED` (none of them is a baseline natural-image recording) |
| ROS-2210 scan9FXD1SBC: ellipses yes, angles no (two equally good eye models) | `ANGLES_EXCLUDED`: its angles are NaN |
| camera frame times on the DAQ clock | section 8.2 |

**Pupil.** Set 12 fits an ellipse to the pupil rim in the video image: 48 rays from a DISK/DLC guide centre, the
steepest bright-to-dark step on each ray, and a RANSAC ellipse through those points (`code_version` image_rim_v4.1).
The **outlier rejection** follows: rim inliers and contrast, axis range, brief temporal jumps, and a spatial gate. A
frame that fails any of these is rejected: `ellipse_dict[i]["accepted"]` is False, and `diameter`, `theta` and `phi`
are NaN. Per video frame, `ellipse_dict` holds `long_axis` (= `diameter`, px) and the centre `X0+ir`, `Y0+ir` (camera
px). A 3D eye model per recording turns the ellipses into eye-in-orbit angles: `theta` (azimuth) and `phi`
(elevation), in radians.

**Glint** (the corneal reflection of the IR light). Set 3 detects it in the image. Where that fails, it falls back to
the DLC marker minus a local offset. Re-detections that jump more than 40 px are marked source 3 and are not used.

**Gaze** = pupil centre − glint, per frame; this cancels small movements of the eye relative to the camera. Frames
without an accepted pupil or a usable glint are interpolated linearly, since the export cannot hold NaN. Per trial,
`meta/export/pupil_flags.npz` stores the fraction of interpolated camera frames in the window.

Besides the pupil–glint vector (`data/pupil_center`, which the model reads), the export stores the corrected **eye
angles** per trial in `meta/export/eye.npz`: `eye_azimuth_deg` and `eye_elevation_deg`, the mean of `theta` and `phi`
over the behaviour window, in degrees.

`PupilEllipseFitting.ImageFit.fissure_px` (the width of the eye opening) is there if you want pupil size relative to
the eye; the export keeps px, as Leon's did. `ImageFit.fissure_source` should be `animal_median` (checked).
""")

code(r"""
# DEF: pupil and glint
PUPIL_SET, GLINT_SET, GLINT_OK = 12, 3, (1, 2)        # glint_source 1 = image, 2 = DLC fallback; 3 = no glint, 0 = none
EYE_MODEL = "LE; LE_kine_eye_tracking_2024-07-17; face_video"
EYE_EXCLUDED = {"scan9FSAA6J7", "scan9FSEGIB2", "scan9FSEGKR3", "scan9FSAAD7S", "scan9FSEIG3X", "scan9FSEII8M"}  # ROS-1985 short
ANGLES_EXCLUDED = {"scan9FXD1SBC"}                    # ROS-2210: ellipses fine, eye-model angles not

def interpolate(v, ok):
    "Linear interpolation over frames where ok is False (nearest value at the ends)."
    v = np.where(ok, v, np.nan); i = np.arange(len(v)); good = np.isfinite(v)
    return np.interp(i, i[good], v[good]) if good.any() else np.full(len(v), np.nan)

def pupil_frames(rec):
    '''Per video frame: diameter (px), its frame-to-frame change, pupil-glint vector x, y (px), eye angles (deg),
    and a flag for interpolated frames. Plus provenance.'''
    if rec["scan_id"] in EYE_EXCLUDED:
        raise ValueError(f"{rec['scan_id']}: excluded from every eye analysis (lab rule of 2026-11-20)")
    q = pupil.PupilEllipseFitting & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]} \
        & {"parameter_id": PUPIL_SET, "model_name": EYE_MODEL} & 'recording_id LIKE "%face%"'
    key = q.fetch1("KEY")
    diameter, theta, phi, ell = q.fetch1("diameter", "theta", "phi", "ellipse_dict")
    diameter, theta, phi = (np.asarray(a, float) for a in (diameter, theta, phi))
    cx = np.array([e["X0+ir"] if e else np.nan for e in ell], float)
    cy = np.array([e["Y0+ir"] if e else np.nan for e in ell], float)
    glint = pupil.CorrectedGlint & {k: v for k, v in key.items() if k != "parameter_id"} & {"glint_param_id": GLINT_SET}
    if len(glint):
        gx, gy, gs = (np.asarray(a) for a in glint.fetch1("glint_x", "glint_y", "glint_source"))
    else:                                  # glint not computed for this recording: no gaze (NaN), flagged
        print(f"WARNING {rec['scan_id']}: no CorrectedGlint set {GLINT_SET}; pupil_center (gaze) is NaN")
        gx = gy = np.full(len(diameter), np.nan); gs = np.zeros(len(diameter), int)
    assert len(gs) == len(diameter), "glint and pupil fit must have one value per video frame"
    ok_pupil = np.isfinite(diameter) & np.isfinite(cx) & np.isfinite(cy)          # accepted by the outlier rejection
    ok_gaze = ok_pupil & np.isin(gs, GLINT_OK)
    ok_angles = np.isfinite(theta) & np.isfinite(phi) & (rec["scan_id"] not in ANGLES_EXCLUDED)
    d = interpolate(diameter, ok_pupil)
    nan = np.full(len(d), np.nan)
    out = dict(size=d, size_derivative=np.r_[0.0, np.diff(d)],
               gaze_x=interpolate(cx - gx.astype(float), ok_gaze), gaze_y=interpolate(cy - gy.astype(float), ok_gaze),
               azimuth=np.degrees(interpolate(theta, ok_angles)) if ok_angles.any() else nan,
               elevation=np.degrees(interpolate(phi, ok_angles)) if ok_angles.any() else nan,
               interpolated=(~ok_gaze).astype(float))
    fit = (pupil.PupilEllipseFitting.ImageFit & key).fetch1("code_version", "fissure_px", "fissure_source", "frac_accepted")
    if fit[2] != "animal_median":
        print(f"WARNING {rec['scan_id']}: fissure_source = {fit[2]} (expected animal_median)")
    info = dict(pupil_parameter_id=PUPIL_SET, glint_param_id=GLINT_SET, glint_sources_used=list(GLINT_OK), eye_model=EYE_MODEL,
                recording_id=key["recording_id"], pupil_code_version=fit[0], fissure_px=float(fit[1]), fissure_source=fit[2],
                frac_pupil_accepted=float(fit[3]), frac_pupil_rejected=float((~ok_pupil).mean()),
                frac_glint_unusable=float((~np.isin(gs, GLINT_OK)).mean()), frac_gaze_interpolated=float((~ok_gaze).mean()),
                angles="excluded (lab rule)" if rec["scan_id"] in ANGLES_EXCLUDED else "theta/phi of the set-12 3D eye model, deg",
                rejected_frames="never used: interpolated between kept frames; fraction per trial in meta/export/pupil_flags.npz")
    return out, info
""")

code(r"""
t0 = time.time(); pf0, pinfo0 = pupil_frames(rec0)
print(f"{len(pf0['size'])} video frames ({time.time()-t0:.0f} s to fetch; the per-frame ellipses are the slow part)"); print(pinfo0)
fig, ax = plt.subplots(3, 1, figsize=(10, 5), sharex=True)
sl = slice(60000, 66000); tt = video_t0[sl] - video_t0[sl][0]
for a, k, lab in zip(ax, ["size", "gaze_x", "gaze_y"], ["pupil diameter (px)", "gaze x (px)", "gaze y (px)"]):
    a.plot(tt, pf0[k][sl], lw=0.6, color="k"); a.set_ylabel(lab, fontsize=8)
ax[-1].set_xlabel("time (s), 100 s of one recording"); plt.tight_layout(); plt.show()
""")

md(r"""
### 8.4 Face motion

`roselab_facemap` holds Leon's FaceMap runs. His site runs (`facemap_paramset = 'leon_site_concat_2026'`,
`task_label = 'images'`) concatenate a site's videos so that each SVD component means the same on every day.
`FacialSignal.Trace` with `roi_no = 0` (the full frame) holds per FaceMap row the movie SVD (`mov_svd`), the motion SVD
(`mot_svd`, first 100 components stored) and the motion energy. The export uses components 0–9 of each, like Leon's.
""")

code(r"""
# DEF: face motion
N_SVD = 10

def face_frames(seg):
    tr = (facemap.FacialSignal.Trace & seg & {"roi_no": 0}).fetch1()
    return dict(mov=np.asarray(tr["mov_svd"], float)[:, :N_SVD], mot=np.asarray(tr["mot_svd"], float)[:, :N_SVD],
                energy=np.asarray(tr["motion_energy"], float).ravel())
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 9. Stimulus images (files, not in the database)

The images are the only part of the export that is not in the database. They are 49,870 grayscale JPEGs (960 × 1280)
on the lab server, in
`/datajoint-data/data/leonk/analysis/texture_resources/natural_images/imagenet_MEI_grayscale_large_subset_stretch_warped/`.
Sorted by file name, image id *k* is the *k*-th file (`files[k − 1]`). The export stores channel 0 as a
`(1, 960, 1280)` `uint8` array. Set `IMAGE_DIR` if you have a copy elsewhere. Set `WRITE_IMAGES = False` to export
everything else (the run in this notebook does that: 4,900 images per recording are 6 GB).
""")

code(r"""
# DEF: images
from PIL import Image
IMAGE_DIR = os.environ.get("DRIFT_IMAGE_DIR", "/datajoint-data/data/leonk/analysis/texture_resources/natural_images/"
                           "imagenet_MEI_grayscale_large_subset_stretch_warped")
WRITE_IMAGES = os.environ.get("DRIFT_WRITE_IMAGES", "1") == "1"
_IMAGE_FILES = None

def load_image(image_id):
    "(1, 960, 1280) uint8 array of one image id."
    global _IMAGE_FILES
    if _IMAGE_FILES is None:
        _IMAGE_FILES = sorted(f for f in os.listdir(IMAGE_DIR) if f.endswith(".jpg"))
    a = np.asarray(Image.open(os.path.join(IMAGE_DIR, _IMAGE_FILES[image_id - 1])))
    a = a[..., 2] if a.ndim == 3 else a          # channel 0 of OpenCV's BGR = blue; grayscale anyway
    return a[None].astype(np.uint8)
""")

code(r"""
if os.access(IMAGE_DIR, os.R_OK):
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.6))
    for a, i in zip(ax, tr0.image_id[:3]):
        a.imshow(load_image(int(i))[0], cmap="gray", vmin=0, vmax=255); a.set_title(f"image {i}"); a.axis("off")
    plt.show(); print(len(_IMAGE_FILES), "image files")
else:
    print("IMAGE_DIR not readable here: images will not be written")
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 10. Statistics and the folder tree

The data loader normalises with the statistics files (`max`, `mean`, `median`, `min`, `std`), stored in two flavours
as in Leon's export: `all` and `stimulus_frame`. It divides by `std.npy` and subtracts no mean.

**Responses and images: per recording**, as in Leon's export. Responses use the activity trace (`all`: every 2P frame;
`stimulus_frame`: frames inside the response windows); image statistics are over the pixels of the shown images.

**Behaviour and pupil: pooled per animal, identical in every recording**, as in release v1.5 (`DATASET.md` §2.5,
§2.10). Per-recording statistics would rescale every day to unit spread and erase the day-to-day differences in
running, arousal and gaze that the drift analysis has to attribute; drift-models' `make_pooledcentered_tree.py`
refuses a tree with them. `pooled_statistics` (below) computes, over all trials of all exported recordings of the
animal (train, validation and test):

| data | columns | stored as | scale (`std.npy`) | `mean.npy` |
|---|---|---|---|---|
| behaviour | 0 running | **minus the pooled median** (physical = stored + `centre` in `data/behavior/header.json`) | SD | mean of the stored values |
| behaviour | 1–2 pupil size, derivative | minus the pooled median | 1.4826·MAD | mean of the stored values |
| behaviour | 3–23 FaceMap | raw | SD | pooled mean (`make_pooledcentered_tree.py` subtracts it) |
| `pupil_center` | x, y | raw (physical) | 1.4826·MAD | pooled median (the centre) |

1.4826·MAD is robust to the heavy tails of the pupil traces (residual fit failures, blinks); where it is below
0.1 × SD the SD is used. Running uses the SD because its MAD is ≈ 0 (the mice stand still on most trials). Both
flavours, `all` and `stimulus_frame`, hold the same pooled values. The per-recording statistics of the 2P-frame series
are kept for reference in `meta/export/statistics_per_recording.npz` (keys `<data>/<flavour>/<stat>`; an `.npz`, because
`tools/split_dataset.py` counts every `.npy` file of a recording).

The pooled values depend on which recordings are exported together: `export_mouse` pools over the recordings it
exports. Pupil size and gaze stay in camera px rather than v1.5's eye-opening units; within an animal that ruler is a
constant, which the pooled scaling cancels.

**For drift-models:** `tools/split_dataset.py` links `data/behavior` and `meta/statistics/{behavior,pupil_center}`
from this tree unchanged. Then run `analyses/make_pooledcentered_tree.py` on the split tree, and train with
`behavior_components` 0–23 and `behavior_dim` 24 (the standard model's 24 columns, section 8).

The tree, one folder per recording `<mouse>_<YYYY-MM-DD>_<scan_id>` (trial *i* = file `i.npy`):

```
config.json                              {"links": {}}
data/images/i.npy                        (1, 960, 1280) uint8
data/responses/i.npy                     (n_neurons,) float64
data/behavior/i.npy                      (24,) float32, columns as in section 8
data/pupil_center/i.npy                  (2,) pupil-glint vector, px
data/*/header.json                       what the files hold, with provenance
meta/trials/*.npy                        per trial: frame_image_id, tiers, frame_trial_ts, trial_idx, … (as Leon's)
meta/neurons/*.npy                       per neuron: unit_ids (mask), global_unit_ids (cell_index), coordinates, flags
meta/statistics/<data>/{all,stimulus_frame}/{max,mean,median,min,std}.npy
meta/export/statistics_per_recording.npz behaviour and pupil statistics of this recording alone (reference)
meta/export/pupil_flags.npz              trial_interp_frac
meta/export/eye.npz                      eye angles per trial (deg)
meta/export/provenance.json              every table, parameter and choice behind this folder
```

New beside Leon's files: `meta/neurons/cell_motor_coordinates_aligned.npy`, `roi_qc_rejected.npy`,
`tracked_in_all_sessions.npy`, `meta/export/eye.npz` and `meta/export/provenance.json`. `cell_motor_coordinates.npy` now holds the
recording's own ROI centres (Leon's held the registered ones, which are now in `…_aligned`), as the drift-model
requirements ask (`working-notes/rose-lab-export-requirements.md`, item 6).
""")

code(r"""
# DEF: build one recording
STATS = {"max": np.nanmax, "mean": np.nanmean, "median": np.nanmedian, "min": np.nanmin, "std": np.nanstd}
BEHAVIOR_FIELDS = (["running_speed", "pupil_size", "pupil_size_derivative"]
                   + [f"face_movie_SVD_component_{j}" for j in range(N_SVD)]
                   + [f"face_motion_SVD_component_{j}" for j in range(N_SVD)] + ["face_motion_energy"])

def build_recording(mouse, rec, run_id, roi_group_ok=None, verbose=True):
    "Everything of one recording, as arrays in memory (nothing written)."
    t0 = time.time(); say = (lambda *a: print(f"  [{time.time()-t0:5.0f} s]", *a)) if verbose else (lambda *a: None)
    cur = curation_of(rec); cells = cells_of(cur)
    ft = frame_times_2p(rec); tr = image_trials(rec, ft)
    n = int(tr.off_frame[0] - tr.on_frame[0] + 2)
    act = activity(cur)
    assert act.shape == (len(cells), len(ft)), (act.shape, len(cells), len(ft))
    rwin, bwin, rdesc, bdesc = windows(tr, ft, n)
    assert rwin.max() < len(ft) and bwin.max() < len(ft)
    responses = act[:, rwin].mean(-1).T
    stim_frames = np.unique(bwin)                      # behaviour and pupil statistics: frames of the behaviour windows
    stats_resp = {"all": {k: f(act, axis=1) for k, f in STATS.items()},
                  "stimulus_frame": {k: f(act[:, rwin].reshape(len(cells), -1), axis=1) for k, f in STATS.items()}}
    del act; say("responses", responses.shape)
    gid, aligned, gsrc = global_ids(run_id, cur, cells, roi_group_ok)
    # behaviour, all as 2P-frame series
    run = running_speed(rec, ft); say("running")
    seg = face_segment(rec); row_t, video_t, cam = camera_times(seg)
    fm = face_frames(seg); say("face motion", cam["sync_method"])
    pf, pinfo = pupil_frames(rec); say("pupil")
    nv = min(len(pf["size"]), len(video_t)); vt = video_t[:nv]
    series = np.column_stack([run, to_2p(pf["size"][:nv], vt, ft), to_2p(pf["size_derivative"][:nv], vt, ft),
                              to_2p(fm["mov"], row_t, ft), to_2p(fm["mot"], row_t, ft), to_2p(fm["energy"], row_t, ft)])
    gaze = np.column_stack([to_2p(pf["gaze_x"][:nv], vt, ft), to_2p(pf["gaze_y"][:nv], vt, ft)])
    angles = (np.column_stack([to_2p(pf["azimuth"][:nv], vt, ft), to_2p(pf["elevation"][:nv], vt, ft)])
              if np.isfinite(pf["azimuth"]).any() else np.full((len(ft), 2), np.nan))
    interp = to_2p(pf["interpolated"][:nv], vt, ft)
    behavior_trials = series[bwin].mean(1).astype(np.float32)
    pupil_trials = gaze[bwin].mean(1)
    s = (session.Session * subject.Subject * subject.Line & {"session_id": rec["session_id"]}).fetch1()
    area = (scan.ScanLocation & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]}).fetch1("anatomical_location")
    on, off = tr.on_frame.to_numpy(), tr.off_frame.to_numpy()
    pre_blank = np.r_[ft[on[0]], ft[on[1:]] - ft[off[:-1]]]   # first: time of the first onset frame (as Leon's)
    return dict(
        mouse=mouse, rec=rec, cur=cur, n=n, date=str(s["session_datetime"])[:10], line=s["line_name"], area=area,
        cells=cells, global_ids=gid, aligned=aligned, global_source=gsrc, cellreg_run_id=run_id,
        trials=tr, frame_trial_ts=ft[on], pre_blank=pre_blank, presentation=ft[off] - ft[on],
        responses=responses, behavior=behavior_trials, pupil_center=pupil_trials,
        trial_interp_frac=interp[bwin].mean(1), eye_angles=angles[bwin].mean(1),
        stats={"responses": stats_resp,
               "behavior": {"all": {k: f(series, axis=0).astype(np.float32) for k, f in STATS.items()},
                            "stimulus_frame": {k: f(series[stim_frames], axis=0).astype(np.float32) for k, f in STATS.items()}},
               "pupil_center": {"all": {k: f(gaze, axis=0) for k, f in STATS.items()},
                                "stimulus_frame": {k: f(gaze[stim_frames], axis=0) for k, f in STATS.items()}}},
        provenance=dict(camera=cam, pupil=pinfo, curation=cur, trace=TRACE, response_window=rdesc,
                        behavior_window=bdesc, n_frames_window=n, onset_source=ONSET_SOURCE,
                        running="wheel_pos angle (100 Hz), gradient x 59.84/360 cm/s, not filtered, at 2P frame times",
                        facemap=dict(paramset=FACEMAP_PARAMSET, task_label=FACEMAP_LABEL, roi_no=0, n_components=N_SVD),
                        cellreg=dict(cellreg_run_id=run_id, global_id_source=gsrc)))
""")

code(r"""
# DEF: pooled behaviour and pupil statistics of an animal
MAD_TO_SD = 1.4826
ROBUST_COLUMNS = (1, 2)            # pupil size and its derivative: 1.4826 MAD; running and FaceMap: SD
N_CENTRED = 3                      # behaviour columns 0-2 are stored minus the pooled median

def _robust_scale(x):
    "1.4826 MAD over finite values; the SD where the MAD is below 0.1 SD."
    x = x[np.isfinite(x)]
    mad, sd = MAD_TO_SD * np.median(np.abs(x - np.median(x))), np.std(x)
    return float(mad if mad >= 0.1 * sd else sd)

def pooled_statistics(built):
    '''One set of behaviour and pupil statistics for all recordings of an animal, over all their trials.
    Returns the centre subtracted from behaviour columns 0-2 and the statistics files (the same for every recording).'''
    B = np.concatenate([b["behavior"] for b in built]).astype(float)
    P = np.concatenate([b["pupil_center"] for b in built]).astype(float)
    sb = {k: f(B, axis=0) for k, f in STATS.items()}
    sp = {k: f(P, axis=0) for k, f in STATS.items()}
    centre = np.zeros(B.shape[1]); centre[:N_CENTRED] = sb["median"][:N_CENTRED]
    beh = {k: (v - centre) for k, v in sb.items() if k != "std"}          # statistics of the stored (centred) values
    beh["std"] = sb["std"].copy()
    for j in ROBUST_COLUMNS:
        beh["std"][j] = _robust_scale(B[:, j])
    pup = dict(sp, mean=sp["median"], std=np.array([_robust_scale(P[:, 0]), _robust_scale(P[:, 1])]))
    beh = {k: v.astype(np.float32) for k, v in beh.items()}
    return dict(centre=centre.astype(np.float32), behavior=beh, pupil_center=pup,
                n_trials=len(B), recordings=[b["rec"]["scan_id"] for b in built])
""")

code(r"""
# DEF: write one recording
def _save(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True); np.save(path, arr)

def _json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

def write_recording(r, root, pooled, tracked=None, write_images=None):
    '''Write one recording's folder. pooled = pooled_statistics() of the animal's exported recordings;
    tracked = bool per neuron (cell present in every exported recording).'''
    write_images = WRITE_IMAGES if write_images is None else write_images
    stored_behavior = (r["behavior"] - pooled["centre"]).astype(np.float32)   # columns 0-2 centred, 3+ raw
    d = os.path.join(root, f"{r['mouse']}_{r['date']}_{r['rec']['scan_id']}")
    tr, cells, nn, nt = r["trials"], r["cells"], len(r["cells"]), len(r["trials"])
    _json(f"{d}/config.json", {"links": {}})
    img_stats = None
    if write_images and os.access(IMAGE_DIR, os.R_OK):
        acc = []
        for i, k in enumerate(tr.image_id):
            im = load_image(int(k)); _save(f"{d}/data/images/{i}.npy", im); acc.append(im.ravel()[::97])
        px = np.concatenate(acc).astype(float)
        img_stats = {k: f(px) for k, f in STATS.items()}
    for i in range(nt):
        _save(f"{d}/data/responses/{i}.npy", r["responses"][i])
        _save(f"{d}/data/behavior/{i}.npy", stored_behavior[i])
        _save(f"{d}/data/pupil_center/{i}.npy", r["pupil_center"][i])
    _json(f"{d}/data/responses/header.json", {"description": "Frame-averaged neuronal responses per trial (n_neurons,).",
          "n_neurons": nn, "trace_type": f"imaging.Activity.Trace, extraction_method={TRACE}",
          "averaging": f"mean over 2P frames {r['provenance']['response_window']}, n = {r['n']}"})
    _json(f"{d}/data/behavior/header.json", {"description": "Behaviour per trial, mean over the behaviour window (float32).",
          "window": r["provenance"]["behavior_window"], "fields": {str(i): f for i, f in enumerate(BEHAVIOR_FIELDS)},
          "units": {"running_speed": "cm/s", "pupil_size": "camera px (long axis)", "pupil_size_derivative": "px per camera frame"},
          "centre": {BEHAVIOR_FIELDS[j]: float(pooled["centre"][j]) for j in range(N_CENTRED)},
          "storage": f"columns 0-{N_CENTRED - 1} stored minus the animal's pooled median (physical = stored + centre); "
                     f"columns {N_CENTRED}-{len(BEHAVIOR_FIELDS) - 1} raw",
          "statistics": {"pooled_over": "all trials of all exported recordings of the animal; identical in every recording",
                         "n_trials": pooled["n_trials"], "recordings": pooled["recordings"],
                         "std": "SD for running and FaceMap; 1.4826 MAD for pupil size and derivative (SD if MAD < 0.1 SD)",
                         "mean": "mean of the stored values (columns 3+: the pooled mean to subtract before training)",
                         "per_recording": "meta/export/statistics_per_recording.npz, keys behavior/<flavour>/<stat>"},
          "drift_models": {"behavior_components": list(range(len(BEHAVIOR_FIELDS))), "behavior_dim": len(BEHAVIOR_FIELDS),
                           "v1_5_columns": [0, 1, 2, *range(3, 13), *range(503, 513), 1003],
                           "before_training": "analyses/make_pooledcentered_tree.py on the split tree"}})
    _json(f"{d}/data/pupil_center/header.json", {"description": "Pupil-glint vector per trial (px).", "coordinate_type": "pixel",
          "fields": {"0": "pupil_glint_x_px", "1": "pupil_glint_y_px"}, "source": r["provenance"]["pupil"],
          "statistics": {"pooled_over": "all trials of all exported recordings of the animal; identical in every recording",
                         "mean": "pooled median (the centre)", "std": "1.4826 MAD per axis (SD if MAD < 0.1 SD)",
                         "per_recording": "meta/export/statistics_per_recording.npz, keys pupil_center/<flavour>/<stat>"},
          "interpolation_flags": "meta/export/pupil_flags.npz: trial_interp_frac",
          "eye_angles": "meta/export/eye.npz: eye_azimuth_deg, eye_elevation_deg per trial (set-12 3D eye model)"})
    _json(f"{d}/data/images/header.json", {"description": "Stimulus images.", "shape": "(n_channels, height, width)",
          "image_type": "stretch_warped", "color_format": "grayscale", "written": bool(img_stats)})
    # trials
    T = f"{d}/meta/trials"
    for name, arr in [("album", np.full(nt, "single", "U100")), ("animal_id", np.full(nt, r["mouse"], "U100")),
                      ("condition_hash", np.full(nt, "-1", "U100")),
                      ("frame_image_class", np.full(nt, "imagenet_grayscale_subset_stretch_warped", "U100")),
                      ("frame_image_id", tr.frame_image_id.to_numpy().astype(str)), ("frame_image_number", tr.image_id.to_numpy()),
                      ("frame_last_flip", np.full(nt, 69.0)), ("frame_pre_blank_period", r["pre_blank"]),
                      ("frame_presentation_time", r["presentation"]), ("frame_trial_ts", r["frame_trial_ts"]),
                      ("scan_idx", np.full(nt, r["rec"]["scan_id"])), ("session", np.full(nt, r["rec"]["session_id"], "U100")),
                      ("tiers", tr.tier.to_numpy().astype("U100")), ("trial_idx", np.arange(nt, dtype=float))]:
        _save(f"{T}/{name}.npy", arr)
    _json(f"{T}/header.json", {"n_trials": nt, "tier_definition": {"test": "image_id <= 100", "validation": "101-623", "train": "> 623"}})
    # neurons
    N = f"{d}/meta/neurons"
    tracked = np.zeros(nn, bool) if tracked is None else tracked
    for name, arr in [("animal_ids", np.full(nn, r["mouse"], "U100")), ("animal_strain", np.full(nn, r["line"], "U100")),
                      ("area", np.full(nn, r["area"], "U100")), ("layer", np.full(nn, "L2/3", "U100")),
                      ("scan_idx", np.full(nn, r["rec"]["scan_id"], "U100")), ("sessions", np.full(nn, r["rec"]["session_id"], "U100")),
                      ("unit_ids", cells["mask"].to_numpy()), ("global_unit_ids", r["global_ids"]),
                      ("cell_motor_coordinates", cells[["mask_center_x", "mask_center_y"]].to_numpy(float)),
                      ("cell_motor_coordinates_aligned", r["aligned"]), ("roi_qc_rejected", cells["roi_qc_rejected"].to_numpy()),
                      ("tracked_in_all_sessions", tracked)]:
        _save(f"{N}/{name}.npy", arr)
    _json(f"{N}/header.json", {"n_neurons": nn, "unit_ids": "Segmentation.Mask.mask (soma, Leon's curation)",
          "global_unit_ids": "CellReg cell_index (-1 = no cell)", "cellreg_run_id": r["cellreg_run_id"],
          "global_id_source": r["global_source"], "cell_motor_coordinates": "ROI centre in this recording (px)",
          "cell_motor_coordinates_aligned": "CellReg registered centroid (px, common frame of the site)"})
    # statistics
    S = f"{d}/meta/statistics"
    for flavour, vals in r["stats"]["responses"].items():
        for k, v in vals.items():
            _save(f"{S}/responses/{flavour}/{k}.npy", np.asarray(v))
    for kind in ("behavior", "pupil_center"):
        for flavour in ("all", "stimulus_frame"):
            for k, v in pooled[kind].items():
                _save(f"{S}/{kind}/{flavour}/{k}.npy", np.asarray(v))
    os.makedirs(f"{d}/meta/export", exist_ok=True)       # an .npz, not .npy files: split_dataset.py counts every .npy
    np.savez(f"{d}/meta/export/statistics_per_recording.npz",
             **{f"{kind}/{flavour}/{k}": np.asarray(v) for kind in ("behavior", "pupil_center")
                for flavour, vals in r["stats"][kind].items() for k, v in vals.items()})
    if img_stats:
        for flavour in ("all", "stimulus_frame"):
            for k, v in img_stats.items():
                _save(f"{S}/images/{flavour}/{k}.npy", np.asarray(v))
    os.makedirs(f"{d}/meta/export", exist_ok=True)
    np.savez(f"{d}/meta/export/pupil_flags.npz", trial_interp_frac=r["trial_interp_frac"])
    np.savez(f"{d}/meta/export/eye.npz", eye_azimuth_deg=r["eye_angles"][:, 0], eye_elevation_deg=r["eye_angles"][:, 1])
    _json(f"{d}/meta/export/provenance.json", dict(r["provenance"], exported=time.strftime("%Y-%m-%d %H:%M"),
          database_query_notebook="adamacs_ingest notebooks/23_drift_export_from_datajoint.ipynb"))
    return d
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 11. Export one recording, step by step

`build_recording` runs sections 4–8 for one recording and keeps the arrays in memory. `write_recording` writes the
folder. On this server one recording takes about 2.5 minutes; most of it is fetching 300,000 per-frame pupil ellipses.
""")

code(r"""
EXPORT_ROOT = os.path.expanduser(os.environ.get("DRIFT_EXPORT_ROOT", "~/drift_export_rose"))
print("export root:", EXPORT_ROOT, "| write images:", WRITE_IMAGES)
r0 = build_recording("ROS-1841", rec0, run0)
print({k: (v.shape if hasattr(v, "shape") else v) for k, v in r0.items() if k in ("responses", "behavior", "pupil_center", "global_ids")})
pd.DataFrame(r0["behavior"], columns=BEHAVIOR_FIELDS).iloc[:, [0, 1, 2, 3, 13, 23]].describe().round(2)
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 12. Export a whole mouse; tracked neurons

`export_mouse` builds every recording of a mouse, marks the neurons whose `cell_index` is present in **all** of the
mouse's recordings (`tracked_in_all_sessions`, the "global" neurons of the drift model; the others are "local"),
computes the animal's pooled behaviour and pupil statistics over all of them (section 10), and writes the folders.
""")

code(r"""
# DEF: export a mouse
def export_mouse(mouse, root=None, write=True, verbose=True):
    root = root or EXPORT_ROOT
    recs = recordings_of(mouse); run_id = cellreg_run(mouse)
    curs = [curation_of(x) for x in recs]
    unresolved = [c for c in curs if run_members(run_id, c)[0] is None]
    rg_ok = roi_group_carries_run(run_id, curs) if unresolved else None
    if verbose:
        print(f"{mouse}: {len(recs)} recordings, CellReg run {run_id[:12]}, {len(unresolved)} unresolved column(s)"
              + (f", roi_group carries the run: {rg_ok}" if unresolved else ""))
    built = []
    for x in recs:
        if verbose: print(" ", x["scan_id"])
        built.append(build_recording(mouse, x, run_id, rg_ok, verbose=False))
    common = set.intersection(*[set(b["global_ids"][b["global_ids"] >= 0]) for b in built])
    pooled = pooled_statistics(built)
    folders = []
    for b in built:
        b["tracked"] = np.isin(b["global_ids"], list(common))
        if write:
            folders.append(write_recording(b, root, pooled, b["tracked"]))
    if verbose:
        print(f"  {len(common)} cells tracked in all {len(built)} recordings; neurons per recording:",
              [len(b["cells"]) for b in built])
        print(f"  pooled over {pooled['n_trials']} trials: centre (running, pupil size, derivative) =",
              np.round(pooled["centre"][:N_CENTRED], 3), "| behaviour std[:3] =", np.round(pooled["behavior"]["std"][:3], 3),
              "| pupil_center std =", np.round(pooled["pupil_center"]["std"], 2))
    return built, folders, pooled
""")

code(r"""
t0 = time.time()
built1841, folders1841, pooled1841 = export_mouse("ROS-1841")
print(f"{time.time()-t0:.0f} s; first folder: {os.path.basename(folders1841[0])}")
print(sorted(os.listdir(folders1841[0] + "/meta/neurons")))
""")

md(r"""
**Check the written statistics.** What drift-models relies on: the behaviour and pupil statistics are the same file
contents in every recording, the stored behaviour plus the header's centre gives back the physical values, and columns
0–2 arrive centred on the animal's median.
""")

code(r"""
def _stat(folder, kind, k):
    return np.load(f"{folder}/meta/statistics/{kind}/all/{k}.npy")

same = {f"{kind}/{k}": all(np.array_equal(_stat(f, kind, k), _stat(folders1841[0], kind, k), equal_nan=True) for f in folders1841)
        for kind in ("behavior", "pupil_center") for k in STATS}
print("identical in all", len(folders1841), "recordings:", all(same.values()), {k: v for k, v in same.items() if not v})
roundtrip = []
for b, f in zip(built1841, folders1841):
    stored = np.stack([np.load(f"{f}/data/behavior/{i}.npy") for i in range(len(b["trials"]))])
    centre = np.array(list(json.load(open(f"{f}/data/behavior/header.json"))["centre"].values()))
    phys = stored.astype(float); phys[:, :N_CENTRED] += centre
    roundtrip.append(np.nanmax(np.abs(phys - b["behavior"])))
print("max |stored + centre - physical|:", f"{max(roundtrip):.2g}")
allstored = np.concatenate([np.stack([np.load(f"{f}/data/behavior/{i}.npy") for i in range(len(b["trials"]))])
                            for b, f in zip(built1841, folders1841)])
print("pooled median of stored columns 0-2 (should be ~0):", np.round(np.nanmedian(allstored[:, :N_CENTRED], axis=0), 6))
print("std.npy, behaviour 0-2:", _stat(folders1841[0], "behavior", "std")[:3], "| pupil_center:", _stat(folders1841[0], "pupil_center", "std"))
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 13. Cross-check against Leon's export

Leon's export of the same recordings is on the lab server (`/datajoint-data/data/leonk/analysis/inception_loops_input`,
one folder per recording). For every ROS-1841 recording we compare each array:

* identical by construction: unit ids, global ids, image ids, tiers, trial times, responses;
* close: the aligned coordinates (the same CellReg centroids, stored rounded in the database);
* different on purpose: running (unfiltered, cm/s), pupil and gaze (rim fit set 12 and glint
  set 3 instead of the DLC-marker fit and the DLC glint). FaceMap is identical where the camera frame times and window
  equal Leon's; the correlation shows how much the window shift changes it.
""")

code(r"""
# DEF: cross-check
LEON_EXPORT = os.environ.get("DRIFT_LEON_EXPORT", "/datajoint-data/data/leonk/analysis/inception_loops_input")

def compare_with_leon(b):
    d = os.path.join(LEON_EXPORT, f"{b['mouse']}_{b['date']}_{b['rec']['scan_id']}")
    L = lambda p: np.load(f"{d}/{p}", allow_pickle=True)
    nt = len(b["trials"])
    lr = np.stack([np.load(f"{d}/data/responses/{i}.npy") for i in range(nt)])
    lb = np.stack([np.load(f"{d}/data/behavior/{i}.npy") for i in range(nt)])
    lp = np.stack([np.load(f"{d}/data/pupil_center/{i}.npy") for i in range(nt)])
    lid = np.array([image_number(s) for s in L("meta/trials/frame_image_id.npy")])
    r = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    lag = window_index(b["trials"].on_frame, 0, b["n"])      # Leon's behaviour window, for the FaceMap check
    return dict(
        scan=b["rec"]["scan_id"], trials=nt, neurons=len(b["cells"]),
        unit_ids=bool(np.array_equal(L("meta/neurons/unit_ids.npy"), b["cells"]["mask"])),
        global_ids=bool(np.array_equal(L("meta/neurons/global_unit_ids.npy"), b["global_ids"])), global_source=b["global_source"],
        coords_max_px=float(np.nanmax(np.abs(L("meta/neurons/cell_motor_coordinates.npy") - b["aligned"]))),
        image_ids=bool(np.array_equal(lid, b["trials"].image_id)), tiers=bool(np.array_equal(L("meta/trials/tiers.npy"), b["trials"].tier)),
        trial_ts=bool(np.allclose(L("meta/trials/frame_trial_ts.npy"), b["frame_trial_ts"])),
        responses_max_rel=float(np.abs(lr - b["responses"]).max() / np.abs(lr).max()),
        r_running=r(lb[:, 0], b["behavior"][:, 0]), r_pupil_size=r(lb[:, 1], b["behavior"][:, 1]),
        r_pupil_deriv=r(lb[:, 2], b["behavior"][:, 2]), r_face_mov0=r(lb[:, 3], b["behavior"][:, 3]),
        r_face_mot0=r(lb[:, 13], b["behavior"][:, 13]), r_energy=r(lb[:, 23], b["behavior"][:, 23]),
        r_gaze_x=r(lp[:, 0], b["pupil_center"][:, 0]), r_gaze_y=r(lp[:, 1], b["pupil_center"][:, 1]),
        camera=b["provenance"]["camera"]["sync_method"])
""")

code(r"""
if os.access(LEON_EXPORT, os.R_OK):
    check = pd.DataFrame([compare_with_leon(b) for b in built1841]).set_index("scan")
    pd.set_option("display.width", 250); display(check.round(4))
else:
    print("Leon's export is not readable from here")
""")

code(r"""
b = built1841[0]; d = os.path.join(LEON_EXPORT, f"{b['mouse']}_{b['date']}_{b['rec']['scan_id']}")
if os.access(d, os.R_OK):
    lb = np.stack([np.load(f"{d}/data/behavior/{i}.npy") for i in range(len(b["trials"]))])
    lp = np.stack([np.load(f"{d}/data/pupil_center/{i}.npy") for i in range(len(b["trials"]))])
    pairs = [(lb[:, 0], b["behavior"][:, 0], "running (Leon deg/s vs cm/s)"), (lb[:, 1], b["behavior"][:, 1], "pupil size (px)"),
             (lb[:, 3], b["behavior"][:, 3], "face movie SVD 0"), (lb[:, 23], b["behavior"][:, 23], "face motion energy"),
             (lp[:, 0], b["pupil_center"][:, 0], "gaze x (px)"), (lp[:, 1], b["pupil_center"][:, 1], "gaze y (px)")]
    fig, ax = plt.subplots(1, 6, figsize=(15, 2.6))
    for a, (x, y, lab) in zip(ax, pairs):
        a.plot(x, y, ".", ms=1, alpha=0.3, color="k"); a.set_title(lab, fontsize=8); a.set_xlabel("Leon", fontsize=7); a.set_ylabel("here", fontsize=7)
    plt.suptitle(f"{b['rec']['scan_id']}: one point per trial", fontsize=9); plt.tight_layout(); plt.show()
""")

md(r"""
**Reading the table.** Unit ids, global ids, image ids, tiers and trial times are identical, and the responses agree to
float precision: the neural side of the export is Leon's.

The behaviour differs on purpose:
* **Running** correlates less than the other columns: here it is the unfiltered wheel speed, Leon's is a 2.5-s box ahead
  of each sample (one trial late, section 8.1), and the unit is cm/s instead of deg/s.
* **FaceMap** columns are identical (r = 1.000) except in recordings whose camera frame times differ from Leon's and in
  the 15 segments whose 4-frame row shift is corrected.
* **Pupil size** agrees at r ≈ 0.97–0.99. Here the rim fit and its outlier rejection replace his ellipse on the DLC
  markers.
* **The pupil–glint vector** changes most: the corrected glint (set 3, image detection) replaces the DLC `IR`
  marker. Across the cohort, x correlates at a median r = 0.97 and y at r = 0.83. In some mice y falls below 0.5
  (ROS-2210, ROS-2356, ROS-2359): there the DLC glint is noisy or jumps, which the image glint corrects (lab QC of
  2026-11-25: glint jumps > 40 px went from 18,338 frames to 36).

Pupil and face motion come from the same eye/face movie, so they always share one set of camera frame times. Where
these frame times differ from Leon's (start-anchored, section 8.2: ROS-1881 scan9FPZHKKB and scan9FQ1UYJD, ROS-1912
scan9FQACAG8, ROS-2356 scan9G2HLHF1), FaceMap and pupil both correlate lower. Leon's values there were 0.13–0.72 s
displaced; the new ones are on time.
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 14. Export all 11 mice

The same loop for the whole cohort. About 2.5 minutes per recording (117 recordings: ~5 h), plus the images if
written. It is not run in this notebook; set `RUN_ALL = True`, or run it as a script.

```python
for mouse in SITES:
    export_mouse(mouse)
```

Cross-check over all 117 recordings (run on 2026-12-01 with the code above and the final settings: Leon's curations,
responses and behaviour on `[on+3, on+3+n)`, unfiltered running; writing nothing):

| mouse | recordings | ids, tiers, times identical | responses max rel. diff | global id source | tracked in all | camera clock | r running | r pupil size | r face mov 0 | r gaze x / y |
|---|---|---|---|---|---|---|---|---|---|---|
| ROS-1841 | 11 | 11/11 | 0e+00 | run 10, roi_group 1 | 103 | events 10, gate rule 1 | 0.69–0.81 | 0.97–0.99 | 0.99–1.00 | 0.73–0.99 / 0.71–0.92 |
| ROS-1881 | 11 | 11/11 | 0e+00 | run 11 | 261 | events 8, start-anchored 2, gate rule 1 | 0.64–0.81 | 0.44–0.98 | 0.87–1.00 | 0.12–0.99 / 0.27–0.89 |
| ROS-1907 | 11 | 11/11 | 0e+00 | run 11 | 196 | events 11 | 0.28–0.91 | 0.95–0.99 | 0.99–1.00 | 0.90–0.99 / 0.55–0.93 |
| ROS-1912 | 11 | 11/11 | 0e+00 | run 11 | 119 | events 10, start-anchored 1 | 0.66–0.88 | 0.96–0.99 | 0.93–1.00 | 0.91–0.99 / 0.67–0.92 |
| ROS-1985 | 7 | 7/7 | 0e+00 | run 6, roi_group 1 | 276 | events 7 | 0.69–0.85 | 0.96–0.99 | 0.99–1.00 | 0.86–0.99 / 0.70–0.93 |
| ROS-2209 | 11 | 11/11 | 0e+00 | run, earlier curation† 11 | 248 | events 11 | 0.83–0.87 | 0.94–0.98 | 1.00–1.00 | 0.73–0.99 / 0.76–0.92 |
| ROS-2210 | 11 | 11/11 | 0e+00 | run, earlier curation† 11 | 149 | events 11 | 0.74–0.84 | 0.80–0.95 | 0.99–1.00 | 0.45–0.97 / -0.39–0.83 |
| ROS-2328 | 11 | 11/11 | 0e+00 | run 10, run, other curation† 1 | 107 | events 11 | 0.70–0.88 | 0.94–0.99 | 0.98–1.00 | 0.81–0.98 / 0.78–0.96 |
| ROS-2356 | 11 | 11/11 | 0e+00 | run 10, run, earlier curation† 1 | 166 | gate rule 8, events 2, start-anchored 1 | 0.77–0.90 | 0.93–0.98 | 0.98–1.00 | 0.65–0.98 / 0.19–0.53 |
| ROS-2357 | 11 | 11/11 | 0e+00 | run 10, run, other curation† 1 | 136 | gate rule 11 | 0.63–0.73 | 0.97–0.99 | 0.99–0.99 | 0.88–0.99 / 0.88–0.93 |
| ROS-2359 | 11 | 11/11 | 0e+00 | run 7, run, other curation† 4 | 288 | gate rule 8, events 3 | 0.63–0.86 | 0.95–0.99 | 0.99–0.99 | 0.50–0.99 / -0.14–0.94 |

† the run registered another curation of the recording whose ROIs are pixel-identical (only the soma classification
differs); checked in the database by `run_members`. `roi_group` only where the run's column is not tied to a curation
(section 7), checked against the run. "ids, tiers, times identical": unit ids, global ids, image ids, tiers and trial
times all equal Leon's. "tracked in all" equals Leon's count of global neurons for every mouse. Correlations are over
trials (4,900 per recording), this export vs his. **Running** compares our unfiltered speed on `[on+3, on+3+n)` with his
2.5-s box ahead of each sample on `[on, on+n)`, hence the wide range; our running best matches his one trial later in
117/117 recordings (his 1.25-s lead, section 8.1). **Face motion** is below 1 only through the window (`[on+3]` vs his
`[on]`) and the recordings whose camera frame times differ from his (start-anchored; pupil and face motion come from
one movie and shift together there). Gaze is NaN for ROS-2328 scan9G1OFAV9 (set 3 rejected its glint,
section 16).
""")

code(r"""
RUN_ALL = False
if RUN_ALL:
    for mouse in SITES:
        export_mouse(mouse)
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 15. Moving gratings

The drift model is also compared with **drifting-grating responses** (drift-model requirements, item 9). Each
imaging day has a grating recording beside the natural-image one: 12 directions × 15 repeats. Gratings are exported
**on their own**, as in Leon's `61_Leon_MovingGratings_Export`. They have their own CellReg run and their own
tracked neurons, with no link to the natural-image ids. Per mouse, the section writes `<root>/<mouse>_gratings/`:

| file | content |
|---|---|
| `<mouse>_MG_results.npy` | float64 (grating session, neuron, direction, trial, channel): channel 0 = stimulus, 1 = control (Leon's layout) |
| `<mouse>_MG_behavior.npz` | `orientations`, `scans`, `grating_global_ids` (the neuron axis), `masks`, `roi_qc_rejected`, behaviour per (session, direction, trial), provenance |
| `scan days.tsv` | each grating session with the natural-image session of the same day and the day number |

**Neurons** follow Leon's rule (`get_indices` → `neuron_only_indices`): the CellReg cells present **and soma in
every** grating recording of the site, in ascending `cell_index`. They come from the **`<site>_Gratings_CR`**
CellReg run:
* the newest such run of the mouse;
* except ROS-1907, where Leon's file used the 2024-10-08 run (`LEON_GRATING_RUNS`).

Membership is read as in section 7: `CellRegResult.Member`, a pixel-identical earlier curation, or `roi_group` for
an unresolved column, after checking that `roi_group` carries the run. The curation of each recording is pinned in
`LEON_GRATING_CURATIONS` (`curation_of`): the latest one, as in Leon's `define_scans`, which reproduces his files.

**Responses** come straight from `roselab_responsiveness`: `Readout.Cell` with `trace_source = 'oasis'`,
`event_selector = 'gratings'`, `readout_idx = 2`. This is Leon's grating read-out (`get_t_activity`, offset 0):
* `trial_resp`: OASIS mean over frames [on, on + n);
* `trial_base`: the same length ending one frame before onset, [on − n − 1, on − 1);
* n = off − on + 2 of the first trial; DataJoint event times.

Trials are ordered by onset (`EventSet.Onset.onset_idx`) and grouped by direction label, repeats in onset order.

**Direction labels.** `orientations` holds the stored labels L (Bonsai `Moving_Gratings:<L>`): the motion direction,
clockwise. The agreed tuning angle is θ = (90 − L) mod 360, and the bar orientation is (90 − L) mod 180.

**Behaviour** per (session, direction, trial), over the same window [on, on + n), with the corrections of section 8.
These replace Leon's `speed`, `pupil_*` and `facemotion_*`:
* `speed_cm_s`;
* `pupil_size_px` and `pupil_delta_size_px` (set 12);
* `pupil_minus_glint_x_px` and `pupil_minus_glint_y_px` (glint set 3);
* `eye_azimuth_deg` and `eye_elevation_deg`;
* `face_motion_energy`, from FaceMap's grating site run;
* `gaze_interp_frac`.
""")

code(r"""
# DEF: gratings
DIRECTIONS = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
N_REPEATS = 15
GRATING_KEY = {"trace_source": "oasis", "event_selector": "gratings", "readout_idx": 2}
LEON_GRATING_RUNS = {"ROS-1907": "f791ab4d19fa"}   # Leon's MG file (2026-07-28) used this run, not the newest

def grating_recordings(mouse):
    "The grating baseline recordings of the mouse's site, in recording order (Leon's selection with 'Gratings')."
    site_sessions = session.SessionSameSite & {"same_site_id": SITES[mouse]}
    q = (session.Session * scan.Scan * event.BehaviorRecording & site_sessions
         & 'scan_notes LIKE "%Gratings%"' & 'scan_notes NOT LIKE "%Do not use!%"'
         & 'recording_notes LIKE "%baseline%"')
    return q.fetch("session_id", "scan_id", "subject", "session_datetime", as_dict=True, order_by="session_datetime")

def grating_cellreg_run(mouse):
    "The '<site>_Gratings_CR' run of the mouse: Leon's where it differs from the newest, else the newest."
    q = cellreg.CellRegRun & {"subject": mouse} & f'result_file LIKE "%{SITES[mouse]}_Gratings_CR/%"'
    if mouse in LEON_GRATING_RUNS:
        q &= f'cellreg_run_id LIKE "{LEON_GRATING_RUNS[mouse]}%"'
    return q.fetch("cellreg_run_id", order_by="result_file_mtime DESC", limit=1)[0]

def grating_neurons(mouse, run_id=None):
    "(tracked cell_index list, per recording {cell_index: mask}, curations, run id, id source per recording)."
    recs = grating_recordings(mouse); run_id = run_id or grating_cellreg_run(mouse)
    curs = [curation_of(x) for x in recs]
    unresolved = [c for c in curs if run_members(run_id, c)[0] is None]
    rg_ok = roi_group_carries_run(run_id, curs) if unresolved else None
    per, src = [], []
    for c in curs:
        cl = cells_of(c); g, _, s = global_ids(run_id, c, cl, rg_ok)
        per.append({k: m for k, m in zip(g, cl["mask"]) if k >= 0}); src.append(s)
    ids = sorted(set.intersection(*[set(d) for d in per]))
    return ids, per, curs, run_id, src

def by_direction(values, labels):
    "(n_trials,) values in onset order -> (12 directions, 15 repeats), repeats in onset order, NaN-padded."
    out = np.full((len(DIRECTIONS), N_REPEATS), np.nan)
    for d, L in enumerate(DIRECTIONS):
        idx = np.where(labels == L)[0][:N_REPEATS]; out[d, :len(idx)] = np.asarray(values, float)[idx]
    return out

def grating_labels(cur):
    "Direction label of every grating trial in onset order (the read-out's own trial order)."
    on = pd.DataFrame((resp.EventSet.Onset & cur & {"event_selector": "gratings"}).fetch("onset_idx", "condition", as_dict=True))
    return on.sort_values("onset_idx").condition.astype(float).astype(int).to_numpy()

def grating_trials(rec, ft):
    "Grating presentations in onset order: direction label, onset and offset frame (event.Event, as read-out 2)."
    q = event.Event & {"session_id": rec["session_id"], "scan_id": rec["scan_id"]} & 'event_type LIKE "Moving_Gratings:%"'
    et, t_on, t_off = q.fetch("event_type", "event_start_time", "event_end_time", order_by="event_start_time")
    return pd.DataFrame({"label": [int(s.split(";")[0].split(":")[1]) for s in et],
                         "on_frame": nearest_frame(t_on.astype(float), ft), "off_frame": nearest_frame(t_off.astype(float), ft)})

def grating_behaviour(rec, tr, ft, n):
    "Behaviour per trial over [on, on + n), with the corrections of section 8; plus camera provenance."
    win = np.clip(window_index(tr.on_frame, 0, n), 0, len(ft) - 1)
    run = running_speed(rec, ft)
    seg = face_segment(rec, "gratings"); row_t, video_t, cam = camera_times(seg)
    pf, pinfo = pupil_frames(rec); nv = min(len(pf["size"]), len(video_t)); vt = video_t[:nv]
    P = {k: to_2p(pf[k][:nv], vt, ft) for k in ("size", "size_derivative", "gaze_x", "gaze_y", "azimuth", "elevation", "interpolated")}
    E = to_2p(face_frames(seg)["energy"], row_t, ft)
    m = lambda x: np.nanmean(x[win], 1) if np.isfinite(x).any() else np.full(len(tr), np.nan)
    beh = dict(speed_cm_s=m(run), pupil_size_px=m(P["size"]), pupil_delta_size_px=m(P["size_derivative"]),
               pupil_minus_glint_x_px=m(P["gaze_x"]), pupil_minus_glint_y_px=m(P["gaze_y"]),
               eye_azimuth_deg=m(P["azimuth"]), eye_elevation_deg=m(P["elevation"]), face_motion_energy=m(E),
               gaze_interp_frac=m(P["interpolated"]))
    return beh, cam, pinfo

BEH_KEYS = ["speed_cm_s", "pupil_size_px", "pupil_delta_size_px", "pupil_minus_glint_x_px", "pupil_minus_glint_y_px",
            "eye_azimuth_deg", "eye_elevation_deg", "face_motion_energy", "gaze_interp_frac"]

def export_gratings(mouse, root=None, write=True, behaviour=True, run_id=None, verbose=True):
    "Grating export of one mouse in Leon's MG layout (see the text above). Returns the arrays, day table and a summary."
    ids, per, curs, run_id, src = grating_neurons(mouse, run_id)
    gr = grating_recordings(mouse); S, N = len(gr), len(ids)
    R = np.full((S, N, len(DIRECTIONS), N_REPEATS, 2), np.nan)
    masks = np.full((S, N), -1); rejected = np.zeros((S, N), bool)
    BEH = {k: np.full((S, len(DIRECTIONS), N_REPEATS), np.nan) for k in BEH_KEYS}
    sync = []
    for j, (rec, cur) in enumerate(zip(gr, curs)):
        rows = {r["mask"]: r for r in (resp.Readout.Cell & cur & GRATING_KEY).fetch("mask", "trial_resp", "trial_base", as_dict=True)}
        rej = set((dj.U("mask") & (imaging.RoiQC.Rejected & cur)).fetch("mask"))
        labels = grating_labels(cur)
        for y, g in enumerate(ids):
            m = per[j][g]; masks[j, y] = m; rejected[j, y] = m in rej
            R[j, y, :, :, 0] = by_direction(rows[m]["trial_resp"], labels)
            R[j, y, :, :, 1] = by_direction(rows[m]["trial_base"], labels)
        if behaviour:
            ft = frame_times_2p(rec); tr = grating_trials(rec, ft)
            assert np.array_equal(tr.label.to_numpy(), labels), f"{rec['scan_id']}: trial order differs between event.Event and EventSet"
            beh, cam, _ = grating_behaviour(rec, tr, ft, int(tr.off_frame[0] - tr.on_frame[0] + 2))
            for k in BEH_KEYS: BEH[k][j] = by_direction(beh[k], labels)
            sync.append(cam["sync_method"])
        else:
            sync.append("")
        if verbose: print(f"  {rec['scan_id']} (curation {cur['curation_id']}, ids from {src[j]}): {N} neurons")
    ni_recs = recordings_of(mouse); first = ni_recs[0]["session_datetime"]
    ni_by_date = {str(x["session_datetime"])[:10]: x["scan_id"] for x in ni_recs}
    days = pd.DataFrame([{"Images Scan": ni_by_date.get(str(x["session_datetime"])[:10], ""), "Moving Gratings Scan": x["scan_id"],
                          "Day": (x["session_datetime"] - first).days, "Date": str(x["session_datetime"])[:10]} for x in gr])
    out = dict(results=R, orientations=np.array(DIRECTIONS), scans=np.array([x["scan_id"] for x in gr]),
               grating_global_ids=np.array(ids), masks=masks, roi_qc_rejected=rejected,
               curation_ids=np.array([c["curation_id"] for c in curs]), id_source=np.array(src),
               cellreg_run_id=np.array(run_id), camera_sync_method=np.array(sync),
               label_convention=np.array("orientations = stored label L, motion direction clockwise; tuning angle (90 - L) mod 360; bar orientation (90 - L) mod 180"),
               response_definition=np.array("roselab_responsiveness.Readout.Cell, oasis, gratings, readout_idx 2: stimulus = mean over frames [on, on+n), control = [on-n-1, on-1), n = off-on+2 of the first trial"),
               **(BEH if behaviour else {}))
    if write:
        d = os.path.join(root or EXPORT_ROOT, f"{mouse}_gratings"); os.makedirs(d, exist_ok=True)
        np.save(f"{d}/{mouse}_MG_results.npy", R)
        np.savez(f"{d}/{mouse}_MG_behavior.npz", **{k: v for k, v in out.items() if k != "results"})
        days.to_csv(f"{d}/scan days.tsv", sep="\t", index=False)
    summary = dict(mouse=mouse, run=run_id[:12], grating_sessions=S, neurons=N,
                   ids_from_roi_group=int(sum(s.startswith("roi_group") for s in src)),
                   roi_qc_rejected_entries=int(rejected.sum()), nan_responses=int(np.isnan(R[..., 0]).all((2, 3)).sum()))
    return out, days, summary
""")

code(r"""
resp = schema("responsiveness")
t0 = time.time()
mg, mg_days, mg_sum = export_gratings("ROS-2328")
print(mg_sum, f"{time.time() - t0:.0f} s"); display(mg_days)
""")

md(r"""
**Cross-check against Leon's grating files.** Leon's per-mouse files (`/datajoint-data/data/leonk/analysis/MG_results/`,
2026-07-28) exist for six of the eleven mice. The cell below rebuilds each one from the database and compares it
value by value. Expected:
* the same scans, the same number of neurons, and every value equal (to float32 rounding);
* for ROS-1907 only with the 2024 run of `LEON_GRATING_RUNS`: the newest run gives 116 neurons instead of 111, and
  6 of Leon's rows then fall on different cells.

Leon's later `_imgmatched` files (ROS-1985, ROS-2328) put grating responses on the natural-image neuron ids, through
a joint image + grating CellReg run: section 15.1.
""")

code(r"""
LEON_MG = "/datajoint-data/data/leonk/analysis/MG_results"
if os.access(LEON_MG, os.R_OK):
    rows = []
    for mouse in SITES:
        f = f"{LEON_MG}/{mouse}_MG_results.npy"
        if not os.path.exists(f):
            continue
        L = np.load(f); LB = np.load(f"{LEON_MG}/{mouse}_MG_behavior.npz", allow_pickle=True)
        ours, _, sm = export_gratings(mouse, write=False, behaviour=False, verbose=False)
        same_shape = L.shape == ours["results"].shape
        rows.append(dict(mouse=mouse, run=sm["run"], leon_neurons=L.shape[1], our_neurons=sm["neurons"],
                         same_scans=list(LB["scans"]) == list(ours["scans"]),
                         max_abs_diff=float(np.nanmax(np.abs(L - ours["results"]))) if same_shape else None))
    display(pd.DataFrame(rows).set_index("mouse"))
""")

md(r"""
**All 11 mice** (responses only, nothing written):
""")

code(r"""
cov = []
for mouse in SITES:
    _, _, sm = export_gratings(mouse, write=False, behaviour=False, verbose=False); cov.append(sm)
display(pd.DataFrame(cov).set_index("mouse"))
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
### 15.1 Gratings on the natural-image ids (Leon's `_imgmatched`)

The grating export above has its own neuron ids. For comparing a neuron's grating tuning with the drift model, the
grating responses are needed on the **natural-image global ids** instead: the model's neurons. Leon made this
for ROS-1985 (2026-08-11) and ROS-2328 (2026-09-01) with `61_Leon_MovingGratings_Export_modelIDs`
(`bridge_neurons_across_stim_types`). His rule, reproduced here from the database:

1. **Neurons**: the natural-image global neurons of the mouse: cells present and soma in every natural-image
   recording, numbered by the natural-image CellReg run (section 7); in ascending id, as `tracked_in_all_sessions`.
2. **Bridge**: a CellReg run that registered the site's image **and** grating recordings together
   (`<site>_ImagesAndGratings_CR`). Each image neuron's mask in every image recording is looked up in that joint
   run; the joint cell that most image recordings agree on is the neuron's bridge.
3. **Grating response**: that joint cell's mask in each grating recording, if it is there and **soma** in that
   recording. Otherwise the neuron keeps NaN in that grating session: it is not dropped. `bridge_status` gives the
   reason for every NaN.
4. **Responses and behaviour**: as in section 15 (read-out 2, window [on, on + n)).

Per mouse it writes `<root>/<mouse>_gratings/<mouse>_MG_results_imgmatched.npy` (grating session, image neuron, 12
directions, 15 trials, stimulus/control) and `<mouse>_MG_behavior_imgmatched.npz` (`images_global_ids` = the neuron
axis, `masks`, `bridge_status`, `roi_qc_rejected`, the CellReg run ids, behaviour, provenance).

A joint run exists for three mice: ROS-1985, ROS-2210 and ROS-2328. Leon made files for the first and the last;
ROS-2210 is exported here from his joint run as well. The other mice have no joint run; it would be a new CellReg
registration (MATLAB on ibehavegpu1).

**ROS-2328: Leon's file and his image export use different ids.** His `_imgmatched` file (2026-09-01) numbers the
neurons by the natural-image run of 2026-08-18 (`3fd770e40d08`, 90 global neurons). His natural-image export, and
the models trained on it, use the run of 2026-08-19 (`d14bb96bc5de`, 107 global neurons); only 18 of the 90 ids occur in both. The export here uses the ids of the natural-image export (`d14bb96bc5de`), so
grating and image ids name the same cells. The cross-check below rebuilds Leon's file with his run
(`LEON_IMGMATCHED_IMAGE_RUNS`) to show the rule itself is his.
""")

code(r"""
# DEF: gratings on the natural-image ids
LEON_IMGMATCHED_IMAGE_RUNS = {"ROS-2328": "3fd770e40d08"}   # the image run Leon's _imgmatched file used (cross-check only)

def joint_cellreg_run(mouse):
    "The newest '<site>_ImagesAndGratings_CR' run of the mouse, or None."
    q = cellreg.CellRegRun & {"subject": mouse} & f'result_file LIKE "%{SITES[mouse]}_ImagesAndGratings_CR/%"'
    r = q.fetch("cellreg_run_id", order_by="result_file_mtime DESC", limit=1)
    return r[0] if len(r) else None

def image_global_neurons(mouse, run_id=None):
    "(global ids present as soma in every natural-image recording, per recording {id: mask}, curations, run id)."
    run_id = run_id or cellreg_run(mouse)
    if len(run_id) < 40:
        run_id = (cellreg.CellRegRun & f'cellreg_run_id LIKE "{run_id}%"').fetch1("cellreg_run_id")
    curs = [curation_of(x) for x in recordings_of(mouse)]
    unresolved = [c for c in curs if run_members(run_id, c)[0] is None]
    rg_ok = roi_group_carries_run(run_id, curs) if unresolved else None
    per = []
    for c in curs:
        cl = cells_of(c); g, _, _ = global_ids(run_id, c, cl, rg_ok)
        per.append({k: m for k, m in zip(g, cl["mask"]) if k >= 0})
    return sorted(set.intersection(*[set(d) for d in per])), per, curs, run_id

def bridge_to_gratings(ids, img_per, img_curs, gr_curs, joint_run):
    '''Leon's bridge_neurons_across_stim_types on CellReg membership: (n_gratings, n_ids) grating mask (-1 = none)
    and the reason for every missing one.'''
    from collections import Counter
    img_members = [run_members(joint_run, c)[0] or {} for c in img_curs]
    joint_cell = {}
    for g in ids:
        votes = Counter(img_members[i][img_per[i][g]] for i in range(len(img_curs)) if img_per[i][g] in img_members[i])
        if votes:
            joint_cell[g] = votes.most_common(1)[0][0]
    masks = np.full((len(gr_curs), len(ids)), -1); status = np.full(masks.shape, "", dtype="U40")
    for j, c in enumerate(gr_curs):
        members = run_members(joint_run, c)[0]
        if members is None:
            status[j] = "joint CellReg column unresolved"; continue
        mask_of = {ci: m for m, ci in members.items()}
        soma = set(soma_query(c).fetch("mask"))
        for y, g in enumerate(ids):
            m = mask_of.get(joint_cell.get(g, -1))
            if g not in joint_cell: status[j, y] = "not in the joint run"
            elif m is None: status[j, y] = "not found in this session"
            elif m not in soma: status[j, y] = "not soma in this session"
            else: masks[j, y] = m
    return masks, status

def export_gratings_imgmatched(mouse, root=None, write=True, behaviour=True, image_run=None, verbose=True):
    "Grating responses on the natural-image global ids (Leon's _imgmatched layout), see the text above."
    joint = joint_cellreg_run(mouse)
    if joint is None:
        if verbose: print(f"{mouse}: no ImagesAndGratings CellReg run")
        return None, dict(mouse=mouse, joint_run=None)
    ids, img_per, img_curs, image_run = image_global_neurons(mouse, image_run)
    gr = grating_recordings(mouse); gr_curs = [curation_of(x) for x in gr]
    masks, status = bridge_to_gratings(ids, img_per, img_curs, gr_curs, joint)
    S, N = masks.shape
    R = np.full((S, N, len(DIRECTIONS), N_REPEATS, 2), np.nan); rejected = np.zeros((S, N), bool)
    BEH = {k: np.full((S, len(DIRECTIONS), N_REPEATS), np.nan) for k in BEH_KEYS}; sync = []
    for j, (rec, cur) in enumerate(zip(gr, gr_curs)):
        rows = {r["mask"]: r for r in (resp.Readout.Cell & cur & GRATING_KEY).fetch("mask", "trial_resp", "trial_base", as_dict=True)}
        rej = set((dj.U("mask") & (imaging.RoiQC.Rejected & cur)).fetch("mask"))
        labels = grating_labels(cur)
        for y in np.nonzero(masks[j] >= 0)[0]:
            m = masks[j, y]; rejected[j, y] = m in rej
            R[j, y, :, :, 0] = by_direction(rows[m]["trial_resp"], labels)
            R[j, y, :, :, 1] = by_direction(rows[m]["trial_base"], labels)
        if behaviour:
            ft = frame_times_2p(rec); tr = grating_trials(rec, ft)
            assert np.array_equal(tr.label.to_numpy(), labels), f"{rec['scan_id']}: trial order differs between event.Event and EventSet"
            beh, cam, _ = grating_behaviour(rec, tr, ft, int(tr.off_frame[0] - tr.on_frame[0] + 2))
            for k in BEH_KEYS: BEH[k][j] = by_direction(beh[k], labels)
            sync.append(cam["sync_method"])
        else:
            sync.append("")
    out = dict(results=R, orientations=np.array(DIRECTIONS), scans=np.array([x["scan_id"] for x in gr]),
               images_global_ids=np.array(ids), masks=masks, bridge_status=status, roi_qc_rejected=rejected,
               curation_ids=np.array([c["curation_id"] for c in gr_curs]),
               image_cellreg_run_id=np.array(image_run), joint_cellreg_run_id=np.array(joint), camera_sync_method=np.array(sync),
               label_convention=np.array("orientations = stored label L, motion direction clockwise; tuning angle (90 - L) mod 360; bar orientation (90 - L) mod 180"),
               response_definition=np.array("roselab_responsiveness.Readout.Cell, oasis, gratings, readout_idx 2: stimulus = mean over frames [on, on+n), control = [on-n-1, on-1), n = off-on+2 of the first trial"),
               neuron_definition=np.array("natural-image global neurons (present and soma in every natural-image recording, image CellReg run); bridged to each grating recording through the joint ImagesAndGratings CellReg run (majority vote over image recordings); NaN where the cell is absent or not soma there"),
               **(BEH if behaviour else {}))
    if write:
        d = os.path.join(root or EXPORT_ROOT, f"{mouse}_gratings"); os.makedirs(d, exist_ok=True)
        np.save(f"{d}/{mouse}_MG_results_imgmatched.npy", R)
        np.savez(f"{d}/{mouse}_MG_behavior_imgmatched.npz", **{k: v for k, v in out.items() if k != "results"})
    summary = dict(mouse=mouse, image_run=image_run[:12], joint_run=joint[:12], grating_sessions=S, image_neurons=N,
                   bridged_pairs=int((masks >= 0).sum()), pairs=int(masks.size),
                   **{f"nan: {k}": int((status == k).sum()) for k in np.unique(status) if k})
    if verbose: print(summary)
    return out, summary
""")

md(r"""
**Cross-check against Leon's `_imgmatched` files.** Expected: the same scans and ids, the same NaN pattern, and every
value equal to float32 rounding, with his image run for ROS-2328.
""")

code(r"""
if os.access(LEON_MG, os.R_OK):
    rows = []
    for mouse in SITES:
        f = f"{LEON_MG}/{mouse}_MG_results_imgmatched.npy"
        if not os.path.exists(f):
            continue
        L = np.load(f); LB = np.load(f"{LEON_MG}/{mouse}_MG_behavior_imgmatched.npz", allow_pickle=True)
        ours, sm = export_gratings_imgmatched(mouse, write=False, behaviour=False, verbose=False,
                                              image_run=LEON_IMGMATCHED_IMAGE_RUNS.get(mouse))
        same = L.shape == ours["results"].shape and np.array_equal(LB["images_global_ids"], ours["images_global_ids"])
        fl, fo = (np.isfinite(L), np.isfinite(ours["results"])) if same else (None, None)
        rows.append(dict(mouse=mouse, image_run=sm["image_run"], joint_run=sm["joint_run"],
                         leon_neurons=L.shape[1], our_neurons=sm["image_neurons"], same_scans=list(LB["scans"]) == list(ours["scans"]),
                         same_ids=same, same_nan_pattern=bool((fl == fo).all()) if same else None,
                         max_abs_diff=float(np.nanmax(np.abs(L - ours["results"]))) if same else None))
    display(pd.DataFrame(rows).set_index("mouse"))
""")

md(r"""
**The three mice with a joint run**, on the ids of the natural-image export (responses only, nothing written):
""")

code(r"""
display(pd.DataFrame([export_gratings_imgmatched(m, write=False, behaviour=False, verbose=False)[1]
                      for m in SITES if joint_cellreg_run(m)]).set_index("mouse").fillna(0))
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 16. What is not in the database

Everything the export reads comes from the database, except these:

1. **Stimulus images.** 49,870 JPEG files (section 9); no table holds them or the id → file mapping.
2. **Glint for one recording.** `CorrectedGlint` set 3 has no row for ROS-2328 scan9G1OFAV9: its quality check
   rejected the recording ("implausible glint": the glint is found in the image in only 36 % of frames, and 32 % of
   frames are in failing blocks, limit 30 %). Its `pupil_center` (gaze) is NaN and flagged; pupil size, eye angles and
   everything else are exported. Decided 2026-11-28: keep it so rather than relax the glint check.
3. **CellReg columns not tied to a curation** (`CellRegRun.UnresolvedColumn`):
   * ROS-1841, scan9FP5TKME (natural images) and scan9FP5SA53 (gratings): the run's file has one ROI more or fewer than
     any curation in the database (1,280 vs 1,279; 1,034 vs 1,035), so the segmentation it used is not stored;
   * ROS-1985, scan9FS3754E (natural images) and scan9FS5JBLE (gratings): the run is tied to paramset 111, whose masks
     equal the paramset-10 curation exported here.

   For these the export uses `roi_group`, checked against the run on the mouse's other recordings. The other columns
   of these runs that were unresolved before (ROS-1985 ×6, ROS-2357 ×11) were resolved on 2026-12-01, and the six
   of ROS-1985's joint image + grating run (section 15.1) on 2026-12-02.
4. **Which CellReg run is the analysis run.** Nothing in the database marks it. The export picks the newest
   `<site>_Natural Images_CR` run by its result-file name; `StableCell` / `RoiGroupProjection` exist but are not
   used for these sites.
5. **The cohort.** Which 11 mice and sites form the curated data set is a list in this notebook, not a table.
6. **Rig geometry and eye-camera position** (drift-model requirements, items 13–14): viewing distance (11 cm), the
   50 × 50° warp, monitor size, and whether the eye camera was moved or refocused between sessions.
7. **The lab's eye-data rules** (sets 12/3, exclusions) and the camera-clock rule are written in code (here and in
   `v1audit.eye_rules`, `adamacs.schemas.facemap`); the database stores every option, not the choice.
8. **Which grating CellReg run Leon used.** ROS-1907's grating file came from the 2024-10-08 `Gratings_CR` run,
   not the newest; nothing in the database records this (section 15, `LEON_GRATING_RUNS`).
9. **Spatial frequency of the gratings** (requirements item 12) is not checked against the rendered stimulus here.
""")

# ----------------------------------------------------------------------------------------------------------------
md(r"""
## 17. Differences from Leon's export, in one table

| item | Leon (`inception_loops_input`) | this export | effect |
|---|---|---|---|
| neurons, responses, trials, tiers | DataJoint | the same queries | identical |
| `global_unit_ids` | `roi_group` at export time | CellReg run membership; `roi_group` only for unresolved columns | identical ids; ROS-2356/2359 would differ with today's `roi_group` |
| `cell_motor_coordinates` | CellReg registered centroid | own ROI centre; registered centroid in `…_aligned` | as the drift-model requirements ask |
| camera clock | gate rule (>150 unsaved → 121) | `FrameSync` rule (stored events → start anchor → gate rule) | 4 recordings shift by 0.13–0.72 s; the other 113 are identical |
| FaceMap rows | his files | `FacialSignal`, 4-frame shift corrected in 15 segments | ROS-1912, ROS-2356 |
| pupil size, centre | cv2 ellipse on DLC markers, set-10 rejection | rim fit set 12 (v4.1) | r ≈ 0.98 (size) |
| glint | DLC `IR`, likelihood ≥ 0.9 | `CorrectedGlint` set 3, sources 1–2 | r ≈ 0.9–0.99 (gaze) |
| outlier rejection | set-10 acceptance on his DLC-marker fit | set-12 acceptance (rim, axis, temporal, spatial gate); rejected frames never used | — |
| eye angles | — | set-12 3D eye model, `meta/export/eye.npz` | new |
| running | 2.5-s box ahead of the sample, deg/s | unfiltered, cm/s | lower r (see section 14); ×1/6.0 |
| gratings | `<mouse>_MG_*.npy/npz`, 6 mice, `roi_group` | the same layout from `Readout.Cell` read-out 2, all 11 mice; corrected behaviour keys | identical responses and neurons for his 6 mice |
| behaviour window | `[on, on+n)` | `[on+3, on+3+n)`, the neurons' window (`BEHAVIOR_OFFSET = RESPONSE_OFFSET`) | behaviour and responses on the same frames |
| behaviour, pupil statistics | per recording | pooled per animal; columns 0–2 stored minus the pooled median | `make_pooledcentered_tree.py` accepts the tree; day-to-day differences kept |
| ROI QC | — | `roi_qc_rejected` flag | no neuron removed |
| tracked neurons | computed downstream | `tracked_in_all_sessions` flag | — |
| provenance | headers | headers + `meta/export/provenance.json` | — |
""")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1], len(C), "cells")
