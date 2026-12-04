"""DB export (notebook 23 DEF cells, images off) of one mouse for the SR/DR behaviour comparison. usage (TATCHU3, env datajoint, run from notebooks/): export_beh.py MOUSE OUTROOT"""
import os, sys, json, time
mouse, root = sys.argv[1], sys.argv[2]
os.environ["DRIFT_WRITE_IMAGES"] = "0"; os.environ["DRIFT_EXPORT_ROOT"] = root
nb = os.environ.get("DRIFT_NB23", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../notebooks/23_drift_export_from_datajoint.ipynb"))
for c in json.load(open(nb))["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and s.startswith("# DEF"):
        exec(s)
t0 = time.time(); export_mouse(mouse, root=root); print(mouse, "done", round(time.time() - t0), "s", flush=True)
