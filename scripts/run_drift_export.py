"""Full drift export (natural images and gratings, all SITES) with the DEF cells of notebook 23; read-only on the
database. Images are not rewritten (DRIFT_WRITE_IMAGES=0 by default here).
    python run_drift_export.py <notebook 23> <export root> [MOUSE ...]"""
import json, os, sys, time
os.environ.setdefault("DRIFT_WRITE_IMAGES", "0")
for c in json.load(open(sys.argv[1]))["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and s.startswith("# DEF"):
        exec(s)
resp = schema("responsiveness")
root = os.path.expanduser(sys.argv[2]); mice = sys.argv[3:] or list(SITES)
for mouse in mice:
    t0 = time.time()
    built, folders, pooled = export_mouse(mouse, root=root, verbose=False)
    _, _, sm = export_gratings(mouse, root=root, verbose=False)
    _, smi = export_gratings_imgmatched(mouse, root=root, verbose=False)
    print(mouse, "natural images:", len(folders), "| gratings:", sm, "| imgmatched:", smi.get("joint_run"), f"| {time.time() - t0:.0f} s", flush=True)
