"""Window rules of 2026-12-05 (docs/WINDOW_RULES.md): the read-outs select exactly the intended 2P frames."""
import numpy as np
import pytest

dj = pytest.importorskip("datajoint")
if not hasattr(dj, "Schema"):     # CI installs only pytest + numpy; conftest then puts a stub in its place
    pytest.skip("needs the real datajoint package", allow_module_level=True)
R = pytest.importorskip("adamacs.schemas.responsiveness")
PS = {c["readout_idx"]: c for c in R.ReadoutParamSet.contents}
FT = np.arange(2000) / 30.0                          # 2P frames at 30 Hz
ON, OFF = np.array([300, 600]), np.array([314, 614])  # onset / offset frames -> n = off - on + 2 = 16


def frames(idx, which=0):
    (r0, r1), base = R.windows(FT[ON], FT[OFF], PS[idx], FT)
    sel = lambda a, b: np.flatnonzero((FT >= a[which] - 1e-9) & (FT < b[which] - 1e-9))
    return sel(r0, r1), (sel(*base) if base is not None else None)


@pytest.mark.parametrize("idx,start", [(3, 3), (20, 3), (21, 1), (22, 0), (23, 1), (24, 0)])
def test_response_window(idx, start):
    for k in (0, 1):
        r, _ = frames(idx, k)
        assert r.tolist() == list(range(ON[k] + start, ON[k] + start + 16)), (idx, k)


@pytest.mark.parametrize("idx", [20, 21, 22, 28, 29, 30])
def test_grating_baseline_same_physical_window(idx):
    _, b = frames(idx)
    assert b.tolist() == list(range(ON[0] - 57, ON[0] - 7))          # 60 to 10 frames before the screen onset (on + 3)


@pytest.mark.parametrize("idx,start,n", [(25, 3, 17), (26, 1, 17), (27, 0, 17), (28, 3, 92), (29, 1, 92), (30, 0, 92)])
def test_uniform_windows_ignore_the_offset(idx, start, n):
    # the first trial's logged offset is early (cut-short first grating): the window length must not change
    off = np.array([ON[0] + 5, ON[1] + 90])
    (r0, r1), _ = R.windows(FT[ON], FT[off], PS[idx], FT)
    for k in (0, 1):
        sel = np.flatnonzero((FT >= r0[k] - 1e-9) & (FT < r1[k] - 1e-9))
        assert sel.tolist() == list(range(ON[k] + start, ON[k] + start + n)), (idx, k)
    assert R.WINDOW_FRAMES["nat_images_repeated" if idx <= 27 else "gratings"] == n


def test_standard_choice():
    assert R.standard_readout("gratings", "oasis") == 28 and R.standard_readout("nat_images_repeated", "dff0_r2") == 25
    assert R.standard_readout("gratings", "cascade25", "CaMK2a-tTA x tetO-GCaMP8s") == 29
    assert R.standard_readout("nat_images_repeated", "cascade25", "CaMK2a-tTA x tetO-GCaMP6s") == 27
    assert R.standard_rule("nat_images_repeated", "cascade25", "tetO-GCaMP8s", positive=True) == "images_cascade25_gc8_u_pos"
    with pytest.raises(ValueError):
        R.indicator_of("GCaMP7f")


def test_cascade_lead_matches_window_shift():
    for oasis, gc8, gc6 in ((20, 21, 22), (25, 26, 27), (28, 29, 30)):
        assert PS[oasis]["resp_start"] - PS[gc8]["resp_start"] == R.CASCADE_LEAD_FRAMES["GCaMP8s"]
        assert PS[oasis]["resp_start"] - PS[gc6]["resp_start"] == R.CASCADE_LEAD_FRAMES["GCaMP6s"]
