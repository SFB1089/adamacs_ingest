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


@pytest.mark.parametrize("idx", [20, 21, 22])
def test_grating_baseline_same_physical_window(idx):
    _, b = frames(idx)
    assert b.tolist() == list(range(ON[0] - 57, ON[0] - 7))          # 60 to 10 frames before the screen onset (on + 3)


def test_standard_choice():
    assert R.standard_readout("gratings", "oasis") == 20 and R.standard_readout("nat_images_repeated", "dff0_r2") == 3
    assert R.standard_readout("gratings", "cascade25", "CaMK2a-tTA x tetO-GCaMP8s") == 21
    assert R.standard_readout("nat_images_repeated", "cascade25", "CaMK2a-tTA x tetO-GCaMP6s") == 24
    assert R.standard_rule("nat_images_repeated", "cascade25", "tetO-GCaMP8s", positive=True) == "images_cascade25_gc8_w2_pos"
    with pytest.raises(ValueError):
        R.indicator_of("GCaMP7f")


def test_cascade_lead_matches_window_shift():
    assert PS[20]["resp_start"] - PS[21]["resp_start"] == R.CASCADE_LEAD_FRAMES["GCaMP8s"]
    assert PS[20]["resp_start"] - PS[22]["resp_start"] == R.CASCADE_LEAD_FRAMES["GCaMP6s"]
