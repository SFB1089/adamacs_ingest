"""Event-correction rules: photodiode matching, fallbacks, frame indices."""
import numpy as np
import pytest

dj = pytest.importorskip("datajoint")
if not hasattr(dj, "Schema"):     # CI installs only pytest + numpy; conftest then puts a stub in its place
    pytest.skip("needs the real datajoint package", allow_module_level=True)
E = pytest.importorskip("adamacs.schemas.event_correction")
P = E._PARAMSETS["photodiode_v1"]


def test_match_photodiode_window_and_single_use():
    t = np.array([0.0, 1.0, 2.0, 2.05])
    pon = np.array([0.1, 1.5, 2.1]); poff = pon + 0.5
    on, off, shared = E.match_photodiode(t, pon, poff, (-0.15, 0.4))
    assert on[0] == pytest.approx(0.1) and off[0] == pytest.approx(0.6)
    assert np.isnan(on[1])                         # 0.5 s late: outside the window
    assert on[2] == pytest.approx(2.1) and np.isnan(on[3]) and shared == 1   # one pulse, two events


def test_correct_times_photodiode_and_recording_median():
    t = np.arange(10.0); toff = t + 0.5
    pon = t[:8] + 0.1; poff = pon + 0.5            # 8 of 10 with a pulse
    c = E.correct_times(t, toff, pon, poff, P)
    assert (c["source"][:8] == "photodiode").all() and (c["source"][8:] == "recording_median").all()
    assert np.allclose(c["onset"], t + 0.1) and np.allclose(c["offset"], toff + 0.1)
    assert c["fallback_source"] == "recording_median" and c["fallback"] == pytest.approx(0.1)


def test_correct_times_without_photodiode_uses_assumed_latency():
    t = np.arange(5.0)
    c = E.correct_times(t, t + 0.5, np.array([0.12]), np.array([0.3]), P)   # one stray pulse: below 50 %
    assert (c["source"] == "assumed").all() and np.allclose(c["onset"], t + P["assumed_latency_s"])


def test_nearest_frame_tie_takes_earlier():
    ft = np.array([0.0, 1.0, 2.0])
    assert E.nearest_frame(np.array([0.5, 0.6, 1.4]), ft).tolist() == [0, 1, 1]


def test_family_of():
    assert E.family_of("Natural Image:2269;x") == "natural_images"
    assert E.family_of("Moving_Gratings:30;...") == "gratings"
    assert E.family_of("aux_photodiode") is None


def test_paramset_hash_stable():
    assert E.params_hash(P) == E.params_hash(dict(reversed(list(P.items()))))
