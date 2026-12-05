"""Robust photodiode detector on a synthetic trace with the failure modes of the newer rigs (2026-12-05): bright refresh
pulses of 40-100 % height, sub-millisecond spikes in the dark state, negative swings."""
import numpy as np
import pytest

pytest.importorskip("scipy")
PD = pytest.importorskip("adamacs.responsiveness.photodiode")
SR, HZ = 20000.0, 60.0


def synthetic(onsets, dur=0.5, total=12.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(total * SR)) / SR
    x = np.zeros_like(t)
    dark = np.zeros_like(t, bool)
    for a in onsets:
        dark |= (t >= a) & (t < a + dur)
    for k in range(int(total * HZ)):
        t0 = k / HZ
        i = int(t0 * SR)
        if dark[min(i, len(t) - 1)]:
            x[i:i + 6] += 1200 * rng.random()                  # narrow spike, < 0.5 ms
            x[i + 60:i + 120] -= 1500                         # negative swing
        else:
            x[i:i + 120] += (0.4 + 0.6 * rng.random()) * 2500  # wide bright pulse, 6 ms, 40-100 % height
            x[i + 150:i + 200] -= 1500
    return x.astype(np.float32)


def test_robust_onsets_after_last_bright_pulse(monkeypatch):
    on = np.array([1.0, 2.5, 4.0, 5.5, 7.0, 8.5])
    tr = synthetic(on + 0.1)                                   # screen 100 ms after the logged onset
    monkeypatch.setattr(PD, "read_photodiode", lambda path: (tr, SR, ["Photodiode"]))
    r = PD.screen_times_robust("x", on)
    lat = r["on"] - on
    assert np.isfinite(lat).all()
    assert np.all(np.abs(lat - 0.1) <= 1.0 / HZ)               # within one refresh of the true onset
    assert np.all(np.abs((r["off"] - r["on"]) - 0.5) <= 2.0 / HZ)
