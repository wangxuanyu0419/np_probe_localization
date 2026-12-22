# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""LFP helpers and current source density on signals with known answers (synthetic)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from probe_loc import csd, lfp

FS = 1000.0


def test_bandpass_and_resample():
    t = np.arange(int(20 * 3000)) / 3000.0
    x = np.c_[np.sin(2 * np.pi * 20 * t), np.sin(2 * np.pi * 900 * t)] * 100 + 500
    y = lfp.resample_uv(lfp.bandpass_uv(x, 3000.0), 3000.0)
    assert y.shape == (20000, 2)
    mid = y[5000:15000]
    assert np.sqrt(np.mean(mid[:, 0] ** 2)) == pytest.approx(100 / np.sqrt(2), rel=0.02)
    assert np.abs(mid[:, 1]).max() < 1.0 and np.abs(mid.mean(0)).max() < 1.0
    notched = lfp.bandpass_uv(np.sin(2 * np.pi * 50 * t)[:, None], 3000.0, notch_hz=50.0)
    assert np.abs(notched[20000:40000]).max() < 0.05


def test_neighbour_correlation():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((2, 5000))
    table = pd.DataFrame(dict(channel_index=[0, 1, 2, 3], shank=0, column=[0, 0, 0, 1], y_um=[0.0, 15.0, 30.0, 0.0]))
    t = lfp.neighbour_correlation_table(np.c_[a, a, b, a], table).set_index("channel_index")
    assert t.loc[0, "nbr_corr_15um_above"] == pytest.approx(1.0) and np.isnan(t.loc[0, "nbr_corr_15um_below"])
    assert abs(t.loc[1, "nbr_corr_15um_above"]) < 0.1
    assert t.loc[3].isna().all()                                 # no neighbour in the other column is used


def test_spectral_features_and_band_power():
    t = np.arange(20000) / FS
    rng = np.random.default_rng(1)
    noise = rng.standard_normal((len(t), 2))
    x = noise + np.c_[10 * np.sin(2 * np.pi * 50 * t), 10 * np.sin(2 * np.pi * 6 * t)]
    s = lfp.spectral_features_table(x, FS)
    assert s["line50_ratio"][0] > 50 and s["line50_ratio"][1] < 1
    b = csd.band_power_table(x, FS)
    assert b["theta"][1] == pytest.approx(50.0, rel=0.05)        # amplitude 10 -> power 50
    f, rel = csd.relative_power_map(x, FS)
    assert rel.shape == (2, len(f)) and np.allclose(rel.max(0), 1.0)


def test_row_profile():
    df = pd.DataFrame(dict(shank=[0, 0, 0], y_um=[0.0, 0.0, 15.0], column=[0, 1, 0], v=[1.0, 3.0, 5.0]))
    p = lfp.row_profile(df, ["v"])
    assert p["v"].tolist() == [2.0, 5.0] and p["n_columns"].tolist() == [2, 1]


def test_csd_of_a_quadratic_potential():
    """V = a z^2 has the constant second derivative 2 a, also with uneven spacing."""
    z = np.array([0.0, 15.0, 30.0, 60.0, 75.0, 90.0])
    v = (3.0 * (z * 1e-6) ** 2)[:, None] * np.ones((1, 4))
    c = csd.csd_second_derivative(v, z, sigma=0.3, vaknin=False)
    assert np.allclose(c[1:-1], -0.3 * 6.0) and np.isnan(c[[0, -1]]).all()
    assert csd.csd_second_derivative(v, z).shape == v.shape      # Vaknin: defined at every depth
    down = csd.csd_second_derivative(v[::-1], z[::-1], vaknin=False)
    assert np.allclose(down[::-1][1:-1], c[1:-1])
    with pytest.raises(ValueError):
        csd.csd_second_derivative(v[:2], z[:2])


def test_csd_per_shank_finds_the_sink():
    z = np.arange(0, 600, 15.0)
    t = np.arange(500)
    sink = -np.exp(-0.5 * ((z - 300) / 40) ** 2)[None, :] * np.exp(-0.5 * ((t - 150) / 10.0) ** 2)[:, None] * 100
    out = csd.compute_csd_per_shank({2: sink}, {2: z})[2]
    k = np.unravel_index(np.argmin(out["csd"]), out["csd"].shape)
    assert out["depth_um"][k[0]] == 300.0 and k[1] == 150


def test_event_average_uses_complete_windows_only():
    x = np.zeros((2000, 1))
    x[[500, 1000, 1990]] = 1.0
    time_ms, m, n = csd.event_average(x, FS, [0.01, 0.5, 1.0, 1.99], before_ms=50, after_ms=100)
    assert n == 2 and m.shape == (150, 1) and time_ms[m[:, 0].argmax()] == 0.0 and m.max() == 1.0
    with pytest.raises(ValueError):
        csd.event_average(x, FS, [0.0])
