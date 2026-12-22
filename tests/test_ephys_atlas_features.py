# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Feature code (``feature_spec``, ``dsp``, ``features``) on synthetic signals: sinusoids, white noise, linear and
quadratic fields, and a small file with the layout of an NWB file.
"""
from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import pytest

from probe_loc.ephys_atlas import dsp
from probe_loc.ephys_atlas import feature_spec as spec
from probe_loc.ephys_atlas import features as feat

FS = 30000.0


# ---------------------------------------------------------------------------------------------
# Band power and RMS (synthetic sinusoids)
# ---------------------------------------------------------------------------------------------

def test_sinusoid_rms_and_band_power_synthetic():
    """SYNTHETIC: a 60 Hz sinusoid of amplitude A at the IBL LF rate gives rms A/sqrt(2) and lands in
    the gamma band with the analytically expected dB value; the delta band stays far below."""
    fs, dur, f0, amp = spec.IBL_FS_LF_HZ, 5.0, 60.0, 100e-6
    t = np.arange(int(fs * dur)) / fs
    x = amp * np.sin(2 * np.pi * f0 * t)[None, :]
    out = dsp.lf_band_features(x, fs)
    assert out["rms_lf"][0] == pytest.approx(amp / np.sqrt(2), rel=1e-6)
    # expected: all power A^2/2 in the single bin f0 (integer number of cycles, boxcar window):
    # periodogram density there = (A^2/2) / df; band power = density * w(f0) / sum(w)
    freqs = np.fft.rfftfreq(t.size, 1 / fs)
    df = freqs[1]
    w = spec.band_weights(freqs, spec.IBL_BANDS["gamma"])
    expected = 10 * np.log10((amp ** 2 / 2) / df * 1.0 / np.sum(w))
    assert out["psd_gamma"][0] == pytest.approx(expected, abs=0.01)
    assert out["psd_gamma"][0] - out["psd_delta"][0] > 100  # delta weights are zero at 60 Hz


def test_band_weights_shape_synthetic():
    """SYNTHETIC frequencies: raised-cosine weights are 1 at the band centre, 0.5 at one half band
    width from it and 0 beyond one full band width (IBL ``_get_power_in_band``)."""
    lo, hi = spec.IBL_BANDS["gamma"]  # 30-90 Hz, centre 60, width 60
    w = spec.band_weights(np.array([60.0, 30.0, 90.0, 0.0, 120.0, 130.0]), (lo, hi))
    np.testing.assert_allclose(w, [1.0, 0.5, 0.5, 0.0, 0.0, 0.0], atol=1e-12)


def test_atlas_transforms_synthetic():
    """SYNTHETIC values: rms in V -> dB re 1 V, spike rate -> log10(rate + 0.1), psd unchanged."""
    df = pd.DataFrame({"rms_ap": [1e-5, 0.0], "spike_count": [0.0, 9.9], "psd_gamma": [-110.0, -100.0],
                       "psd_lfp": [-105.0, -100.0]})
    out = spec.to_atlas_units(df)
    np.testing.assert_allclose(out["rms_ap_atlas"].iloc[0], -100.0)
    assert np.isnan(out["rms_ap_atlas"].iloc[1])
    np.testing.assert_allclose(out["spike_count_atlas"], [-1.0, 1.0])
    np.testing.assert_allclose(out["psd_gamma_atlas"], [-110.0, -100.0])
    np.testing.assert_allclose(out["psd_gamma_rel"], [-5.0, 0.0])


# ---------------------------------------------------------------------------------------------
# Decimation (synthetic sinusoids)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("f0", [7.0, 37.0, 180.0])
def test_decimation_preserves_in_band_power_synthetic(f0):
    """SYNTHETIC: 30 kHz -> 2.5 kHz decimation keeps the amplitude of in-band sinusoids (< 0.05 dB)
    and the snippet crop has the expected length."""
    amp = 200e-6
    n_read = int(7 * FS)
    t = np.arange(n_read) / FS
    xs = (amp * np.sin(2 * np.pi * f0 * t) + 1e-3)[None, :]  # with a DC offset, removed by the code
    core0, core1 = int(FS), int(6 * FS)
    lf = feat.lf_from_wideband(xs, core0, core1)
    assert lf.shape == (1, int(5 * spec.IBL_FS_LF_HZ))
    r = dsp.rms(lf - lf.mean())[0]
    assert 20 * np.log10(r / (amp / np.sqrt(2))) == pytest.approx(0.0, abs=0.05)


# ---------------------------------------------------------------------------------------------
# Micrometre-based neighbourhoods (synthetic geometries with different pitch)
# ---------------------------------------------------------------------------------------------

def _two_column_shank(pitch_um, n_rows, col_x=(0.0, 32.0)):
    """SYNTHETIC two-column shank geometry, channels ordered by height."""
    y = np.repeat(np.arange(n_rows) * pitch_um, 2).astype(float)
    x = np.tile(np.array(col_x), n_rows)
    return x, y


@pytest.mark.parametrize("pitch", [15.0, 20.0])
def test_cor_ratio_neighbourhood_is_80um_synthetic(pitch):
    """SYNTHETIC orthogonal signals: channel i shares its signal with exactly one other channel at
    distance d. The ratio rises above the floor only if d <= 80 um, whatever the row pitch."""
    x, y = _two_column_shank(pitch, 40)
    nc = x.size
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.standard_normal((4000, nc)))  # orthonormal columns -> zero covariances
    base = q.T
    i = int(np.where((y == y[nc // 2]) & (x == 0))[0][0])
    inside_d = np.floor(80 / pitch) * pitch     # largest row distance within 80 um
    outside_d = inside_d + pitch                # first row distance beyond 80 um
    for d, should_count in ((inside_d, True), (outside_d, False)):
        v = base.copy()
        j = int(np.where((y == y[i] + d) & (x == 0))[0][0])
        v[j] = v[i]
        r_shared = dsp.cor_ratio_um(v, x, y)[i]
        r_floor = dsp.cor_ratio_um(base, x, y)[i]
        assert (r_shared > r_floor + 1e-9) == should_count


def test_cor_ratio_same_on_two_pitches_synthetic():
    """SYNTHETIC smooth field (sources with a 60-um Gaussian depth profile): the um-based cor_ratio at
    the same physical height agrees within 0.03 between a 15-um and a 20-um pitch shank."""
    rng = np.random.default_rng(1)
    src_y = rng.uniform(-300, 1100, 400)
    src_t = rng.standard_normal((400, 6000))

    def field(y):
        prof = np.exp(-((y[:, None] - src_y[None, :]) ** 2) / (2 * 60.0 ** 2))
        return prof @ src_t

    vals = []
    for pitch, n_rows in ((15.0, 54), (20.0, 41)):
        x, y = _two_column_shank(pitch, n_rows)
        r = dsp.cor_ratio_um(field(y), x, y)
        sel = (x == 0) & (np.isclose(y, 360.0) | np.isclose(y, 420.0))
        vals.append(r[sel])
    np.testing.assert_allclose(vals[0], vals[1], atol=0.03)


@pytest.mark.parametrize("pitch", [10.0, 15.0, 20.0, 40.0])
def test_bpr_gradient_same_on_any_pitch_synthetic(pitch):
    """SYNTHETIC linear field v = g(t) * y: the 40-um bipolar difference returns g * sigma (A/m^2)
    on every channel, whatever the pitch (exact, including the copied top rows)."""
    x, y = _two_column_shank(pitch, int(720 / pitch))
    g = np.random.default_rng(2).standard_normal(500)  # V/m
    v = (y[:, None] * 1e-6) * g[None, :]
    bpr = dsp.spatial_difference_um(v, x, y, order=1)
    np.testing.assert_allclose(bpr, np.broadcast_to(g * spec.TISSUE_CONDUCTIVITY_S_PER_M, bpr.shape),
                               rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("pitch", [10.0, 20.0, 40.0])
def test_csd_curvature_same_on_pitches_dividing_40um_synthetic(pitch):
    """SYNTHETIC quadratic field v = g(t) * y^2: the 40-um second difference returns 2 g sigma
    (A/m^3) for every pitch that divides 40 um (no interpolation error)."""
    x, y = _two_column_shank(pitch, int(720 / pitch))
    g = np.random.default_rng(3).standard_normal(200)
    v = ((y[:, None] * 1e-6) ** 2) * g[None, :]
    csd = dsp.spatial_difference_um(v, x, y, order=2)
    np.testing.assert_allclose(csd, np.broadcast_to(2 * g * spec.TISSUE_CONDUCTIVITY_S_PER_M,
                                                    csd.shape), rtol=1e-6)


# ---------------------------------------------------------------------------------------------
# Spike detector (synthetic spikes in noise)
# ---------------------------------------------------------------------------------------------

def test_detect_spikes_counts_and_polarity_synthetic():
    """SYNTHETIC: 50 negative 'spikes' (12 x noise sd) on one channel, with a weaker copy on its
    neighbours, in white noise. Each is detected once, on the right channel, with sign -1."""
    rng = np.random.default_rng(4)
    x, y = _two_column_shank(15.0, 48)
    n = int(FS * 2)
    v = rng.standard_normal((x.size, n))
    times = np.arange(50) * 1000 + 500
    i = 40
    shape = -np.exp(-0.5 * ((np.arange(-15, 16)) / 4.0) ** 2)
    for t in times:
        v[i, t - 15:t + 16] += 12 * shape
        for j in (i - 2, i + 2):
            v[j, t - 15:t + 16] += 5 * shape
    ch, samp, sign = dsp.detect_spikes(v, x, y)
    # white-noise crossings of 4 sd also occur elsewhere (as in real data); look only at channels
    # within the 150-um de-duplication radius and +-8 samples around each inserted spike: exactly one
    # detection, on channel i, negative, at the inserted time (+-3 samples, noise can move the peak)
    d_um = np.abs((x - x[i]) + 1j * (y - y[i]))
    for t in times:
        near = (np.abs(samp - t) <= 8) & (d_um[ch] <= spec.SPIKE_SPATIAL_DEDUP_RADIUS_UM)
        assert near.sum() == 1
        assert ch[near][0] == i and sign[near][0] == -1 and abs(samp[near][0] - t) <= 3


# ---------------------------------------------------------------------------------------------
# Snippet selection never reads outside the file
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("duration", [26.0, 45.3, 60.75, 133.06, 1367.13])
def test_snippet_windows_inside_file_synthetic(duration):
    """SYNTHETIC durations: every padded read window lies inside [0, n_samples) and snippets
    do not overlap; the first/last 10 s are skipped."""
    n_samples = int(duration * FS)
    try:
        starts = feat.select_snippet_starts(duration)
    except ValueError:
        assert duration < 2 * feat.EDGE_SKIP_S + 5 * feat.SNIPPET_S
        return
    wins = feat.snippet_read_windows(starts, FS, n_samples)
    for w in wins:
        assert 0 <= w["i0"] < w["i1"] <= n_samples
    assert starts.min() >= feat.EDGE_SKIP_S
    assert starts.max() + feat.SNIPPET_S <= duration - feat.EDGE_SKIP_S + 1e-9
    assert np.all(np.diff(starts) >= feat.SNIPPET_S)


def test_snippet_window_outside_raises_synthetic():
    """SYNTHETIC: a snippet requested too close to the end raises instead of reading past it."""
    with pytest.raises(ValueError):
        feat.snippet_read_windows([58.5], FS, int(60 * FS))
    with pytest.raises(ValueError):
        feat.select_snippet_starts(20.0)


# ---------------------------------------------------------------------------------------------
# Per-shank processing does not mix shanks (synthetic NWB-like file)
# ---------------------------------------------------------------------------------------------

XPOS = np.array([27, 59, 277, 309, 527, 559, 777, 809], dtype=float)


def _write_synthetic_nwb(path, loud_shank0: bool, seed=5, dur_s=12.0):
    """SYNTHETIC NWB-like HDF5 (only the groups ``features.read_layout`` uses): 4 shanks x 2 columns
    x 6 rows = 48 channels of white noise; optionally a large 1 kHz + 20 Hz signal with
    channel-dependent amplitude on shank 0 only."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * FS)
    xpos = np.concatenate([np.tile(XPOS[2 * s:2 * s + 2], 6) for s in range(4)])
    ypos = np.tile(np.repeat(np.arange(6) * 15.0, 2), 4)
    nc = xpos.size
    data = rng.normal(0, 50, (n, nc))
    if loud_shank0:
        t = np.arange(n) / FS
        sh0 = np.arange(12)
        data[:, sh0] += (np.sin(2 * np.pi * 1000 * t)[:, None] * (500 + 100 * sh0)[None, :]
                         + np.sin(2 * np.pi * 20 * t)[:, None] * (3000 - 150 * sh0)[None, :])
    with h5py.File(path, "w") as f:
        g = f.create_group("acquisition/NeuronalData")
        d = g.create_dataset("data", data=np.clip(np.round(data), -32768, 32767).astype(np.int16))
        d.attrs["conversion"] = 1.95e-7
        st = g.create_dataset("starting_time", data=0.0)
        st.attrs["rate"] = FS
        g.create_dataset("electrodes", data=np.arange(nc))
        e = f.create_group("general/extracellular_ephys/electrodes")
        e.create_dataset("Xpos", data=xpos)
        e.create_dataset("Ypos", data=ypos)
        e.create_dataset("channel_name", data=np.array([f"CH{i}".encode() for i in range(nc)]))
        e.create_dataset("inter_sample_shift", data=feat.np2_sample_shifts(np.arange(nc)))
    return path


def test_per_shank_processing_does_not_mix_shanks_synthetic(tmp_path):
    """SYNTHETIC: adding a large signal to shank 0 changes shank 0's features but leaves the
    features of shanks 1-3 bit-identical (no filter, reference or detector mixes shanks)."""
    pa = _write_synthetic_nwb(str(tmp_path / "quiet.nwb"), loud_shank0=False)
    pb = _write_synthetic_nwb(str(tmp_path / "loud.nwb"), loud_shank0=True)
    kw = dict(n_snippets=2, snippet_s=2.0, edge_skip_s=2.0, online_car="none")
    a = feat.compute_features_for_nwb(pa, **kw)
    b = feat.compute_features_for_nwb(pb, **kw)
    assert len(a) == len(b) == 48
    assert sorted(a["shank"].unique()) == [0, 1, 2, 3]
    cols = [c for c in feat.SNIPPET_FEATURES if c in a.columns]
    other = a["shank"] != 0
    np.testing.assert_array_equal(a.loc[other, cols].to_numpy(), b.loc[other, cols].to_numpy())
    assert not np.allclose(a.loc[~other, "rms_lf_nocar"], b.loc[~other, "rms_lf_nocar"])


def test_sweep_table_and_file_table_synthetic(tmp_path, monkeypatch):
    """The sweep writes one table with all files; the file table resolves names, repeats and defaults."""
    for k in (0, 1):
        _write_synthetic_nwb(str(tmp_path / f"rec{k}.nwb"), loud_shank0=False, seed=k)
    (tmp_path / "files.csv").write_text("file,repeat\nrec0.nwb,0\nrec1.nwb,1\n")
    t = feat.read_file_table(str(tmp_path / "files.csv"))
    assert t["repeat"].tolist() == [0, 1] and set(t["online_car"]) == {"unknown"}
    short = feat.compute_features_for_nwb
    monkeypatch.setattr(feat, "compute_features_for_nwb",
                        lambda *a, **k: short(*a, **{**k, "n_snippets": 1, "snippet_s": 2.0, "edge_skip_s": 2.0}))
    df = feat.compute_sweep("demo", "s1", t, features_dir=str(tmp_path / "out"), n_jobs=1)
    assert len(df) == 96 and sorted(df["repeat"].unique()) == [0, 1]
    stored = pd.read_parquet(tmp_path / "out" / "demo" / "demo_s1_channels.parquet")
    assert stored["nwb_file"].nunique() == 2 and {"rms_ap", "spike_count", "polarity"} <= set(stored.columns)
    with pytest.raises(ValueError, match="column 'file'"):
        (tmp_path / "bad.csv").write_text("name\nx\n")
        feat.read_file_table(str(tmp_path / "bad.csv"))
