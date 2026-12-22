# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""``probe_loc.ephys_atlas.likelihood`` on synthetic numbers: binning along the shank, closed-form fit of a known offset
and gain, positive gain, and preference for the true profile.
"""
from __future__ import annotations

import numpy as np
import pytest

from probe_loc.ephys_atlas import likelihood as LK


def test_bin_along_shank_median_and_shanks():
    depth = np.array([0, 15, 30, 95, 100, 150, 0, 50.0])
    shank = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    vals = np.array([1, 2, 3, 100, 5, 7, 10, 20.0])[:, None]
    b = LK.bin_along_shank(vals, shank, depth, bin_um=100.0)
    assert list(b["shank"]) == [0, 0, 1]
    assert np.allclose(b["depth_um"], [50, 150, 50])
    assert np.allclose(b["values"][:, 0], [2.5, 6.0, 15.0])     # medians (robust to the 100 outlier)
    assert list(b["n"]) == [4, 2, 2]


@pytest.mark.parametrize("mode,a_true,g_true", [("offset", 2.0, 1.0), ("offset_gain", 2.0, 1.5)])
def test_profile_recovers_known_offset_gain(mode, a_true, g_true):
    rng = np.random.default_rng(0)
    B, F = 40, 3
    mu = rng.normal(0, 2, (1, B, F))                            # SYNTHETIC atlas profile
    y = a_true + g_true * mu[0] + 0.01 * rng.standard_normal((B, F))
    sd = np.full_like(mu, 0.1)
    prior = LK.NuisancePrior(tau_offset_sd=100.0, tau_gain=100.0, gain_max=5.0)
    a, g = LK.profile_nuisance(y, mu, sd, mode, np.ones(F) * 100.0, prior)
    assert np.allclose(a, a_true, atol=0.02)
    assert np.allclose(g, g_true, atol=0.02)


def test_gain_stays_positive():
    rng = np.random.default_rng(1)
    mu = rng.normal(0, 1, (1, 30, 2))
    y = -2.0 * mu[0]                                            # anti-correlated observation
    a, g = LK.profile_nuisance(y, mu, np.ones_like(mu), "offset_gain", np.ones(2) * 10, LK.NuisancePrior())
    assert np.all(g >= LK.NuisancePrior().gain_min)


def test_loglik_prefers_true_profile_under_each_mode():
    rng = np.random.default_rng(2)
    B, F = 30, 4
    true = rng.normal(0, 1, (B, F))
    wrong = np.roll(true, 7, axis=0)
    y = 3.0 + true
    mu = np.stack([true, wrong])
    sd = np.full_like(mu, 0.3)
    for mode in ("offset", "offset_gain"):
        ll = LK.loglik(y, mu, sd, mode, global_sd=np.ones(F))
        assert ll[0] > ll[1]
    # without a nuisance (and without an offset in the data) the true profile also wins
    ll = LK.loglik(true, mu, sd, "none")
    assert ll[0] > ll[1]


def test_missing_observations_are_ignored():
    mu = np.zeros((2, 5, 1))
    sd = np.ones_like(mu)
    y = np.array([[0.0], [np.nan], [0.0], [np.nan], [0.0]])
    ll = LK.loglik(y, mu, sd, "none")
    full = LK.loglik(np.zeros((3, 1)), mu[:, :3], sd[:, :3], "none")
    assert np.allclose(ll, full)


def test_feature_sets_partition():
    avail = ["rms_ap_db", "spike_rate_log10", "cor_ratio", "rms_lf_db", "psd_delta", "psd_delta_rel",
             "alpha_mean", "psd_lfp_csd"]
    assert set(LK.feature_set("ap", avail)) | set(LK.feature_set("lfp", avail)) == set(avail)
    assert not set(LK.feature_set("ap", avail)) & set(LK.feature_set("lfp", avail))
    assert "alpha_mean" not in LK.feature_set("portable", avail)
