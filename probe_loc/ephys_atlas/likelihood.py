# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Observation model: how likely are the features measured on a probe, given a candidate placement?

The gridded atlas (:class:`probe_loc.ephys_atlas.build.EphysAtlas`) gives the expected value and spread.

Model (per probe, per 100 um bin b along a shank, per feature f)
    y_bf = a_f + g_f * mu_f(x_b) + e_bf,   e_bf ~ Student-t(nu, scale = sd_f(x_b))
    * x_b: the bin centre's atlas position under the candidate placement (from
      :mod:`probe_loc.ephys_atlas.localize`).
    * mu_f, sd_f: atlas mean and predictive SD (trilinear).
    * Nuisance ``a_f`` (offset), ``g_f`` (gain) are per probe and per feature, shared by all shanks
      of one probe. ``nuisance`` = "none" (a = 0, g = 1), "offset" (a free), "offset_gain" (a, g
      free). They are profiled out in closed form: the penalised weighted least-squares solution with
      weights 1/sd^2 and Gaussian priors a ~ N(0, tau_a^2), g ~ N(1, tau_g^2); g is clipped to
      [g_min, g_max] (> 0) and a re-solved if clipped. The Student-t log density is then evaluated at
      the profiled residuals, and the two prior log densities are added.
    * Binning to 100 um (median of the channels of a bin) tames channel-to-channel correlation; the
      remaining correlation (between neighbouring bins and between features) is absorbed by a
      temperature T that divides the summed log-likelihood, calibrated in ``validate_ibl``.

Inputs
    Observations as arrays (values (n, F), shank id (n,), depth along shank (n,)); an EphysAtlas.

Outputs
    Log-likelihood per candidate (vectorised over candidates) and the fitted nuisance parameters.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
from scipy.special import gammaln

NUISANCE_MODES = ("none", "offset", "offset_gain")

# ---------------------------------------------------------------------------------------------
# Feature sets used in the validation (names are atlas feature names, see reference.py)
# ---------------------------------------------------------------------------------------------
PORTABLE_FEATURES = [
    "rms_ap_db", "spike_rate_log10", "cor_ratio", "rms_lf_db",
    "psd_delta", "psd_theta", "psd_alpha", "psd_beta", "psd_gamma",
    "psd_delta_rel", "psd_theta_rel", "psd_alpha_rel", "psd_beta_rel", "psd_gamma_rel",
]
_AP_BAND = {"rms_ap_db", "cor_ratio", "spike_rate_log10", "alpha_mean", "alpha_std", "polarity",
            "peak_val_uv", "trough_val_uv", "tip_val_uv", "peak_time_ms", "trough_time_ms",
            "tip_time_ms", "recovery_time_ms", "depolarisation_slope", "repolarisation_slope",
            "recovery_slope", "spatial_spread_um", "spatial_spread_um_std", "slowness_s_per_m",
            "slowness_s_per_m_std"}


def feature_set(name: str, available) -> list:
    """Feature list of a named set, restricted to (and ordered as) ``available``.

    'all' = every atlas feature; 'portable' = PORTABLE_FEATURES; 'ap' = AP-band and spike/waveform
    features; 'lfp' = everything else (LF band, PSD, spectral parameterisation, CSD, bipolar).
    """
    available = list(available)
    if name == "all":
        return available
    if name == "portable":
        return [f for f in available if f in PORTABLE_FEATURES]
    if name == "ap":
        return [f for f in available if f in _AP_BAND]
    if name == "lfp":
        return [f for f in available if f not in _AP_BAND]
    raise ValueError(f"unknown feature set {name!r}")


# ---------------------------------------------------------------------------------------------
# Binning
# ---------------------------------------------------------------------------------------------

def bin_along_shank(values: np.ndarray, shank: np.ndarray, depth_um: np.ndarray,
                    bin_um: float = 100.0, extra: np.ndarray | None = None) -> dict:
    """Median of channels within ``bin_um`` bins of probe-local depth, separately per shank.

    Parameters
    ----------
    values : (n, F) per-channel features (NaN = missing).
    shank : (n,) shank id per channel.
    depth_um : (n,) height above the lowest site row along the shank (``y_um``; for IBL
        tables ``axial_um``).
    bin_um : bin width; bin k covers [k*bin_um, (k+1)*bin_um).
    extra : optional (n, k) per-channel quantities averaged (mean) per bin, e.g. positions.

    Returns
    -------
    dict with values (B, F) nanmedian, shank (B,), depth_um (B,) bin centre, n (B,) channels per
    bin, extra (B, k) or None.
    """
    values = np.asarray(values, dtype=np.float64)
    shank = np.asarray(shank)
    depth_um = np.asarray(depth_um, dtype=np.float64)
    k = np.floor(depth_um / bin_um).astype(np.int64)
    keys = np.unique(np.c_[shank, k], axis=0)
    B = len(keys)
    out = np.full((B, values.shape[1]), np.nan)
    n = np.zeros(B, np.int64)
    ex = None if extra is None else np.full((B, np.asarray(extra).shape[1]), np.nan)
    for j, (s, kk) in enumerate(keys):
        sel = (shank == s) & (k == kk)
        n[j] = sel.sum()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN feature in a bin -> NaN
            out[j] = np.nanmedian(values[sel], axis=0)
        if ex is not None:
            ex[j] = np.asarray(extra)[sel].mean(axis=0)
    return dict(values=out, shank=keys[:, 0], depth_um=(keys[:, 1] + 0.5) * bin_um, n=n, extra=ex)


# ---------------------------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------------------------
@dataclasses.dataclass
class NuisancePrior:
    """Priors of the per-probe nuisance parameters.

    tau_offset_sd : offset prior SD in units of each feature's global atlas SD (wide by default).
    tau_gain : gain prior SD around 1.
    gain_min, gain_max : hard limits keeping the gain positive.
    """
    tau_offset_sd: float = 3.0
    tau_gain: float = 0.3
    gain_min: float = 0.2
    gain_max: float = 3.0


def student_t_logpdf(r: np.ndarray, scale: np.ndarray, nu: float) -> np.ndarray:
    """Log density of a location-0 Student-t with ``nu`` degrees of freedom at r."""
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
    return c - np.log(scale) - (nu + 1) / 2 * np.log1p((r / scale) ** 2 / nu)


def profile_nuisance(y: np.ndarray, mu: np.ndarray, sd: np.ndarray, mode: str,
                     tau_a: np.ndarray, prior: NuisancePrior):
    """Closed-form penalised profile of offset a_f and gain g_f, vectorised over candidates.

    Parameters
    ----------
    y : (B, F) observations (NaN = missing); mu, sd : (M, B, F) atlas predictions.
    mode : one of NUISANCE_MODES. tau_a : (F,) offset prior SD (feature units).

    Returns
    -------
    a, g : (M, F)
    """
    if mode not in NUISANCE_MODES:
        raise ValueError(mode)
    M, B, F = mu.shape
    if mode == "none":
        return np.zeros((M, F)), np.ones((M, F))
    valid = np.isfinite(y)[None]
    w = np.where(valid, 1.0 / sd.astype(np.float64) ** 2, 0.0)
    y0 = np.where(np.isfinite(y), y, 0.0)[None]
    pa = 1.0 / tau_a ** 2                      # (F,)
    Sw = w.sum(1)                              # (M, F)
    Swy = (w * y0).sum(1)
    Swm = (w * mu).sum(1)
    if mode == "offset":
        a = (Swy - Swm) / (Sw + pa)
        return a, np.ones_like(a)
    pg = 1.0 / prior.tau_gain ** 2
    Swmm = (w * mu * mu).sum(1)
    Swmy = (w * mu * y0).sum(1)
    # normal equations [[Sw+pa, Swm], [Swm, Swmm+pg]] [a, g] = [Swy, Swmy + pg]
    a11, a12, a22 = Sw + pa, Swm, Swmm + pg
    b1, b2 = Swy, Swmy + pg
    det = a11 * a22 - a12 * a12
    g = (a11 * b2 - a12 * b1) / det
    g = np.clip(g, prior.gain_min, prior.gain_max)
    a = (b1 - g * a12) / a11                   # exact re-solve of a for the (possibly clipped) g
    return a, g


def loglik(y: np.ndarray, mu: np.ndarray, sd: np.ndarray, mode: str = "offset",
           global_sd: np.ndarray | None = None, nu: float = 4.0,
           prior: NuisancePrior | None = None, return_nuisance: bool = False):
    """Summed (untempered) log-likelihood per candidate.

    Parameters
    ----------
    y : (B, F) binned observations. mu, sd : (M, B, F) atlas mean / predictive SD at the bins for
        M candidate placements. mode : nuisance mode. global_sd : (F,) scale for the offset prior.
    nu : Student-t degrees of freedom.

    Returns
    -------
    ll : (M,) sum over bins and features of the log density + nuisance prior log densities.
    (a, g) : (M, F) each, if return_nuisance.
    """
    prior = prior or NuisancePrior()
    F = y.shape[1]
    gsd = np.ones(F) if global_sd is None else np.asarray(global_sd, dtype=np.float64)
    tau_a = prior.tau_offset_sd * gsd
    a, g = profile_nuisance(y, mu, sd, mode, tau_a, prior)
    r = y[None] - a[:, None, :] - g[:, None, :] * mu
    lp = student_t_logpdf(r, sd.astype(np.float64), nu)
    lp = np.where(np.isfinite(y)[None], lp, 0.0)
    ll = lp.sum(axis=(1, 2))
    if mode != "none":
        ll += (-0.5 * (a / tau_a) ** 2).sum(1)
    if mode == "offset_gain":
        ll += (-0.5 * ((g - 1.0) / prior.tau_gain) ** 2).sum(1)
    return (ll, (a, g)) if return_nuisance else ll
