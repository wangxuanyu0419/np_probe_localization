# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Current source density (CSD) and LFP band-power maps for one shank.

These functions work on plain arrays and are NOT used by the localisation method. Including CSD in the likelihood
is planned. Use them to look at a recording: CSD needs a stimulus with known onset times.

CSD here is the second spatial derivative of the event-averaged LFP, C(z) = -sigma d2V/dz2 (Nicholson and
Freeman 1975; Mitzdorf 1985), with the boundary method of Vaknin et al. (1988): the first and last site are
repeated one pitch beyond the shank, so the CSD is defined at every site. The estimate assumes that activity is
uniform in the plane perpendicular to the shank. A sink is negative.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from .lfp import band_power, welch_psd

DEFAULT_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 12.0),
    "alpha_beta": (12.0, 30.0),
    "gamma": (30.0, 80.0),
    "high_gamma": (80.0, 200.0),
}


def band_power_table(lfp_uv: np.ndarray, fs_hz: float, channel_index=None, bands: dict = DEFAULT_BANDS,
                     nperseg_s: float = 2.0) -> pd.DataFrame:
    """Band power (uV^2) per channel: ``channel_index`` plus one column per band. ``lfp_uv`` is (time, channel)."""
    f, psd = welch_psd(lfp_uv, fs_hz, nperseg_s)
    out = dict(channel_index=np.arange(lfp_uv.shape[1]) if channel_index is None else channel_index)
    out.update({name: band_power(f, psd, lo, hi) for name, (lo, hi) in bands.items()})
    return pd.DataFrame(out)


def relative_power_map(lfp_uv: np.ndarray, fs_hz: float, freq_range=(1.0, 150.0), nperseg_s: float = 2.0):
    """Power per frequency and channel, divided by the maximum over the channels at that frequency.

    Give the channels of ONE shank. Returns (frequencies, map of shape (n_channels, n_freqs), values 0 to 1).
    """
    f, psd = welch_psd(lfp_uv, fs_hz, nperseg_s)
    m = (f >= freq_range[0]) & (f <= freq_range[1])
    p = psd[m].T
    top = p.max(axis=0, keepdims=True)
    return f[m], p / np.where(top > 0, top, np.nan)


def event_average(lfp_uv: np.ndarray, fs_hz: float, onset_times_s, before_ms: float = 100.0,
                  after_ms: float = 400.0):
    """Mean LFP around events. Events whose window is not completely inside the recording are left out.

    Parameters
    ----------
    lfp_uv : (n_samples, n_channels). onset_times_s : event times relative to the first sample.

    Returns
    -------
    (time_ms, mean of shape (n_window, n_channels), number of events used)
    """
    pre, post = int(round(before_ms * fs_hz / 1000.0)), int(round(after_ms * fs_hz / 1000.0))
    onset = np.round(np.asarray(onset_times_s, dtype=float) * fs_hz).astype(int)
    onset = onset[(onset >= pre) & (onset + post <= len(lfp_uv))]
    if len(onset) == 0:
        raise ValueError("no event has its complete window inside the recording")
    window = np.arange(-pre, post)
    return window / fs_hz * 1000.0, np.mean([lfp_uv[k + window] for k in onset], axis=0), len(onset)


def csd_second_derivative(lfp_zt: np.ndarray, depth_um: np.ndarray, sigma: float = 0.3, vaknin: bool = True,
                          smooth_sigma_um: float = 0.0) -> np.ndarray:
    """One-dimensional CSD of one shank, -sigma d2V/dz2.

    Parameters
    ----------
    lfp_zt : (n_depth, n_time), one trace per depth (average the two columns first, see ``lfp.row_profile``).
    depth_um : (n_depth,) positions, ascending or descending; the spacing may vary.
    sigma : conductivity of the tissue in S/m.
    vaknin : repeat the first and last trace beyond the shank. False: the first and last row are NaN.
    smooth_sigma_um : SD of a Gaussian smoothing along depth before the derivative (0 = none).

    Returns
    -------
    (n_depth, n_time). Input in V gives A/m^3; input in uV gives uA/m^3.
    """
    v = np.asarray(lfp_zt, dtype=float)
    depth_um = np.asarray(depth_um, dtype=float)
    if len(depth_um) != len(v):
        raise ValueError(f"depth_um has {len(depth_um)} entries but the LFP has {len(v)} depths")
    if len(v) < 3:
        raise ValueError(f"at least 3 depths are needed, got {len(v)}")
    if smooth_sigma_um > 0:
        pitch = float(np.mean(np.abs(np.diff(depth_um))))
        v = ndimage.gaussian_filter1d(v, sigma=smooth_sigma_um / pitch, axis=0, mode="nearest")
    z = depth_um * 1e-6
    if vaknin:
        z = np.concatenate([[2 * z[0] - z[1]], z, [2 * z[-1] - z[-2]]])
        v = np.concatenate([v[:1], v, v[-1:]])
    h = np.diff(z)[:, None]
    slope = np.diff(v, axis=0) / h
    csd = -sigma * 2.0 * np.diff(slope, axis=0) / (h[:-1] + h[1:])
    if not vaknin:
        csd = np.pad(csd, ((1, 1), (0, 0)), constant_values=np.nan)
    return csd


def compute_csd_per_shank(mean_uv_by_shank: dict, depth_um_by_shank: dict, **kwargs) -> dict:
    """CSD of several shanks.

    Parameters
    ----------
    mean_uv_by_shank : {shank: (n_time, n_depth) event average}. depth_um_by_shank : {shank: (n_depth,)}.
    kwargs : passed to :func:`csd_second_derivative`.

    Returns
    -------
    {shank: {"csd": (n_depth, n_time), "depth_um": (n_depth,)}}
    """
    return {sh: dict(csd=csd_second_derivative(np.asarray(v).T, depth_um_by_shank[sh], **kwargs),
                     depth_um=np.asarray(depth_um_by_shank[sh], dtype=float))
            for sh, v in mean_uv_by_shank.items()}
