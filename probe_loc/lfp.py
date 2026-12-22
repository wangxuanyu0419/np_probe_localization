# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Local field potential (LFP) helpers that work on plain arrays.

Band-pass filter and resampling, correlation between neighbouring sites, simple spectral features, and depth
profiles. They are independent of the localisation method: nothing in ``probe_loc.ephys_atlas`` uses them. They
prepare the planned use of current source density (``probe_loc.csd``).

Units: traces in microvolts, shape (n_samples, n_channels); frequencies in Hz; positions in um. Channel tables
have one row per channel with ``channel_index``, ``shank``, ``column`` and ``y_um`` (height above the lowest
electrode).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal
from scipy.integrate import trapezoid

DEFAULT_LOW_HZ = 1.0
DEFAULT_HIGH_HZ = 300.0
DEFAULT_TARGET_FS_HZ = 1000.0
DEFAULT_NOTCH_Q = 30.0
#: Distances to the neighbouring sites of the same column (row pitch of Neuropixels 2.0: 15 um).
STEP_15UM = 15.0
STEP_30UM = 30.0
#: Bands of :func:`spectral_features_table` (mains frequency 50 Hz).
LINE_NOISE_BAND_HZ = (49.0, 51.0)
LINE_REF_BAND_HZ = (40.0, 60.0)
HF_BAND_HZ = (150.0, 300.0)


def bandpass_uv(trace_uv: np.ndarray, fs_hz: float, low_hz: float = DEFAULT_LOW_HZ,
                high_hz: float = DEFAULT_HIGH_HZ, notch_hz: float | None = None,
                notch_q: float = DEFAULT_NOTCH_Q) -> np.ndarray:
    """Zero-phase band-pass (order-3 Butterworth), optionally with a notch at the mains frequency.

    Parameters
    ----------
    trace_uv : (n_samples, n_channels) trace.
    fs_hz : sampling rate. Filter before downsampling.
    low_hz, high_hz : band edges.
    notch_hz : e.g. 50 or 60; ``None`` = no notch. Do not use a notch before :func:`spectral_features_table`,
        which measures the mains contamination.
    notch_q : quality factor of the notch.
    """
    x = np.asarray(trace_uv, dtype=float)
    sos = signal.butter(3, [low_hz, high_hz], btype="band", output="sos", fs=fs_hz)
    y = signal.sosfiltfilt(sos, x, axis=0)
    if notch_hz is not None:
        b, a = signal.iirnotch(notch_hz, notch_q, fs_hz)
        y = signal.filtfilt(b, a, y, axis=0)
    return y


def resample_uv(trace_uv: np.ndarray, fs_hz: float, target_fs_hz: float = DEFAULT_TARGET_FS_HZ) -> np.ndarray:
    """Polyphase resampling to ``target_fs_hz``. Both rates are rounded to whole Hz for the ratio."""
    fs, target = int(round(fs_hz)), int(round(target_fs_hz))
    lcm = int(np.lcm(fs, target))
    return signal.resample_poly(np.asarray(trace_uv, dtype=float), lcm // fs, lcm // target, axis=0)


def neighbour_correlation_table(lfp_uv: np.ndarray, channel_table: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of every channel with the sites 15 and 30 um away in the same column.

    Parameters
    ----------
    lfp_uv : (n_samples, n_channels); column ``channel_index`` of the table is the column of this array.
    channel_table : one row per channel (module docstring).

    Returns
    -------
    DataFrame with ``channel_index``, ``nbr_corr_15um_below``, ``nbr_corr_15um_above`` and ``nbr_corr_30um`` (mean
    of both sides, or the one that exists). NaN if the neighbour was not recorded or a trace is constant.
    """
    index = {(int(r.shank), int(r.column), round(float(r.y_um), 1)): int(r.channel_index)
             for r in channel_table.itertuples(index=False)}
    constant = np.std(lfp_uv, axis=0) == 0
    rows = []
    for (shank, column, y_um), ch in index.items():
        def corr(step, shank=shank, column=column, y_um=y_um, ch=ch):
            other = index.get((shank, column, round(y_um + step, 1)))
            if other is None or constant[ch] or constant[other]:
                return np.nan
            return float(np.corrcoef(lfp_uv[:, ch], lfp_uv[:, other])[0, 1])

        far = [c for c in (corr(-STEP_30UM), corr(STEP_30UM)) if np.isfinite(c)]
        rows.append(dict(channel_index=ch, nbr_corr_15um_below=corr(-STEP_15UM),
                         nbr_corr_15um_above=corr(STEP_15UM),
                         nbr_corr_30um=float(np.mean(far)) if far else np.nan))
    return pd.DataFrame(rows)


def welch_psd(lfp_uv: np.ndarray, fs_hz: float, nperseg_s: float = 2.0):
    """(frequencies, PSD in uV^2/Hz of shape (n_freqs, n_channels)) by Welch's method."""
    nperseg = min(len(lfp_uv), int(round(nperseg_s * fs_hz)))
    return signal.welch(lfp_uv, fs=fs_hz, nperseg=nperseg, axis=0)


def band_power(freqs: np.ndarray, psd: np.ndarray, low_hz: float, high_hz: float, exclude=None) -> np.ndarray:
    """Power (uV^2) per channel in a band: trapezoidal integral of the PSD. NaN with fewer than 2 bins."""
    m = (freqs >= low_hz) & (freqs <= high_hz)
    if exclude is not None:
        m &= ~((freqs >= exclude[0]) & (freqs <= exclude[1]))
    if m.sum() < 2:
        return np.full(psd.shape[1], np.nan)
    return trapezoid(psd[m], freqs[m], axis=0)


def spectral_features_table(lfp_uv: np.ndarray, fs_hz: float, channel_index=None,
                            nperseg_s: float = 2.0) -> pd.DataFrame:
    """Mains contamination and high-frequency LFP power per channel.

    Returns
    -------
    DataFrame with ``channel_index``, ``line50_ratio`` (power at 49 to 51 Hz divided by the power at 40 to 60 Hz
    without that band) and ``hf_lfp_power`` (uV^2, 150 to 300 Hz; at the edge of the default pass-band, so only
    useful to compare channels of one recording).
    """
    n = lfp_uv.shape[1]
    f, psd = welch_psd(lfp_uv, fs_hz, nperseg_s)
    line = band_power(f, psd, *LINE_NOISE_BAND_HZ)
    ref = band_power(f, psd, *LINE_REF_BAND_HZ, exclude=LINE_NOISE_BAND_HZ)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ref > 0, line / ref, np.nan)
    return pd.DataFrame(dict(channel_index=np.arange(n) if channel_index is None else channel_index,
                             line50_ratio=ratio, hf_lfp_power=band_power(f, psd, *HF_BAND_HZ)))


def row_profile(channel_df: pd.DataFrame, value_cols: list, group_cols=()) -> pd.DataFrame:
    """Mean over the two columns of a shank at each height: one row per (group, shank, y_um).

    ``n_columns`` tells how many channels were averaged (1 or 2). ``group_cols`` are further columns that must not
    be averaged across, e.g. the recording.
    """
    keys = [*group_cols, "shank", "y_um"]
    g = channel_df.groupby(keys, as_index=False)
    out = g[list(value_cols)].mean().merge(g.size().rename(columns={"size": "n_columns"}), on=keys)
    return out.sort_values(keys).reset_index(drop=True)
