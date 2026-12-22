# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Signal processing for the per-channel features (numpy / scipy).

Ports of the functions of the International Brain Laboratory that define the ephys-atlas features, two
definitions re-expressed in micrometres (``cor_ratio_um``, ``spatial_difference_um``), and a threshold spike
detector that stands in for DARTsort. Every function works on the channels of ONE shank, shape
``(n_channels, n_samples)``, in volts.

Attribution
    Ported (re-typed, not imported) from ``int-brain-lab/ibl-neuropixel`` (``src/ibldsp/voltage.py``, ``utils.py``,
    ``fourier.py``; Copyright (c) 2022 International Brain Laboratory) and ``int-brain-lab/ibleatools``
    (``src/ephysatlas/features.py``; Copyright (c) 2026 International Brain Laboratory), both under the MIT
    licence. The full licence texts are in THIRD_PARTY_NOTICES. Each ported function names its source function
    and lists the changes made.
"""
from __future__ import annotations

import numpy as np
import scipy.fft
import scipy.ndimage
import scipy.signal

from . import feature_spec as fs_spec

# ---------------------------------------------------------------------------------------------
# Basic ports
# ---------------------------------------------------------------------------------------------

def rms(x, axis=-1):
    """Root mean square (port of ``ibldsp.utils.rms``; no mean removal)."""
    return np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2, axis=axis))


def fshift(w, s):
    """Fractional-sample shift along the last axis, in the frequency domain (port of
    ``ibldsp.fourier.fshift``).

    Parameters
    ----------
    w : ndarray (n_channels, n_samples), real
    s : ndarray (n_channels,) or float
        Shift in samples; positive shifts forward in time (IBL convention). IBL's ``destripe``
        applies ``fshift(x, sample_shift)`` with the probe's ADC sample shifts; here the NWB
        ``inter_sample_shift`` values are passed the same way (checked on NP2.0 data: this sign gives the
        lower residual after common-median referencing).
    """
    w = np.asarray(w, dtype=np.float64)
    s = np.asarray(s, dtype=float)
    if np.all(s == 0):
        return w
    ns = w.shape[-1]
    dephas = np.zeros(ns)
    dephas[1] = 1.0
    ang = np.angle(scipy.fft.rfft(dephas))
    W = scipy.fft.rfft(w, axis=-1)
    if s.ndim == 1 and w.ndim == 2:
        s = s[:, None]
    W = W * np.exp(1j * ang * s)
    return np.real(scipy.fft.irfft(W, ns, axis=-1))


def butter_sosfiltfilt(x, fs, btype, wn_hz, order):
    """Zero-phase Butterworth filter along the last axis (as ``ibldsp.voltage.destripe``)."""
    sos = scipy.signal.butter(order, wn_hz, btype=btype, fs=fs, output="sos")
    return scipy.signal.sosfiltfilt(sos, x, axis=-1)


def car_median(x, include):
    """Median common reference over the channels in ``include`` (port of ``ibldsp.voltage.car``
    with operator='median', applied as in ``destripe``: only to channels not labelled 3).

    Parameters
    ----------
    x : ndarray (n_channels, n_samples)
    include : bool ndarray (n_channels,)
        Channels that form the reference AND are re-referenced (IBL: label != 3).
    """
    out = np.array(x, dtype=np.float64, copy=True)
    if np.count_nonzero(include) == 0:
        return out
    out[include] = out[include] - np.median(out[include], axis=0)
    return out


# ---------------------------------------------------------------------------------------------
# Bad channels
# ---------------------------------------------------------------------------------------------

def _detrend_medfilt(x, nmed):
    """Port of ``detect_bad_channels.detrend``: subtract a median-filtered trend (edge-padded)."""
    ntap = int(np.ceil(nmed / 2))
    xf = np.r_[np.zeros(ntap) + x[0], x, np.zeros(ntap) + x[-1]]
    xf = scipy.signal.medfilt(xf, nmed)[ntap:-ntap]
    return x - xf


def _channels_similarity(raw):
    """Port of ``detect_bad_channels.channels_similarity`` (nmed=0): zero-lag cross-correlation of
    each channel with the median trace, normalised by the median trace's auto-correlation."""
    ref = np.median(raw, axis=0)
    ref = ref - np.mean(ref)
    n = raw.shape[-1]
    R = scipy.fft.rfft(ref)
    apeak = scipy.fft.irfft(R * np.conj(R), n=n)[0]
    xx = raw - np.mean(raw, axis=-1)[:, None]
    xc = scipy.fft.irfft(scipy.fft.rfft(xx, axis=-1) * np.conj(R)[None, :], n=n, axis=-1)[:, 0]
    return xc / apeak


def detect_bad_channels(raw, fs, similarity_threshold=(-0.5, 1.0), psd_hf_threshold=None,
                        outside_threshold=-0.75):
    """Port of ``ibldsp.voltage.detect_bad_channels`` (fixed outside_threshold branch only).

    Parameters
    ----------
    raw : ndarray (n_channels, n_samples), volts
        Channels of ONE shank, ORDERED BY HEIGHT (index 0 = deepest), so that "the top of the probe"
        of the IBL logic is the top of the recorded segment.
    fs : float, Hz

    Returns
    -------
    labels : ndarray (n_channels,) float, 0 good / 1 dead / 2 noisy / 3 outside the brain
    xfeats : dict of the per-channel quantities used (rms_raw, xcor_hf, xcor_lf, psd_hf)
    """
    nc = raw.shape[0]
    raw = raw - np.mean(raw, axis=-1)[:, None]
    xcor = _channels_similarity(raw)
    nperseg = min(256, raw.shape[-1])
    fscale, psd = scipy.signal.welch(raw * 1e6, fs=fs, nperseg=nperseg)  # uV^2/Hz
    if fs > 2600:
        psd_hf_threshold = 0.02 if psd_hf_threshold is None else psd_hf_threshold
        sos = scipy.signal.butter(3, 300 / fs * 2, btype="highpass", output="sos")
    else:
        psd_hf_threshold = 1.4 if psd_hf_threshold is None else psd_hf_threshold
        sos = scipy.signal.butter(3, 1 / fs * 2, btype="highpass", output="sos")
    hf = scipy.signal.sosfiltfilt(sos, raw, axis=-1)
    xcorf = _channels_similarity(hf)
    xfeats = {
        "rms_raw": rms(raw),
        "xcor_hf": _detrend_medfilt(xcor, 11),
        "xcor_lf": xcorf - _detrend_medfilt(xcorf, 11) - 1,
        "psd_hf": np.mean(psd[:, fscale > (fs / 2 * 0.8)], axis=-1),
    }
    labels = np.zeros(nc)
    idead = np.where(similarity_threshold[0] > xfeats["xcor_hf"])[0]
    inoisy = np.where(np.logical_or(xfeats["psd_hf"] > psd_hf_threshold,
                                    xfeats["xcor_hf"] > similarity_threshold[1]))[0]
    ioutside = np.where(xfeats["xcor_lf"] < outside_threshold)[0]
    if ioutside.size > 0 and ioutside[-1] == (nc - 1):
        # only the contiguous run that reaches the top channel counts as outside the brain
        a = np.cumsum(np.r_[0, np.diff(ioutside) - 1])
        ioutside = ioutside[a == np.max(a)]
        labels[ioutside] = 3
    labels[idead] = 1
    labels[inoisy] = 2
    return labels, xfeats


def interpolate_bad_channels(data, labels, x_um, y_um, p=fs_spec.KRIGING_P,
                             kriging_distance_um=fs_spec.KRIGING_DISTANCE_UM):
    """Port of ``ibldsp.voltage.interpolate_bad_channels`` (kriging branch, groupby_y=False).

    Channels labelled 1 or 2 are replaced by an exp(-(d/20 um)^1.3)-weighted mean of the good
    channels of the same shank (weights < 0.005 dropped). Already in micrometres, so the same
    definition holds on NP2.0. Returns a modified copy.
    """
    data = np.array(data, dtype=np.float64, copy=True)
    bad = np.where(np.logical_or(labels == 1, labels == 2))[0]
    for i in bad:
        offset = np.abs(x_um - x_um[i] + 1j * (y_um - y_um[i]))
        weights = np.exp(-((offset / kriging_distance_um) ** p))
        weights[bad] = 0
        weights[weights < 0.005] = 0
        wsum = np.sum(weights)
        if wsum == 0:
            data[i, :] = 0
            continue
        weights = weights / wsum
        imult = np.where(weights > 0.005)[0]
        data[i, :] = weights[imult] @ data[imult, :]
    return data


# ---------------------------------------------------------------------------------------------
# Spectral band features
# ---------------------------------------------------------------------------------------------

def lf_band_features(data, fs, bands=None):
    """Port of ``ibleatools.features.lf`` without the specparam decay features.

    Returns a dict: ``rms_lf`` (same unit as ``data``) and ``psd_<band>`` (dB re unit^2/Hz), each an
    array (n_channels,). Periodogram: ``scipy.signal.periodogram(data, fs)`` with its defaults
    (boxcar window, constant detrend, density scaling, one-sided), as in IBL.
    """
    bands = fs_spec.IBL_BANDS if bands is None else bands
    fscale, period = scipy.signal.periodogram(data, fs, axis=-1)
    out = {"rms_lf": rms(data, axis=-1)}
    for b, rng in bands.items():
        w = fs_spec.band_weights(fscale, rng)
        with np.errstate(divide="ignore"):
            out[f"psd_{b}"] = 10 * np.log10(np.sum(period * w / np.sum(w), axis=-1))
    return out


# ---------------------------------------------------------------------------------------------
# Micrometre-based spatial definitions
# ---------------------------------------------------------------------------------------------

def _row_grid(x_um, y_um):
    """Row/column lookup of one shank: unique heights (rows), unique x (columns), and a table
    ``idx[row, col]`` -> channel index (-1 where no site). Also the row pitch (median diff)."""
    ys = np.unique(y_um)
    xs = np.unique(x_um)
    idx = -np.ones((ys.size, xs.size), dtype=int)
    r = np.searchsorted(ys, y_um)
    c = np.searchsorted(xs, x_um)
    idx[r, c] = np.arange(len(y_um))
    pitch = float(np.median(np.diff(ys))) if ys.size > 1 else np.nan
    return ys, xs, idx, r, pitch


def cor_ratio_um(v, x_um, y_um, half_width_um=fs_spec.COR_RATIO_HALF_WIDTH_UM):
    """Cross-/auto-correlation ratio with a micrometre neighbourhood.

    Port of ``ibleatools.features.xcor_acor_ratio`` with its channel-count neighbourhood (channel
    indices -8..+8, i.e. 80 um on NP1.0) replaced by: all sites of this shank whose height differs by
    at most ``half_width_um`` (both columns). As in IBL: zero-lag covariance (no mean removal - the
    AP band is zero-mean), the channel itself is included in the mean, positions beyond the ends of
    the segment are mirrored (reflection without repeating the end row, like IBL's ``i_mirror``),
    and a mirrored copy of the channel itself is excluded (IBL sets it to NaN).

    Parameters
    ----------
    v : ndarray (n_channels, n_samples)
        Destriped AP band of ONE shank.
    x_um, y_um : ndarray (n_channels,)
    half_width_um : float

    Returns
    -------
    ndarray (n_channels,)
    """
    v = np.asarray(v, dtype=np.float64)
    cov = v @ v.T
    ys, xs, idx, rows, pitch = _row_grid(x_um, y_um)
    nrow = ys.size
    kmax = int(np.floor(half_width_um / pitch + 1e-6)) if np.isfinite(pitch) else 0
    out = np.full(v.shape[0], np.nan)
    for i in range(v.shape[0]):
        vals = []
        for k in range(-kmax, kmax + 1):
            rr = rows[i] + k
            if rr < 0:
                rr = -rr
            elif rr > nrow - 1:
                rr = 2 * (nrow - 1) - rr
            if rr < 0 or rr > nrow - 1:
                continue
            for c in range(xs.size):
                j = idx[rr, c]
                if j < 0 or (j == i and k != 0):
                    continue
                vals.append(cov[i, j])
        if cov[i, i] > 0 and vals:
            out[i] = np.mean(vals) / cov[i, i]
    return out


def _interp_matrix(ys, targets):
    """Linear-interpolation matrix W (len(targets), len(ys)) so that W @ f(ys) = f(targets).
    Rows for targets outside [ys[0], ys[-1]] are all NaN."""
    W = np.zeros((len(targets), len(ys)))
    for k, t in enumerate(targets):
        if t < ys[0] - 1e-6 or t > ys[-1] + 1e-6:
            W[k, :] = np.nan
            continue
        j = int(np.searchsorted(ys, t))
        if j < len(ys) and abs(ys[j] - t) < 1e-6:
            W[k, j] = 1.0
            continue
        j0, j1 = j - 1, j
        a = (t - ys[j0]) / (ys[j1] - ys[j0])
        W[k, j0], W[k, j1] = 1 - a, a
    return W


def spatial_difference_um(v, x_um, y_um, order=1, baseline_um=fs_spec.BPR_BASELINE_UM,
                          sigma=fs_spec.TISSUE_CONDUCTIVITY_S_PER_M, scale=True):
    """First (bipolar, ``_bpr``) or second (``_csd``) spatial difference over a fixed baseline in um.

    Port of ``ibldsp.voltage.current_source_density(method='diff')``, which differences consecutive
    sites of one column (40 um apart on NP1.0). Here the difference is taken over ``baseline_um``
    along each column, interpolating linearly between sites when the pitch does not divide it
    (exact on NP1.0, interpolated on 15-um NP2.0 rows). Scaling as IBL: / (baseline in m)^order
    x sigma -> A/m^2 (order 1) or A/m^3 (order 2).

    Order 1 is a forward difference f(y + b) - f(y) assigned to y (IBL: np.diff assigned to the lower
    site); rows without a site b above copy the highest valid row (IBL copies its last row).
    Order 2 is f(y - b) - 2 f(y) + f(y + b); rows lacking either neighbour copy the nearest valid row.

    Parameters
    ----------
    v : ndarray (n_channels, n_samples), one shank
    x_um, y_um : ndarray (n_channels,)
    order : 1 or 2

    Returns
    -------
    ndarray (n_channels, n_samples)
    """
    v = np.asarray(v, dtype=np.float64)
    out = np.full(v.shape, np.nan)
    b = float(baseline_um)
    for xc in np.unique(x_um):
        ind = np.where(x_um == xc)[0]
        ind = ind[np.argsort(y_um[ind])]
        ys = y_um[ind].astype(float)
        vc = v[ind]
        if order == 1:
            Wp = _interp_matrix(ys, ys + b)
            valid = np.isfinite(Wp[:, 0])
            d = np.full(vc.shape, np.nan)
            d[valid] = Wp[valid] @ vc - vc[valid]
        elif order == 2:
            Wp = _interp_matrix(ys, ys + b)
            Wm = _interp_matrix(ys, ys - b)
            valid = np.isfinite(Wp[:, 0]) & np.isfinite(Wm[:, 0])
            d = np.full(vc.shape, np.nan)
            d[valid] = Wm[valid] @ vc - 2 * vc[valid] + Wp[valid] @ vc
        else:
            raise ValueError("order must be 1 or 2")
        if not np.any(valid):
            continue
        iv = np.where(valid)[0]
        # copy the nearest valid row into invalid rows (IBL copies its first/last row)
        for k in np.where(~valid)[0]:
            d[k] = d[iv[np.argmin(np.abs(iv - k))]]
        if scale:
            d = d / (b * 1e-6) ** order * sigma
        out[ind] = d
    return out


# ---------------------------------------------------------------------------------------------
# Spike detection (stand-in for DARTsort's voltage detection)
# ---------------------------------------------------------------------------------------------

def detect_spikes(ap, x_um, y_um, threshold=fs_spec.SPIKE_THRESHOLD_RMS,
                  temporal_radius=fs_spec.SPIKE_TEMPORAL_DEDUP_SAMPLES,
                  spatial_radius_um=fs_spec.SPIKE_SPATIAL_DEDUP_RADIUS_UM,
                  positive_dedup_samples=fs_spec.SPIKE_POSITIVE_DEDUP_SAMPLES):
    """Threshold spike detection on the destriped AP band of one shank.

    Approximates the detection step IBL runs through DARTsort (``ibleatools.features.
    dart_subtraction_numpy``: data / channel RMS, ``voltage_threshold=4``,
    ``spatial_dedup_radius_um=150``, ``positive_temporal_dedup_radius_samples=7``). Not ported:
    the iterative subtraction, the NN denoiser and the residual-norm acceptance test.

    Steps: z = x / rms(x) per channel; a sample is a detection when |z| >= threshold and |z| is the
    maximum of |z| within +-``temporal_radius`` samples on all channels within ``spatial_radius_um``
    (Euclidean distance on the shank); positive detections are dropped when a negative crossing
    (z <= -threshold) occurs within +-``positive_dedup_samples`` samples on a channel within the
    same radius.

    Returns
    -------
    channel : ndarray[int]  detection channel of each spike
    sample : ndarray[int]
    sign : ndarray[float]   sign of z at the detection (-1 negative-going)
    """
    ap = np.asarray(ap, dtype=np.float32)
    r = rms(ap, axis=-1).astype(np.float32)
    r[r == 0] = np.inf
    z = ap / r[:, None]
    e = np.abs(z)
    size = 2 * int(temporal_radius) + 1
    et = scipy.ndimage.maximum_filter1d(e, size=size, axis=1, mode="nearest")
    dist = np.abs((x_um[:, None] - x_um[None, :]) + 1j * (y_um[:, None] - y_um[None, :]))
    nbrs = [np.where(dist[i] <= spatial_radius_um)[0] for i in range(len(x_um))]
    es = np.empty_like(et)
    for i, nb in enumerate(nbrs):
        es[i] = et[nb].max(axis=0)
    cand = (e >= threshold) & (e >= es)
    neg = (z <= -threshold).astype(np.uint8)
    negt = scipy.ndimage.maximum_filter1d(neg, size=2 * int(positive_dedup_samples) + 1, axis=1,
                                          mode="nearest")
    negs = np.zeros_like(negt)
    for i, nb in enumerate(nbrs):
        negs[i] = negt[nb].max(axis=0)
    keep = cand & ~((z > 0) & (negs > 0))
    ch, t = np.nonzero(keep)
    return ch, t, np.sign(z[ch, t]).astype(float)
