# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Per-channel features of Neuropixels 2.0 four-shank recordings, defined as in the IBL ephys-atlas tables.

The definitions and all differences from the IBL code are listed in :mod:`probe_loc.ephys_atlas.feature_spec`.

Steps per NWB file
    1. Five 5 s snippets spread evenly over the file, without the first and last 10 s. Each is read with 1 s of
       padding on both sides; the whole file is never loaded.
    2. Each shank separately.
       AP band: high-pass 300 Hz (3rd-order Butterworth, zero phase), bad-channel labels, ADC sample-shift
       correction, interpolation of dead and noisy channels, median reference. Features: rms_ap, cor_ratio,
       spike_count (a rate), polarity.
       LF band: low-pass and decimation 30 kHz -> 2.5 kHz, band-pass 0.5-300 Hz, interpolation, median
       reference. Features: rms_lf, psd_<band>, and *_nocar without the reference.
       BPR / CSD: the LF traces at 250 Hz, first / second spatial difference over 40 um along each column.
    3. Over the snippets: median; mean for spike_count (missing = 0); most frequent value for channel_labels.
       ``feature_spec.to_atlas_units`` adds the columns in atlas units.

Input files
    NWB with ``acquisition/NeuronalData`` (ElectricalSeries, 30 kHz wideband, all 384 channels) and an electrodes
    table with ``Xpos`` / ``Ypos`` (or ``rel_x`` / ``rel_y``) in um and optionally ``inter_sample_shift``. The NWB files
    are given explicitly (``--files``) or in a table (``--file-table``: CSV with the column ``file`` and optionally
    ``repeat`` and ``online_car``; relative paths are relative to the table).

    A depth sweep is a set of short recordings with different banks. If a bank was recorded more than once,
    give the further recordings another ``repeat`` number: the localisation uses repeat 0 unless told otherwise.

Output files (below ``<features>/<animal>/``)
    <animal>_<sweep>_channels.parquet   the feature table that ``probe-loc localize`` reads
    <animal>_<sweep>_snippets.parquet   values of every snippet
    <animal>_<sweep>_runlog.json        status of every file
    per_file/<file>.parquet             cache, reused unless ``--overwrite`` is given
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
import scipy.signal

from .. import config as _config
from .. import geometry as _geometry
from . import dsp
from . import feature_spec as spec

LOG = logging.getLogger("probe_loc.ephys_atlas.features")

#: Snippet scheme (IBL: 5 x 5 s at 300..1500 s of a recording of about 1 h).
N_SNIPPETS = spec.IBL_N_SNIPPETS
SNIPPET_S = spec.IBL_SNIPPET_DURATION_S
EDGE_SKIP_S = 10.0
#: Extra data read on both sides of a snippet so that the filters have no edge transients inside it.
PAD_S = 1.0
#: 30 kHz -> 2.5 kHz (IBL LF rate).
LF_DECIMATION = 12

SERIES = "acquisition/NeuronalData"
ELECTRODES = "general/extracellular_ephys/electrodes"
ONLINE_CAR_VALUES = ("online_car", "none", "unknown")

#: Raw-unit feature columns produced per snippet (order of the output table).
AP_FEATURES = ["rms_ap", "cor_ratio", "spike_count", "polarity"]
LF_FEATURES = ["rms_lf"] + [f"psd_{b}" for b in spec.BAND_NAMES]
LF_NOCAR_FEATURES = [f"{n}_nocar" for n in LF_FEATURES]
BPR_FEATURES = ["rms_lf_bpr"] + [f"psd_{b}_bpr" for b in spec.BAND_NAMES]
CSD_FEATURES = ["rms_lf_csd"] + [f"psd_{b}_csd" for b in spec.BAND_NAMES]
SNIPPET_FEATURES = AP_FEATURES + LF_FEATURES + LF_NOCAR_FEATURES + BPR_FEATURES + CSD_FEATURES


# ---------------------------------------------------------------------------------------------
# File access
# ---------------------------------------------------------------------------------------------

def _decode(a):
    """bytes/str array -> list of str."""
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def np2_sample_shifts(channel_ids: np.ndarray) -> np.ndarray:
    """ADC sample shifts of an NP2.0 probe (16 ADCs x 2, 16 conversion cycles), in samples.

    Same formula as SpikeInterface ``get_neuropixels_sample_shifts(384, 16, 16)``.
    """
    ch = np.asarray(channel_ids, dtype=int)
    adc = np.floor(ch / 32) * 2 + ch % 2
    out = np.zeros(ch.size)
    for a in np.unique(adc):
        i = np.where(adc == a)[0]
        out[i] = np.argsort(np.argsort(ch[i])) / 16.0
    return out


def read_layout(f: h5py.File) -> dict:
    """Read the time base and the electrode geometry of an open NWB file (no signal data).

    Returns
    -------
    dict with keys: data (h5py dataset, n_samples x n_channels), conversion (V/bit), fs_hz,
    n_samples, duration_s, time_mode, timestamps_contiguous (bool or None), channels (DataFrame:
    channel_index [column of the data array], nwb_channel_id, shank, column, x_um, y_um, bank,
    sample_shift).

    Raises
    ------
    KeyError if Xpos/Ypos are missing from the electrodes table.
    """
    g = f[SERIES]
    data = g["data"]
    n_samples, n_ch = data.shape
    # `conversion` alone gives volts. Some files made from Open Ephys data repeat the same value in
    # `channel_conversion`; it is not a further factor there.
    conversion = float(data.attrs.get("conversion", 1.0))
    if "starting_time" in g:
        fs = float(g["starting_time"].attrs["rate"])
        time_mode, contiguous = "rate", None
    else:
        ts = g["timestamps"]
        fs = 1.0 / float(ts[1] - ts[0])
        fs = 30000.0 if abs(fs - 30000.0) < 1.0 else fs
        span = float(ts[-1] - ts[0])
        contiguous = abs(span - (n_samples - 1) / fs) < 0.05
        time_mode = "timestamps"
    e = f[ELECTRODES]
    region = g["electrodes"][:] if "electrodes" in g else np.arange(n_ch)
    if "Xpos" in e and "Ypos" in e:
        xpos = e["Xpos"][:][region].astype(float)
        ypos = e["Ypos"][:][region].astype(float)
    elif "rel_x" in e and "rel_y" in e:
        xpos = e["rel_x"][:][region].astype(float)
        ypos = e["rel_y"][:][region].astype(float)
    else:
        raise KeyError("electrodes table has neither Xpos/Ypos nor rel_x/rel_y")
    names = None
    for key in ("channel_name", "channel_names"):
        if key in e:
            names = _decode(e[key][:][region])
            break
    if names is not None and all(n.startswith("CH") for n in names):
        ch_ids = np.array([int(n[2:]) for n in names])
    else:
        ch_ids = np.arange(n_ch)
    if "inter_sample_shift" in e:
        shift = e["inter_sample_shift"][:][region].astype(float)
    else:
        shift = np2_sample_shifts(ch_ids)
    geom = _geometry.build_geometry(xpos, ypos)
    ch = geom.to_dataframe()
    ch["nwb_channel_id"] = ch_ids
    ch["sample_shift"] = shift
    return dict(data=data, conversion=conversion, fs_hz=fs, n_samples=int(n_samples),
                duration_s=n_samples / fs, time_mode=time_mode, timestamps_contiguous=contiguous,
                channels=ch)


# ---------------------------------------------------------------------------------------------
# Snippets
# ---------------------------------------------------------------------------------------------

def select_snippet_starts(duration_s: float, n: int = N_SNIPPETS, snippet_s: float = SNIPPET_S,
                          edge_skip_s: float = EDGE_SKIP_S, pad_s: float = PAD_S) -> np.ndarray:
    """Start times (s from the first sample) of ``n`` snippets spread evenly over the file.

    Follows ``get_snippet_start_times(method='linspace')`` of ibleatools (MIT licence, THIRD_PARTY_NOTICES).
    Changes made: margins of ``edge_skip_s`` instead of 300 s, starts floored to whole seconds. The padded read window
    [start - pad_s, start + snippet_s + pad_s] always lies inside the file (edge_skip_s >= pad_s).

    Raises
    ------
    ValueError if the file is too short or the snippets would overlap.
    """
    if edge_skip_s < pad_s:
        raise ValueError("edge_skip_s must be >= pad_s so the padding stays inside the file")
    t_first = edge_skip_s
    t_last = duration_s - edge_skip_s - snippet_s
    if t_last < t_first:
        raise ValueError(f"file of {duration_s:.1f} s too short for {edge_skip_s} s margins and "
                         f"{snippet_s} s snippets")
    starts = np.floor(np.linspace(t_first, t_last, n))
    if n > 1 and np.min(np.diff(starts)) < snippet_s:
        raise ValueError(f"file of {duration_s:.1f} s too short for {n} non-overlapping snippets")
    return starts


def snippet_read_windows(starts_s, fs_hz: float, n_samples: int, snippet_s: float = SNIPPET_S,
                         pad_s: float = PAD_S):
    """Sample windows to read for each snippet.

    Returns
    -------
    list of dict(i0, i1, core0, core1): read samples [i0, i1) of the file; the snippet itself is
    [core0, core1) relative to i0. Raises ValueError if any window leaves [0, n_samples).
    """
    out = []
    ns_core = int(round(snippet_s * fs_hz))
    npad = int(round(pad_s * fs_hz))
    for t in starts_s:
        c0 = int(round(t * fs_hz))
        i0, i1 = c0 - npad, c0 + ns_core + npad
        if i0 < 0 or i1 > n_samples:
            raise ValueError(f"snippet at {t} s reads [{i0}, {i1}) outside [0, {n_samples})")
        out.append(dict(i0=i0, i1=i1, core0=npad, core1=npad + ns_core))
    return out


# ---------------------------------------------------------------------------------------------
# Per-shank processing of one snippet
# ---------------------------------------------------------------------------------------------

def lf_from_wideband(xs, core0, core1, factor=LF_DECIMATION, fs_hz=spec.IBL_FS_AP_HZ):
    """LF stream from the padded wideband read, as IBL derives the LF of NP2 probes.

    Port of ``ibl-neuropixel`` ``neuropixel.NP2Converter.extract_lfp``: 4th-order Butterworth
    low-pass at 0.8 x 1250 Hz = 1 kHz applied with sosfiltfilt (anti-alias and LP), then every
    ``factor``-th sample (30 kHz -> 2.5 kHz). Changes made: IBL tapers the chunk edges; here the
    per-channel median (DC) is removed first and the 1-s padding is cropped afterwards, so the snippet itself
    has no edge taper. Stands in for NP1.0's separate 2.5 kHz LF ADC.

    Parameters
    ----------
    xs : ndarray (n_channels, n_read_samples), volts, wideband
    core0, core1 : int
        Snippet bounds inside the read, wideband samples (core0 must be a multiple of ``factor``).

    Returns
    -------
    ndarray (n_channels, (core1 - core0) / factor)
    """
    fs_lf = fs_hz / factor
    sos = scipy.signal.butter(4, 0.8 * fs_lf / 2, btype="lowpass", fs=fs_hz, output="sos")
    lw = xs - np.median(xs, axis=1, keepdims=True)
    lw = scipy.signal.sosfiltfilt(sos, lw, axis=1)[:, ::factor]
    if core0 % factor:
        raise ValueError("core0 must be a multiple of the decimation factor")
    c0 = core0 // factor
    n_lf = int(round((core1 - core0) / factor))
    return lw[:, c0:c0 + n_lf]


def destripe_shank(xs, fs_hz, core, x_um, y_um, sample_shift):
    """IBL-style destriping of one shank's padded wideband snippet.

    Parameters
    ----------
    xs : ndarray (n_channels, n_read_samples), volts; channels of ONE shank sorted by height
    fs_hz : float, wideband rate (30 kHz)
    core : (core0, core1) samples of the snippet inside the padded read
    x_um, y_um, sample_shift : ndarray (n_channels,)

    Returns
    -------
    dict with ap (destriped AP, n x ns_core), lf (destriped LF at 2.5 kHz), lf_nocar (LF chain
    without the reference), labels (0/1/2/3), fs_lf
    """
    core0, core1 = core
    # --- AP band: Butterworth high-pass on the padded read, then crop to the snippet
    ap = dsp.butter_sosfiltfilt(xs, fs_hz, "highpass", spec.AP_HIGHPASS_HZ, spec.AP_BUTTER_ORDER)
    ap = ap[:, core0:core1]
    # bad channels from the high-passed snippet (IBL: from the raw AP stream, hardware high-passed)
    labels, _ = dsp.detect_bad_channels(ap, fs_hz)
    ap = dsp.fshift(ap, sample_shift)
    ap = dsp.interpolate_bad_channels(ap, labels, x_um, y_um)
    inside = labels != 3
    ap = dsp.car_median(ap, inside)
    # --- LF band: remove DC, decimate the padded read to 2.5 kHz, crop, then IBL destripe_lfp
    fs_lf = fs_hz / LF_DECIMATION
    lf = lf_from_wideband(xs, core0, core1)
    lf = dsp.butter_sosfiltfilt(lf, fs_lf, "bandpass", spec.LF_BANDPASS_HZ, spec.LF_BUTTER_ORDER)
    # IBL sets the sample shift to 0 for NP2 in destripe_lfp -> no fshift here
    lf = dsp.interpolate_bad_channels(lf, labels, x_um, y_um)
    lf_nocar = lf
    lf = dsp.car_median(lf, inside)
    return dict(ap=ap, lf=lf, lf_nocar=lf_nocar, labels=labels, fs_lf=fs_lf)


def shank_snippet_features(d, fs_hz, x_um, y_um):
    """Per-channel features of one destriped shank snippet (output of ``destripe_shank``).

    Returns
    -------
    dict name -> ndarray (n_channels,), raw units (see ``feature_spec``).
    """
    ap, lf, lf_nocar, fs_lf = d["ap"], d["lf"], d["lf_nocar"], d["fs_lf"]
    nc, ns = ap.shape
    out = {"channel_labels": d["labels"]}
    out["rms_ap"] = dsp.rms(ap)
    out["cor_ratio"] = dsp.cor_ratio_um(ap, x_um, y_um)
    ch, _, sign = dsp.detect_spikes(ap, x_um, y_um)
    counts = np.bincount(ch, minlength=nc)
    out["spike_count"] = counts / (ns / fs_hz)  # spikes/s, as ibleatools >= 0.9.0
    sums = np.bincount(ch, weights=sign, minlength=nc)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["polarity"] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    for k, v in dsp.lf_band_features(lf, fs_lf).items():
        out[k] = v
    for k, v in dsp.lf_band_features(lf_nocar, fs_lf).items():
        out[f"{k}_nocar"] = v
    # BPR / CSD: decimate by 10 (FIR) to 250 Hz as ibleatools.features.csd, no Cadzow denoising
    l250 = scipy.signal.decimate(lf, spec.IBL_CSD_DECIMATE, axis=1, ftype="fir")
    fs_250 = fs_lf / spec.IBL_CSD_DECIMATE
    for order, suffix in ((1, "_bpr"), (2, "_csd")):
        tr = dsp.spatial_difference_um(l250, x_um, y_um, order=order)
        for k, v in dsp.lf_band_features(tr, fs_250).items():
            out[f"{k}{suffix}"] = v
    return out


def destriped_snippet(nwb_path: str, t_start_s: float, duration_s: float = SNIPPET_S,
                      shanks=None):
    """Destriped AP and LF traces of one snippet, per shank (to look at the signals).

    Returns
    -------
    dict shank -> dict(ap, lf, lf_nocar, labels, fs_lf, channels [DataFrame rows of that shank,
    sorted by height]).
    """
    with h5py.File(nwb_path, "r") as f:
        lay = read_layout(f)
        win = snippet_read_windows([t_start_s], lay["fs_hz"], lay["n_samples"], duration_s)[0]
        raw = lay["data"][win["i0"]:win["i1"], :].astype(np.float64).T * lay["conversion"]
    chans = lay["channels"]
    out = {}
    for sh in sorted(chans["shank"].unique()) if shanks is None else shanks:
        rows = chans[chans["shank"] == sh].sort_values(["y_um", "x_um"])
        idx = rows["channel_index"].to_numpy()
        x_um, y_um = rows["x_um"].to_numpy(float), rows["y_um"].to_numpy(float)
        d = destripe_shank(raw[idx], lay["fs_hz"], (win["core0"], win["core1"]), x_um, y_um,
                           rows["sample_shift"].to_numpy())
        d["channels"] = rows.reset_index(drop=True)
        out[int(sh)] = d
    return out


# ---------------------------------------------------------------------------------------------
# Per-file features
# ---------------------------------------------------------------------------------------------

def _aggregate_snippets(snip: pd.DataFrame) -> pd.DataFrame:
    """IBL aggregation over snippets: median (NaN ignored), spike_count mean with missing = 0,
    channel_labels mode (ties -> highest code)."""
    g = snip.groupby("channel_index", sort=True)
    med_cols = [c for c in SNIPPET_FEATURES if c != "spike_count"]
    agg = g[med_cols].median()
    agg["spike_count"] = g["spike_count"].apply(lambda s: s.fillna(0).mean())
    agg["channel_labels"] = g["channel_labels"].agg(
        lambda s: s.value_counts().sort_index(ascending=False).idxmax())
    agg["n_snippets"] = g.size()
    agg["n_snippets_bad"] = g["channel_labels"].agg(lambda s: int(np.isin(s, (1, 2)).sum()))
    return agg.reset_index()


def compute_features_for_nwb(nwb_path: str, animal: str = None, sweep: str = None, repeat: int = 0,
                             n_snippets: int = N_SNIPPETS, snippet_s: float = SNIPPET_S,
                             edge_skip_s: float = EDGE_SKIP_S, online_car: str = "unknown",
                             return_snippets: bool = False):
    """Per-channel features of one NWB file.

    Parameters
    ----------
    nwb_path : str
        NWB file (read in place).
    animal, sweep : str, optional
        Identifiers written into the table.
    repeat : int
        0 for the main recording of a bank, 1, 2, ... for further recordings of the same bank.
    n_snippets, snippet_s, edge_skip_s
        Snippet scheme (default 5 x 5 s, first and last 10 s skipped).
    online_car : str
        'online_car', 'none' or 'unknown': was a common-average reference applied during the recording?
        Written into the table; it does not change the computation.
    return_snippets : bool
        Also return the per-snippet table.

    Returns
    -------
    DataFrame, one row per channel: identifiers (animal, sweep, nwb_file, bank, repeat), geometry
    (channel_index, nwb_channel_id, shank, column, x_um, y_um), quality (channel_labels: mode over snippets,
    n_snippets, n_snippets_bad, online_car, timestamps_contiguous), snippet times (snippet_starts_s, as a
    string), raw-unit features and ``<feature>_atlas`` columns. With ``return_snippets`` a tuple
    (channels, snippets).
    """
    t0 = time.time()
    if online_car not in ONLINE_CAR_VALUES:
        raise ValueError(f"online_car must be one of {ONLINE_CAR_VALUES}, not {online_car!r}")
    if not os.path.isfile(nwb_path):
        raise FileNotFoundError(f"NWB file not found: {nwb_path}")
    nwb_file = os.path.basename(nwb_path)
    rows = []
    with h5py.File(nwb_path, "r") as f:
        lay = read_layout(f)
        chans = lay["channels"]
        starts = select_snippet_starts(lay["duration_s"], n_snippets, snippet_s, edge_skip_s)
        wins = snippet_read_windows(starts, lay["fs_hz"], lay["n_samples"], snippet_s)
        shank_rows = {sh: chans[chans["shank"] == sh].sort_values(["y_um", "x_um"])
                      for sh in sorted(chans["shank"].unique())}
        for k, (t, w) in enumerate(zip(starts, wins)):
            # only this padded snippet is loaded (7 s x 384 channels int16 = 160 MB)
            raw = lay["data"][w["i0"]:w["i1"], :].astype(np.float64).T * lay["conversion"]
            for rr in shank_rows.values():
                idx = rr["channel_index"].to_numpy()
                x_um, y_um = rr["x_um"].to_numpy(float), rr["y_um"].to_numpy(float)
                d = destripe_shank(raw[idx], lay["fs_hz"], (w["core0"], w["core1"]), x_um, y_um,
                                   rr["sample_shift"].to_numpy())
                feats = shank_snippet_features(d, lay["fs_hz"], x_um, y_um)
                df = pd.DataFrame(feats)
                df["channel_index"] = idx
                df["snippet"] = k
                df["t_start_s"] = float(t)
                rows.append(df)
            del raw
    snip = pd.concat(rows, ignore_index=True)
    agg = _aggregate_snippets(snip)
    out = chans.merge(agg, on="channel_index", how="left")
    ids = dict(animal=animal, sweep=sweep, nwb_file=nwb_file, repeat=int(repeat),
               online_car=online_car, duration_s=lay["duration_s"], time_mode=lay["time_mode"],
               timestamps_contiguous=lay["timestamps_contiguous"],
               snippet_starts_s=",".join(f"{s:g}" for s in starts),
               lf_reference_scope="shank_bank_96ch", runtime_s=np.nan)
    for k, v in ids.items():
        out[k] = v
    spec.to_atlas_units(out, inplace=True)
    out["runtime_s"] = time.time() - t0
    lead = ["animal", "sweep", "nwb_file", "bank", "repeat", "shank", "column", "x_um", "y_um",
            "channel_index", "nwb_channel_id", "channel_labels", "n_snippets", "n_snippets_bad",
            "online_car"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out = out.sort_values(["shank", "y_um", "x_um"]).reset_index(drop=True)
    if return_snippets:
        snip = snip.merge(chans[["channel_index", "shank", "column", "x_um", "y_um", "bank"]],
                          on="channel_index", how="left")
        snip.insert(0, "nwb_file", nwb_file)
        snip.insert(0, "repeat", int(repeat))
        snip.insert(0, "sweep", sweep)
        snip.insert(0, "animal", animal)
        return out, snip
    return out


# ---------------------------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------------------------

def read_file_table(path: str) -> pd.DataFrame:
    """Table of the NWB files of one sweep: columns file (absolute path), repeat, online_car.

    ``path`` is a CSV file with the column ``file`` and optionally ``repeat`` (default 0) and ``online_car`` (default
    'unknown'). Relative file names are relative to the folder of the table.
    """
    t = pd.read_csv(path, comment="#")
    if "file" not in t.columns:
        raise ValueError(f"{path}: the table needs a column 'file', it has {list(t.columns)}")
    base = os.path.dirname(os.path.abspath(path))
    t["file"] = [os.path.join(base, os.path.expanduser(str(f))) for f in t["file"]]
    t["repeat"] = t["repeat"].fillna(0).astype(int) if "repeat" in t.columns else 0
    t["online_car"] = t["online_car"].fillna("unknown").astype(str) if "online_car" in t.columns else "unknown"
    return t[["file", "repeat", "online_car"]]


def _one_file_job(args):
    """Worker: compute (or load from cache) one file; returns (channels, snippets, log record)."""
    path, animal, sweep, repeat, online_car, per_file_dir, overwrite = args
    nwb_file = os.path.basename(path)
    stem = os.path.splitext(nwb_file)[0]
    p_ch = os.path.join(per_file_dir, f"{stem}.parquet")
    p_sn = os.path.join(per_file_dir, f"{stem}_snippets.parquet")
    rec = dict(nwb_file=nwb_file, repeat=repeat, status="ok", error="")
    t0 = time.time()
    try:
        if os.path.isfile(p_ch) and os.path.isfile(p_sn) and not overwrite:
            ch, sn = pd.read_parquet(p_ch), pd.read_parquet(p_sn)
            rec["status"] = "cached"
        else:
            ch, sn = compute_features_for_nwb(path, animal=animal, sweep=sweep, repeat=repeat,
                                              online_car=online_car, return_snippets=True)
            ch.to_parquet(p_ch)
            sn.to_parquet(p_sn)
        rec.update(runtime_s=float(ch["runtime_s"].iloc[0]),
                   bank=int(ch["bank"].mode().iloc[0]), n_channels=int(len(ch)))
        return ch, sn, rec
    except Exception as exc:  # a failing file must not stop the sweep; it is reported
        rec.update(status="failed", error=f"{type(exc).__name__}: {exc}", runtime_s=time.time() - t0)
        return None, None, rec


def compute_sweep(animal: str, sweep: str, files, features_dir: str = None, n_jobs: int = 4,
                  overwrite: bool = False) -> pd.DataFrame:
    """Compute the feature table of one depth sweep.

    Parameters
    ----------
    animal, sweep : str
        Names used in the output files; ``sweep`` is any label, e.g. the recording date.
    files : list of str, or DataFrame with columns file, repeat, online_car (:func:`read_file_table`).
    features_dir : str, optional
        Output folder (default ``config.features_dir()``).
    n_jobs : int
        Worker processes (each needs about 1 to 2 GB of memory).
    overwrite : bool
        Recompute files that are already in the per-file cache.

    Returns
    -------
    DataFrame of all channels of all files (:func:`compute_features_for_nwb`).

    Raises
    ------
    RuntimeError
        If no file could be processed. Single failures are logged and written to the run log.
    """
    if not isinstance(files, pd.DataFrame):
        files = pd.DataFrame(dict(file=list(files), repeat=0, online_car="unknown"))
    names = [os.path.basename(f) for f in files["file"]]
    if len(set(names)) != len(names):
        raise ValueError("two files of the sweep have the same name")
    out_dir = os.path.join(_config.features_dir(features_dir), animal)
    per_file_dir = os.path.join(out_dir, "per_file")
    os.makedirs(per_file_dir, exist_ok=True)
    jobs = [(r.file, animal, sweep, int(r.repeat), str(r.online_car), per_file_dir, overwrite)
            for r in files.itertuples()]
    LOG.info("%s %s: %d files, n_jobs=%d", animal, sweep, len(jobs), n_jobs)
    results = []
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for res in ex.map(_one_file_job, jobs):
                results.append(res)
                LOG.info("%s", res[2])
    else:
        for j in jobs:
            res = _one_file_job(j)
            results.append(res)
            LOG.info("%s", res[2])
    chs = [r[0] for r in results if r[0] is not None]
    sns = [r[1] for r in results if r[1] is not None]
    log = [r[2] for r in results]
    with open(os.path.join(out_dir, f"{animal}_{sweep}_runlog.json"), "w") as fh:
        json.dump(dict(animal=animal, sweep=sweep, created=_dt.datetime.now().isoformat(),
                       files=log), fh, indent=1, default=str)
    if not chs:
        raise RuntimeError(f"no file of the sweep could be processed; first error: {log[0]['error']}")
    ch = pd.concat(chs, ignore_index=True)
    sn = pd.concat(sns, ignore_index=True)
    ch.to_parquet(os.path.join(out_dir, f"{animal}_{sweep}_channels.parquet"))
    sn.to_parquet(os.path.join(out_dir, f"{animal}_{sweep}_snippets.parquet"))
    return ch


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Parser of ``probe-loc features``."""
    p = argparse.ArgumentParser(
        prog="probe-loc features",
        description="Compute the per-channel feature table of one depth sweep from NWB recordings. The table is "
                    "written to <features-dir>/<animal>/<animal>_<sweep>_channels.parquet.")
    p.add_argument("--animal", required=True, help="animal name used in the output files")
    p.add_argument("--sweep", required=True, help="name of the depth sweep, e.g. the recording date")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--files", nargs="+", metavar="NWB", help="NWB files of the sweep, one or more banks each")
    src.add_argument("--file-table", metavar="CSV",
                     help="CSV with the column 'file' and optionally 'repeat' (0 = main recording of a bank) and "
                          "'online_car' (online_car, none or unknown)")
    p.add_argument("--features-dir", default=None,
                   help="output folder; default: PROBE_LOC_FEATURES_DIR or <output>/features")
    p.add_argument("--n-jobs", type=int, default=4, help="files processed at the same time (default 4)")
    p.add_argument("--overwrite", action="store_true", help="recompute files that are already in the cache")
    return p


def main(argv=None) -> int:
    """Command-line entry point; returns 0, 1 if single files failed, 2 if nothing was computed."""
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        files = read_file_table(a.file_table) if a.file_table else a.files
        df = compute_sweep(a.animal, a.sweep, files, features_dir=a.features_dir, n_jobs=a.n_jobs,
                           overwrite=a.overwrite)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    n_files = df["nwb_file"].nunique()
    LOG.info("done: %d channel rows from %d of %d files", len(df), n_files, len(files))
    return 0 if n_files == len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
