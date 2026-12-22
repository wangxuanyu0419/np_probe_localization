# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Definition of every per-channel feature of the IBL ephys-atlas tables and of its counterpart here.

For each feature of the IBL tables (release ``2026_W50``) this module records how IBL computes it, whether and how
``features.py`` computes it on Neuropixels 2.0 four-shank recordings, the differences, and the transform to
"atlas units" that both sides use. ``specs_table()`` returns it as a table.

Sources (read, not imported; MIT licence, copyright International Brain Laboratory, full texts in
THIRD_PARTY_NOTICES): ``int-brain-lab/ibleatools`` at commit f764b61 and
``int-brain-lab/ibl-neuropixel`` at commit 286c5a9:

* ``ibleatools/src/ephysatlas/features.py``: ``BANDS``, ``_get_power_in_band``, ``lf``, ``csd``, ``ap``,
  ``xcor_acor_ratio``, ``spikes``, ``DartParameters``;
* ``ibleatools/src/ephysatlas/feature_computation.py``: ``destripe_ap_lf`` and the ``compute_features_*`` functions;
* ``ibleatools/src/ephysatlas/aggregation.py``: ``aggregate_raw_features`` (median over snippets, mean for
  ``spike_count``);
* ``ibleatools/src/ephysatlas/feature_calculators/aggregate.py``: ``get_snippet_start_times``;
* ``ibl-neuropixel/src/ibldsp/voltage.py``: ``destripe``, ``destripe_lfp``, ``car``, ``interpolate_bad_channels``,
  ``detect_bad_channels``, ``current_source_density``; ``utils.py``: ``rms``, ``fcn_cosine``; ``fourier.py``:
  ``fshift``; ``waveforms.py``: ``invert_peak_waveform`` (sign used by ``polarity``).

The tables were made with ibleatools 0.9.0, not with the commit read here; where this may matter the entry says so.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------
# IBL constants (ported values; see the module docstring for the source files)
# ---------------------------------------------------------------------------------------------

#: Frequency bands in Hz, ``ibleatools.features.BANDS``. The band power is NOT a sharp band
#: integral: see ``band_weights``.
IBL_BANDS = {
    "delta": (0.0, 4.0),
    "theta": (4.0, 10.0),
    "alpha": (8.0, 12.0),
    "beta": (15.0, 30.0),
    "gamma": (30.0, 90.0),
    "lfp": (0.0, 90.0),
}
BAND_NAMES = ("delta", "theta", "alpha", "beta", "gamma", "lfp")

#: Sampling rates of the IBL NP1.0 streams (AP 30 kHz, LF 2.5 kHz) and of the CSD/BPR traces
#: (LF decimated by 10, ``features.csd(decimate=10)``).
IBL_FS_AP_HZ = 30000.0
IBL_FS_LF_HZ = 2500.0
IBL_CSD_DECIMATE = 10

#: IBL snippet scheme (snippets_df.pqt of release 2026_W50: 5 snippets x 5 s, starts at
#: 300/600/900/1200/1500 s). For shorter files see ``features.select_snippet_starts``.
IBL_N_SNIPPETS = 5
IBL_SNIPPET_DURATION_S = 5.0

#: AP destriping (``ibldsp.voltage._get_destripe_parameters``): 3rd-order Butterworth high-pass at
#: 300 Hz, zero-phase (sosfiltfilt).
AP_HIGHPASS_HZ = 300.0
AP_BUTTER_ORDER = 3
#: LF destriping (``ibldsp.voltage.destripe_lfp``): 3rd-order Butterworth band-pass 0.5-300 Hz.
LF_BANDPASS_HZ = (0.5, 300.0)
LF_BUTTER_ORDER = 3

#: ``ibldsp.voltage.interpolate_bad_channels`` kriging parameters (already in micrometres).
KRIGING_DISTANCE_UM = 20.0
KRIGING_P = 1.3

#: ``ibldsp.voltage.current_source_density`` tissue conductivity, S/m.
TISSUE_CONDUCTIVITY_S_PER_M = 1.0 / 3.0

#: DARTsort detection parameters used by IBL (``ibleatools.features.DartParameters`` defaults).
SPIKE_THRESHOLD_RMS = 4.0
SPIKE_SPATIAL_DEDUP_RADIUS_UM = 150.0
SPIKE_POSITIVE_DEDUP_SAMPLES = 7
#: Temporal de-duplication half-window, samples. NOT taken from the IBL code (it is a DARTsort default):
#: 11 samples (0.37 ms at 30 kHz) is an assumption.
SPIKE_TEMPORAL_DEDUP_SAMPLES = 11

# ---------------------------------------------------------------------------------------------
# Channel-count definitions re-expressed in micrometres
# ---------------------------------------------------------------------------------------------

#: NP1.0 geometry the IBL channel-count definitions were written for: 2 sites per row, rows 20 um
#: apart, 4 lateral positions in a checkerboard, so one column (constant x) has a site every 40 um.
NP1_ROW_PITCH_UM = 20.0
NP1_COLUMN_PITCH_UM = 40.0

#: ``xcor_acor_ratio`` averages the covariance of each channel with the channels -8..+8 positions
#: away in channel-index order. On NP1.0 that is the channels within 4 rows = 80 um above/below.
#: Here: every channel of the same shank within this vertical distance.
COR_RATIO_HALF_WIDTH_UM = 4 * NP1_ROW_PITCH_UM  # 80 um

#: ``current_source_density`` differences consecutive sites of one column; on NP1.0 they are
#: 40 um apart. Here the difference is taken along each column over this baseline (linear interpolation along
#: the column, exact on NP1.0; 15 um pitch on NP2.0).
BPR_BASELINE_UM = NP1_COLUMN_PITCH_UM  # 40 um

# ---------------------------------------------------------------------------------------------
# Atlas-unit transforms
# ---------------------------------------------------------------------------------------------

#: Offset of the spike-rate transform, spikes/s.
SPIKE_RATE_OFFSET_PER_S = 0.1


def _db20(x):
    """20*log10 of a non-negative amplitude (V, A/m^2 or A/m^3); 0 or negative -> NaN."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 20.0 * np.log10(x)
    out[~np.isfinite(out)] = np.nan
    return out


def _log10_rate(x):
    """log10(rate + 0.1) for a spike rate in spikes/s."""
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.log10(x + SPIKE_RATE_OFFSET_PER_S)


def _identity(x):
    """No transform (feature already in dB or dimensionless)."""
    return np.asarray(x, dtype=float)


TRANSFORMS = {"db20": _db20, "log10_rate": _log10_rate, "identity": _identity}


@dataclasses.dataclass(frozen=True)
class FeatureSpec:
    """Specification of one per-channel feature.

    Attributes
    ----------
    name : str
        Column name, identical to the IBL column name where IBL has the feature.
    family : str
        "ap", "spikes", "lf", "bpr", "csd", "derived", "waveform", "specparam", "meta".
    ibl_definition : str
        What IBL computes (from the reference source; function cited).
    raw_unit : str
        Unit in IBL ``raw_ephys_features.pqt`` and in the feature tables of this package.
    transform : str
        Key of ``TRANSFORMS`` giving atlas units.
    atlas_unit : str
        Unit after the transform.
    status : str
        "A" same definition, "B" computed with a documented approximation, "C" not computed (needs IBL's
        spike-sorting / waveform or model-fitting pipeline).
    np2_method : str
        What ``features.py`` does (empty for status C).
    deviation : str
        Deviations from the IBL chain.
    """

    name: str
    family: str
    ibl_definition: str
    raw_unit: str
    transform: str
    atlas_unit: str
    status: str
    np2_method: str = ""
    deviation: str = ""


_COMMON_AP = ("AP chain (IBL ``destripe``, k_filter=False): 3rd-order Butterworth high-pass 300 Hz "
              "(sosfiltfilt) on the 30 kHz AP stream, ADC sample-shift correction (``fshift``), "
              "kriging interpolation of dead/noisy channels (labels 1, 2), median common reference "
              "over the probe's channels not labelled outside-brain (3).")
_COMMON_AP_NP2 = ("Same chain on the 30 kHz wideband NWB stream, per shank (96 channels of one bank); "
                  "sample shift from the NWB `inter_sample_shift` column (or the NP2.0 16-ADC formula, "
                  "identical where both exist).")
_AP_DEV = ("NP1.0 AP stream is hardware high-passed at ~300 Hz before the digital filter, here it is "
           "wideband (0.5 Hz-10 kHz hardware); median reference over 96 channels/720 um of one shank "
           "instead of up to 384 channels/3.84 mm; NP2.0 front-end noise and gain differ.")
_COMMON_LF = ("LF chain (IBL ``destripe_lfp``, k_filter=False): 3rd-order Butterworth band-pass "
              "0.5-300 Hz (sosfiltfilt) on the 2.5 kHz LF stream, no sample shift for NP2 (NP1 shift "
              "applied), kriging interpolation of channels labelled 1/2 (labels from the AP band), "
              "median common reference over all channels not labelled 3 (whole probe, up to 3.84 mm).")
_COMMON_LF_NP2 = ("LF derived from the wideband stream as IBL does for NP2 probes "
                  "(``NP2Converter.extract_lfp``: 4th-order Butterworth low-pass 1 kHz, zero phase, "
                  "every 12th sample -> 2.5 kHz; padded by 1 s and cropped), then the IBL LF chain on "
                  "the 5-s snippet, per shank. Median reference over the 96 channels (720 um) of that "
                  "shank in that bank.")
_LF_DEV = ("Reference scope 720 um instead of up to 3.84 mm: the median removes more of the spatially "
           "broad LFP, so absolute LF power is lower and the depth profile is flattened within a bank; "
           "NP1.0 LF hardware filter (0.5-500 Hz) not emulated; decimated wideband instead of a "
           "separate LF ADC.")
_PSD_DEF = ("10*log10 of the weighted mean of the periodogram (scipy.signal.periodogram, boxcar, V^2/Hz) "
            "with raised-cosine weights centred on the band centre, half-width = band width "
            "(``_get_power_in_band``), on the destriped LF snippet; dB re 1 V^2/Hz.")
_BPR_DEF = ("Destriped LF decimated by 10 (FIR) to 250 Hz, Cadzow-denoised (``cadzow_lfp_kwargs``: "
            "rank 5, Gavish-Donoho shrinkage, 64-trace windows), first spatial difference between "
            "consecutive sites of one column (40 um on NP1.0) divided by the spacing and multiplied by "
            "sigma = 1/3 S/m (A/m^2); then the ``lf`` features at 250 Hz.")
_BPR_NP2 = ("Destriped LF (as rms_lf) decimated by 10 (FIR) to 250 Hz; first difference over 40 um along "
            "each column (linear interpolation between the 15-um rows), /40 um x 1/3 S/m; then the same "
            "``lf`` features. Top rows of each column (no site 40 um above) copy the highest valid row, "
            "as IBL copies its last row.")
_BPR_DEV = ("No Cadzow denoising (not ported): uncorrelated noise is not removed, so BPR/CSD power is "
            "expected to sit above IBL's where the signal is small. 40-um baseline by interpolation. "
            "Inherits all LF deviations.")
_CSD_DEF = _BPR_DEF.replace("first spatial difference", "second spatial difference").replace(
    "divided by the spacing", "divided by the spacing squared").replace("(A/m^2)", "(A/m^3)")


def _band_specs():
    """Spec entries of the LF / BPR / CSD band powers and RMS (generated, same text per band)."""
    specs = []
    for b in BAND_NAMES:
        lo, hi = IBL_BANDS[b]
        specs.append(FeatureSpec(
            name=f"psd_{b}", family="lf",
            ibl_definition=f"Band power {lo:g}-{hi:g} Hz. " + _PSD_DEF + " " + _COMMON_LF,
            raw_unit="dB re 1 V^2/Hz", transform="identity", atlas_unit="dB re 1 V^2/Hz", status="B",
            np2_method=_COMMON_LF_NP2 + " Band power as IBL.", deviation=_LF_DEV))
        specs.append(FeatureSpec(
            name=f"psd_{b}_bpr", family="bpr",
            ibl_definition=f"Band power {lo:g}-{hi:g} Hz of the bipolar trace. " + _BPR_DEF,
            raw_unit="dB re 1 (A/m^2)^2/Hz", transform="identity", atlas_unit="dB re 1 (A/m^2)^2/Hz",
            status="B", np2_method=_BPR_NP2, deviation=_BPR_DEV))
        specs.append(FeatureSpec(
            name=f"psd_{b}_csd", family="csd",
            ibl_definition=f"Band power {lo:g}-{hi:g} Hz of the CSD trace. " + _CSD_DEF,
            raw_unit="dB re 1 (A/m^3)^2/Hz", transform="identity", atlas_unit="dB re 1 (A/m^3)^2/Hz",
            status="B", np2_method=_BPR_NP2.replace("first difference", "second difference").replace(
                "/40 um", "/(40 um)^2"), deviation=_BPR_DEV))
        if b != "lfp":
            specs.append(FeatureSpec(
                name=f"psd_{b}_rel", family="derived",
                ibl_definition=f"Not an IBL column: psd_{b} - psd_lfp (both dB), i.e. the band power "
                               f"relative to the broadband 0-90 Hz power.",
                raw_unit="dB", transform="identity", atlas_unit="dB", status="B",
                np2_method="Difference of the two columns (computed identically on IBL rows by "
                           "``add_relative_band_powers``).",
                deviation="Inherits the LF deviations; the common gain/offset of the LF band cancels."))
    return specs


FEATURE_LIST = [
    FeatureSpec(
        name="rms_ap", family="ap",
        ibl_definition="RMS over the 5-s snippet of the destriped AP band (``features.ap``, "
                       "``ibldsp.utils.rms``). " + _COMMON_AP,
        raw_unit="V", transform="db20", atlas_unit="dB re 1 V", status="A",
        np2_method=_COMMON_AP_NP2, deviation=_AP_DEV),
    FeatureSpec(
        name="cor_ratio", family="ap",
        ibl_definition="``xcor_acor_ratio``: zero-lag covariance matrix of the destriped AP snippet; "
                       "for each channel, mean of its covariances with the channels -8..+8 in "
                       "channel-index order (self included, indices mirrored at the probe ends, a "
                       "mirrored copy of itself excluded) divided by its own variance.",
        raw_unit="dimensionless", transform="identity", atlas_unit="dimensionless", status="B",
        np2_method="Same ratio; neighbourhood = all channels of the same shank within 80 um vertical "
                   "distance (the extent of +-8 channels on NP1.0), rows mirrored at the bank ends "
                   "like IBL's index mirroring.",
        deviation="Neighbourhood in um (21 neighbours on NP2.0 vs 16 on NP1.0, so the floor for "
                  "uncorrelated noise is 1/22 instead of 1/17); bank ends are the ends of a 720-um "
                  "segment, so 160 um of every bank is mirrored instead of 160 um per probe. "
                  + _AP_DEV),
    FeatureSpec(
        name="spike_count", family="spikes",
        ibl_definition="Spike RATE (spikes/s) despite the name: DARTsort subtraction detection on the "
                       "destriped AP band normalised by channel RMS, voltage threshold 4, spatial "
                       "de-duplication 150 um, iterative subtraction with residual-norm threshold "
                       "sqrt(10), NN waveform denoiser; spikes counted on their detection channel and "
                       "divided by the snippet duration (``features.spikes``, ibleatools >= 0.9.0); "
                       "aggregated as the MEAN over snippets, missing = 0. Checked on the table: "
                       "for 79 % of channels of 5-snippet insertions spike_count x 25 is an integer.",
        raw_unit="spikes/s", transform="log10_rate", atlas_unit="log10(spikes/s + 0.1)", status="B",
        np2_method="Threshold detection without DARTsort: |x|/RMS >= 4 on the destriped AP band, kept "
                   "only where it is the maximum of |x|/RMS within +-11 samples and within 150 um on "
                   "the same shank; positive peaks within +-7 samples of a negative crossing on a "
                   "channel within 150 um are dropped. Rate = detections on the channel / 5 s; mean "
                   "over snippets.",
        deviation="No subtraction (overlapping spikes within 150 um are lost), no NN denoiser and no "
                  "residual-norm acceptance test (noise crossings are kept). The table was made with "
                  "DARTsort as configured in ibleatools 0.9.0, which may have used a different "
                  "threshold schedule (the code comment mentions an older gradual threshold). "
                  + _AP_DEV),
    FeatureSpec(
        name="polarity", family="spikes",
        ibl_definition="Mean over the channel's spikes of sign(peak_val), where peak_val is the signed "
                       "value of largest magnitude of the denoised waveform (``invert_peak_waveform``: "
                       "invert_sign_peak = -sign(peak_val); polarity = -mean(invert_sign_peak)). "
                       "-1 = all negative-going. Median over snippets.",
        raw_unit="dimensionless (-1..1)", transform="identity", atlas_unit="dimensionless",
        status="B",
        np2_method="Mean over the channel's detections of the sign of the detected extremum "
                   "(raw destriped trace, not a denoised waveform); median over snippets.",
        deviation="Sign taken at the detection sample of the raw trace; same detector deviations as "
                  "spike_count."),
    FeatureSpec(
        name="rms_lf", family="lf",
        ibl_definition="RMS of the destriped LF snippet (``features.lf``). " + _COMMON_LF,
        raw_unit="V", transform="db20", atlas_unit="dB re 1 V", status="B",
        np2_method=_COMMON_LF_NP2, deviation=_LF_DEV),
    FeatureSpec(
        name="rms_lf_bpr", family="bpr",
        ibl_definition="RMS of the bipolar trace. " + _BPR_DEF,
        raw_unit="A/m^2", transform="db20", atlas_unit="dB re 1 A/m^2", status="B",
        np2_method=_BPR_NP2, deviation=_BPR_DEV),
    FeatureSpec(
        name="rms_lf_csd", family="csd",
        ibl_definition="RMS of the CSD trace. " + _CSD_DEF,
        raw_unit="A/m^3", transform="db20", atlas_unit="dB re 1 A/m^3", status="B",
        np2_method=_BPR_NP2.replace("first difference", "second difference"), deviation=_BPR_DEV),
    FeatureSpec(
        name="rms_lf_nocar", family="lf",
        ibl_definition="Not in release 2026_W50 (newer ibleatools has ``rms_lf_no_car``): RMS of the LF "
                       "band destriped without the common reference.",
        raw_unit="V", transform="db20", atlas_unit="dB re 1 V", status="B",
        np2_method="Diagnostic: LF chain without the median reference.",
        deviation="No IBL counterpart in the reference table; shows what the reference does to the "
                  "depth profile."),
    FeatureSpec(
        name="channel_labels", family="meta",
        ibl_definition="``ibldsp.voltage.detect_bad_channels`` on the raw AP snippet: 0 good, 1 dead "
                       "(low similarity to the median trace), 2 noisy (PSD above 80 % Nyquist > "
                       "0.02 uV^2/Hz or similarity > 1), 3 outside the brain (contiguous channels at "
                       "the top of the probe with low-frequency coherence < -0.75). Mode over snippets.",
        raw_unit="code", transform="identity", atlas_unit="code", status="B",
        np2_method="Same function ported, run per shank on the 300 Hz high-passed wideband snippet "
                   "(channels ordered by height, so 'top of the probe' is the top of the bank).",
        deviation="NP2.0 hardware low-pass (~10 kHz) leaves little power above 12 kHz, so the "
                  "'noisy' PSD test rarely fires; 'outside' can only be found when the brain surface "
                  "lies inside the recorded bank."),
] + _band_specs()

#: Features that need IBL's spike-sorting / waveform pipeline or model fits (status C).
STATUS_C_FEATURES = {
    "waveform": ["alpha_mean", "alpha_std", "depolarisation_slope", "repolarisation_slope",
                 "recovery_slope", "peak_val", "peak_time_secs", "trough_val", "trough_time_secs",
                 "tip_val", "tip_time_secs", "recovery_time_secs", "spatial_spread_um",
                 "spatial_spread_um_std", "slowness_s_per_m", "slowness_s_per_m_std",
                 "spike_width_secs", "predepolarisation_width_secs", "spike_amplitude",
                 "peak_to_trough_ratio_log"],
    "specparam": ["aperiodic_offset", "aperiodic_exponent", "decay_fit_error", "decay_fit_r_squared",
                  "decay_n_peaks", "psd_residual_delta", "psd_residual_theta", "psd_residual_alpha",
                  "psd_residual_beta", "psd_residual_gamma", "psd_residual_lfp"],
}
for _fam, _names in STATUS_C_FEATURES.items():
    for _n in _names:
        FEATURE_LIST.append(FeatureSpec(
            name=_n, family=_fam,
            ibl_definition=("DARTsort-detected, NN-denoised waveforms (``ibldsp.waveforms."
                            "compute_spike_features``), mean over the channel's spikes"
                            if _fam == "waveform" else
                            "specparam (FOOOF) fit of the LF periodogram (``get_psd_decay_features``)"),
            raw_unit="various", transform="identity", atlas_unit="various", status="C",
            deviation=("Needs DARTsort and its waveform denoiser (not available here)"
                       if _fam == "waveform" else "Needs the specparam fitting library")))

FEATURE_SPECS = {s.name: s for s in FEATURE_LIST}

#: Features computed by ``features.py`` (status A or B), in display order.
COMPUTED_FEATURES = [s.name for s in FEATURE_LIST if s.status in ("A", "B") and s.family != "meta"]


def atlas_column(name: str) -> str:
    """Column name of a feature in atlas units (``<name>_atlas``)."""
    return f"{name}_atlas"


def add_relative_band_powers(df: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """Add ``psd_<band>_rel = psd_<band> - psd_lfp`` (dB) for delta..gamma, in place.

    Parameters
    ----------
    df : DataFrame
        Must contain ``psd_<band><suffix>`` and ``psd_lfp<suffix>`` columns in dB.
    suffix : str
        Optional column suffix (e.g. ``"_nocar"``); output is ``psd_<band>_rel<suffix>``.

    Returns
    -------
    DataFrame
        The same object, for chaining.
    """
    for b in BAND_NAMES:
        if b == "lfp":
            continue
        src, ref = f"psd_{b}{suffix}", f"psd_lfp{suffix}"
        if src in df.columns and ref in df.columns:
            df[f"psd_{b}_rel{suffix}"] = df[src] - df[ref]
    return df


def to_atlas_units(df: pd.DataFrame, features=None, inplace: bool = False) -> pd.DataFrame:
    """Append ``<feature>_atlas`` columns (atlas units) for raw-unit feature columns.

    Works on the IBL ``raw_ephys_features.pqt`` table and on the tables of ``features.py`` alike:
    rms_* -> 20 log10 (dB re 1 V or re 1 A/m^n), psd_* unchanged (dB), spike_count (spikes/s)
    -> log10(rate + 0.1), dimensionless features unchanged. Relative band powers are added first if the psd
    columns exist.

    Parameters
    ----------
    df : DataFrame
        Raw-unit columns named as in ``FEATURE_SPECS``. Missing columns are skipped. Columns with a
        suffix (e.g. ``rms_lf_nocar``) are handled if their full name is a spec entry.
    features : iterable of str, optional
        Restrict to these feature names. Default: every A/B feature present.
    inplace : bool
        Modify ``df`` instead of a copy.

    Returns
    -------
    DataFrame
    """
    out = df if inplace else df.copy()
    add_relative_band_powers(out)
    names = features if features is not None else [n for n in COMPUTED_FEATURES if n in out.columns]
    for n in names:
        if n not in out.columns:
            continue
        spec = FEATURE_SPECS[n]
        out[atlas_column(n)] = TRANSFORMS[spec.transform](out[n].to_numpy())
    return out


def band_weights(freqs_hz: np.ndarray, band) -> np.ndarray:
    """Raised-cosine frequency weights of one IBL band (port of the weighting in
    ``ibleatools.features._get_power_in_band`` with ``ibldsp.utils.fcn_cosine``).

    Weight 1 at the band centre fc = (lo + hi)/2, falling as (1 + cos(pi |f - fc| / w))/2 to 0 at
    |f - fc| = w, where w = hi - lo (the full band width, so the weights extend half a band width
    beyond each edge; e.g. gamma 30-90 Hz has weights on 0-120 Hz).

    Parameters
    ----------
    freqs_hz : ndarray
        Frequencies of the periodogram, Hz.
    band : (float, float)
        (lo, hi) in Hz.

    Returns
    -------
    ndarray, same shape as ``freqs_hz``.
    """
    lo, hi = float(band[0]), float(band[1])
    w = hi - lo
    d = np.abs(np.asarray(freqs_hz, float) - 0.5 * (lo + hi))
    # fcn_cosine([-w, 0])(-d): 0 for -d <= -w, (1 - cos((x + w)/w * pi))/2 in between, 1 at x = 0
    x = -d
    wts = (1.0 - np.cos((x + w) / w * np.pi)) / 2.0
    wts[x <= -w] = 0.0
    wts[x >= 0] = 1.0
    return wts


def specs_table() -> pd.DataFrame:
    """All feature specs as a DataFrame (one row per feature), for documentation and reports."""
    return pd.DataFrame([dataclasses.asdict(s) for s in FEATURE_LIST])
