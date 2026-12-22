# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""From a per-channel feature table to the likelihood of a placement.

This module connects a feature table (``features.py``: one row per recorded channel, raw units) with the
reference atlas (``build.EphysAtlas``: atlas names and units):

1. Names and units. A raw column (``rms_ap`` in V, ``spike_count`` in spikes/s) is transformed with the
   function that also built the atlas (``reference.transform_features``) and clipped to the atlas limits.
2. Measurement noise. The atlas SD is the spread between IBL insertions. The probe that is localised adds its
   own measurement noise (:data:`MEASUREMENT_NOISE_SD`), so the predictive SD of a bin is
   ``sqrt(sd_atlas^2 + sd_noise^2)``.
3. Outside of the brain (:func:`estimate_outside_model`, :func:`make_recording_loglik_fn`).
4. Atlas support and temperature (below).

Outside the brain
    The outside distribution of the atlas comes from acute recordings (saline or agar over a fresh craniotomy).
    Above the brain a chronic implant sits in dura, silicone, agar or cement, and Neuropixels 2.0 has another
    noise level. A depth sweep also records sites that are certainly outside: those higher above the lowest
    electrode than the planned brain surface plus a margin of 1.5 mm (5 prior SDs of the surface height). Their
    feature distribution, in the units of this recording, is the outside model:

        mean = median of the 100 um bins of those sites,
        sd   = sqrt(robust SD of those bins ^ 2 + measurement noise SD ^ 2).

    A bin that a candidate placement puts above the brain surface is compared with this distribution. A bin in
    the brain is compared with the atlas plus an offset (and gain) per probe and feature, fitted on the
    in-brain bins only, so cement or air cannot change the offset. If the sweep has fewer than ``min_bins``
    such bins, the outside distribution of the atlas is used, with the fitted offset.

    Assumption: sites just above the brain surface look like the sites far above it. If they do not, the
    surface can be misplaced.

    The bins used to ESTIMATE this distribution are not SCORED against it (:func:`outside_model_bin_mask`).
    They are above the brain in every plausible placement and would only add a constant.

Atlas support
    Outside its grid the atlas returns area or global means, which hardly depend on the placement. A candidate
    is therefore REJECTED (log-likelihood -inf) if less than ``support_min_fraction`` (0.8) of its in-brain
    scored bins lie inside the grid. Not covered by this rule: the atlas is mirrored at the midline, so a
    placement in the wrong hemisphere stays inside the grid. Only the prior excludes it.

Temperature
    Bins and features are correlated, so the summed log-likelihood is divided by a temperature T. T* is
    calibrated on IBL insertions for one feature set and nuisance mode (``validate_ibl``) and stored in
    ``probe_loc/data/calibration/``. It belongs to the atlas built from the IBL tables and to a single shank;
    ``pipeline.py`` decides how it is scaled for four shanks.
"""
from __future__ import annotations

import dataclasses
import json
import os
import warnings

import numpy as np
import pandas as pd

from .. import config as _config
from . import feature_spec as fs_spec
from . import reference as ref_mod
from .likelihood import _AP_BAND, PORTABLE_FEATURES, NuisancePrior, bin_along_shank, profile_nuisance, student_t_logpdf

#: Default features. AP-band and spike features do not depend on how long the recorded stretch of the probe
#: is; LF-band features do (the median reference), see ``feature_spec``.
DEFAULT_FEATURES = ("rms_ap", "spike_count", "polarity")
#: Channel labels dropped before binning, as in the atlas build (1 = dead, 2 = noisy).
EXCLUDED_LABELS = ref_mod.EXCLUDED_CHANNEL_LABELS
#: Measurement-noise SD per feature (atlas units: dB, log10 spikes/s, dimensionless), estimated from repeated
#: Neuropixels 2.0 recordings of the same sites.
MEASUREMENT_NOISE_SD = {
    "rms_ap": 0.3320638813422589,
    "spike_count": 0.0896317204434205,
    "cor_ratio": 0.0121002301295786,
    "polarity": 0.1657506263602415,
}
#: Margin above the planned brain-surface height beyond which sites count as certainly outside.
OUTSIDE_MARGIN_UM = 1500.0


# =============================================================================================
# Names, units, noise, temperature
# =============================================================================================

def atlas_name(raw_feature: str) -> str:
    """Atlas feature name of a raw feature column (``rms_ap`` -> ``rms_ap_db``, ``spike_count`` ->
    ``spike_rate_log10``, ``psd_gamma_rel`` -> ``psd_gamma_rel``, others unchanged)."""
    return ref_mod.atlas_feature_name(raw_feature)


def atlas_units(df: pd.DataFrame, raw_features, clip_bounds: dict | None) -> pd.DataFrame:
    """Raw-unit columns -> atlas features (atlas names), with the atlas transform and clipping.

    Parameters
    ----------
    df : DataFrame with the raw-unit columns ``raw_features`` (e.g. ``rms_ap`` in V,
        ``spike_count`` in spikes/s). Relative band powers (``psd_<b>_rel``) are taken as given.
    raw_features : iterable of str.
    clip_bounds : the atlas ``meta["clip_bounds"]`` (dict atlas name -> (lo, hi)) or None.

    Returns
    -------
    DataFrame, same index, columns = atlas names in the order of ``raw_features``.
    """
    raw_features = list(raw_features)
    raw = df[[f for f in raw_features if not f.endswith("_rel")]]
    out = ref_mod.transform_features(raw, clip_bounds=None)
    for f in raw_features:
        if f.endswith("_rel"):
            out[f] = pd.to_numeric(df[f], errors="coerce").astype(np.float64)
    out = out[[atlas_name(f) for f in raw_features]]
    if clip_bounds:
        for c in out.columns:
            if c in clip_bounds:
                lo, hi = clip_bounds[c]
                out[c] = out[c].clip(lo, hi)
    return out


def compare_transforms(raw: pd.DataFrame, features=None) -> pd.DataFrame:
    """Compare the transform of the feature tables (``feature_spec.to_atlas_units``) with that of the atlas.

    Parameters
    ----------
    raw : DataFrame in raw IBL units (e.g. rows of ``raw_ephys_features.pqt``).
    features : raw feature names to compare (default: every computed feature present in ``raw``, plus the
        relative band powers).

    Returns
    -------
    DataFrame, one row per feature: raw name, column compared, atlas name, n rows, n rows finite on both sides,
    n rows where exactly one side is NaN, max |difference| over rows finite on both sides.
    """
    tab = fs_spec.to_atlas_units(raw)                 # adds <f>_atlas (and psd_<b>_rel)
    atl = ref_mod.transform_features(raw)             # atlas names, no clipping
    if features is None:
        features = [f for f in fs_spec.COMPUTED_FEATURES if f in raw.columns]
        features += [f"psd_{b}_rel" for b in ref_mod.REL_BANDS
                     if f"psd_{b}" in raw.columns and "psd_lfp" in raw.columns]
    rows = []
    for f in features:
        a_name = atlas_name(f)
        col = fs_spec.atlas_column(f) if fs_spec.atlas_column(f) in tab.columns else f
        x = tab[col].to_numpy(np.float64)
        y = atl[a_name].to_numpy(np.float64)
        both = np.isfinite(x) & np.isfinite(y)
        rows.append(dict(raw_feature=f, column=col, atlas_feature=a_name, n_rows=len(x),
                         n_finite_both=int(both.sum()),
                         n_nan_mismatch=int((np.isfinite(x) != np.isfinite(y)).sum()),
                         max_abs_diff=float(np.max(np.abs(x[both] - y[both]))) if both.any() else np.nan))
    return pd.DataFrame(rows)


def measurement_noise_sd(raw_features, overrides: dict | None = None) -> dict:
    """Measurement-noise SD per raw feature (atlas units).

    Parameters
    ----------
    raw_features : iterable of raw feature names.
    overrides : dict raw feature -> SD, used instead of or in addition to :data:`MEASUREMENT_NOISE_SD`.

    Raises
    ------
    KeyError
        If no value is known for a feature.
    """
    table = {**MEASUREMENT_NOISE_SD, **(overrides or {})}
    missing = [f for f in raw_features if f not in table]
    if missing:
        raise KeyError(f"no measurement-noise SD for {missing}; known: {sorted(table)}. Give a value, e.g. "
                       f"--noise-sd {missing[0]}=0.5 (in atlas units)")
    return {f: float(table[f]) for f in raw_features}


def feature_set_key(atlas_features) -> str:
    """Name of the broad feature set whose calibrated temperature applies.

    'ap' if every feature is an AP-band / spike feature, 'portable' if every feature is in the
    portable set, else 'all'.
    """
    s = set(atlas_features)
    if s <= set(_AP_BAND):
        return "ap"
    if s <= set(PORTABLE_FEATURES):
        return "portable"
    return "all"


def exact_feature_key(atlas_features) -> str:
    """Key of an exact feature set: sorted atlas names joined by '+'."""
    return "+".join(sorted(atlas_features))


#: Calibration files in ``probe_loc/data/calibration/``: exact feature sets, then broad feature sets.
EXACT_TEMPERATURE_FILE = "temperature_star_v0.2.json"
BROAD_TEMPERATURE_FILE = "temperature_star.json"


def calibrated_temperature(nuisance: str, atlas_features, path: str | None = None) -> tuple:
    """(T*, key, file) for a nuisance mode and feature set (single shank, IBL insertions).

    1. ``temperature_star_v0.2.json`` if it has the key ``<nuisance>|<exact_feature_key(...)>``: T* calibrated
       with exactly these features and the likelihood of a recording (``validate_ibl`` sets rec3 / rec4).
    2. Otherwise ``temperature_star.json`` with the key ``<nuisance>|<feature_set_key(...)>``, calibrated with
       the simple likelihood and a whole group of features, and a warning.

    ``path`` forces one file of the second kind (flat dict key -> T*).
    """
    if path is not None:
        key = f"{nuisance}|{feature_set_key(atlas_features)}"
        with open(path, encoding="utf-8") as fh:
            return float(json.load(fh)[key]), key, path
    folder = os.path.join(_config.package_data_dir(), "calibration")
    p2 = os.path.join(folder, EXACT_TEMPERATURE_FILE)
    key2 = f"{nuisance}|{exact_feature_key(atlas_features)}"
    with open(p2, encoding="utf-8") as fh:
        t_star = json.load(fh)["t_star"]
    if key2 in t_star:
        return float(t_star[key2]), key2, p2
    p1 = os.path.join(folder, BROAD_TEMPERATURE_FILE)
    key1 = f"{nuisance}|{feature_set_key(atlas_features)}"
    warnings.warn(f"no temperature was calibrated for {key2!r}; using the value of the broad set {key1!r}",
                  stacklevel=2)
    with open(p1, encoding="utf-8") as fh:
        return float(json.load(fh)[key1]), key1, p1


# =============================================================================================
# Binned observation
# =============================================================================================
@dataclasses.dataclass
class BinnedRecording:
    """100 um bins of one probe in atlas units.

    values (B, F) atlas units; shank (B,) hardware shank index; depth_um (B,) bin centre
    as height above the lowest electrode (ypos_um); n (B,) channels per bin; features: atlas names;
    raw_features: names of the raw columns.
    """
    values: np.ndarray
    shank: np.ndarray
    depth_um: np.ndarray
    n: np.ndarray
    features: list
    raw_features: list


def qc_channels(df: pd.DataFrame) -> pd.DataFrame:
    """Drop channels labelled dead (1) or noisy (2), as the atlas build did for IBL channels."""
    labels = pd.to_numeric(df["channel_labels"], errors="coerce").fillna(0).astype(int)
    return df[~labels.isin(EXCLUDED_LABELS)]


def bin_channel_table(df: pd.DataFrame, raw_features, clip_bounds, bin_um: float = 100.0,
                  min_y_um: float | None = None) -> BinnedRecording:
    """Channel table -> 100 um bins per shank (median of the channels of a bin), atlas units.

    Parameters
    ----------
    df : channel table (columns shank, y_um, channel_labels and the raw features).
    raw_features : raw feature names. clip_bounds : atlas clip bounds.
    min_y_um : keep only channels with y_um > this value (used for the outside model).
    """
    d = qc_channels(df)
    if min_y_um is not None:
        d = d[d["y_um"] > min_y_um]
    vals = atlas_units(d, raw_features, clip_bounds)
    b = bin_along_shank(vals.to_numpy(np.float64), d["shank"].to_numpy(int), d["y_um"].to_numpy(float),
                        bin_um)
    return BinnedRecording(values=b["values"], shank=b["shank"].astype(int), depth_um=b["depth_um"],
                          n=b["n"], features=list(vals.columns), raw_features=list(raw_features))


# =============================================================================================
# Outside-the-brain model
# =============================================================================================
@dataclasses.dataclass
class OutsideModel:
    """Outside-brain feature distribution of this probe (atlas feature names and units).

    source: 'recording' (estimated from the probe's own far-above sites) or 'atlas' (fall-back).
    """
    mean: np.ndarray
    sd: np.ndarray
    features: list
    source: str
    threshold_ypos_um: float
    n_bins: int
    n_channels: int

    def to_dict(self):
        """JSON-ready dict of all fields."""
        return dict(source=self.source, features=list(self.features), mean=self.mean.tolist(),
                    sd=self.sd.tolist(), threshold_ypos_um=self.threshold_ypos_um,
                    n_bins=self.n_bins, n_channels=self.n_channels)


def robust_sd(x, axis=0):
    """1.4826 x median absolute deviation (NaN ignored)."""
    x = np.asarray(x, dtype=np.float64)
    med = np.nanmedian(x, axis=axis, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(x - med), axis=axis)


def estimate_outside_model(df: pd.DataFrame, raw_features, clip_bounds, plan_tip_depth_um: float,
                           noise_sd: np.ndarray, atlas=None, margin_um: float = OUTSIDE_MARGIN_UM,
                           bin_um: float = 100.0, min_bins: int = 3) -> OutsideModel:
    """Outside distribution from the probe's own certainly-outside sites (module docstring).

    Parameters
    ----------
    df : channel table (all recorded banks of the sweep used for localisation).
    plan_tip_depth_um : planned height of the brain surface above the lowest electrode
        (``tip_depth_um`` of the plan = insertion depth - 217 um).
    noise_sd : (F,) measurement-noise SDs in atlas units, order of ``raw_features``.
    atlas : EphysAtlas, for the fall-back.
    margin_um : sites with y_um > plan_tip_depth_um + margin_um are taken as outside.
    min_bins : fewer valid bins than this (per feature) -> fall back to the atlas distribution.

    Returns
    -------
    OutsideModel
    """
    thr = float(plan_tip_depth_um) + float(margin_um)
    feats = [atlas_name(f) for f in raw_features]
    ob = bin_channel_table(df, raw_features, clip_bounds, bin_um, min_y_um=thr)
    n_valid = np.isfinite(ob.values).sum(0) if len(ob.values) else np.zeros(len(feats), int)
    if len(ob.values) and np.all(n_valid >= min_bins):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmedian(ob.values, axis=0)
            spread = robust_sd(ob.values, axis=0)
        sd = np.sqrt(spread ** 2 + np.asarray(noise_sd, np.float64) ** 2)
        n_ch = int((qc_channels(df)["y_um"] > thr).sum())
        return OutsideModel(mean=mean, sd=sd, features=feats, source="recording",
                            threshold_ypos_um=thr, n_bins=int(len(ob.values)), n_channels=n_ch)
    if atlas is None:
        raise ValueError("no outside sites recorded and no atlas given for the fall-back")
    fi = atlas.feature_index(feats)
    return OutsideModel(mean=np.asarray(atlas.outside_mean[fi], np.float64),
                        sd=np.sqrt(np.asarray(atlas.outside_sd[fi], np.float64) ** 2
                                   + np.asarray(noise_sd, np.float64) ** 2),
                        features=feats, source="atlas", threshold_ypos_um=thr,
                        n_bins=int(len(ob.values)), n_channels=0)


# =============================================================================================
# Likelihood
# =============================================================================================

def recording_loglik(y, mu, sd_atlas, inbrain, noise_sd, outside: OutsideModel | None, mode="offset",
               global_sd=None, nu=4.0, prior: NuisancePrior | None = None, return_parts=False):
    """Summed (untempered) log-likelihood of binned observations for M candidates.

    Parameters
    ----------
    y : (B, F) observations (NaN = missing). mu, sd_atlas : (M, B, F) atlas mean / SD at the bins.
    inbrain : (M, B) bool, bin below the brain surface under each candidate.
    noise_sd : (F,) measurement noise (atlas units), added in quadrature to the atlas SD.
    outside : OutsideModel with source 'recording' -> outside bins compared with it directly; source
        'atlas' or None -> outside bins keep the atlas prediction (outside voxels) + offset.
    mode : 'none' | 'offset' | 'offset_gain'; the nuisance is fitted on in-brain bins only.

    Returns
    -------
    ll : (M,); with ``return_parts`` also dict(a, g, pred (M,B,F), scale (M,B,F)).
    """
    prior = prior or NuisancePrior()
    y = np.asarray(y, np.float64)
    F = y.shape[1]
    gsd = np.ones(F) if global_sd is None else np.asarray(global_sd, dtype=np.float64)
    tau_a = prior.tau_offset_sd * gsd
    sd_tot = np.sqrt(np.asarray(sd_atlas, np.float64) ** 2 + np.asarray(noise_sd, np.float64) ** 2)
    inb = np.asarray(inbrain, bool)[..., None]
    # infinite SD = zero weight: outside bins do not enter the offset / gain fit
    with np.errstate(divide="ignore"):
        a, g = profile_nuisance(y, mu, np.where(inb, sd_tot, np.inf), mode, tau_a, prior)
    pred = a[:, None, :] + g[:, None, :] * mu
    scale = sd_tot
    if outside is not None and outside.source == "recording":
        pred = np.where(inb, pred, outside.mean[None, None, :])
        scale = np.where(inb, sd_tot, outside.sd[None, None, :])
    r = y[None] - pred
    lp = student_t_logpdf(r, scale, nu)
    lp = np.where(np.isfinite(y)[None], lp, 0.0)
    ll = lp.sum(axis=(1, 2))
    if mode != "none":
        ll += (-0.5 * (a / tau_a) ** 2).sum(1)
    if mode == "offset_gain":
        ll += (-0.5 * ((g - 1.0) / prior.tau_gain) ** 2).sum(1)
    if return_parts:
        return ll, dict(a=a, g=g, pred=pred, scale=scale)
    return ll


def outside_model_bin_mask(depth_um: np.ndarray, outside: OutsideModel | None,
                           bin_um: float = 100.0) -> np.ndarray:
    """(B,) bool: bins that overlap the sites used to estimate the outside model.

    A bin [d - bin_um/2, d + bin_um/2) is flagged if any part of it lies above the outside-model
    threshold (``outside.threshold_ypos_um``); all False if there is no outside model.
    """
    d = np.asarray(depth_um, np.float64)
    if outside is None or not np.isfinite(outside.threshold_ypos_um):
        return np.zeros(len(d), bool)
    return d + 0.5 * bin_um > float(outside.threshold_ypos_um)


def make_recording_loglik_fn(obs: BinnedRecording, geom_shank: np.ndarray, atlas, areavol, layout,
                       nuisance="offset", hemisphere_sign=1.0, convention="package",
                       noise_sd=None, outside: OutsideModel | None = None, nu=4.0,
                       nuisance_prior: NuisancePrior | None = None, chunk=500,
                       depth_reference: str = "first_contact", score_mask: np.ndarray | None = None,
                       support_min_fraction: float | None = 0.8):
    """Closure theta (M, 7) -> untempered log-likelihood (M,) for one recording.

    ``geom_shank`` (B,) is the geometric shank index (``localize.ProbeLayout`` order) of each bin,
    i.e. the hardware shank after the shank-order choice (``pipeline.shank_order_map``).
    In-brain = depth below the bin's OWN shank's surface entry > 0 (``localize.site_positions``;
    with ``depth_reference`` "first_contact" or "centre" the shanks share one tip plane, so this
    depth differs between shanks).
    ``score_mask`` (B,) bool: bins that enter the likelihood (default all; the pipeline drops the
    bins used for the outside model). ``support_min_fraction``: candidates with a smaller share
    of their in-brain scored bins inside the atlas grid get -inf (None = no rejection).

    Attributes of the returned closure: ``predict(theta1)`` (prediction at one placement, all bins)
    and ``support(theta)`` ((M,) support fraction).
    """
    from . import localize as L
    fi = atlas.feature_index(obs.features)
    gsd = atlas.global_sd[fi]
    noise = np.zeros(len(fi)) if noise_sd is None else np.asarray(noise_sd, np.float64)
    scored = np.ones(len(obs.depth_um), bool) if score_mask is None else np.asarray(score_mask, bool)
    y_all = obs.values
    y = np.where(scored[:, None], y_all, np.nan)      # NaN = missing: no weight, no log density

    def _eval(th):
        pos, below, _ = L.site_positions(th, geom_shank, obs.depth_um, layout, areavol,
                                         hemisphere_sign, convention, depth_reference=depth_reference)
        mu, sd, inside = atlas.predict(pos, fi)
        mu = np.moveaxis(mu, 0, -1).astype(np.float64)
        sd = np.moveaxis(sd, 0, -1).astype(np.float64)
        return pos, below > 0, mu, sd, inside

    def fn(theta):
        theta = np.atleast_2d(theta)
        out = np.empty(len(theta))
        for s in range(0, len(theta), chunk):
            th = theta[s:s + chunk]
            _, inb, mu, sd, inside = _eval(th)
            ll = recording_loglik(y, mu, sd, inb, noise, outside, nuisance, gsd, nu, nuisance_prior)
            if support_min_fraction is not None:
                frac = L.support_fraction(inside, inb, scored)
                ll = np.where(frac >= support_min_fraction, ll, -np.inf)
            out[s:s + chunk] = ll
        return out

    def support(theta):
        """(M,) share of in-brain scored bins inside the atlas grid box."""
        theta = np.atleast_2d(theta)
        _, inb, _, _, inside = _eval(theta)
        return L.support_fraction(inside, inb, scored)

    def predict(theta1):
        """Nuisance-corrected prediction (B, F), predictive SD (B, F), in-brain (B,), a, g.

        The nuisance is fitted on the scored bins only; the prediction covers all bins."""
        th = np.atleast_2d(theta1)
        pos, inb, mu, sd, inside = _eval(th)
        _, parts = recording_loglik(y, mu, sd, inb, noise, outside, nuisance, gsd, nu, nuisance_prior,
                              return_parts=True)
        return dict(pred=parts["pred"][0], scale=parts["scale"][0], inbrain=inb[0],
                    a=parts["a"][0], g=parts["g"][0], pos=pos[0], inside_grid=inside[0],
                    scored=scored)

    fn.predict = predict
    fn.support = support
    fn.score_mask = scored
    return fn
