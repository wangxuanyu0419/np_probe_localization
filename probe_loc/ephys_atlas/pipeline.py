# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""One localisation run: feature table + surgical plan -> placement, site areas, channel maps.

Steps
    feature table of the depth sweep (``features.py``)
    -> 100 um bins per shank in atlas units (``observation.bin_channel_table``)
    -> posterior over the placement of the rigid four-shank probe, with the surgical plan as prior
       (``localize.GaussianPrior``, ``localize.sample_posterior``, ``observation.make_recording_loglik_fn``)
    -> probability of every brain area for ALL 5120 sites, also those never recorded
       (``localize.area_probabilities``)
    -> P(target) per site = sum over the target areas (default PL)
    -> channel maps (``channel_map.select_channel_map``, layouts free and blocks)
    -> files (:func:`write_outputs`).

Defaults (all can be changed through :class:`PipelineSettings` / the command line)
    Features rms_ap, spike_count (a rate) and polarity; one offset per feature as nuisance.
    Temperature T = 4 x T*: T* was calibrated on single-shank IBL insertions with this feature set and
    nuisance, with the atlas ``frontal_v1``. It has not been recalibrated for ``brainwide_v1``. The factor 4
    (``shank_redundancy="full"``) treats the four shanks, 250 um apart, as fully redundant, because the atlas is
    smooth on about 300 um. It is an UNCALIBRATED ASSUMPTION: there are no four-shank reference data.
    ``shank_redundancy="none"`` uses T*.
    Rigid comb, depth counted from the first shank that touches the brain (``localize`` docstring).
    Placements with less than 80 % of their in-brain bins inside the atlas grid are rejected, and the plan
    itself must pass this test.
    Shank order S3M: hardware shank 3 is the medial one. CHECK THIS FOR YOUR IMPLANT; S0M means shank 0.
    Prior: ``localize.DEFAULT_PRIOR_SD`` around the plan of the animal file; surface height above the lowest
    electrode = planned insertion depth - 217 um (tip length), SD 300 um.
    ML convention "package": CCF ML = 5739 um - ML. Bregma lies 44 um beside the atlas midplane, so a plan in
    the right hemisphere lies (ML - 44 um) from the midplane.

Inputs
    Animal file (``configs/animals/README.md``), feature table
    ``<features>/<animal>/<animal>_<sweep>_channels.parquet``, reference atlas (.npz + .json; default: the
    whole-brain atlas ``brainwide_v1``, downloaded once by ``fetch_atlas``), and the area volume that belongs to the
    atlas grid (:func:`load_area_volume`).

Outputs (default ``<output>/localization/<animal>/<sweep>/``)
    placement_posterior.json, per_site_area_probability.parquet and .csv,
    channel_map_<target>_<layout>.imro / .csv / .json, channel_map_<target>_presets.csv,
    posterior_draws.npz, binned_observation.csv, run_summary.json, figures/*.png.
    A folder that already holds a run is not overwritten unless asked for.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

from .. import __version__
from .. import atlas as atlas_mod
from .. import config as _config
from ..channel_map import io as cm_io
from ..channel_map import report as cm_report
from ..channel_map import select as cm_select
from ..channel_map import wiring as W
from . import fetch_atlas
from . import localize as L
from . import observation as OB
from . import reference as ref_mod

VERSION_LABEL = f"probe_loc {__version__}"
#: Distance from the physical tip to the centre of the lowest electrode of NP2014.
TIP_TO_LOWEST_UM = W.TIP_TO_LOWEST_ELECTRODE_UM
#: Shank order = which HARDWARE shank is the medial one.
SHANK_ORDERS = {"S3M": 3, "S0M": 0}
N_SHANKS = 4
#: Scaling of the likelihood temperature for the four shanks (module docstring).
SHANK_REDUNDANCY = {"full": float(N_SHANKS), "none": 1.0}
#: Part of the name of cached area volumes; to be changed whenever ``reference.parent_area_of`` gives other areas.
AREA_DEFINITIONS = "parents from structure_id_path; strata of CA1, CA2 and CA3 merged"
COARSE_CLASSES = ("out", "gray", "wm", "vent")

_CACHE = {}


# =============================================================================================
# Settings
# =============================================================================================
@dataclasses.dataclass
class PipelineSettings:
    """All choices of one localisation run."""
    animal: str
    sweep: str | None = None                  # required: name of the depth sweep, e.g. its date
    targets: tuple = ("PL",)
    features: tuple = OB.DEFAULT_FEATURES
    nuisance: str = "offset"
    # None -> calibrated T* x SHANK_REDUNDANCY[shank_redundancy] x temperature_factor;
    # a number -> that number x temperature_factor (no redundancy factor)
    temperature: float | None = None
    temperature_factor: float = 1.0
    shank_redundancy: str = "full"            # 'full' (x n_shanks, default) | 'none' (x 1)
    depth_reference: str = "first_contact"    # localize.DEPTH_REFERENCES
    support_min_fraction: float | None = L.DEFAULT_SUPPORT_MIN_FRACTION   # None = no rejection
    exclude_outside_model_bins: bool = True
    shank_order: str = "S3M"
    prior_sd: dict | None = None              # overrides of localize.DEFAULT_PRIOR_SD
    tip_depth_prior_um: float | None = None   # None -> plan (insertion depth - 217 um)
    fixed: tuple = ()
    outside_model: str = "recording"          # 'recording' | 'atlas'
    outside_margin_um: float = OB.OUTSIDE_MARGIN_UM
    noise_sd: dict | None = None              # overrides of observation.MEASUREMENT_NOISE_SD
    repeat_for_bank: dict | None = None       # {bank: repeat}; default repeat 0 for every bank
    extra_tables: tuple = ()                  # further feature tables with other banks
    prior_only: bool = False                  # ignore the recording: posterior = prior
    n_channels: int = W.N_CHANNELS
    layouts: tuple = ("free", "blocks")
    reference: str = "ext"
    # Monte Carlo sizes: large enough that two random seeds give nearly the same channel map
    n_per_stage: tuple = (6000, 4000, 4000)
    n_area_draws: int = 2000
    seed: int = 0
    bin_um: float = 100.0
    convention: str = "package"
    label: str = "default"
    # files; None -> environment variable or default folder (probe_loc.config)
    atlas_npz: str | None = None
    allow_download: bool = True               # download the default atlas if it is needed and missing
    area_volume_npz: str | None = None
    config_dir: str | None = None
    features_dir: str | None = None
    feature_table: str | None = None

    def __post_init__(self):
        if not self.sweep:
            raise ValueError(f"no sweep given for animal {self.animal!r} (--sweep): the name used when the "
                             "feature table was made, e.g. the recording date")
        if self.shank_order not in SHANK_ORDERS:
            raise ValueError(f"shank_order must be one of {list(SHANK_ORDERS)}")
        if self.shank_redundancy not in SHANK_REDUNDANCY:
            raise ValueError(f"shank_redundancy must be one of {list(SHANK_REDUNDANCY)}")
        if self.depth_reference not in L.DEPTH_REFERENCES:
            raise ValueError(f"depth_reference must be one of {L.DEPTH_REFERENCES}")
        self.targets = tuple(self.targets)
        self.features = tuple(self.features)

    def to_dict(self):
        """JSON-ready dict of all settings (files by name only, without folders)."""
        d = dataclasses.asdict(self)
        for k in ("atlas_npz", "area_volume_npz", "config_dir", "features_dir", "feature_table"):
            d[k] = os.path.basename(os.path.normpath(d[k])) if d[k] else None
        d["extra_tables"] = [os.path.basename(p) for p in self.extra_tables]
        return d


# =============================================================================================
# Inputs
# =============================================================================================
def _grid_key(grid) -> str:
    """Short hash of the annotation, the area definitions and an atlas grid (name of the cached area volume)."""
    text = json.dumps([atlas_mod.ATLAS_NAME, AREA_DEFINITIONS, grid.to_dict()], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def load_area_volume(atlas, atlas_npz: str, areavol_npz: str | None = None):
    """Area volume (10 um parent areas) that belongs to the atlas grid.

    Looked for in this order: ``areavol_npz``; the file named ``area_volume_file`` in the atlas metadata, in
    the folder of the atlas; the user cache (``PROBE_LOC_CACHE_DIR``). If none exists, it is cut from the
    Allen annotation (downloaded by brainglobe on first use) and stored in the user cache.
    """
    from .grid import AreaVolume
    if areavol_npz:
        if not os.path.isfile(areavol_npz):
            raise FileNotFoundError(f"area volume {areavol_npz} not found")
        return AreaVolume.load(areavol_npz)
    name = atlas.meta.get("area_volume_file")
    if name:
        beside = os.path.join(os.path.dirname(atlas_npz), os.path.basename(name))
        if os.path.isfile(beside):
            return AreaVolume.load(beside)
    cached = os.path.join(_config.cache_dir(), f"area_volume_{_grid_key(atlas.grid)}.npz")
    if os.path.isfile(cached):
        return AreaVolume.load(cached)
    av = AreaVolume.from_annotation(atlas.grid)
    try:
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        tmp = f"{cached[:-4]}.{os.getpid()}.npz"
        av.save(tmp)
        os.replace(tmp, cached)
    except OSError as exc:
        warnings.warn(f"area volume not cached ({exc}); it will be rebuilt next time", stacklevel=2)
    return av


def load_atlas_and_areas(atlas_npz: str | None = None, areavol_npz: str | None = None, allow_download: bool = True):
    """(EphysAtlas, AreaVolume), cached per process.

    Parameters
    ----------
    atlas_npz : default: environment variable ``PROBE_LOC_ATLAS``, else the downloaded whole-brain atlas
        (``config.atlas_path``), which is downloaded if it is missing.
    areavol_npz : default: see :func:`load_area_volume`.
    allow_download : False = error instead of a download (``fetch_atlas.default_atlas``).
    """
    from .build import load_atlas
    chosen = _config.chosen_atlas(atlas_npz)
    path = _config.atlas_path(chosen or fetch_atlas.default_atlas(allow_download))
    key = (os.path.abspath(path), areavol_npz)
    if key not in _CACHE:
        atlas = load_atlas(path)
        atlas.source = dict(name=atlas.meta.get("name"), file=os.path.basename(path), sha256=_sha256(path))
        if atlas.meta.get("npz_sha256", atlas.source["sha256"]) != atlas.source["sha256"]:
            raise ValueError(f"{path} does not have the SHA-256 given in the .json file beside it: the two files do "
                             "not belong together, or one of them is damaged")
        _CACHE.clear()
        _CACHE[key] = (atlas, load_area_volume(atlas, path, areavol_npz))
    return _CACHE[key]


def plan_from_config(c: dict) -> dict:
    """Surgical plan in ``localize`` parameters from the content of an animal file.

    ap_um = probe_center_AP_mm * 1000; ml_um = probe_center_ML_mm * 1000; hemisphere_sign = +1 for 'right'
    (default), -1 for 'left'; pitch and roll from ``insertion`` (default 0); yaw 0; depth_scale 1;
    tip_depth_um = insertion_depth_mm_recorded * 1000 - 217 um (surface height above the lowest electrode).
    """
    ins = c.get("insertion") or {}
    return dict(ap_um=float(c["probe_center_AP_mm"]) * 1000.0,
                ml_um=float(c["probe_center_ML_mm"]) * 1000.0,
                yaw_deg=0.0, pitch_deg=float(ins.get("pitch_deg", 0.0) or 0.0),
                roll_deg=float(ins.get("roll_deg", 0.0) or 0.0),
                tip_depth_um=float(c["insertion_depth_mm_recorded"]) * 1000.0 - TIP_TO_LOWEST_UM,
                depth_scale=1.0,
                hemisphere_sign=1.0 if str(c.get("hemisphere", "right")).lower() == "right" else -1.0)


def plan_for_animal(animal: str, config_dir: str | None = None) -> dict:
    """Surgical plan of one animal, read from ``<config_dir>/<animal>.json`` (:func:`plan_from_config`)."""
    return plan_from_config(_config.load_animal_config(animal, config_dir))


def feature_table_path(animal: str, sweep: str, features_dir: str | None = None) -> str:
    """``<features_dir>/<animal>/<animal>_<sweep>_channels.parquet``."""
    return os.path.join(_config.features_dir(features_dir), animal, f"{animal}_{sweep}_channels.parquet")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_feature_tables(s: PipelineSettings):
    """Feature table of the sweep, restricted to one recording per bank, plus the extra tables.

    Returns (DataFrame, list of dicts describing the input files).

    Raises
    ------
    FileNotFoundError
        If the table does not exist; the message says how to compute it.
    """
    p = s.feature_table or feature_table_path(s.animal, s.sweep, s.features_dir)
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f"feature table not found: {p}. Compute it with 'probe-loc features --animal {s.animal} --sweep "
            f"{s.sweep} --files <recording.nwb> ...', or give its folder with --features-dir or "
            f"{_config.FEATURES_DIR_ENV}, or the file itself with --feature-table.")
    df = pd.read_parquet(p)
    rep = dict(s.repeat_for_bank or {})
    keep = np.zeros(len(df), bool)
    for b, g in df.groupby("bank"):
        r = int(rep.get(int(b), 0))
        if not (g["repeat"] == r).any():
            raise ValueError(f"{s.animal} bank {b}: no recording with repeat {r}")
        keep[g.index[g["repeat"] == r]] = True
    df = df[keep].copy()
    inputs = [dict(file=os.path.basename(p), sha256=_sha256(p), role="feature table of the sweep",
                   nwb_files=sorted(df["nwb_file"].unique().tolist()))]
    for xp in s.extra_tables:
        x = pd.read_parquet(xp)
        clash = set(x["bank"].unique()) & set(df["bank"].unique())
        if clash:
            raise ValueError(f"extra table {xp} repeats banks {sorted(clash)} of the sweep table")
        df = pd.concat([df, x[[c for c in df.columns if c in x.columns]]], ignore_index=True)
        inputs.append(dict(file=os.path.basename(xp), sha256=_sha256(xp), role="extra feature table",
                           banks=sorted(int(b) for b in x["bank"].unique())))
    return df.reset_index(drop=True), inputs


# =============================================================================================
# Core
# =============================================================================================

def shank_order_map(order: str, hemisphere_sign: float = 1.0, convention: str = "package") -> np.ndarray:
    """(4,) geometric shank index (``localize.ProbeLayout`` order) of hardware shanks 0-3.

    The geometric shank axis at yaw 0 is +CCF ML, so geometric
    shank 3 has the largest CCF ML. In the package convention (ccf_ml = 5739 - hemisphere_sign *
    ml_um) a right-hemisphere probe (hemisphere_sign +1) lies at
    CCF ML below the midplane, where larger CCF ML is MEDIAL: geometric shank 3 is medial. In the
    left hemisphere geometric shank 0 is medial. In the IBL convention (ccf_ml = 5739 +
    hemisphere_sign * ml_um) the sides swap. ``order`` names the medial HARDWARE shank
    (``SHANK_ORDERS``); the map is identity if that hardware shank has the medial geometric index,
    else reversed. Right hemisphere: S3M -> [0, 1, 2, 3], S0M -> [3, 2, 1, 0].
    """
    if order not in SHANK_ORDERS:
        raise ValueError(f"shank order must be one of {list(SHANK_ORDERS)}")
    if convention == "package":
        plus_ml_is_medial = hemisphere_sign > 0
    elif convention == "ibl":
        plus_ml_is_medial = hemisphere_sign < 0
    else:
        raise ValueError(convention)
    medial_geometric = N_SHANKS - 1 if plus_ml_is_medial else 0
    ident = np.arange(N_SHANKS)
    return ident if SHANK_ORDERS[order] == medial_geometric else ident[::-1].copy()


def geometric_shank(hardware_shank, order: str, hemisphere_sign: float = 1.0,
                    convention: str = "package") -> np.ndarray:
    """Geometric shank index of hardware shanks under a shank order and hemisphere."""
    return shank_order_map(order, hemisphere_sign, convention)[np.asarray(hardware_shank, int)]


def log_evidence(post: L.Posterior, temperature: float) -> float:
    """Importance-sampling estimate of log Z(T) = log of the integral of prior x lik^(1/T)."""
    lw = post.log_prior + post.ll / temperature - post.log_q
    m = lw.max()
    return float(m + np.log(np.exp(lw - m).sum()) - np.log(len(lw)))


def log_evidence_se(post: L.Posterior, temperature: float) -> float:
    """Monte-Carlo standard error of :func:`log_evidence` (delta method on the IS weights).

    se(log Z) ~ sd(w) / (mean(w) sqrt(N)), w = the unnormalised importance weights. It treats the
    draws as independent, which the adaptive stages only approximate; compare with a second seed.
    """
    lw = post.log_prior + post.ll / temperature - post.log_q
    w = np.exp(lw - lw.max())
    return float(np.std(w) / (np.mean(w) * np.sqrt(len(w))))


def coarse_class_of_codes(areavol) -> np.ndarray:
    """Coarse evidence class (out/gray/wm/vent index) of every area code of the area volume."""
    out = []
    for n, mj in zip(areavol.names, areavol.major):
        if n == "void":
            out.append(0)
        elif mj == "fiber tracts":
            out.append(2)
        elif mj == "VS":
            out.append(3)
        else:
            out.append(1)
    return np.asarray(out, int)


def grid_extent_text(grid) -> str:
    """AP and ML range of an atlas grid relative to bregma, for messages."""
    ap, _, ml = grid.axes_um()
    b = atlas_mod.BREGMA_CCF_UM_DEFAULT
    return (f"AP {(b['ap'] - ap[-1]) / 1000:+.1f} to {(b['ap'] - ap[0]) / 1000:+.1f} mm and ML up to "
            f"{(b['ml'] - ml[0]) / 1000:.1f} mm from bregma")


def target_codes(targets, names) -> list:
    """Position of each target area in ``names`` (the areas of an area volume).

    Raises
    ------
    KeyError
        If a target is not an area of its own. For a layer or stratum the message names the area to use.
    """
    names, problems = list(names), []
    for t in targets:
        if t not in names or t == ref_mod.VOID_AREA:
            area = ref_mod.merged_into(t, names)
            problems.append(f"{t!r} is not a target area by itself: layers and strata are merged into their area. "
                            f"Use {area!r}, which covers all of them." if area else
                            f"{t!r} is not an area of the atlas in use. Give the Allen acronym of an area that this "
                            "atlas contains (upper and lower case matter).")
    if problems:
        raise KeyError(" ".join(problems))
    return [names.index(t) for t in targets]


def localize_recording(s: PipelineSettings, df: pd.DataFrame | None = None, inputs=None, *, atlas=None,
                       areavol=None, plan: dict | None = None) -> dict:
    """Run the localisation without writing files.

    Parameters
    ----------
    s : settings.
    df : feature table (default: read with :func:`load_feature_tables`); ``inputs`` describes it.
    atlas, areavol : EphysAtlas and AreaVolume, both or neither (default: :func:`load_atlas_and_areas`).
    plan : surgical plan (default: :func:`plan_for_animal`).

    Returns
    -------
    dict with everything :func:`write_outputs` and ``report`` need, among others ``summary`` (posterior per
    parameter), ``P`` (5120 x areas), ``p_target`` (5120,), ``maps``, ``draws``, ``sites``.
    """
    t0 = time.time()
    if (atlas is None) != (areavol is None):
        raise ValueError("give both atlas and areavol, or neither (they must describe the same grid)")
    if atlas is None:
        atlas, av = load_atlas_and_areas(s.atlas_npz, s.area_volume_npz, s.allow_download)
    else:
        av = areavol
    if df is None:
        df, inputs = load_feature_tables(s)
    plan = plan_for_animal(s.animal, s.config_dir) if plan is None else dict(plan)
    names = list(av.names)
    tcodes = target_codes(s.targets, names)
    hs = plan["hemisphere_sign"]
    plan_prior = dict(plan)
    if s.tip_depth_prior_um is not None:
        plan_prior["tip_depth_um"] = float(s.tip_depth_prior_um)
    prior = L.GaussianPrior.around(plan_prior, s.prior_sd, s.fixed)
    layout = L.ProbeLayout.np2014()
    clip = atlas.meta.get("clip_bounds")
    obs = OB.bin_channel_table(df, s.features, clip, s.bin_um)
    noise = OB.measurement_noise_sd(s.features, s.noise_sd)
    noise_vec = np.array([noise[f] for f in s.features])
    if s.temperature is None:
        t_star, t_key, t_file = OB.calibrated_temperature(s.nuisance, obs.features)
        redundancy = SHANK_REDUNDANCY[s.shank_redundancy]
    else:
        t_star, t_key, t_file = float(s.temperature), "given", None
        redundancy = 1.0
    T = t_star * redundancy * s.temperature_factor
    # The outside model of the recording is always estimated, because it also defines the bins that are not
    # scored. With outside_model='atlas' it is not used for scoring.
    outside_rec = OB.estimate_outside_model(df, s.features, clip, plan["tip_depth_um"], noise_vec,
                                            atlas=atlas, margin_um=s.outside_margin_um, bin_um=s.bin_um)
    if s.outside_model == "recording":
        outside = outside_rec
    elif s.outside_model == "atlas":
        outside = None
    else:
        raise ValueError(s.outside_model)
    excluded = (OB.outside_model_bin_mask(obs.depth_um, outside_rec, s.bin_um)
                if (s.exclude_outside_model_bins and outside_rec.source == "recording")
                else np.zeros(len(obs.depth_um), bool))
    gs = geometric_shank(obs.shank, s.shank_order, hs, s.convention)
    fn = OB.make_recording_loglik_fn(obs, gs, atlas, av, layout, s.nuisance, hs, s.convention, noise_vec,
                                     outside, depth_reference=s.depth_reference, score_mask=~excluded,
                                     support_min_fraction=s.support_min_fraction)
    plan_support = float(fn.support(prior.mean[None])[0])
    if s.support_min_fraction is not None and plan_support < s.support_min_fraction:
        raise ValueError(
            f"{s.animal}: only {100 * plan_support:.0f} % of the in-brain bins of the PLAN lie inside the "
            f"atlas grid (minimum {100 * s.support_min_fraction:.0f} %). The atlas covers "
            f"{grid_extent_text(atlas.grid)}. Check the plan in the animal file, or use an atlas that covers "
            "this region.")
    if s.prior_only:
        rng = np.random.default_rng(s.seed)
        th = prior.sample(sum(s.n_per_stage), rng)
        post = L.Posterior(theta=th, ll=np.zeros(len(th)), log_prior=prior.logpdf(th),
                           log_q=prior.logpdf(th), prior=prior, stage_temperatures=[])
    else:
        post = L.sample_posterior(fn, prior, s.n_per_stage, temperature_floor=T, seed=s.seed)
    summ = L.summarize(post, T)
    rng = np.random.default_rng(s.seed + 1)
    draws = post.resample(T, s.n_area_draws, rng)
    # ---- all 5120 sites -------------------------------------------------------------------
    sites = W.site_table()
    site_geom = geometric_shank(sites["shank"].to_numpy(), s.shank_order, hs, s.convention)
    P = L.area_probabilities(draws, site_geom, sites["y_um"].to_numpy(float), layout, av, hs,
                             s.convention, depth_reference=s.depth_reference)
    pos, dfs, _, surf = L.site_positions(draws, site_geom, sites["y_um"].to_numpy(float), layout, av,
                                         hs, s.convention, depth_reference=s.depth_reference,
                                         return_surface=True)
    p_target = P[:, tcodes].sum(1)
    cc = coarse_class_of_codes(av)
    Pc = np.zeros((len(P), 4))
    for k in range(4):
        Pc[:, k] = P[:, cc == k].sum(1)
    mean_theta = post.mean(T)
    res = dict(settings=s, plan=plan, prior=prior, posterior=post, summary=summ, temperature=T,
               temperature_star=t_star, temperature_key=t_key, temperature_file=t_file,
               draws=draws, obs=obs, geom_shank_bins=gs, noise_sd=noise, outside=outside,
               loglik_fn=fn, sites=sites, site_geom=site_geom, P=P, Pc=Pc, area_names=names,
               p_target=p_target, site_pos_mean=pos.mean(0), site_pos_sd=pos.std(0),
               site_dfs_mean=dfs.mean(0), site_dfs_sd=dfs.std(0), inputs=inputs or [],
               log_evidence=(None if s.prior_only else log_evidence(post, T)),
               log_evidence_se=(None if s.prior_only else log_evidence_se(post, T)),
               mean_theta=mean_theta, map_theta=post.map(T), atlas=atlas, areavol=av,
               recorded=recorded_sites(df, sites), runtime_s=None,
               # per geometric shank, over the area draws: height of the brain surface above the
               # lowest electrode and the surface entry point (rigid comb: differs between shanks)
               surface_height_draws=surf["surface_height_um"], surface_ccf_draws=surf["surface_ccf_um"],
               temperature_redundancy=redundancy, excluded_bins=excluded, plan_support=plan_support,
               n_rejected=post.n_rejected(), n_draws_total=int(len(post.theta)),
               n_rejected_prior_stage=int(np.sum(~np.isfinite(post.ll[:s.n_per_stage[0]])))
               if not s.prior_only else 0)
    # per-channel values in atlas units (QC'd channels), kept for the raw-point figures
    dq = OB.qc_channels(df)
    ch_vals = OB.atlas_units(dq, s.features, clip)
    ch_vals.insert(0, "y_um", dq["y_um"].to_numpy(float))
    ch_vals.insert(0, "shank", dq["shank"].to_numpy(int))
    ch_vals.insert(0, "bank", dq["bank"].to_numpy())
    res["channels_atlas"] = ch_vals.reset_index(drop=True)
    res["maps"] = make_maps(res)
    res["runtime_s"] = time.time() - t0
    return res


def recorded_sites(df: pd.DataFrame, sites: pd.DataFrame) -> np.ndarray:
    """(5120,) bool: site present in the channel table used (matched on shank, column, y_um).

    Matched on the column index, not on x_um: some files store x = 8 + 32*column + 250*shank, others and the
    wiring table x = 27 + 32*column + 250*shank (same sites).
    """
    rec = set(zip(df["shank"].astype(int), df["column"].astype(int),
                  df["y_um"].round(0).astype(int)))
    return np.array([(int(a), int(b), int(round(c))) in rec for a, b, c in
                     zip(sites["shank"], sites["column"], sites["y_um"])])


def p_target_table(res: dict) -> pd.DataFrame:
    """(shank, electrode, p) input for ``channel_map.select_channel_map``."""
    st = res["sites"]
    return pd.DataFrame(dict(shank=st["shank"].to_numpy(), electrode=st["electrode"].to_numpy(),
                             p=np.clip(res["p_target"], 0.0, 1.0)))


def make_maps(res: dict) -> dict:
    """Channel maps for every layout + the 13 presets scored on the same P(target)."""
    s = res["settings"]
    pt = p_target_table(res)
    out = {}
    for lay in s.layouts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = cm_select.select_channel_map(pt, s.n_channels, lay)
        out[lay] = dict(map=m, summary=cm_report.summarize_map(m, pt, s.n_channels))
    pres = cm_report.compare_presets(pt, s.n_channels)
    out["presets"] = pres
    out["best_preset"] = pres.loc[pres["sum_p_counted"].idxmax()].to_dict()
    return out


# =============================================================================================
# Outputs
# =============================================================================================

def default_out_dir(animal: str, sweep: str) -> str:
    """``<output root>/localization/<animal>/<sweep>``."""
    return os.path.join(_config.output_root(), "localization", animal, sweep)


def check_out_dir(out_dir: str, overwrite: bool = False) -> None:
    """Raise FileExistsError if ``out_dir`` already holds a run, unless ``overwrite``."""
    if overwrite or not os.path.isdir(out_dir):
        return
    found = [f for f in ("run_summary.json", "placement_posterior.json") if
             os.path.isfile(os.path.join(out_dir, f))]
    if found:
        raise FileExistsError(f"{out_dir} already holds a run ({', '.join(found)}); refusing to "
                              "overwrite it. Use another --out folder or pass --overwrite.")


def surface_height_table(res: dict) -> list:
    """Per hardware shank: brain-surface height above the lowest electrode and surface entry point.

    Over the posterior area draws. With the rigid comb ("first_contact" / "centre") the heights
    differ between shanks (deeper surface entry -> less tissue above the lowest electrode); with
    "per_shank" they all equal tip_depth_um.
    """
    s = res["settings"]
    hs = res["plan"]["hemisphere_sign"]
    H, C = res["surface_height_draws"], res["surface_ccf_draws"]       # (K, 4), (K, 4, 3) geometric
    rows = []
    for ps in range(N_SHANKS):
        g = int(geometric_shank([ps], s.shank_order, hs, s.convention)[0])
        h = H[:, g]
        ccf = C[:, g, :]
        ap, dv, ml = atlas_mod.ccf_voxel_to_bregma_um(ccf[:, 0] / 10, ccf[:, 1] / 10, ccf[:, 2] / 10)
        rows.append(dict(hardware_shank=ps, geometric_shank=g,
                         surface_height_um_mean=float(np.mean(h)), surface_height_um_sd=float(np.std(h)),
                         surface_height_um_q025=float(np.quantile(h, 0.025)),
                         surface_height_um_q975=float(np.quantile(h, 0.975)),
                         surface_ap_um_mean=float(np.nanmean(ap)), surface_ml_um_mean=float(np.nanmean(ml)),
                         surface_dv_um_mean=float(np.nanmean(dv)), surface_ml_um_sd=float(np.nanstd(ml)),
                         dist_from_atlas_midplane_um_mean=float(np.nanmean(
                             np.abs(5695.0 - ccf[:, 2])))))
    return rows


def placement_record(res: dict) -> dict:
    """Posterior/prior per parameter + derived quantities (JSON-ready)."""
    s, summ, prior = res["settings"], res["summary"], res["prior"]
    par = {}
    for j, p in enumerate(L.PARAM_NAMES):
        d = dict(summ[p])
        d["prior_mean"] = float(prior.mean[j])
        d["prior_sd"] = float(prior.sd[j])
        d["sd_ratio_post_over_prior"] = (float(d["sd"] / prior.sd[j]) if prior.sd[j] > 0 else None)
        d["plan"] = float(res["plan"][p])
        par[p] = d
    draws = res["draws"]
    surf = draws[:, L.PARAM_NAMES.index("tip_depth_um")]
    ref_note = {"first_contact": "height on the shank that meets the brain first (rigid comb; "
                                 "the other shanks: surface_height_per_shank)",
                "centre": "height at the probe's centre line (rigid comb; per shank: "
                          "surface_height_per_shank)",
                "per_shank": "identical on all four shanks (every shank counted from its own "
                             "surface point)"}[s.depth_reference]
    derived = dict(
        depth_reference=s.depth_reference,
        brain_surface_height_above_lowest_electrode_um=dict(
            mean=float(surf.mean()), sd=float(surf.std()), q025=float(np.quantile(surf, 0.025)),
            q975=float(np.quantile(surf, 0.975)), note="tip_depth_um: " + ref_note),
        physical_insertion_depth_um=dict(mean=float(surf.mean() + TIP_TO_LOWEST_UM),
                                         sd=float(surf.std())))
    # per-shank surface height and surface entry (relative to bregma), over the draws
    derived["surface_height_per_shank"] = surface_height_table(res)
    return dict(parameters=par, derived=derived)


def atlas_record(atlas) -> dict:
    """Name, file and SHA-256 of the atlas that was used (None for an atlas that was not read from a file)."""
    return dict(name=atlas.meta.get("name"), file=atlas.source.get("file"), sha256=atlas.source.get("sha256"))


def known_issues(res: dict) -> list:
    """Assumptions of the run that the reader of the output must know."""
    s, plan = res["settings"], res["plan"]
    b = atlas_mod.BREGMA_CCF_UM_DEFAULT["ml"]
    sign = plan["hemisphere_sign"] * (1.0 if s.convention == "package" else -1.0)
    dist = abs(ref_mod.CCF_MIDPLANE_ML_UM - (b - sign * plan["ml_um"]))
    out = [f"ML is counted from bregma, which lies {b - ref_mod.CCF_MIDPLANE_ML_UM:.0f} um beside the atlas "
           f"midplane: the planned ML of {plan['ml_um']:.0f} um is {dist:.0f} um from the midplane"]
    name = res["atlas"].meta.get("name") or "without a name"
    if s.temperature is None and name != "frontal_v1":
        out.append("temperature: the single-shank T* was calibrated with the atlas frontal_v1. It has not been "
                   f"recalibrated for the atlas used here ({name}), and the accuracy with this atlas has not been "
                   "measured")
    if s.temperature is None and s.shank_redundancy == "full":
        out.append("temperature: number of shanks x single-shank T* is an uncalibrated assumption (there are no "
                   "four-shank reference data)")
    if s.depth_reference == "first_contact":
        out.append("the depth reference assumes that the surgical depth was set to zero when the first shank "
                   "touched the brain")
    out.append(f"shank order {s.shank_order}: hardware shank {SHANK_ORDERS[s.shank_order]} is taken as the medial "
               "one; the recording does not check this")
    return out


def write_outputs(res: dict, out_dir: str | None = None, figures: bool = True,
                  light: bool = False, overwrite: bool = False) -> dict:
    """Write all files of one run; returns the run summary dict.

    light=True (sensitivity variants): placement_posterior.json, per-site P(target) CSV, map CSVs and
    run_summary.json only. Refuses to write into a folder that already holds a run unless
    ``overwrite`` (:func:`check_out_dir`).
    """
    s = res["settings"]
    out_dir = out_dir or default_out_dir(s.animal, s.sweep)
    check_out_dir(out_dir, overwrite)
    os.makedirs(out_dir, exist_ok=True)
    tlabel = "+".join(s.targets)
    st, names, P = res["sites"], res["area_names"], res["P"]
    # ---- placement_posterior.json ----------------------------------------------------------
    rec = placement_record(res)
    nuis = res["loglik_fn"].predict(res["mean_theta"])
    pp = dict(version=VERSION_LABEL, created=_dt.datetime.now().isoformat(timespec="seconds"),
              animal=s.animal, sweep=s.sweep, label=s.label, settings=s.to_dict(),
              plan=res["plan"], temperature=res["temperature"],
              temperature_calibrated=res["temperature_star"], temperature_key=res["temperature_key"],
              temperature_file=(os.path.basename(res["temperature_file"])
                                if res["temperature_file"] else None),
              ess=float(res["posterior"].ess(res["temperature"])),
              temperature_shank_redundancy_factor=res["temperature_redundancy"],
              temperature_factor=s.temperature_factor,
              stage_temperatures=list(map(float, res["posterior"].stage_temperatures)),
              n_draws_total=int(len(res["posterior"].theta)),
              n_draws_rejected_outside_atlas_support=int(res["n_rejected"]),
              n_prior_stage_draws_rejected=int(res["n_rejected_prior_stage"]),
              plan_atlas_support_fraction=res["plan_support"],
              log_evidence_tempered=res["log_evidence"],
              log_evidence_tempered_mc_se=res["log_evidence_se"],
              parameters=rec["parameters"], derived=rec["derived"],
              features=dict(raw=list(s.features), atlas=list(res["obs"].features)),
              noise_sd=res["noise_sd"],
              outside_model=(res["outside"].to_dict() if res["outside"] is not None
                             else dict(source="atlas (option outside_model='atlas')")),
              nuisance_at_posterior_mean=dict(offset=nuis["a"].tolist(), gain=nuis["g"].tolist()),
              n_bins=int(len(res["obs"].depth_um)), n_bins_inbrain_at_mean=int(nuis["inbrain"].sum()),
              n_bins_not_scored_outside_model=int(np.sum(res["excluded_bins"])),
              inputs=res["inputs"], atlas=atlas_record(res["atlas"]), convention=s.convention,
              known_issues=known_issues(res))
    with open(os.path.join(out_dir, "placement_posterior.json"), "w") as fh:
        json.dump(pp, fh, indent=1, default=_json_default)
    # ---- per-site table -------------------------------------------------------------------
    keep = np.flatnonzero(P.max(0) > 0)
    tab = st[["shank", "electrode", "bank", "row", "column", "x_um", "y_um", "channel"]].copy()
    tab.insert(1, "geometric_shank", res["site_geom"])
    tab["recorded"] = res["recorded"]
    tab["depth_from_surface_um_mean"] = res["site_dfs_mean"]
    tab["depth_from_surface_um_sd"] = res["site_dfs_sd"]
    for k, c in enumerate(("ccf_ap_um", "ccf_dv_um", "ccf_ml_um")):
        tab[f"{c}_mean"] = res["site_pos_mean"][:, k]
        tab[f"{c}_sd"] = res["site_pos_sd"][:, k]
    for k, c in enumerate(COARSE_CLASSES):
        tab[f"p_class_{c}"] = res["Pc"][:, k]
    tab[f"p_target_{tlabel}"] = res["p_target"]
    tab["argmax_area"] = [names[i] for i in P.argmax(1)]
    tab["argmax_area_p"] = P.max(1)
    if not light:
        for i in keep:
            tab[f"p_{names[i]}"] = P[:, i]
        tab.to_parquet(os.path.join(out_dir, "per_site_area_probability.parquet"), index=False)
        tab.to_csv(os.path.join(out_dir, "per_site_area_probability.csv"), index=False,
                   float_format="%.5g")
        np.savez_compressed(os.path.join(out_dir, "posterior_draws.npz"), draws=res["draws"],
                            param_names=np.array(L.PARAM_NAMES),
                            prior_mean=res["prior"].mean, prior_sd=res["prior"].sd)
        o = res["obs"]
        bo = pd.DataFrame(dict(shank=o.shank, geometric_shank=res["geom_shank_bins"],
                               depth_um=o.depth_um, n_channels=o.n,
                               inbrain_at_posterior_mean=nuis["inbrain"],
                               inside_atlas_grid_at_posterior_mean=nuis["inside_grid"],
                               scored=nuis["scored"]))
        for j, f in enumerate(o.features):
            bo[f"obs_{f}"] = o.values[:, j]
            bo[f"pred_mean_{f}"] = nuis["pred"][:, j]
            bo[f"pred_sd_{f}"] = nuis["scale"][:, j]
        bo.to_csv(os.path.join(out_dir, "binned_observation.csv"), index=False, float_format="%.5g")
    else:
        tab.to_csv(os.path.join(out_dir, "per_site_p_target.csv"), index=False, float_format="%.5g")
    # ---- channel maps ------------------------------------------------------------------------
    maps = res["maps"]
    map_files = {}
    for lay in s.layouts:
        m = maps[lay]["map"]
        stem = os.path.join(out_dir, f"channel_map_{tlabel}_{lay}")
        hdr = dict(target=tlabel, version=VERSION_LABEL, animal=s.animal, sweep=s.sweep, label=s.label)
        cm_io.write_map_csv(m, stem + ".csv", reference=s.reference, extra_header=hdr)
        map_files[lay] = [stem + ".csv"]
        if not light:
            cm_io.write_imro(m, stem + ".imro", reference=s.reference)
            cm_io.write_probeinterface_json(m, stem + ".json")
            map_files[lay] += [stem + ".imro", stem + ".json"]
    maps["presets"].to_csv(os.path.join(out_dir, f"channel_map_{tlabel}_presets.csv"), index=False,
                           float_format="%.4f")
    # ---- figures -----------------------------------------------------------------------------
    fig_files = []
    if figures and not light:
        from . import report
        fig_files = report.figures_for_run(res, os.path.join(out_dir, "figures"))
    # ---- run summary -------------------------------------------------------------------------
    par = rec["parameters"]
    summary = dict(version=VERSION_LABEL, animal=s.animal, sweep=s.sweep, label=s.label,
                   created=pp["created"], runtime_s=res["runtime_s"], targets=list(s.targets),
                   features=list(s.features), nuisance=s.nuisance, temperature=res["temperature"],
                   shank_order=s.shank_order, outside_model_source=(res["outside"].source if
                                                                    res["outside"] is not None else "atlas"),
                   prior_only=s.prior_only, ess=pp["ess"], log_evidence_tempered=res["log_evidence"],
                   log_evidence_tempered_mc_se=res["log_evidence_se"],
                   depth_reference=s.depth_reference, shank_redundancy=s.shank_redundancy,
                   n_draws_rejected_outside_atlas_support=int(res["n_rejected"]),
                   posterior_mean={p: par[p]["mean"] for p in L.PARAM_NAMES},
                   posterior_sd={p: par[p]["sd"] for p in L.PARAM_NAMES},
                   sd_ratio={p: par[p]["sd_ratio_post_over_prior"] for p in L.PARAM_NAMES},
                   surface_height_um=rec["derived"]["brain_surface_height_above_lowest_electrode_um"],
                   surface_height_per_shank_um={r["hardware_shank"]: dict(
                       mean=r["surface_height_um_mean"], sd=r["surface_height_um_sd"])
                       for r in rec["derived"]["surface_height_per_shank"]},
                   maps={lay: {k: maps[lay]["summary"][k] for k in
                               ("expected_target_sites_counted", "total_target_mass_on_probe",
                                "share_captured_counted", "upper_bound_topN_unconstrained")}
                         for lay in s.layouts},
                   best_preset=dict(preset=maps["best_preset"]["preset"],
                                    sum_p_counted=float(maps["best_preset"]["sum_p_counted"])),
                   n_sites_recorded=int(res["recorded"].sum()),
                   files=dict(placement="placement_posterior.json",
                              per_site=("per_site_p_target.csv" if light else
                                        "per_site_area_probability.parquet"),
                              maps={k: [os.path.basename(f) for f in v] for k, v in map_files.items()},
                              figures=[os.path.relpath(f, out_dir) for f in fig_files]))
    with open(os.path.join(out_dir, "run_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=_json_default)
    return summary


def _json_default(o):
    """JSON fallback for numpy scalars and arrays."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def run(s: PipelineSettings, out_dir: str | None = None, figures: bool = True,
        light: bool = False, overwrite: bool = False) -> tuple:
    """Localise, select maps, write files. Returns (result dict, run summary dict).

    The output folder is checked BEFORE the (slow) localisation: an existing run there raises
    FileExistsError unless ``overwrite``."""
    out_dir = out_dir or default_out_dir(s.animal, s.sweep)
    check_out_dir(out_dir, overwrite)
    res = localize_recording(s)
    summ = write_outputs(res, out_dir, figures=figures, light=light, overwrite=overwrite)
    return res, summ


def compare_runs(base: dict, var: dict, layout: str = "free") -> dict:
    """How much a variant changes the practical result (the target map).

    Returns dict: n_common_sites (counted sites of both maps, of n_channels), shift_um per shank
    (median y of the variant's counted sites minus the default's; NaN if a shank has none in one of
    them), sum_p_default_map_under_variant (default map's counted sites scored with the variant's
    P(target)), sum_p_default_map_under_default, sum_p_variant_map_under_variant.
    """
    mb = base["maps"][layout]["map"]
    mv = var["maps"][layout]["map"]
    cb = mb[mb["counted"]]
    cv = mv[mv["counted"]]
    kb = set(zip(cb["shank"], cb["electrode"]))
    kv = set(zip(cv["shank"], cv["electrode"]))
    pv = var["p_target"]
    pb = base["p_target"]
    idx_b = cb["shank"].to_numpy(int) * W.ELECTRODES_PER_SHANK + cb["electrode"].to_numpy(int)
    idx_v = cv["shank"].to_numpy(int) * W.ELECTRODES_PER_SHANK + cv["electrode"].to_numpy(int)
    shift = {}
    for sh in range(4):
        yb = cb.loc[cb["shank"] == sh, "y_um"]
        yv = cv.loc[cv["shank"] == sh, "y_um"]
        shift[f"shank{sh}_shift_um"] = (float(yv.median() - yb.median()) if len(yb) and len(yv)
                                        else np.nan)
        shift[f"shank{sh}_n_default"] = int(len(yb))
        shift[f"shank{sh}_n_variant"] = int(len(yv))
    return dict(layout=layout, n_channels=int(len(cb)), n_common_sites=len(kb & kv),
                sum_p_default_map_under_variant=float(pv[idx_b].sum()),
                sum_p_default_map_under_default=float(pb[idx_b].sum()),
                sum_p_variant_map_under_variant=float(pv[idx_v].sum()),
                total_p_target_variant=float(pv.sum()), **shift)


# =============================================================================================
# Command line
# =============================================================================================

def build_parser() -> argparse.ArgumentParser:
    """Parser of ``probe-loc localize``."""
    p = argparse.ArgumentParser(
        prog="probe-loc localize",
        description="Localise one four-shank probe from a depth sweep and the surgical plan: posterior "
                    "placement, area probability of all 5120 sites, and channel maps for the target area.")
    d = PipelineSettings("example", sweep="example")      # only to show the defaults
    p.add_argument("--animal", required=True, help="name of the animal file, without .json")
    p.add_argument("--sweep", required=True,
                   help="name of the depth sweep, as used for the feature table (e.g. the recording date)")
    g = p.add_argument_group("files")
    g.add_argument("--atlas", default=None, metavar="NPZ",
                   help="reference atlas (.npz with its .json beside it); default: PROBE_LOC_ATLAS, else the "
                        "whole-brain atlas brainwide_v1, which is downloaded once (probe-loc fetch-atlas)")
    g.add_argument("--no-download", action="store_true",
                   help="stop with an error if the default atlas is missing, instead of downloading it (same as "
                        "PROBE_LOC_NO_DOWNLOAD=1)")
    g.add_argument("--area-volume", default=None, metavar="NPZ",
                   help="area volume of the atlas grid; default: beside the atlas, else the user cache, else "
                        "cut from the Allen annotation")
    g.add_argument("--config-dir", default=None,
                   help="folder of the animal files; default: PROBE_LOC_CONFIG_DIR or ./configs/animals")
    g.add_argument("--features-dir", default=None,
                   help="folder of the feature tables; default: PROBE_LOC_FEATURES_DIR or <output>/features")
    g.add_argument("--feature-table", default=None, metavar="PARQUET",
                   help="feature table to use, instead of <features-dir>/<animal>/<animal>_<sweep>_channels.parquet")
    g.add_argument("--extra-table", nargs="*", default=[], metavar="PARQUET",
                   help="further feature tables with banks that the sweep table does not have")
    g.add_argument("--out", default=None,
                   help="output folder; default <output>/localization/<animal>/<sweep>/, where <output> is "
                        "PROBE_LOC_OUTPUT_DIR or ./output")
    g.add_argument("--overwrite", action="store_true",
                   help="allow writing into a folder that already holds a run (default: refuse)")
    g.add_argument("--no-figures", action="store_true", help="do not draw the figures")
    g = p.add_argument_group("target and channel map")
    g.add_argument("--targets", nargs="+", default=list(d.targets), metavar="AREA",
                   help="Allen acronyms of the target area(s), layers and hippocampal strata merged (PL, not PL5; CA1, "
                        "not CA1sp); P(target) is their sum (default PL)")
    g.add_argument("--n-channels", type=int, default=d.n_channels,
                   help="channels counted as covering the target, 1..384 (default 384)")
    g.add_argument("--layouts", nargs="+", default=list(d.layouts), choices=["free", "blocks"],
                   help="channel-map layouts to write (default both)")
    g.add_argument("--reference", default=d.reference, choices=cm_io.REFERENCES,
                   help="probe reference written into the IMRO files (default ext)")
    g = p.add_argument_group("probe and prior")
    g.add_argument("--shank-order", default=d.shank_order, choices=list(SHANK_ORDERS),
                   help="S3M: hardware shank 3 is the medial one (default); S0M: shank 0. Check your implant")
    g.add_argument("--depth-reference", default=d.depth_reference, choices=list(L.DEPTH_REFERENCES),
                   help="where the insertion depth is zero: the first shank to touch the brain (default), the "
                        "centre line, or every shank on its own")
    g.add_argument("--tip-depth-prior-um", type=float, default=None,
                   help="prior mean of the surface height above the lowest electrode; default: planned insertion "
                        "depth - 217 um")
    g.add_argument("--prior-sd", nargs="*", default=[], metavar="PARAM=SD",
                   help="prior SDs to change, e.g. tip_depth_um=100 ap_um=200. Defaults: "
                        + ", ".join(f"{k}={v:g}" for k, v in L.DEFAULT_PRIOR_SD.items()))
    g.add_argument("--fixed", nargs="*", default=[], metavar="PARAM", choices=L.PARAM_NAMES,
                   help="parameters held at the plan")
    g.add_argument("--prior-only", action="store_true", help="ignore the recording: posterior = prior")
    g = p.add_argument_group("likelihood")
    g.add_argument("--features", nargs="+", default=list(d.features),
                   help="raw feature columns (default rms_ap spike_count polarity)")
    g.add_argument("--nuisance", default=d.nuisance, choices=["offset", "offset_gain", "none"],
                   help="correction per feature between probe and atlas (default offset)")
    g.add_argument("--noise-sd", nargs="*", default=[], metavar="FEATURE=SD",
                   help="measurement-noise SDs in atlas units, to change the defaults or add features. Defaults: "
                        + ", ".join(f"{k}={v:.3g}" for k, v in OB.MEASUREMENT_NOISE_SD.items()))
    g.add_argument("--temperature", type=float, default=None,
                   help="likelihood temperature; default 4 x the single-shank value that was calibrated with the "
                        "atlas frontal_v1")
    g.add_argument("--temperature-factor", type=float, default=1.0,
                   help="multiplies the temperature (default 1)")
    g.add_argument("--shank-redundancy", default=d.shank_redundancy, choices=list(SHANK_REDUNDANCY),
                   help="full: T = 4 x T*, shanks fully redundant (default, an assumption); none: T = T*")
    g.add_argument("--support-min-fraction", type=float, default=d.support_min_fraction,
                   help="reject placements with a smaller share of in-brain bins inside the atlas grid (default "
                        "0.8; 0 switches this off)")
    g.add_argument("--outside-model", default=d.outside_model, choices=["recording", "atlas"],
                   help="feature distribution above the brain: from this recording (default) or from the atlas")
    g.add_argument("--score-outside-model-bins", action="store_true",
                   help="also score the bins that were used to estimate the outside model")
    g.add_argument("--repeat-for-bank", nargs="*", default=[], metavar="BANK=REPEAT",
                   help="which recording to use for a bank recorded more than once (default repeat 0)")
    g.add_argument("--seed", type=int, default=d.seed, help="random seed (default 0)")
    return p


def main(argv=None) -> int:
    """Command-line entry point; returns the exit code (2 if an input is missing or wrong)."""
    parser = build_parser()
    a = parser.parse_args(argv)

    def _kv(items, key, value, option):
        out = {}
        for it in items:
            k, sep, v = it.partition("=")
            try:
                if not sep:
                    raise ValueError
                out[key(k)] = value(v)
            except ValueError:
                parser.error(f"{option}: expected NAME=NUMBER, got {it!r}")
        return out

    prior_sd = _kv(a.prior_sd, str, float, "--prior-sd")
    unknown = sorted(set(prior_sd) - set(L.PARAM_NAMES))
    if unknown:
        parser.error(f"--prior-sd: unknown parameter {', '.join(unknown)}; known: {', '.join(L.PARAM_NAMES)}")
    try:
        s = PipelineSettings(
            animal=a.animal, sweep=a.sweep, targets=tuple(a.targets), features=tuple(a.features),
            nuisance=a.nuisance, temperature=a.temperature, temperature_factor=a.temperature_factor,
            shank_order=a.shank_order, tip_depth_prior_um=a.tip_depth_prior_um,
            prior_sd=prior_sd or None, fixed=tuple(a.fixed), outside_model=a.outside_model,
            noise_sd=_kv(a.noise_sd, str, float, "--noise-sd") or None,
            repeat_for_bank=_kv(a.repeat_for_bank, int, int, "--repeat-for-bank") or None,
            extra_tables=tuple(a.extra_table), prior_only=a.prior_only, n_channels=a.n_channels,
            layouts=tuple(a.layouts), reference=a.reference, seed=a.seed,
            shank_redundancy=a.shank_redundancy, depth_reference=a.depth_reference,
            support_min_fraction=(a.support_min_fraction if a.support_min_fraction else None),
            exclude_outside_model_bins=not a.score_outside_model_bins, atlas_npz=a.atlas,
            allow_download=not a.no_download,
            area_volume_npz=a.area_volume, config_dir=a.config_dir, features_dir=a.features_dir,
            feature_table=a.feature_table)
        out_dir = a.out or default_out_dir(s.animal, s.sweep)
        _, summ = run(s, out_dir, figures=not a.no_figures, overwrite=a.overwrite)
    except (FileNotFoundError, FileExistsError, KeyError, ValueError) as exc:
        print(f"error: {exc.args[0] if isinstance(exc, KeyError) else exc}", file=sys.stderr)
        return 2
    print(json.dumps(dict(out_dir=out_dir, version=VERSION_LABEL, runtime_s=summ["runtime_s"],
                          temperature=summ["temperature"],
                          surface_height_um=summ["surface_height_um"],
                          surface_height_per_shank_um=summ["surface_height_per_shank_um"],
                          maps=summ["maps"], best_preset=summ["best_preset"]),
                     indent=1, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
