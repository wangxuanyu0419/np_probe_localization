# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""IBL-on-IBL accuracy test of the localisation (``probe-loc validate-ibl``).

Every held-out insertion of the International Brain Laboratory (IBL) in the atlas region is localised with an atlas
rebuilt WITHOUT it (leave one insertion out), starting from a simulated surgical plan (truth plus an error drawn from
the prior), and the posterior is compared with the truth.

Design
    * Test set: insertions with at least 20 quality-controlled in-brain channels in the atlas box. The
      "frontal-track" subset has at least 20 channels in AP +1.3 to +2.3 mm, |ML| up to 1.2 mm.
    * Truth: a straight line fitted (SVD) to the released channel positions (folded onto one hemisphere per
      insertion), expressed in the placement parameters of the package (ap_um, ml_um at the CCF top, pitch, roll;
      tip_depth_um and depth_scale from a linear fit of the along-track distance from the brain surface to
      ``axial_um``). Yaw has no effect on a single shank and is held at 0.
    * Plans: truth + N(0, prior SD) on AP, ML, pitch, roll, tip depth and depth scale; 5 draws per insertion, seeds
      fixed by the insertion id. The prior is a Gaussian at the plan with the same SDs.
    * Temperature: pass 1 (calibration half of the insertions, split by a hash of the id) evaluates the coverage of
      the 68 and 95 % intervals over a grid of temperatures and picks per variant the smallest one within 0.03 of
      nominal (:func:`calibrate`). Pass 2 runs every insertion with the sampler annealed to that temperature and
      reports all metrics; coverage is reported on the other (test) half.

Two sets of variants
    default              nuisance {none, offset, offset_gain} x feature sets {all, portable, lfp, ap}, likelihood of
                         ``localize.make_loglik_fn``.
    ``--recording-sets`` the likelihood used for recordings by ``probe-loc localize``: features ``rec3``
                         (rms_ap_db, spike_rate_log10, polarity) or ``rec4`` (adds cor_ratio), offset (gain) fitted on
                         in-brain bins only, measurement-noise SDs added in quadrature to the atlas SD, bins outside
                         the brain scored with the outside distribution of the atlas
                         (``observation.make_recording_loglik_fn`` with ``outside=None``). Two parts of the recording
                         pipeline are not tested here: the outside model taken from the recording itself (IBL probes
                         have no sites far above the brain) and the atlas-support rule (many test insertions extend
                         beyond the grid by construction; the share of truths that would fail the 0.8 rule is stored
                         as ``truth_support_fraction``). Pass 1 also stores the per-channel error, the along-track
                         error and the target picking per temperature. Coverage alone is a weak criterion: the plans
                         are drawn from the prior, so every large temperature is "calibrated". Files get the prefix
                         ``recording_sets_`` and are never overwritten without ``--overwrite``.

Inputs
    The IBL tables and the output folder of ``probe-loc build-atlas`` (``--atlas-dir``). The test needs an operating
    system with ``fork`` (Linux or macOS).
Outputs, in ``--out`` (default ``<output>/validation_ibl``)
    pass1_coverage.csv, temperature_calibration.csv, temperature_star.json, pass2_rows.csv, pass2_coverage.csv,
    pass2_usecase.csv, pass2_reliability.npz, pass2_examples.npz, summary_*.csv, figures/.

Usage::

    probe-loc validate-ibl --pass 1 --pass2-after --summarize --figures --procs 8
    probe-loc validate-ibl --recording-sets --pass 1 --pass2-after --summarize --procs 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

from .. import config
from . import build as B
from . import build_cli as RB
from . import localize as L
from . import observation as O
from . import reference as R
from .likelihood import bin_along_shank, feature_set
from .observation import exact_feature_key

EVAL_PARAMS = ("ap_um", "ml_um", "pitch_deg", "roll_deg", "tip_depth_um", "depth_scale")
NUISANCES = ("none", "offset", "offset_gain")
FEATURE_SETS = ("all", "portable", "lfp", "ap")
VARIANTS = [(fs, nu) for fs in FEATURE_SETS for nu in NUISANCES]
T_GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0)
N_DRAWS = 5
N_PER_STAGE = (2000, 1500, 1500, 1500)
ESS_TARGET = 300.0
N_AREA_DRAWS = 200
TARGETS = {"PL": ["PL"], "ILA": ["ILA"], "ACAd": ["ACAd"], "MOs": ["MOs"],
           "OLF(DP+TT+AON)": ["DP", "TTd", "TTv", "AON"]}
MIN_TARGET_CHANNELS = 20
REL_BINS = np.linspace(0, 1, 11)
#: Feature sets of recordings (atlas names) and the variants run with the recording likelihood
#: (``--recording-sets``).
RECORDING_SETS = {"rec3": ["rms_ap_db", "spike_rate_log10", "polarity"],
            "rec4": ["rms_ap_db", "spike_rate_log10", "polarity", "cor_ratio"]}
RECORDING_VARIANTS = [("rec3", "offset"), ("rec3", "offset_gain"), ("rec4", "offset")]
#: raw column name of each atlas feature (for the noise table)
RAW_NAME = {"rms_ap_db": "rms_ap", "spike_rate_log10": "spike_count", "polarity": "polarity",
            "cor_ratio": "cor_ratio"}
RECORDING_PREFIX = "recording_sets_"

_G = {}
_RUN = dict(prefix="", recording=False, overwrite=False, out=None, atlas_dir=None)


def log(*a):
    """Print with a time stamp."""
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _out(name: str) -> str:
    """Output path of ``name`` for the current mode (with ``RECORDING_PREFIX`` for ``--recording-sets``)."""
    return os.path.join(_RUN["out"], _RUN["prefix"] + name)


def _out_new(name: str) -> str:
    """Like :func:`_out` for a file about to be written (existence check for ``--recording-sets``)."""
    p = _out(name)
    if _RUN["recording"] and os.path.exists(p) and not _RUN["overwrite"]:
        raise FileExistsError(f"{p} exists; refusing to overwrite (use --overwrite)")
    return p


def _variants():
    """(feature set, nuisance) pairs of the current mode."""
    return RECORDING_VARIANTS if _RUN["recording"] else VARIANTS


def pid_seed(pid: str) -> int:
    """Deterministic seed from an insertion id."""
    return int(hashlib.sha1(pid.encode()).hexdigest()[:8], 16) % (2 ** 31)


def pid_half(pid: str) -> int:
    """0 = calibration half, 1 = test half (fixed by the pid hash)."""
    return int(hashlib.sha1(("half" + pid).encode()).hexdigest(), 16) % 2


# =============================================================================================
# Truth
# =============================================================================================

def fit_true_placement(ch: pd.DataFrame, areavol) -> dict:
    """Straight-line truth of one IBL insertion in the package's placement parameters.

    Parameters
    ----------
    ch : kept channels of one insertion (ReferenceSet.channels.loc[pid]).

    Returns
    -------
    dict: theta (7,), pos (n, 3) released positions folded per insertion, direction (3,),
    mirrored (bool), fit_residual_um (median distance released vs model positions), axial_um (n,).
    """
    P = ch[["ap_ccf_um", "dv_ccf_um", "ml_ccf_um_unfolded"]].to_numpy(np.float64).copy()
    mirrored = bool(np.median(P[:, 2]) > R.CCF_MIDPLANE_ML_UM)
    if mirrored:  # fold the whole insertion (not channel by channel) so the line stays straight
        P[:, 2] = 2 * R.CCF_MIDPLANE_ML_UM - P[:, 2]
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    d = vt[0] / np.linalg.norm(vt[0])
    if d[1] < 0:
        d = -d
    top = c + (0.0 - c[1]) / d[1] * d
    b = R.IBL_BREGMA_CCF_UM
    ap_um, ml_um = b["ap"] - top[0], b["ml"] - top[2]      # package convention, hemisphere_sign = +1
    pitch = np.degrees(np.arcsin(np.clip(-d[0], -1, 1)))   # trajectory.compute_rigid_axes inverse
    roll = np.degrees(np.arctan2(d[2], d[1]))
    surf, found = areavol.surface_along_lines(top[None], d[None], step_um=10.0)
    axial = ch["axial_um"].to_numpy(np.float64)
    t = (P - surf[0]) @ d
    A = np.c_[np.ones_like(axial), axial]
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    s = -coef[1]
    tip = coef[0] / s
    theta = np.array([ap_um, ml_um, 0.0, pitch, roll, tip, s])
    model, _, _ = L.site_positions(theta[None], np.zeros(len(axial), int), axial,
                                   L.ProbeLayout.single_shank(), areavol, 1.0, "package")
    res = np.linalg.norm(model[0] - P, axis=1)
    return dict(theta=theta, pos=P, direction=d, mirrored=mirrored, surface_found=bool(found[0]),
                fit_residual_um=float(np.median(res)), fit_residual_p90_um=float(np.percentile(res, 90)),
                axial_um=axial)


def plan_draws(theta_true: np.ndarray, n: int, seed: int) -> np.ndarray:
    """truth + N(0, prior SD) on the evaluated parameters (yaw stays 0)."""
    rng = np.random.default_rng(seed)
    sd = np.array([L.DEFAULT_PRIOR_SD[p] if p in EVAL_PARAMS else 0.0 for p in L.PARAM_NAMES])
    return theta_true[None] + rng.standard_normal((n, len(sd))) * sd


# =============================================================================================
# Metrics helpers
# =============================================================================================

def roc_auc(score, label):
    """Rank-based ROC AUC (ties averaged); NaN if one class is empty."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def weighted_quantiles(x, w, qs):
    """Quantiles ``qs`` of x under normalised weights w (midpoint rule)."""
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return np.interp(qs, cw - 0.5 * w[o], x[o])


def area_metrics(P, true_code):
    """Accuracy of the most probable area, multi-class Brier, reliability sums (10 bins)."""
    n, A = P.shape
    onehot = np.zeros_like(P)
    ok = true_code >= 0
    onehot[np.arange(n)[ok], true_code[ok]] = 1.0
    acc = float(np.mean(np.argmax(P, 1) == true_code))
    brier = float(np.mean(((P - onehot) ** 2).sum(1) + (~ok) * 1.0))
    k = np.clip(np.digitize(P.ravel(), REL_BINS[1:-1]), 0, 9)
    rel = np.zeros((3, 10))
    np.add.at(rel[0], k, 1.0)
    np.add.at(rel[1], k, P.ravel())
    np.add.at(rel[2], k, onehot.ravel())
    return acc, brier, rel


def usecase_metrics(P, true_code, names):
    """For each target with >= 20 true channels: precision of the top-K channels by P(target)."""
    rows = []
    for tname, members in TARGETS.items():
        cols = [names.index(m) for m in members if m in names]
        if not cols:
            continue
        truth = np.isin(true_code, cols)
        K = int(truth.sum())
        if K < MIN_TARGET_CHANNELS:
            continue
        p = P[:, cols].sum(1)
        # stable tie-break by a tiny deterministic jitter on the channel order
        order = np.argsort(-(p + 1e-9 * np.arange(len(p)) / len(p)), kind="stable")
        prec = float(truth[order[:K]].mean())
        rows.append(dict(target=tname, n_true=K, precision_at_k=prec, auc=roc_auc(p, truth)))
    return rows


# =============================================================================================
# Per-insertion worker
# =============================================================================================

def _setup(pass_no, t_star=None):
    """Load everything once in the parent; forked workers inherit it."""
    region = RB.region_of_dir(_RUN["atlas_dir"])
    ref, grid, av, st, bg, qc = RB.load_inputs(_RUN["atlas_dir"], region=region)
    with open(os.path.join(_RUN["atlas_dir"], RB.atlas_npz_name(region).replace(".npz", ".json"))) as fh:
        meta = json.load(fh)
    p = B.BuildParams(**meta["builder_params"])
    state = B.BuildState(ref, grid, av, p)
    pids, _ = RB.roi_test_pids(ref, grid)
    frontal = set(RB.frontal_track_pids(ref))
    noise = {}
    if _RUN["recording"]:
        nz = O.measurement_noise_sd([RAW_NAME[f] for f in RECORDING_SETS["rec4"]])
        noise = {f: nz[RAW_NAME[f]] for f in RECORDING_SETS["rec4"]}
        log("measurement-noise SDs", noise)
    _G.update(ref=ref, grid=grid, av=av, state=state, pids=pids, frontal=frontal, pass_no=pass_no,
              t_star=t_star or {}, area_names=list(av.names), noise=noise)
    return pids


DERIVED = ("along", "centroid_ap", "centroid_ml")


def _derived_cols(v):
    return {f"{nm}_err_um": float(v[c]) for c, nm in enumerate(DERIVED)}


def _variant_key(fs, nu):
    """'<nuisance>|<feature set>'."""
    return f"{nu}|{fs}"


def _make_fn(fs, nu, la, av, layout, b):
    """(Observation, log-likelihood closure) of one variant for one insertion's bins ``b``.

    Default variants: ``localize.make_loglik_fn``. Recording sets:
    ``observation.make_recording_loglik_fn`` with the measurement-noise SDs, nuisance fitted on in-brain
    bins, atlas outside model, all bins scored, no support rejection (module docstring)."""
    if fs in RECORDING_SETS:
        feats = RECORDING_SETS[fs]
        fidx = [la.features.index(f) for f in feats]
        nb = len(b["depth_um"])
        obs = O.BinnedRecording(values=b["values"][:, fidx], shank=np.zeros(nb, int),
                                depth_um=b["depth_um"], n=b["n"], features=list(feats),
                                raw_features=[RAW_NAME[f] for f in feats])
        noise = np.array([_G["noise"][f] for f in feats])
        fn = O.make_recording_loglik_fn(obs, np.zeros(nb, int), la, av, layout, nu, 1.0, "package",
                                   noise_sd=noise, outside=None, depth_reference="first_contact",
                                   score_mask=None, support_min_fraction=None)
        lobs = L.Observation(values=obs.values, shank_id=np.zeros(nb, int), depth_um=obs.depth_um,
                             features=list(feats))
        return lobs, fn
    feats = feature_set(fs, la.features)
    fidx = [la.features.index(f) for f in feats]
    obs = L.Observation(values=b["values"][:, fidx], shank_id=np.zeros(len(b["depth_um"]), int),
                        depth_um=b["depth_um"], features=feats)
    return obs, L.make_loglik_fn(obs, la, av, layout, nu, 1.0, "package")


def run_insertion(pid):
    """All plan draws x variants for one insertion; returns dict of row lists."""
    g = _G
    t0 = time.time()
    ref, av, state = g["ref"], g["av"], g["state"]
    la = state.loio_atlas(pid)
    ch = ref.channels.loc[pid]
    fe = ref.features.loc[pid, la.features]
    truth = fit_true_placement(ch, av)
    b = bin_along_shank(fe.to_numpy(np.float64), np.zeros(len(ch)), ch["axial_um"].to_numpy())
    layout = L.ProbeLayout.single_shank()
    names = g["area_names"]
    true_code = np.array([names.index(a) if a in names else -1 for a in ch["parent_area"].values])
    axial = truth["axial_um"]
    zeros_n = np.zeros(len(axial), int)
    mean_axial = np.array([axial.mean()])
    true_centroid = truth["pos"].mean(0)
    dvec = truth["direction"]
    plans = plan_draws(truth["theta"], N_DRAWS, pid_seed(pid))
    info = dict(pid=pid, frontal=pid in g["frontal"], half=pid_half(pid), n_channels=len(ch),
                n_bins=len(b["depth_um"]), fit_residual_um=truth["fit_residual_um"],
                fit_residual_p90_um=truth["fit_residual_p90_um"], mirrored=truth["mirrored"],
                **{f"true_{p}": truth["theta"][j] for j, p in enumerate(L.PARAM_NAMES)})
    rec_mode = _RUN["recording"]
    if rec_mode:
        # share of the TRUTH's in-brain bins inside the atlas grid
        _, fn0 = _make_fn("rec3", "offset", la, av, layout, b)
        info["truth_support_fraction"] = float(fn0.support(truth["theta"][None])[0])
    rows, cov_rows, use_rows, rel = [], [], [], {}
    plan1 = []
    examples = {}

    def derived(theta):
        """Offsets (K, 3) of the channel centroid from the released centroid, as
        [along-track (um, + = deeper), AP (um, + = anterior), ML (um, + = larger ccf ml)].
        ap_um / ml_um are parameters at the CCF top (dv = 0) and trade off with pitch / roll, so the
        centroid AP / ML is the quantity that matters for the recorded sites."""
        cpos, _, _ = L.site_positions(theta, np.zeros(1, int), mean_axial, layout, av, 1.0, "package")
        dc = cpos[:, 0, :] - true_centroid
        return np.c_[dc @ dvec, -dc[:, 0], dc[:, 2]]

    def per_channel_err(theta1):
        pos, _, _ = L.site_positions(theta1[None], zeros_n, axial, layout, av, 1.0, "package")
        return float(np.median(np.linalg.norm(pos[0] - truth["pos"], axis=1)))

    for d in range(N_DRAWS):
        plan = plans[d]
        plan_dict = dict(zip(L.PARAM_NAMES, plan))
        prior = L.GaussianPrior.around(plan_dict, fixed=("yaw_deg",))
        rng = np.random.default_rng(pid_seed(pid) + 7919 * d)
        if g["pass_no"] == 2:
            # plan-only (prior) metrics, independent of the variant
            pd_draws = prior.sample(N_AREA_DRAWS, rng)
            Pp = L.area_probabilities(pd_draws, zeros_n, axial, layout, av, 1.0, "package")
            acc, brier, r = area_metrics(Pp, true_code)
            rel["plan"] = rel.get("plan", 0) + r
            row = dict(info, draw=d, variant="plan", nuisance="plan", feature_set="plan",
                       area_acc=acc, area_brier=brier, chan3d_err_um=per_channel_err(plan), ess=np.nan,
                       temperature=np.nan, **_derived_cols(derived(plan[None])[0]))
            for j, p in enumerate(L.PARAM_NAMES):
                if p in EVAL_PARAMS:
                    row[f"err_{p}"] = plan[j] - truth["theta"][j]
                    row[f"sdratio_{p}"] = 1.0
            rows.append(row)
            for u in usecase_metrics(Pp, true_code, names):
                use_rows.append(dict(pid=pid, draw=d, variant="plan", frontal=info["frontal"],
                                     half=info["half"], **u))
        elif rec_mode:
            # pass 1, recording sets: the plan baseline of the per-temperature error table
            rngp = np.random.default_rng(pid_seed(pid) + 7919 * d + 1)
            Pp = L.area_probabilities(prior.sample(N_AREA_DRAWS, rngp), zeros_n, axial, layout, av,
                                      1.0, "package")
            plan1.append(dict(pid=pid, draw=d, variant="plan", half=info["half"],
                              frontal=info["frontal"], temperature=np.inf,
                              chan3d_err_um=per_channel_err(plan),
                              **_derived_cols(derived(plan[None])[0])))
            for u in usecase_metrics(Pp, true_code, names):
                use_rows.append(dict(pid=pid, draw=d, variant="plan", frontal=info["frontal"],
                                     half=info["half"], temperature=np.inf, **u))
        for fs, nu in _variants():
            key = _variant_key(fs, nu)
            obs, fn = _make_fn(fs, nu, la, av, layout, b)
            tfloor = 1.0 if g["pass_no"] == 1 else g["t_star"][key]
            post = L.sample_posterior(fn, prior, N_PER_STAGE, temperature_floor=tfloor,
                                      ess_target=ESS_TARGET, seed=pid_seed(pid) + 31 * d + 7)
            along_all = derived(post.theta)
            temps = T_GRID if g["pass_no"] == 1 else (g["t_star"][key],)
            for T in temps:
                w = post.weights(T)
                q = post.quantiles(T, [0.025, 0.16, 0.84, 0.975])
                m, s = post.mean(T), post.sd(T)
                cr = dict(pid=pid, draw=d, variant=key, nuisance=nu, feature_set=fs, temperature=T,
                          half=info["half"], frontal=info["frontal"], ess=post.ess(T))
                for j, p in enumerate(L.PARAM_NAMES):
                    if p not in EVAL_PARAMS:
                        continue
                    tv = truth["theta"][j]
                    cr[f"in68_{p}"] = bool(q[1, j] <= tv <= q[2, j])
                    cr[f"in95_{p}"] = bool(q[0, j] <= tv <= q[3, j])
                    cr[f"err_{p}"] = m[j] - tv
                    cr[f"sdratio_{p}"] = s[j] / prior.sd[j]
                for c, nm in enumerate(DERIVED):
                    qa = weighted_quantiles(along_all[:, c], w, [0.025, 0.16, 0.84, 0.975])
                    cr[f"in68_{nm}"] = bool(qa[1] <= 0 <= qa[2])
                    cr[f"in95_{nm}"] = bool(qa[0] <= 0 <= qa[3])
                    cr[f"{nm}_err_um"] = float(w @ along_all[:, c])
                if rec_mode and g["pass_no"] == 1:
                    # per-temperature accuracy (calibration half): per-channel error of the
                    # posterior mean and target picking from 200 posterior draws at this T
                    cr["chan3d_err_um"] = per_channel_err(m)
                    rngT = np.random.default_rng(pid_seed(pid) + 31 * d + int(T))
                    PT = L.area_probabilities(post.resample(T, N_AREA_DRAWS, rngT), zeros_n, axial,
                                              layout, av, 1.0, "package")
                    for u in usecase_metrics(PT, true_code, names):
                        use_rows.append(dict(pid=pid, draw=d, variant=key, frontal=info["frontal"],
                                             half=info["half"], temperature=T, **u))
                cov_rows.append(cr)
            if g["pass_no"] != 2:
                continue
            T = g["t_star"][key]
            m = post.mean(T)
            draws = post.resample(T, N_AREA_DRAWS, rng)
            Pq = L.area_probabilities(draws, zeros_n, axial, layout, av, 1.0, "package")
            acc, brier, r = area_metrics(Pq, true_code)
            rel[key] = rel.get(key, 0) + r
            row = dict(info, draw=d, variant=key, nuisance=nu, feature_set=fs, area_acc=acc,
                       area_brier=brier, **_derived_cols(derived(m[None])[0]),
                       chan3d_err_um=per_channel_err(m), ess=post.ess(T), temperature=T,
                       stage_temperatures=json.dumps([round(x, 2) for x in post.stage_temperatures]))
            mp_ = post.map(T)
            for j, p in enumerate(L.PARAM_NAMES):
                if p in EVAL_PARAMS:
                    row[f"err_{p}"] = m[j] - truth["theta"][j]
                    row[f"maperr_{p}"] = mp_[j] - truth["theta"][j]
                    row[f"sdratio_{p}"] = post.sd(T)[j] / prior.sd[j]
            rows.append(row)
            for u in usecase_metrics(Pq, true_code, names):
                use_rows.append(dict(pid=pid, draw=d, variant=key, frontal=info["frontal"],
                                     half=info["half"], **u))
            if d == 0 and (fs, nu) in (("portable", "offset_gain"), ("all", "none")):
                examples[key] = _example_payload(obs, la, av, layout, nu, plan, mp_, truth, b, ch, Pq, Pp)
    log(f"{pid} done in {time.time() - t0:.0f}s")
    return dict(rows=rows, cov=cov_rows, use=use_rows, rel=rel, plan1=plan1,
                examples={pid: examples} if examples else {})


def _example_payload(obs, atlas, av, layout, nuisance, plan, mapt, truth, b, ch, Pq, Pp):
    """Observed bins and the nuisance-corrected atlas prediction at plan / MAP / truth."""
    from .likelihood import loglik
    fi = atlas.feature_index(obs.features)
    out = dict(features=list(obs.features), depth_um=obs.depth_um, y=obs.values)
    for lab, th in (("plan", plan), ("map", mapt), ("truth", truth["theta"])):
        pos, _, _ = L.site_positions(th[None], obs.shank_id, obs.depth_um, layout, av, 1.0, "package")
        mu, sd, _ = atlas.predict(pos, fi)
        mu, sd = np.moveaxis(mu, 0, -1), np.moveaxis(sd, 0, -1)
        _, (a, g) = loglik(obs.values, mu, sd, nuisance, atlas.global_sd[fi], return_nuisance=True)
        out[f"pred_{lab}"] = (a[:, None, :] + g[:, None, :] * mu)[0]
        out[f"sd_{lab}"] = sd[0]
    out["true_area"] = ch["parent_area"].values
    out["axial_um"] = ch["axial_um"].values
    out["p_post"] = Pq
    out["p_plan"] = Pp
    return out


# =============================================================================================
# Passes
# =============================================================================================

def pass1(procs, limit=0):
    """Calibration half: coverage (and, for the recording sets, accuracy) over T_GRID, then T*."""
    pids = _setup(1)
    cal = [p for p in pids if pid_half(p) == 0]
    cal = cal[:limit] if limit else cal
    log("pass 1 on", len(cal), "calibration insertions", "(recording sets)" if _RUN["recording"] else "")
    paths = {k: _out_new(k) for k in ("pass1_coverage.csv",)}
    with mp.get_context("fork").Pool(procs) as pool:
        res = pool.map(run_insertion, cal, chunksize=1)
    cov = pd.DataFrame([r for x in res for r in x["cov"]])
    cov.to_csv(paths["pass1_coverage.csv"], index=False)
    if _RUN["recording"]:
        pd.DataFrame([r for x in res for r in x["use"]]).to_csv(_out_new("pass1_usecase_by_T.csv"),
                                                                 index=False)
        pd.DataFrame([r for x in res for r in x["plan1"]]).to_csv(_out_new("pass1_plan.csv"),
                                                                   index=False)
    calibrate(cov)


COVERAGE_TOL = 0.03


def calibrate(cov: pd.DataFrame) -> dict:
    """Per variant: the SMALLEST temperature on T_GRID whose 68 % and 95 % coverage (mean over the
    evaluated parameters and the derived offsets) are both within COVERAGE_TOL of nominal.

    Why not simply the temperature closest to nominal: as T grows the posterior returns to the
    prior, and the prior is calibrated by construction (plans are drawn from it), so coverage is
    flat at nominal for every large T and the arg-min becomes noise that tends to pick the
    largest T, i.e. it throws the atlas information away. Among calibrated temperatures the
    smallest one is the sharpest. The arg-min choice is kept in the
    table for comparison (is_T_argmin). This rule was chosen after looking at the coverage curves of the
    calibration half.
    If no temperature is within tolerance, the arg-min is used.
    """
    keys = [c for c in cov.columns if c.startswith("in68_")]
    rows = []
    for (v, T), g in cov.groupby(["variant", "temperature"]):
        c68 = np.mean([g[k].mean() for k in keys])
        c95 = np.mean([g[k.replace("in68", "in95")].mean() for k in keys])
        rows.append(dict(variant=v, temperature=T, cov68=c68, cov95=c95,
                         loss=abs(c68 - 0.68) + abs(c95 - 0.95), median_ess=g["ess"].median()))
    t = pd.DataFrame(rows)
    tstar, targmin = {}, {}
    for v, g in t.groupby("variant"):
        g = g.sort_values("temperature")
        targmin[v] = float(g.loc[g["loss"].idxmin(), "temperature"])
        ok = g[((g.cov68 - 0.68).abs() <= COVERAGE_TOL) & ((g.cov95 - 0.95).abs() <= COVERAGE_TOL)]
        tstar[v] = float(ok.temperature.iloc[0]) if len(ok) else targmin[v]
    t["is_T_star"] = [tstar[v] == T for v, T in zip(t.variant, t.temperature)]
    t["is_T_argmin"] = [targmin[v] == T for v, T in zip(t.variant, t.temperature)]
    t.to_csv(_out_new("temperature_calibration.csv"), index=False)
    for name, val in (("temperature_star.json", tstar), ("temperature_argmin_unused.json", targmin)):
        with open(_out_new(name), "w") as fh:
            json.dump(val, fh, indent=1)
    if _RUN["recording"]:
        write_recording_calibration(tstar)
    log("T* per variant", tstar)
    log("(arg-min rule, not used)", targmin)
    return tstar


def write_recording_calibration(tstar: dict) -> str:
    """Calibration file of the recording feature sets, keyed by the exact feature set, in the format read by
    ``observation.calibrated_temperature`` (``probe_loc/data/calibration/temperature_star_v0.2.json``)."""
    t = {}
    for v, T in tstar.items():
        nu, fs = v.split("|")
        t[f"{nu}|{exact_feature_key(RECORDING_SETS[fs])}"] = float(T)
    doc = dict(created=time.strftime("%Y-%m-%d"),
               t_star=t, aliases={k: exact_feature_key(v) for k, v in RECORDING_SETS.items()},
               rule=f"smallest T on {list(T_GRID)} whose mean 68 % and 95 % coverage on the calibration "
                    f"half are within {COVERAGE_TOL} of nominal (validate_ibl.calibrate)",
               likelihood="observation.make_recording_loglik_fn: offset (gain) on in-brain bins, measurement "
                          "noise added, atlas outside model, single shank (Neuropixels 1.0)",
               noise_sd={k: v for k, v in _G.get("noise", {}).items()},
               per_shank_note="T* is calibrated for ONE shank; the pipeline multiplies it by "
                              "n_shanks (shank_redundancy='full'), an uncalibrated assumption")
    p = _out_new("temperature_star_exact_sets.json")
    with open(p, "w") as fh:
        json.dump(doc, fh, indent=1)
    return p


def pass2(procs, limit=0):
    """All insertions at T* of each variant; rows, coverage, use case, reliability (+ examples)."""
    with open(_out("temperature_star.json")) as fh:
        tstar = json.load(fh)
    pids = _setup(2, tstar)
    pids = pids[:limit] if limit else pids
    log("pass 2 on", len(pids), "insertions", "(recording sets)" if _RUN["recording"] else "")
    paths = {k: _out_new(k) for k in ("pass2_rows.csv", "pass2_coverage.csv", "pass2_usecase.csv",
                                      "pass2_reliability.npz")}
    with mp.get_context("fork").Pool(procs) as pool:
        res = pool.map(run_insertion, pids, chunksize=1)
    pd.DataFrame([r for x in res for r in x["rows"]]).to_csv(paths["pass2_rows.csv"], index=False)
    pd.DataFrame([r for x in res for r in x["cov"]]).to_csv(paths["pass2_coverage.csv"], index=False)
    pd.DataFrame([r for x in res for r in x["use"]]).to_csv(paths["pass2_usecase.csv"], index=False)
    rel = {}
    for x in res:
        for k, v in x["rel"].items():
            rel[k] = rel.get(k, 0) + v
    np.savez(paths["pass2_reliability.npz"], keys=np.array(list(rel)),
             vals=np.stack([rel[k] for k in rel]))
    if _RUN["recording"]:
        return
    flat = {}
    for x in res:
        for pid, byvar in x["examples"].items():
            for key, payload in byvar.items():
                for name, val in payload.items():
                    arr = np.asarray(val)
                    if arr.dtype == object:
                        arr = arr.astype(str)
                    flat[f"{pid}__{key}__{name}"] = arr
    np.savez_compressed(os.path.join(_RUN["out"], "pass2_examples.npz"), **flat)


# =============================================================================================
# Summaries
# =============================================================================================

def _loc_table(r: pd.DataFrame) -> pd.DataFrame:
    """Median / 90th-percentile |error|, SD ratio, area accuracy and Brier per variant."""
    tab = []
    for v, g in r.groupby("variant", sort=False):
        t = dict(variant=v, n_insertions=g.pid.nunique(), n_runs=len(g))
        for p in EVAL_PARAMS:
            e = g[f"err_{p}"].abs()
            t[f"{p}_med"] = e.median()
            t[f"{p}_p90"] = e.quantile(0.9)
            t[f"{p}_sdratio"] = g[f"sdratio_{p}"].median()
        for q in ("along_err_um", "centroid_ap_err_um", "centroid_ml_err_um", "chan3d_err_um"):
            e = g[q].abs()
            t[f"{q}_med"] = e.median()
            t[f"{q}_p90"] = e.quantile(0.9)
        t["area_acc"] = g.area_acc.mean()
        t["area_brier"] = g.area_brier.mean()
        t["median_ess"] = g.ess.median()
        tab.append(t)
    return pd.DataFrame(tab)


def error_vs_temperature():
    """Calibration half (pass 1): median |posterior-mean error| per variant and temperature, next
    to the 68 / 95 % coverage. Shows where the atlas helps most and what calibration costs."""
    c = pd.read_csv(os.path.join(_RUN["out"], "pass1_coverage.csv"))
    qs = ["centroid_ap_err_um", "centroid_ml_err_um", "along_err_um", "err_pitch_deg", "err_roll_deg"]
    t = c.groupby(["variant", "temperature"])[qs].agg(lambda x: x.abs().median()).reset_index()
    cal = pd.read_csv(os.path.join(_RUN["out"], "temperature_calibration.csv"))
    t = t.merge(cal[["variant", "temperature", "cov68", "cov95"]], on=["variant", "temperature"])
    t.to_csv(os.path.join(_RUN["out"], "pass1_error_vs_temperature.csv"), index=False)
    return t


def summarize_recording_sets() -> dict:
    """Tables of the recording-set run (all prefixed ``RECORDING_PREFIX``; not overwritten by default).

    error_vs_temperature.csv   calibration half, per variant and T (and the plan, T = inf): coverage,
                               median |error| of per-channel 3-D / along-track / centroid AP / ML, PL
                               (and other targets') picking precision; flags T* and the error minima.
    summary_heldout.csv        per test set (test half, frontal, frontal & test half) and variant
                               incl. the plan: errors (median, p90), SD ratios, area accuracy, share of
                               runs whose per-channel error is worse than the plan's by > 100 um.
    summary_usecase_heldout.csv  precision@K and AUC per target, set and variant.
    summary_coverage_testhalf.csv  coverage of the 68 / 95 % intervals on the test half.
    """
    out = {}
    c = pd.read_csv(_out("pass1_coverage.csv"))
    cal = pd.read_csv(_out("temperature_calibration.csv"))
    u1 = pd.read_csv(_out("pass1_usecase_by_T.csv"))
    p1 = pd.read_csv(_out("pass1_plan.csv"))
    qs = ["chan3d_err_um", "along_err_um", "centroid_ap_err_um", "centroid_ml_err_um"]
    t = c.groupby(["variant", "temperature"])[qs].agg(lambda x: x.abs().median()).reset_index()
    tp = p1.groupby(["variant", "temperature"])[qs].agg(lambda x: x.abs().median()).reset_index()
    t = pd.concat([t, tp], ignore_index=True)
    t = t.merge(cal[["variant", "temperature", "cov68", "cov95", "is_T_star"]],
                on=["variant", "temperature"], how="left")
    prec = u1.groupby(["variant", "temperature", "target"])["precision_at_k"].mean().unstack("target")
    prec.columns = [f"precision_{x}" for x in prec.columns]
    nprec = u1[u1.target == "PL"].groupby(["variant", "temperature"])["pid"].nunique().rename(
        "n_insertions_PL")
    t = t.merge(prec.reset_index(), on=["variant", "temperature"], how="left")
    t = t.merge(nprec.reset_index(), on=["variant", "temperature"], how="left")
    for tname in TARGETS:                       # targets with no qualifying insertion -> NaN column
        if f"precision_{tname}" not in t.columns:
            t[f"precision_{tname}"] = np.nan
    t["is_min_chan3d"] = False
    t["is_min_along"] = False
    t["is_max_precision_PL"] = False
    for _, g in t[t.variant != "plan"].groupby("variant"):
        t.loc[g["chan3d_err_um"].idxmin(), "is_min_chan3d"] = True
        t.loc[g["along_err_um"].idxmin(), "is_min_along"] = True
        if g["precision_PL"].notna().any():
            t.loc[g["precision_PL"].idxmax(), "is_max_precision_PL"] = True
    t = t.sort_values(["variant", "temperature"])
    t.to_csv(_out_new("error_vs_temperature.csv"), index=False)
    out["error_vs_temperature"] = t
    # ---- held-out tables -------------------------------------------------------------------
    rows = pd.read_csv(_out("pass2_rows.csv"))
    use = pd.read_csv(_out("pass2_usecase.csv"))
    cov = pd.read_csv(_out("pass2_coverage.csv"))
    plan = rows[rows.variant == "plan"].set_index(["pid", "draw"])["chan3d_err_um"]
    sets = (("testhalf", rows.half == 1), ("frontal", rows.frontal),
            ("frontal_testhalf", rows.frontal & (rows.half == 1)))
    tab, utab = [], []
    for setname, sel in sets:
        r = rows[sel]
        lt = _loc_table(r)
        lt.insert(0, "set", setname)
        worse = []
        for v in lt.variant:
            g = r[r.variant == v].set_index(["pid", "draw"])["chan3d_err_um"]
            dlt = g - plan.reindex(g.index)
            worse.append(float((dlt > 100).mean()) if v != "plan" else 0.0)
        lt["share_runs_chan3d_worse_than_plan_by_100um"] = worse
        lt["share_truth_support_below_0.8"] = float((r.drop_duplicates("pid")
                                                     ["truth_support_fraction"] < 0.8).mean())
        tab.append(lt)
        pids = set(r.pid)
        u = use[use.pid.isin(pids)]
        ut = u.groupby(["target", "variant"]).agg(n_insertions=("pid", "nunique"), n_runs=("pid", "size"),
                                                  precision_at_k=("precision_at_k", "mean"),
                                                  auc=("auc", "mean")).reset_index()
        ut.insert(0, "set", setname)
        utab.append(ut)
    pd.concat(tab).to_csv(_out_new("summary_heldout.csv"), index=False)
    pd.concat(utab).to_csv(_out_new("summary_usecase_heldout.csv"), index=False)
    ch = cov[cov.half == 1]
    ctab = []
    for v, g in ch.groupby("variant", sort=False):
        d = dict(variant=v, n_runs=len(g), temperature=g.temperature.iloc[0])
        k68 = [x for x in g.columns if x.startswith("in68_")]
        d["cov68_mean"] = float(np.mean([g[k].mean() for k in k68]))
        d["cov95_mean"] = float(np.mean([g[k.replace("in68", "in95")].mean() for k in k68]))
        for k in [x for x in g.columns if x.startswith("in68_") or x.startswith("in95_")]:
            d[k] = g[k].mean()
        ctab.append(d)
    pd.DataFrame(ctab).to_csv(_out_new("summary_coverage_testhalf.csv"), index=False)
    out["heldout"] = pd.concat(tab)
    return out


def summarize():
    """Summary tables; for ``--recording-sets`` see :func:`summarize_recording_sets`."""
    if _RUN["recording"]:
        return summarize_recording_sets()
    if os.path.isfile(os.path.join(_RUN["out"], "pass1_coverage.csv")):
        error_vs_temperature()
    rows = pd.read_csv(os.path.join(_RUN["out"], "pass2_rows.csv"))
    cov = pd.read_csv(os.path.join(_RUN["out"], "pass2_coverage.csv"))
    use = pd.read_csv(os.path.join(_RUN["out"], "pass2_usecase.csv"))
    out = {}
    for setname, sel in (("frontal", rows.frontal), ("all_roi", np.ones(len(rows), bool)),
                         ("all_roi_testhalf", rows.half == 1)):
        r = rows[sel]
        if setname == "all_roi_testhalf":   # errors on insertions never used for T*
            _loc_table(r).to_csv(os.path.join(_RUN["out"], f"summary_localisation_{setname}.csv"), index=False)
            continue
        tab = _loc_table(r)
        tab.to_csv(os.path.join(_RUN["out"], f"summary_localisation_{setname}.csv"), index=False)
        out[setname] = tab
        # coverage on the TEST half only (temperature was calibrated on the other half)
        if setname == "frontal":
            c = cov[(cov.half == 1) & cov.frontal]
        else:
            c = cov[cov.half == 1]
        ctab = []
        for v, g in c.groupby("variant", sort=False):
            t = dict(variant=v, n_runs=len(g), temperature=g.temperature.iloc[0])
            for k in [x for x in g.columns if x.startswith("in68_") or x.startswith("in95_")]:
                t[k] = g[k].mean()
            ctab.append(t)
        pd.DataFrame(ctab).to_csv(os.path.join(_RUN["out"], f"summary_coverage_testhalf_{setname}.csv"), index=False)
        u = use[use.frontal] if setname == "frontal" else use
        ut = u.groupby(["target", "variant"]).agg(n_insertions=("pid", "nunique"), n_runs=("pid", "size"),
                                                  precision_at_k=("precision_at_k", "mean"),
                                                  auc=("auc", "mean")).reset_index()
        ut.to_csv(os.path.join(_RUN["out"], f"summary_usecase_{setname}.csv"), index=False)
    return out


def build_parser() -> argparse.ArgumentParser:
    """Parser of ``probe-loc validate-ibl``."""
    ap = argparse.ArgumentParser(prog="probe-loc validate-ibl", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pass", dest="pass_no", type=int, choices=[1, 2], default=None,
                    help="1: calibrate the temperature on one half, 2: run all insertions")
    ap.add_argument("--pass2-after", action="store_true", help="run pass 2 right after pass 1")
    ap.add_argument("--calibrate", action="store_true",
                    help="derive T* again from an existing pass1_coverage.csv (no sampling)")
    ap.add_argument("--summarize", action="store_true", help="write the summary tables")
    ap.add_argument("--figures", action="store_true", help="figures of the default variants")
    ap.add_argument("--recording-sets", action="store_true",
                    help="feature sets rec3 and rec4 with the likelihood of 'probe-loc localize'; files get the "
                         f"prefix {RECORDING_PREFIX}")
    ap.add_argument("--overwrite", action="store_true", help="with --recording-sets: allow overwriting its files")
    ap.add_argument("--atlas-dir", default=None, metavar="DIR",
                    help="output folder of 'probe-loc build-atlas' (default: its default folder for the region "
                         "frontal_v1, for which this test was designed)")
    ap.add_argument("--out", default=None, metavar="DIR",
                    help="output folder (default: $PROBE_LOC_OUTPUT_DIR/validation_ibl or "
                         "./output/validation_ibl)")
    ap.add_argument("--procs", type=int, default=4, help="processes (default 4)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N insertions (for a quick check)")
    return ap


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = build_parser()
    args = ap.parse_args(argv)
    if not (args.pass_no or args.calibrate or args.summarize or args.figures):
        ap.error("nothing to do; give --pass, --calibrate, --summarize or --figures")
    _RUN["atlas_dir"] = args.atlas_dir or RB.default_out_dir("frontal_v1")
    _RUN["out"] = args.out or os.path.join(config.output_root(), "validation_ibl")
    if args.recording_sets:
        _RUN.update(prefix=RECORDING_PREFIX, recording=True, overwrite=args.overwrite)
    try:
        os.makedirs(_RUN["out"], exist_ok=True)
        if args.calibrate:
            calibrate(pd.read_csv(_out("pass1_coverage.csv")))
        if args.pass_no == 1:
            pass1(args.procs, args.limit)
        if args.pass_no == 2 or (args.pass_no == 1 and args.pass2_after):
            pass2(args.procs, args.limit)
        if args.summarize:
            summarize()
        if args.figures and not args.recording_sets:
            from . import figures as FIG
            from .grid import AreaVolume
            names = AreaVolume.load(os.path.join(_RUN["atlas_dir"], RB.AREAVOL_NPZ)).names
            FIG.make_validation_figures(_RUN["out"], names)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
