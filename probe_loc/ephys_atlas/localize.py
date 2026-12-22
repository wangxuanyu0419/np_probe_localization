# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Bayesian localisation of a rigid probe (one or more parallel shanks) in the reference atlas.

A Gaussian prior around the surgical plan and the atlas likelihood (:mod:`probe_loc.ephys_atlas.likelihood`)
give a posterior over placements, computed by adaptive importance sampling. From the posterior draws
follow the most probable placement, mean, SD and intervals, and for every electrode site a probability per
brain area.

Placement parameters (``PARAM_NAMES``)
    ap_um, ml_um   Position of the probe centre relative to bregma (AP: anterior positive; ML: distance
                   to the side given by ``hemisphere_sign``), taken at the top of the CCF volume (dv = 0) and
                   lowered along the insertion axis. Bregma to CCF: ``atlas.bregma_to_ccf_voxel``.
    yaw_deg, pitch_deg, roll_deg   Orientation, see :mod:`probe_loc.trajectory`.
    tip_depth_um   Height of the brain surface above the LOWEST ELECTRODE, along the insertion axis, at
                   the reference surface point (below). A site at height ``ypos_um`` lies
                   depth_scale * (tip_depth_um - ypos_um) beyond the reference point. The physical tip is
                   217 um deeper than the lowest electrode on NP2014.
    depth_scale    Scales probe distances to atlas distances (brain size, compression); 1 = no scaling.

Shank offsets are measured along the shank-spacing axis from the probe centre: [-375, -125, 125, 375] um
for NP2014, [0] for a single shank. The brain surface is the first in-brain voxel along each shank line.

Depth reference (``DEPTH_REFERENCES``)
    "first_contact"  Default. The shanks form a rigid comb with all tips in one plane, and tip_depth_um is
                     counted from the shank that meets the brain FIRST. This assumes that the depth
                     was set to zero when the first shank touched the brain. Check that this holds for
                     your surgeries.
    "centre"         Rigid comb, counted from the surface point of the probe's centre line.
    "per_shank"      Every shank is counted from its OWN surface point. The tips are then not in one plane
                     where the brain surface is curved; for comparison only.
    With the first two, the surface height above the lowest electrode differs between shanks: on shank s
    it is tip_depth_um + (u_ref - u_s) / depth_scale, where u is the distance from the top of the volume to
    the surface along the axis (``site_positions(..., return_surface=True)``). For one shank at offset 0
    the three modes give identical results.

Why importance sampling and not a grid: with 6 to 7 free parameters a useful grid needs over 10^6 points,
while the likelihood of a few thousand candidates is fast to compute. The sampler draws from the prior,
then in two or more stages from a Gaussian fitted to the weighted draws. All draws are combined with the
deterministic-mixture proposal density, so the posterior is available at any temperature above the
annealing floor by re-weighting, which the temperature calibration needs.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from . import reference as ref_mod
from .likelihood import NuisancePrior, loglik

PARAM_NAMES = ("ap_um", "ml_um", "yaw_deg", "pitch_deg", "roll_deg", "tip_depth_um", "depth_scale")

#: Default prior SDs around the surgical plan. They describe how far a real placement can be from the
#: plan and are a choice, not a measurement: adapt them to your surgeries.
DEFAULT_PRIOR_SD = dict(ap_um=300.0, ml_um=200.0, yaw_deg=10.0, pitch_deg=3.0, roll_deg=3.0,
                        tip_depth_um=300.0, depth_scale=0.07)
#: Depth reference of a multi-shank placement (module docstring).
DEPTH_REFERENCES = ("first_contact", "centre", "per_shank")
DEFAULT_DEPTH_REFERENCE = "first_contact"
#: Minimum share of a candidate's in-brain bins that must lie inside the atlas grid box
#: (``support_fraction``). Outside the box the atlas has no data and returns only
#: area or global means, so a likelihood there says little about the placement.
DEFAULT_SUPPORT_MIN_FRACTION = 0.8


# =============================================================================================
# Probe layout and plan helpers
# =============================================================================================
@dataclasses.dataclass
class ProbeLayout:
    """Shank offsets (um) along the shank-spacing axis from the array centre."""
    shank_offsets_um: np.ndarray

    @classmethod
    def np2014(cls):
        """NP2014 four-shank layout: offsets [-375, -125, 125, 375] um."""
        from probe_loc import trajectory
        return cls(np.asarray(trajectory.SHANK_CENTER_OFFSETS_UM, dtype=np.float64))

    @classmethod
    def single_shank(cls):
        """One shank at offset 0 (IBL NP1.0 probes)."""
        return cls(np.zeros(1))


def placements_from_table(df: pd.DataFrame) -> np.ndarray:
    """(M, 7) parameter array from a table with columns named as PARAM_NAMES (missing depth_scale -> 1,
    any other missing parameter -> 0)."""
    cols = []
    for p in PARAM_NAMES:
        if p in df.columns:
            cols.append(df[p].to_numpy(np.float64))
        else:
            cols.append(np.full(len(df), 1.0 if p == "depth_scale" else 0.0))
    return np.stack(cols, axis=1)


# =============================================================================================
# Forward model: placement -> site positions (CCF um, unfolded)
# =============================================================================================

def entry_top_ccf_um(ap_um, ml_um, hemisphere_sign=1.0, convention="package"):
    """Array-centre start point at the top of the CCF volume (dv = 0), CCF um.

    convention 'package': ml_ccf = 5739 - hemisphere_sign * ml_um (``atlas.bregma_to_ccf_voxel``);
    'ibl': ml_ccf = 5739 + x with x = hemisphere_sign * ml_um, as in the IBL tables. AP is identical.
    """
    ap_um = np.asarray(ap_um, dtype=np.float64)
    ml_um = np.asarray(ml_um, dtype=np.float64)
    if convention == "package":
        ap_c, _, ml_c = ref_mod.package_bregma_to_ccf_um(ap_um, ml_um, 0.0, hemisphere_sign)
    elif convention == "ibl":
        b = ref_mod.IBL_BREGMA_CCF_UM
        ap_c, ml_c = b["ap"] - ap_um, b["ml"] + hemisphere_sign * ml_um
    else:
        raise ValueError(convention)
    return np.stack([np.broadcast_to(ap_c, ap_um.shape), np.zeros(ap_um.shape),
                     np.broadcast_to(ml_c, ap_um.shape)], axis=-1)


def site_positions(theta: np.ndarray, shank_id: np.ndarray, depth_um: np.ndarray,
                   layout: ProbeLayout, areavol, hemisphere_sign=1.0, convention="package",
                   surface_step_um=20.0, depth_reference: str = DEFAULT_DEPTH_REFERENCE,
                   return_surface: bool = False):
    """Positions of probe sites for M placements.

    Parameters
    ----------
    theta : (M, 7) parameters in PARAM_NAMES order.
    shank_id : (n,) int index into layout.shank_offsets_um. depth_um : (n,) height of the site
        above the lowest electrode (ypos_um).
    depth_reference : one of DEPTH_REFERENCES (module docstring).
    return_surface : also return a dict of per-shank surface quantities (see Returns).

    Returns
    -------
    pos : (M, n, 3) CCF um (unfolded);
    depth_below_own_surface_um : (M, n) distance along the insertion axis below the surface entry of
        the site's OWN shank (> 0 = in the brain; this is what the likelihood uses as "in-brain").
        In "per_shank" mode this equals depth_scale * (tip_depth_um - ypos_um);
    surface_found : (M, S) bool;
    surface (only if return_surface) : dict with
        u_shank_um (M, S) distance from the top (dv = 0) to each shank's surface entry along the axis,
        u_ref_um (M,) the same for the reference point,
        surface_height_um (M, S) height of the brain surface above the lowest electrode per shank
            (= tip_depth_um + (u_ref - u_s) / depth_scale; equal to tip_depth_um on every shank in
            "per_shank" mode),
        surface_ccf_um (M, S, 3) the surface entry points.
    """
    from probe_loc import trajectory
    if depth_reference not in DEPTH_REFERENCES:
        raise ValueError(f"depth_reference must be one of {DEPTH_REFERENCES}, not {depth_reference!r}")
    theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    M = theta.shape[0]
    ins_dir, shank_axis = trajectory.compute_rigid_axes(theta[:, 2], theta[:, 3], theta[:, 4])
    top = entry_top_ccf_um(theta[:, 0], theta[:, 1], hemisphere_sign, convention)     # (M, 3)
    offs = np.asarray(layout.shank_offsets_um, dtype=np.float64)
    S = len(offs)
    origins = top[:, None, :] + offs[None, :, None] * shank_axis[:, None, :]          # (M, S, 3)
    dirs = np.repeat(ins_dir[:, None, :], S, axis=1)
    surf, found = areavol.surface_along_lines(origins.reshape(-1, 3), dirs.reshape(-1, 3),
                                              step_um=surface_step_um)
    surf = surf.reshape(M, S, 3)
    found = found.reshape(M, S)
    # a shank that never meets the brain (should not happen in the ROI): anchor it at the top so
    # its sites stay finite; they then lie above the brain and get the outside distribution
    surf = np.where(found[..., None], surf, origins)
    shank_id = np.asarray(shank_id, dtype=np.int64)
    depth_um = np.asarray(depth_um, dtype=np.float64)
    dfs = theta[:, 6:7] * (theta[:, 5:6] - depth_um[None, :])                           # (M, n)
    # u_s: distance along the axis from the shank's top point to its surface entry. The shank axis
    # is perpendicular to the insertion axis (both rotated rigidly from orthogonal unit vectors in
    # trajectory.compute_rigid_axes), so the top points of all shanks share u = 0 and u is one
    # common coordinate along the probe for every shank.
    u_s = np.einsum("msk,mk->ms", surf - origins, ins_dir)                              # (M, S)
    if depth_reference == "per_shank":
        u_ref = None
        pos = surf[:, shank_id, :] + dfs[..., None] * ins_dir[:, None, :]
        below = dfs
    else:
        if depth_reference == "first_contact":
            # the shank that meets the brain first = smallest u among shanks that meet it at all
            u_ref = np.where(found, u_s, np.inf).min(axis=1)
            u_ref = np.where(np.isfinite(u_ref), u_ref, 0.0)
        else:  # "centre": the probe's centre line (offset 0 along the shank axis)
            sc, fc = areavol.surface_along_lines(top, ins_dir, step_um=surface_step_um)
            sc = np.where(fc[:, None], sc, top)
            # same einsum signature as u_s, so a single shank at offset 0 gives the same bits
            u_ref = np.einsum("msk,mk->ms", sc[:, None, :] - top[:, None, :], ins_dir)[:, 0]
        # a site at ypos lies (u_ref + dfs) below the top on its own shank, i.e.
        # (u_ref - u_s + dfs) below its own shank's surface entry. For a single shank at offset 0
        # u_ref - u_s == 0.0 exactly, so pos / below are bit-identical to "per_shank".
        shift = u_ref[:, None] - u_s                                                    # (M, S)
        below = dfs + shift[:, shank_id]
        pos = surf[:, shank_id, :] + below[..., None] * ins_dir[:, None, :]
    if not return_surface:
        return pos, below, found
    if u_ref is None:      # per_shank: every shank is its own reference
        height = np.repeat(theta[:, 5:6], S, axis=1)
        ur = np.full(M, np.nan)
    else:
        height = theta[:, 5:6] + (u_ref[:, None] - u_s) / theta[:, 6:7]
        ur = u_ref
    return pos, below, found, dict(u_shank_um=u_s, u_ref_um=ur, surface_height_um=height,
                                   surface_ccf_um=surf)


def support_fraction(inside: np.ndarray, inbrain: np.ndarray, scored: np.ndarray | None = None):
    """Share of a candidate's in-brain bins that lie inside the atlas grid box.

    Parameters
    ----------
    inside : (M, B) bool, bin position inside the grid box (``EphysAtlas.predict`` third output).
    inbrain : (M, B) bool, bin below its own shank's surface entry.
    scored : optional (B,) bool, bins that enter the likelihood (others are ignored here too).

    Returns
    -------
    (M,) float in [0, 1]; 1.0 for a candidate with no in-brain bin (nothing to support).
    """
    inb = np.asarray(inbrain, bool)
    if scored is not None:
        inb = inb & np.asarray(scored, bool)[None, :]
    n = inb.sum(1)
    k = (inb & np.asarray(inside, bool)).sum(1)
    return np.where(n > 0, k / np.maximum(n, 1), 1.0)


# =============================================================================================
# Prior
# =============================================================================================
@dataclasses.dataclass
class GaussianPrior:
    """Independent Gaussian prior; parameters with sd == 0 are held fixed at the mean."""
    mean: np.ndarray
    sd: np.ndarray

    @classmethod
    def around(cls, plan: dict, prior_sd: dict | None = None, fixed=()):
        """Prior centred on ``plan`` with DEFAULT_PRIOR_SD (overridden by ``prior_sd``; ``fixed`` -> SD 0)."""
        sd = dict(DEFAULT_PRIOR_SD)
        sd.update(prior_sd or {})
        for f in fixed:
            sd[f] = 0.0
        return cls(np.array([plan[p] for p in PARAM_NAMES], np.float64),
                   np.array([sd[p] for p in PARAM_NAMES], np.float64))

    @property
    def free(self):
        """(7,) bool: parameters with a positive prior SD."""
        return self.sd > 0

    def sample(self, n, rng):
        """(n, 7) independent draws (fixed parameters stay at the mean)."""
        z = rng.standard_normal((n, len(self.mean)))
        return self.mean + z * self.sd

    def logpdf(self, theta):
        """(M,) log density over the free parameters."""
        f = self.free
        z = (theta[:, f] - self.mean[f]) / self.sd[f]
        return -0.5 * (z ** 2).sum(1) - np.log(self.sd[f]).sum() - 0.5 * f.sum() * np.log(2 * np.pi)


def _mvn_logpdf(x, mean, cov):
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (x - mean).T)
    return -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * len(mean) * np.log(2 * np.pi)


# =============================================================================================
# Posterior container
# =============================================================================================
@dataclasses.dataclass
class Posterior:
    """All draws of the adaptive importance sampler and what is needed to re-weight them."""
    theta: np.ndarray        # (N, 7)
    ll: np.ndarray           # (N,) untempered log-likelihood
    log_prior: np.ndarray    # (N,)
    log_q: np.ndarray        # (N,) deterministic-mixture proposal log density
    prior: GaussianPrior
    stage_temperatures: list

    def log_weights(self, temperature: float) -> np.ndarray:
        """(N,) unnormalised log importance weights of prior x lik^(1/T), max = 0."""
        lw = self.log_prior + self.ll / temperature - self.log_q
        return lw - lw.max()

    def weights(self, temperature: float) -> np.ndarray:
        """(N,) normalised importance weights at temperature T."""
        w = np.exp(self.log_weights(temperature))
        return w / w.sum()

    def ess(self, temperature: float) -> float:
        """Kish effective sample size of the weights at temperature T."""
        w = self.weights(temperature)
        return float(1.0 / (w ** 2).sum())

    def n_rejected(self) -> int:
        """Number of draws with log-likelihood -inf (rejected, e.g. outside the atlas support)."""
        return int(np.sum(~np.isfinite(self.ll)))

    def mean(self, temperature):
        """(7,) weighted posterior mean."""
        return self.weights(temperature) @ self.theta

    def sd(self, temperature):
        """(7,) weighted posterior SD."""
        w = self.weights(temperature)
        m = w @ self.theta
        return np.sqrt(np.maximum(w @ (self.theta - m) ** 2, 0))

    def map(self, temperature):
        """Draw with the highest tempered posterior density (prior x likelihood^(1/T))."""
        return self.theta[np.argmax(self.log_prior + self.ll / temperature)]

    def quantiles(self, temperature, qs):
        """Weighted quantiles per parameter, (len(qs), 7)."""
        w = self.weights(temperature)
        out = np.empty((len(qs), self.theta.shape[1]))
        for j in range(self.theta.shape[1]):
            o = np.argsort(self.theta[:, j])
            cw = np.cumsum(w[o])
            out[:, j] = np.interp(qs, cw - 0.5 * w[o], self.theta[o, j])
        return out

    def resample(self, temperature, n, rng):
        """Systematic resampling: (n, 7) equally weighted draws."""
        w = self.weights(temperature)
        u = (rng.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(np.cumsum(w), u), len(w) - 1)
        return self.theta[idx]


def _temperature_for_ess(ll, base, target_ess, t_floor, t_max=1e6):
    """Smallest T >= t_floor whose weights exp(base + ll/T) have ESS >= target (bisection in log T)."""
    def ess(T):
        lw = base + ll / T
        w = np.exp(lw - lw.max())
        w /= w.sum()
        return 1.0 / (w ** 2).sum()
    if ess(t_floor) >= target_ess:
        return t_floor
    lo, hi = np.log(t_floor), np.log(t_max)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if ess(np.exp(mid)) >= target_ess:
            hi = mid
        else:
            lo = mid
    return float(np.exp(hi))


def sample_posterior(loglik_fn, prior: GaussianPrior, n_per_stage=(2000, 2000, 2000),
                     temperature_floor: float = 1.0, ess_target: float = 300.0,
                     inflate: float = 1.5, seed: int = 0, max_stages: int = 15) -> Posterior:
    """Adaptive importance sampling with tempered annealing.

    Stage 1 draws from the prior. Each later stage fits a Gaussian to the weighted draws at the
    smallest temperature T_k >= ``temperature_floor`` whose ESS is still >= ``ess_target``, inflates
    its SDs by ``inflate`` and draws from it. ``n_per_stage`` gives the minimum stages; further
    stages of ``n_per_stage[-1]`` draws are added until T_k has reached the floor (or
    ``max_stages``). All draws are weighted with the deterministic-mixture proposal density, so the
    result is a valid importance sample of prior x lik^(1/T) for any T (well resolved for
    T >= the last stage temperature, check ``Posterior.ess``).
    """
    rng = np.random.default_rng(seed)
    f = prior.free
    th = prior.sample(n_per_stage[0], rng)
    lls = [loglik_fn(th)]
    thetas = [th]
    comps = [("prior", None, None, n_per_stage[0])]
    temps = []
    sizes = list(n_per_stage[1:])
    while sizes or (temps and temps[-1] > temperature_floor * 1.0001 and len(comps) < max_stages):
        n = sizes.pop(0) if sizes else n_per_stage[-1]
        T = np.concatenate(thetas)
        ll = np.concatenate(lls)
        lp = prior.logpdf(T)
        lq = _mixture_logq(T, prior, comps)
        Tk = _temperature_for_ess(ll, lp - lq, ess_target, temperature_floor)
        temps.append(Tk)
        lw = lp - lq + ll / Tk
        w = np.exp(lw - lw.max())
        w /= w.sum()
        mu = w @ T[:, f]
        d = T[:, f] - mu
        cov = (w[:, None] * d).T @ d
        cov = cov * inflate ** 2 + np.diag((0.02 * prior.sd[f]) ** 2)
        z = rng.multivariate_normal(mu, cov, size=n)
        th = np.tile(prior.mean, (n, 1))
        th[:, f] = z
        thetas.append(th)
        lls.append(loglik_fn(th))
        comps.append(("gauss", mu, cov, n))
    T = np.concatenate(thetas)
    ll = np.concatenate(lls)
    return Posterior(theta=T, ll=ll, log_prior=prior.logpdf(T), log_q=_mixture_logq(T, prior, comps),
                     prior=prior, stage_temperatures=temps)


def _mixture_logq(theta, prior, comps):
    f = prior.free
    ntot = sum(c[3] for c in comps)
    parts = []
    for kind, mu, cov, n in comps:
        lq = prior.logpdf(theta) if kind == "prior" else _mvn_logpdf(theta[:, f], mu, cov)
        parts.append(np.log(n / ntot) + lq)
    P = np.vstack(parts)
    m = P.max(0)
    return m + np.log(np.exp(P - m).sum(0))


# =============================================================================================
# Likelihood of placements for one probe
# =============================================================================================
@dataclasses.dataclass
class Observation:
    """Binned observation of one probe (see likelihood.bin_along_shank)."""
    values: np.ndarray       # (B, F) in atlas feature units, columns = features
    shank_id: np.ndarray     # (B,) index into the layout
    depth_um: np.ndarray     # (B,) bin centre, height above the lowest electrode
    features: list


def make_loglik_fn(obs: Observation, atlas, areavol, layout: ProbeLayout, nuisance="offset",
                   hemisphere_sign=1.0, convention="package", nu=4.0,
                   nuisance_prior: NuisancePrior | None = None, chunk=1000,
                   depth_reference: str = DEFAULT_DEPTH_REFERENCE):
    """Closure theta (M, 7) -> untempered log-likelihood (M,), chunked over candidates.

    The simple likelihood (``likelihood.loglik``): no measurement noise, outside-brain distribution of the
    atlas, nuisance fitted on all bins. The localisation of a recording uses
    ``observation.make_recording_loglik_fn``.
    """
    fi = atlas.feature_index(obs.features)
    gsd = atlas.global_sd[fi]
    y = obs.values

    def fn(theta):
        out = np.empty(len(theta))
        for s in range(0, len(theta), chunk):
            th = theta[s:s + chunk]
            pos, _, _ = site_positions(th, obs.shank_id, obs.depth_um, layout, areavol,
                                       hemisphere_sign, convention, depth_reference=depth_reference)
            mu, sd, _ = atlas.predict(pos, fi)            # (F, m, B)
            mu = np.moveaxis(mu, 0, -1)
            sd = np.moveaxis(sd, 0, -1)
            out[s:s + chunk] = loglik(y, mu, sd, nuisance, gsd, nu, nuisance_prior)
        return out
    return fn


# =============================================================================================
# Area probabilities
# =============================================================================================

def area_probabilities(theta_draws: np.ndarray, shank_id, depth_um, layout, areavol,
                       hemisphere_sign=1.0, convention="package", weights=None,
                       depth_reference: str = DEFAULT_DEPTH_REFERENCE) -> np.ndarray:
    """Per-site probability of each Allen parent area (codes of ``areavol.names``).

    Parameters
    ----------
    theta_draws : (K, 7) placement draws (equally weighted unless ``weights``).
    shank_id, depth_um : (n,) site layout. depth_reference : see ``site_positions``.

    Returns
    -------
    P : (n, A) probabilities, A = len(areavol.names); column 0 = void (outside the brain).
    """
    K = len(theta_draws)
    w = np.full(K, 1.0 / K) if weights is None else np.asarray(weights) / np.sum(weights)
    pos, _, _ = site_positions(theta_draws, shank_id, depth_um, layout, areavol,
                               hemisphere_sign, convention, depth_reference=depth_reference)
    codes = areavol.lookup(pos)                          # (K, n)
    A = len(areavol.names)
    n = codes.shape[1]
    P = np.zeros((n, A))
    for k in range(K):
        np.add.at(P, (np.arange(n), codes[k]), w[k])
    return P


def summarize(post: Posterior, temperature: float) -> dict:
    """MAP, posterior mean/SD, 68 % and 95 % central intervals, ESS (dict of name -> value)."""
    q = post.quantiles(temperature, [0.025, 0.16, 0.5, 0.84, 0.975])
    out = dict(temperature=temperature, ess=post.ess(temperature),
               stage_temperatures=list(post.stage_temperatures))
    m, s, mp = post.mean(temperature), post.sd(temperature), post.map(temperature)
    for j, p in enumerate(PARAM_NAMES):
        out[p] = dict(map=float(mp[j]), mean=float(m[j]), sd=float(s[j]), prior_sd=float(post.prior.sd[j]),
                      q025=float(q[0, j]), q16=float(q[1, j]), median=float(q[2, j]),
                      q84=float(q[3, j]), q975=float(q[4, j]))
    return out


def localize(obs: Observation, atlas, areavol, plan: dict, layout: ProbeLayout | None = None,
             prior_sd: dict | None = None, fixed=(), nuisance="offset", temperature=1.0,
             hemisphere_sign=None, convention="package", site_shank_id=None, site_depth_um=None,
             n_per_stage=(2000, 2000, 2000), n_area_draws=300, seed=0,
             depth_reference: str = DEFAULT_DEPTH_REFERENCE) -> dict:
    """Localise one probe with the simple likelihood (:func:`make_loglik_fn`).

    Parameters
    ----------
    obs : Observation (binned features, atlas units).
    plan : dict with PARAM_NAMES (and optionally hemisphere_sign).
    layout : ProbeLayout (default NP2014 4-shank).
    prior_sd : overrides of DEFAULT_PRIOR_SD. fixed : parameter names held at the plan.
    nuisance : 'none' | 'offset' | 'offset_gain'. temperature : divides the summed log-likelihood.
    site_shank_id, site_depth_um : sites for the area probabilities (default: the bin centres).
    depth_reference : see ``site_positions`` (no effect for a single shank).

    Returns
    -------
    dict: posterior (Posterior), summary (dict), area_prob (n_sites, A), area_names (list),
    map_theta, mean_theta (7,).
    """
    layout = layout or ProbeLayout.np2014()
    hs = float(plan.get("hemisphere_sign", 1.0) if hemisphere_sign is None else hemisphere_sign)
    prior = GaussianPrior.around(plan, prior_sd, fixed)
    fn = make_loglik_fn(obs, atlas, areavol, layout, nuisance, hs, convention,
                        depth_reference=depth_reference)
    post = sample_posterior(fn, prior, n_per_stage, temperature_floor=temperature, seed=seed)
    rng = np.random.default_rng(seed + 1)
    draws = post.resample(temperature, n_area_draws, rng)
    sid = obs.shank_id if site_shank_id is None else site_shank_id
    sdp = obs.depth_um if site_depth_um is None else site_depth_um
    P = area_probabilities(draws, sid, sdp, layout, areavol, hs, convention,
                           depth_reference=depth_reference)
    return dict(posterior=post, summary=summarize(post, temperature), area_prob=P,
                area_names=list(areavol.names), map_theta=post.map(temperature),
                mean_theta=post.mean(temperature))
