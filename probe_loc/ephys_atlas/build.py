# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Build, evaluate, save and load the gridded electrophysiological reference atlas.

The atlas is computed from the IBL reference channels (:mod:`probe_loc.ephys_atlas.reference`) on a regular
grid (:mod:`probe_loc.ephys_atlas.grid`) and evaluated by leave-one-insertion-out (LOIO).

Estimator (per voxel v, per feature f)
    1. Gaussian kernel weights of every in-brain reference channel c:
       w_cv = exp(-|x_c - v|^2 / 2h^2) * (lambda if parent_area(c) != Allen area(v) else 1),
       truncated at 3h. ``h`` = bandwidth, ``lambda`` = cross-area weight.
    2. Per-insertion normalisation (no insertion can dominate): each insertion i gives one local mean
       m_i(v) = sum_c w y / sum_c w and one saturating weight u_i(v) = 1 - exp(-S_i(v) / s0), where
       S_i = sum_c w and s0 is the kernel mass of an NP1-density track (0.1 channel/um) passing at a
       distance h (so u ~ 0.81 for a track through v, 0.63 at distance h, 0.2 at 2h, 0.02 at 3h).
    3. Pooled over insertions: U = sum u (= the effective number of insertions, stored as n_eff),
       weighted mean, and the weighted between-insertion variance with df = U - sum u^2 / U.
    4. Shrinkage towards the hierarchical prior of the voxel's Allen parent area (area -> major
       division -> global, each level shrunk with kappa_h = 3 insertions):
       mean = (U m + kappa mu_area) / (U + kappa);  var = (df var_loc + kappa var_area) / (df + kappa)
       where var_area is the insertion-balanced TOTAL variance of the area's channels (within-area
       spatial spread + between-insertion spread). A voxel with no support therefore gets the area
       distribution, which is wide, and never an extrapolated sharp one.
    5. Predictive SD = sqrt(var * (1 + 1 / (U + kappa)) + floor^2), floor = 0.15 x global SD.
    6. Voxels whose Allen label is void (above the brain): one global "outside" distribution from
       histology-void reference channels (insertion-balanced mean and total SD).

Everything in steps 1-3 is a sum over insertions, so LOIO is exact by subtracting the held-out
insertion's own block of kernel sums (:meth:`BuildState.loio_atlas`), without rebuilding.

Inputs
    :class:`~probe_loc.ephys_atlas.reference.ReferenceSet`, :class:`~probe_loc.ephys_atlas.grid.Grid`,
    :class:`~probe_loc.ephys_atlas.grid.AreaVolume`, :class:`BuildParams`.

Outputs
    :class:`EphysAtlas` (in memory) and, via :meth:`EphysAtlas.save`, one compressed ``.npz`` + one
    ``.json`` metadata file.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os

import numpy as np
import pandas as pd

from . import reference as ref_mod
from .grid import AreaVolume, Grid

#: Channel linear density of a Neuropixels 1.0 probe along the track (384 channels / 3840 um), used only to
#: put the saturation constant s0 on a physical scale.
REF_CHANNEL_DENSITY_PER_UM = 0.1
#: Hierarchical shrinkage strength (insertions) for area -> division -> global.
HIER_KAPPA = 3.0


@dataclasses.dataclass
class BuildParams:
    """Builder hyper-parameters (the defaults were selected by LOIO)."""
    bandwidth_um: float = 150.0
    cross_area_weight: float = 0.3
    shrink_kappa: float = 2.0
    sd_floor_frac: float = 0.15
    cutoff_sigma: float = 3.0
    hier_kappa: float = HIER_KAPPA
    selection_margin_um: float = 1000.0

    @property
    def s0(self) -> float:
        """Saturation constant of the insertion weight (module docstring, step 2)."""
        return REF_CHANNEL_DENSITY_PER_UM * np.sqrt(2 * np.pi) * self.bandwidth_um * np.exp(-0.5)


# =============================================================================================
# The atlas object
# =============================================================================================
@dataclasses.dataclass
class EphysAtlas:
    """Gridded ephys atlas: per voxel and feature a mean, a predictive SD and n_eff.

    Arrays are (F, n_vox) in the grid's C order. ``predict`` folds the hemispheres and interpolates
    trilinearly; points outside the grid get the global in-brain distribution (uninformative) or,
    above the grid, the outside distribution.
    """
    grid: Grid
    features: list
    mean: np.ndarray
    sd: np.ndarray
    n_eff: np.ndarray
    vox_area: np.ndarray
    is_outside: np.ndarray
    area_names: list
    global_mean: np.ndarray
    global_sd: np.ndarray
    outside_mean: np.ndarray
    outside_sd: np.ndarray
    meta: dict = dataclasses.field(default_factory=dict)

    def feature_index(self, names=None) -> np.ndarray:
        """Indices of the requested features (all if None); raises on unknown names."""
        if names is None:
            return np.arange(len(self.features))
        pos = {f: i for i, f in enumerate(self.features)}
        missing = [n for n in names if n not in pos]
        if missing:
            raise KeyError(f"features not in atlas: {missing}")
        return np.array([pos[n] for n in names], dtype=np.int64)

    def predict(self, points_um: np.ndarray, features=None, fold: bool = True):
        """Expected value and predictive SD at points.

        Parameters
        ----------
        points_um : (..., 3) CCF um (ap, dv, ml); folded here unless ``fold=False``.
        features : list of names or index array or None (all).

        Returns
        -------
        mean, sd : (F', ...) arrays (float32); inside : (...) bool (inside the grid box).
        """
        fi = features if isinstance(features, np.ndarray) else self.feature_index(features)
        p = np.asarray(points_um, dtype=np.float64)
        shape = p.shape[:-1]
        p = p.reshape(-1, 3).copy()
        if fold:
            p[:, 2] = ref_mod.fold_ml_ccf_um(p[:, 2])
        idx, w, inside = self.grid.trilinear(p)
        m = np.einsum("fpk,pk->fp", self.mean[fi][:, idx], w)
        # interpolate variances (not SDs) so a blend of a sharp and a wide voxel stays wide
        v = np.einsum("fpk,pk->fp", (self.sd[fi].astype(np.float32) ** 2)[:, idx], w)
        s = np.sqrt(v)
        if not inside.all():
            above = p[:, 1] < self.grid.origin_um[1]
            out_in = ~inside & ~above
            out_ab = ~inside & above
            m[:, out_in] = self.global_mean[fi][:, None]
            s[:, out_in] = self.global_sd[fi][:, None]
            m[:, out_ab] = self.outside_mean[fi][:, None]
            s[:, out_ab] = self.outside_sd[fi][:, None]
        return (m.reshape((len(fi),) + shape).astype(np.float32),
                s.reshape((len(fi),) + shape).astype(np.float32), inside.reshape(shape))

    def volume(self, name: str, what: str = "mean") -> np.ndarray:
        """One feature as a 3-D (ap, dv, ml) array; what in {'mean', 'sd', 'n_eff'}."""
        arr = {"mean": self.mean, "sd": self.sd, "n_eff": self.n_eff}[what]
        return np.asarray(arr[self.feature_index([name])[0]], np.float32).reshape(self.grid.shape)

    # -- persistence --------------------------------------------------------------------------
    def save(self, npz_path: str, json_path: str | None = None) -> dict:
        """Write the atlas (compressed npz: mean/sd float32, n_eff float16) and JSON metadata."""
        os.makedirs(os.path.dirname(npz_path) or ".", exist_ok=True)
        np.savez_compressed(
            npz_path, mean=self.mean.astype(np.float32), sd=self.sd.astype(np.float32),
            n_eff=self.n_eff.astype(np.float16), vox_area=self.vox_area.astype(np.int16),
            is_outside=self.is_outside, global_mean=self.global_mean, global_sd=self.global_sd,
            outside_mean=self.outside_mean, outside_sd=self.outside_sd)
        meta = dict(self.meta)
        meta.update(features=list(self.features), area_names=list(self.area_names),
                    grid=self.grid.to_dict(), npz_file=os.path.basename(npz_path),
                    npz_sha256=_sha256(npz_path),
                    npz_bytes=os.path.getsize(npz_path))
        json_path = json_path or os.path.splitext(npz_path)[0] + ".json"
        with open(json_path, "w") as f:
            json.dump(meta, f, indent=1, default=_json_default)
        return meta


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_atlas(npz_path: str, json_path: str | None = None) -> EphysAtlas:
    """Load an atlas written by :meth:`EphysAtlas.save` (no pickle)."""
    json_path = json_path or os.path.splitext(npz_path)[0] + ".json"
    with open(json_path) as f:
        meta = json.load(f)
    z = np.load(npz_path, allow_pickle=False)
    return EphysAtlas(grid=Grid.from_dict(meta["grid"]), features=list(meta["features"]),
                      mean=z["mean"], sd=z["sd"], n_eff=z["n_eff"], vox_area=z["vox_area"],
                      is_outside=z["is_outside"], area_names=list(meta["area_names"]),
                      global_mean=z["global_mean"], global_sd=z["global_sd"],
                      outside_mean=z["outside_mean"], outside_sd=z["outside_sd"], meta=meta)


# =============================================================================================
# Reference arrays restricted to the grid region
# =============================================================================================
@dataclasses.dataclass
class RefArrays:
    """Numeric arrays of the reference channels used by the builder."""
    pos: np.ndarray            # (n, 3) folded CCF um
    y: np.ndarray              # (n, F) float64, NaN = missing
    valid: np.ndarray          # (n, F) bool
    area_code: np.ndarray      # (n,) code in the AreaVolume name list, -1 if not in it
    div_code: np.ndarray       # (n,) index into div_names
    ins: np.ndarray            # (n,) insertion index into pids
    pids: list
    features: list
    div_names: list
    void_y: np.ndarray         # (n_void, F) features of histology-void channels in the region
    void_ins: np.ndarray       # (n_void,) insertion index (own numbering into void_pids)
    void_pids: list


def prepare_ref_arrays(ref: ref_mod.ReferenceSet, grid: Grid, areavol: AreaVolume,
                       margin_um: float = 1000.0, features=None) -> RefArrays:
    """Select reference channels within the grid box + margin; split in-brain / histology-void."""
    ch = ref.channels
    feats = list(ref.features.columns) if features is None else list(features)
    ax = grid.axes_um()
    P = ch[["ap_ccf_um", "dv_ccf_um", "ml_ccf_um"]].to_numpy(np.float64)
    lo = np.array([ax[0][0], ax[1][0], ax[2][0]]) - margin_um
    hi = np.array([ax[0][-1], ax[1][-1], ax[2][-1]]) + margin_um
    inbox = np.all((P >= lo) & (P <= hi), axis=1)
    void = (ch["parent_area"].values == ref_mod.VOID_AREA)
    brain = inbox & ~void
    Y = ref.features[feats].to_numpy(np.float64)
    pid_all = ch.index.get_level_values(0).to_numpy()
    pids = sorted(set(pid_all[brain]))
    pidx = {p: i for i, p in enumerate(pids)}
    area_code = np.array([areavol.code(a) for a in ch["parent_area"].values[brain]], np.int64)
    div_names = sorted(set(ch["major_division"].values[brain]))
    dmap = {d: i for i, d in enumerate(div_names)}
    vsel = inbox & void
    vpids = sorted(set(pid_all[vsel]))
    vidx = {p: i for i, p in enumerate(vpids)}
    return RefArrays(pos=P[brain], y=Y[brain], valid=np.isfinite(Y[brain]), area_code=area_code,
                     div_code=np.array([dmap[d] for d in ch["major_division"].values[brain]]),
                     ins=np.array([pidx[p] for p in pid_all[brain]]), pids=pids, features=feats,
                     div_names=div_names, void_y=Y[vsel],
                     void_ins=np.array([vidx[p] for p in pid_all[vsel]], dtype=np.int64),
                     void_pids=vpids)


# =============================================================================================
# Kernel sums
# =============================================================================================

def insertion_block(ra: RefArrays, i: int, grid: Grid, vox_area: np.ndarray, params: BuildParams):
    """Kernel contribution of one insertion.

    Returns
    -------
    flat : (m,) flat voxel indices touched
    u : (F, m) saturating insertion weight u_i(v) per feature
    mi : (F, m) local insertion mean m_i(v) (0 where u == 0)
    """
    sel = ra.ins == i
    P, Y, V, A = ra.pos[sel], ra.y[sel], ra.valid[sel], ra.area_code[sel]
    h = params.bandwidth_um
    cut = params.cutoff_sigma * h
    ax = grid.axes_um()
    rng = []
    for a in range(3):
        lo = np.searchsorted(ax[a], P[:, a].min() - cut, side="left")
        hi = np.searchsorted(ax[a], P[:, a].max() + cut, side="right")
        rng.append(np.arange(lo, hi))
    if any(len(r) == 0 for r in rng):
        F = len(ra.features)
        return np.zeros(0, np.int64), np.zeros((F, 0)), np.zeros((F, 0))
    ia, ib, ic = np.meshgrid(*rng, indexing="ij")
    flat = ((ia * grid.shape[1] + ib) * grid.shape[2] + ic).ravel()
    C = np.c_[ax[0][ia.ravel()], ax[1][ib.ravel()], ax[2][ic.ravel()]]
    d2 = ((C[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    w = np.exp(-d2 / (2 * h * h))
    w[d2 > cut * cut] = 0.0
    if params.cross_area_weight < 1.0:
        same = vox_area[flat][:, None] == A[None, :]
        w = np.where(same, w, w * params.cross_area_weight)
    Vf = V.astype(np.float64)
    S = w @ Vf                                  # (m, F)
    T = w @ np.where(V, Y, 0.0)                 # (m, F)
    keep = S.max(axis=1) > 1e-6 * params.s0
    flat, S, T = flat[keep], S[keep], T[keep]
    with np.errstate(invalid="ignore", divide="ignore"):
        mi = np.where(S > 0, T / np.where(S > 0, S, 1.0), 0.0)
    u = 1.0 - np.exp(-S / params.s0)
    return flat, u.T, mi.T


@dataclasses.dataclass
class Totals:
    """Sums over insertions: U = sum u, M1 = sum u m, M2 = sum u m^2, Q = sum u^2; all (F, n_vox)."""
    U: np.ndarray
    M1: np.ndarray
    M2: np.ndarray
    Q: np.ndarray

    def copy(self):
        """Independent copy."""
        return Totals(self.U.copy(), self.M1.copy(), self.M2.copy(), self.Q.copy())

    def add_block(self, flat, u, mi, sign=1.0):
        """Add (sign=1) or subtract (sign=-1) the block of one insertion."""
        self.U[:, flat] += sign * u
        self.M1[:, flat] += sign * u * mi
        self.M2[:, flat] += sign * u * mi * mi
        self.Q[:, flat] += sign * u * u


def kernel_totals(ra: RefArrays, grid: Grid, vox_area: np.ndarray, params: BuildParams) -> Totals:
    """Sum the blocks of all insertions."""
    F = len(ra.features)
    tot = Totals(*(np.zeros((F, grid.n_vox)) for _ in range(4)))
    for i in range(len(ra.pids)):
        flat, u, mi = insertion_block(ra, i, grid, vox_area, params)
        if len(flat):
            tot.add_block(flat, u, mi)
    return tot


# =============================================================================================
# Hierarchical (area -> division -> global) priors
# =============================================================================================

def _balanced_stats(n, sy, syy):
    """Insertion-balanced mean and total variance from per-insertion (n, sum y, sum y^2), (I, F).

    Each insertion with n >= 1 counts with weight min(1, n / 10) (an insertion with 10+ valid
    channels counts fully). Returns mean (F,), var (F,), n_ins (F,) (sum of weights)."""
    wgt = np.minimum(1.0, n / 10.0)
    W = wgt.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mi = np.where(n > 0, sy / np.where(n > 0, n, 1), 0.0)
        mu = (wgt * mi).sum(0) / W
        msd = np.where(n > 0, (syy - 2 * mu * sy + n * mu * mu) / np.where(n > 0, n, 1), 0.0)
        var = (wgt * msd).sum(0) / W
    return mu, np.maximum(var, 0.0), W


@dataclasses.dataclass
class PriorStats:
    """Per-insertion sufficient statistics by area / division / global, arrays (I, G, F)."""
    area: tuple
    div: tuple
    glob: tuple
    area_div: np.ndarray       # (A,) division index of each area code (-1 unknown)


def prior_stats(ra: RefArrays, areavol: AreaVolume) -> PriorStats:
    """Accumulate (n, sum y, sum y^2) per insertion x area, insertion x division, insertion."""
    I, F, A, D = len(ra.pids), len(ra.features), len(areavol.names), len(ra.div_names)
    y0 = np.where(ra.valid, ra.y, 0.0)
    v = ra.valid.astype(np.float64)

    def acc(key, G):
        n, sy, syy = (np.zeros((I * G, F)) for _ in range(3))
        np.add.at(n, key, v)
        np.add.at(sy, key, y0)
        np.add.at(syy, key, y0 * y0)
        return n.reshape(I, G, F), sy.reshape(I, G, F), syy.reshape(I, G, F)

    ac = np.where(ra.area_code >= 0, ra.area_code, 0)
    akey = ra.ins * A + ac
    area = acc(akey, A)
    # channels whose area is not in the volume list must not count as 'void' (code 0)
    if (ra.area_code < 0).any():
        bad = ra.area_code < 0
        for arr, val in zip(area, (v, y0, y0 * y0)):
            np.subtract.at(arr.reshape(I * A, F), akey[bad], val[bad])
    div = acc(ra.ins * D + ra.div_code, D)
    glob = acc(ra.ins, 1)
    div_names = {d: i for i, d in enumerate(ra.div_names)}
    area_div = np.array([div_names.get(m, -1) for m in areavol.major], np.int64)
    return PriorStats(area=area, div=div, glob=glob, area_div=area_div)


def hierarchical_priors(ps: PriorStats, exclude_ins: int | None, kappa: float):
    """Area-level prior mean / variance (A, F) shrunk area -> division -> global.

    Returns mu_area (A, F), var_area (A, F), and the global (mu, var) (F,).
    """
    def take(t):
        if exclude_ins is None:
            return t
        keep = np.ones(t[0].shape[0], bool)
        keep[exclude_ins] = False
        return tuple(a[keep] for a in t)

    gn, gsy, gsyy = take(ps.glob)
    mu_g, var_g, _ = _balanced_stats(gn[:, 0], gsy[:, 0], gsyy[:, 0])
    dn, dsy, dsyy = take(ps.div)
    D = dn.shape[1]
    mu_d = np.empty((D, len(mu_g)))
    var_d = np.empty_like(mu_d)
    for d in range(D):
        m, v, W = _balanced_stats(dn[:, d], dsy[:, d], dsyy[:, d])
        m, v = np.nan_to_num(m, nan=0.0), np.nan_to_num(v, nan=0.0)
        mu_d[d] = (W * m + kappa * mu_g) / (W + kappa)
        dfw = np.maximum(W - 1, 0)
        var_d[d] = (dfw * v + kappa * var_g) / (dfw + kappa)
    an, asy, asyy = take(ps.area)
    A = an.shape[1]
    mu_a = np.empty((A, len(mu_g)))
    var_a = np.empty_like(mu_a)
    for a in range(A):
        dd = ps.area_div[a]
        pm, pv = (mu_d[dd], var_d[dd]) if dd >= 0 else (mu_g, var_g)
        m, v, W = _balanced_stats(an[:, a], asy[:, a], asyy[:, a])
        m, v = np.nan_to_num(m, nan=0.0), np.nan_to_num(v, nan=0.0)
        mu_a[a] = (W * m + kappa * pm) / (W + kappa)
        dfw = np.maximum(W - 1, 0)
        var_a[a] = (dfw * v + kappa * pv) / (dfw + kappa)
    return mu_a, var_a, mu_g, var_g


def outside_distribution(ra: RefArrays, exclude_pid: str | None = None):
    """Global 'outside the brain' distribution from histology-void channels (mean, SD, n_ins)."""
    keep = np.ones(len(ra.void_ins), bool)
    if exclude_pid is not None and exclude_pid in ra.void_pids:
        keep &= ra.void_ins != ra.void_pids.index(exclude_pid)
    y, ins = ra.void_y[keep], ra.void_ins[keep]
    I = len(ra.void_pids)
    F = y.shape[1]
    v = np.isfinite(y)
    y0 = np.where(v, y, 0.0)
    n, sy, syy = (np.zeros((I, F)) for _ in range(3))
    np.add.at(n, ins, v.astype(float))
    np.add.at(sy, ins, y0)
    np.add.at(syy, ins, y0 * y0)
    mu, var, W = _balanced_stats(n, sy, syy)
    return mu, np.sqrt(var), W


# =============================================================================================
# Finalisation: totals + priors -> mean / SD / n_eff
# =============================================================================================

def finalize(tot: Totals, flat, vox_area, mu_area, var_area, sd_floor, params: BuildParams):
    """Mean, predictive SD and n_eff at the voxels ``flat`` (F, m)."""
    U, M1, M2, Q = (a[:, flat] for a in (tot.U, tot.M1, tot.M2, tot.Q))
    U = np.maximum(U, 0.0)  # LOIO subtraction can leave -1e-15
    k = params.shrink_kappa
    with np.errstate(invalid="ignore", divide="ignore"):
        m_loc = np.where(U > 1e-9, M1 / np.where(U > 1e-9, U, 1), 0.0)
        vw = np.where(U > 1e-9, M2 / np.where(U > 1e-9, U, 1) - m_loc ** 2, 0.0)
        df = np.where(U > 1e-9, U - Q / np.where(U > 1e-9, U, 1), 0.0)
        df = np.maximum(df, 0.0)
        var_loc = np.where(df > 1e-3, np.maximum(vw, 0) * U / np.maximum(df, 1e-3), 0.0)
    codes = vox_area[flat]
    pm = mu_area[codes].T          # (F, m)
    pv = var_area[codes].T
    mean = (U * m_loc + k * pm) / (U + k)
    var = (df * var_loc + k * pv) / (df + k)
    sd = np.sqrt(var * (1.0 + 1.0 / (U + k)) + sd_floor[:, None] ** 2)
    return mean, sd, U


# =============================================================================================
# Build state (holds everything needed for the full atlas and exact LOIO variants)
# =============================================================================================
class BuildState:
    """Reference arrays + kernel totals + prior statistics for one parameter set."""

    def __init__(self, ref: ref_mod.ReferenceSet, grid: Grid, areavol: AreaVolume,
                 params: BuildParams, features=None, ra: RefArrays | None = None):
        self.grid, self.areavol, self.params = grid, areavol, params
        self.ra = ra if ra is not None else prepare_ref_arrays(ref, grid, areavol,
                                                               params.selection_margin_um, features)
        self.vox_area = areavol.lookup(grid.centres_um(), fold=False).astype(np.int64)
        self.is_outside = self.vox_area == 0
        self.tot = kernel_totals(self.ra, grid, self.vox_area, params)
        self.ps = prior_stats(self.ra, areavol)
        _, _, mu_g, var_g = hierarchical_priors(self.ps, None, params.hier_kappa)
        self.sd_floor = params.sd_floor_frac * np.sqrt(var_g)
        self.ref_meta = {}

    def _atlas_from(self, tot, exclude_ins=None, exclude_pid=None, meta=None) -> EphysAtlas:
        p = self.params
        mu_a, var_a, mu_g, var_g = hierarchical_priors(self.ps, exclude_ins, p.hier_kappa)
        sd_floor = p.sd_floor_frac * np.sqrt(var_g)   # from the same (possibly LOIO) insertion set
        flat = np.arange(self.grid.n_vox)
        mean, sd, U = finalize(tot, flat, self.vox_area, mu_a, var_a, sd_floor, p)
        om, osd, _ = outside_distribution(self.ra, exclude_pid)
        osd = np.sqrt(osd ** 2 + sd_floor ** 2)
        mean[:, self.is_outside] = om[:, None]
        sd[:, self.is_outside] = osd[:, None]
        U = U.copy()
        U[:, self.is_outside] = 0.0
        gsd = np.sqrt(var_g + sd_floor ** 2)
        return EphysAtlas(grid=self.grid, features=list(self.ra.features),
                          mean=mean.astype(np.float32), sd=sd.astype(np.float32),
                          n_eff=U.astype(np.float32), vox_area=self.vox_area.astype(np.int16),
                          is_outside=self.is_outside, area_names=list(self.areavol.names),
                          global_mean=mu_g, global_sd=gsd, outside_mean=om, outside_sd=osd,
                          meta=meta or {})

    def atlas(self, meta=None) -> EphysAtlas:
        """The full atlas (all insertions)."""
        return self._atlas_from(self.tot, meta=meta)

    def loio_totals(self, pid: str) -> Totals:
        """Totals without one insertion (exact subtraction of its kernel block)."""
        tot = self.tot.copy()
        if pid in self.ra.pids:
            i = self.ra.pids.index(pid)
            flat, u, mi = insertion_block(self.ra, i, self.grid, self.vox_area, self.params)
            tot.add_block(flat, u, mi, sign=-1.0)
        return tot

    def loio_atlas(self, pid: str) -> EphysAtlas:
        """Exact leave-one-insertion-out atlas (kernel sums, priors and outside distribution)."""
        tot = self.loio_totals(pid)
        i = self.ra.pids.index(pid) if pid in self.ra.pids else None
        return self._atlas_from(tot, exclude_ins=i, exclude_pid=pid,
                                meta=dict(loio_excluded_pid=pid))


def source_manifest_hash(release: str = ref_mod.RELEASE) -> dict:
    """sha256 of the checksum manifest of this package and of the release_manifest.json (provenance)."""
    from .. import config
    out = {}
    for p in (os.path.join(config.package_data_dir(), "ibl_ephys_atlas", "MANIFEST.json"),
              os.path.join(config.ibl_ephys_atlas_dir(), release, "release_manifest.json")):
        if os.path.isfile(p):
            out[os.path.basename(p)] = _sha256(p)
    return out


# =============================================================================================
# LOIO evaluation at the held-out insertion's own 100 um bins
# =============================================================================================

def insertion_bins(ref: ref_mod.ReferenceSet, pid: str, features, bin_um: float = 100.0) -> dict:
    """100 um bins along the shank of one reference insertion (median features, mean position).

    Uses :func:`probe_loc.ephys_atlas.likelihood.bin_along_shank` so evaluation and localisation
    bin identically.
    """
    from .likelihood import bin_along_shank
    ch = ref.channels.loc[pid]
    fe = ref.features.loc[pid, list(features)]
    b = bin_along_shank(fe.to_numpy(np.float64), np.zeros(len(ch)), ch["axial_um"].to_numpy(),
                        bin_um=bin_um,
                        extra=ch[["ap_ccf_um", "dv_ccf_um", "ml_ccf_um"]].to_numpy(np.float64))
    return b


def loio_predict_insertion(state: BuildState, ref: ref_mod.ReferenceSet, pid: str, kappas,
                           bin_um: float = 100.0):
    """LOIO predictions (atlas, area baseline, global baseline) at the held-out insertion's bins.

    Only the voxels of the insertion's own block are re-finalised (all others are irrelevant for
    its own bins), so this is cheap. Returns a dict with y (B, F), pos (B, 3), and for each kappa
    pred_mean (B, F), pred_sd (B, F); plus area_mean (B, F), glob_mean (B, F), area_code (B,).
    """
    ra, grid = state.ra, state.grid
    b = insertion_bins(ref, pid, ra.features, bin_um)
    y, pos = b["values"], b["extra"]
    tot = state.loio_totals(pid)
    i = ra.pids.index(pid) if pid in ra.pids else None
    idx, w, inside = grid.trilinear(pos)
    need = np.unique(idx)
    out = dict(pid=pid, y=y, pos=pos, inside=inside, n_channels=b["n"])
    acode = state.areavol.lookup(pos, fold=False)
    out["area_code"] = acode
    remap = np.full(grid.n_vox, -1, np.int64)
    remap[need] = np.arange(len(need))
    for k in kappas:
        p = dataclasses.replace(state.params, shrink_kappa=k)
        mu_a, var_a, mu_g, var_g = hierarchical_priors(state.ps, i, p.hier_kappa)
        sd_floor = p.sd_floor_frac * np.sqrt(var_g)
        mean, sd, U = finalize(tot, need, state.vox_area, mu_a, var_a, sd_floor, p)
        om, osd, _ = outside_distribution(ra, pid)
        outv = state.is_outside[need]
        mean[:, outv] = om[:, None]
        sd[:, outv] = np.sqrt(osd ** 2 + sd_floor ** 2)[:, None]
        li = remap[idx]
        out[f"pred_mean_k{k}"] = np.einsum("fpk,pk->pf", mean[:, li], w)
        out[f"pred_sd_k{k}"] = np.sqrt(np.einsum("fpk,pk->pf", (sd ** 2)[:, li], w))
        out[f"neff_k{k}"] = np.einsum("fpk,pk->pf", U[:, li], w)
    mu_a, var_a, mu_g, var_g = hierarchical_priors(state.ps, i, state.params.hier_kappa)
    out["area_mean"] = mu_a[acode]
    out["glob_mean"] = np.broadcast_to(mu_g, y.shape).copy()
    return out


def r2_tables(preds: list, features, pred_key: str, in_brain_only: bool = True) -> pd.DataFrame:
    """R^2 per feature pooled over held-out insertions, absolute and insertion-mean-removed.

    Rows: feature; columns r2_abs_{atlas,area,global}, r2_shape_{atlas,area,global}, z2_mean
    (mean squared standardised residual of the atlas prediction; ~1 if the SD is calibrated),
    n_bins, n_insertions.
    """
    rows = []
    F = len(features)
    Ys, P = [], {"atlas": [], "area": [], "global": []}
    Zs, ins_id = [], []
    for j, d in enumerate(preds):
        ok = d["inside"].copy()
        if in_brain_only:
            ok &= d["area_code"] > 0
        if ok.sum() < 3:
            continue
        Ys.append(d["y"][ok])
        P["atlas"].append(d[pred_key][ok])
        P["area"].append(d["area_mean"][ok])
        P["global"].append(d["glob_mean"][ok])
        Zs.append((d["y"][ok] - d[pred_key][ok]) / d[pred_key.replace("mean", "sd")][ok])
        ins_id.append(np.full(ok.sum(), j))
    Y = np.vstack(Ys)
    ins = np.concatenate(ins_id)
    Z = np.vstack(Zs)
    for f in range(F):
        yv = Y[:, f]
        ok = np.isfinite(yv)
        row = dict(feature=features[f], n_bins=int(ok.sum()), n_insertions=int(len(np.unique(ins[ok]))))
        for name in ("atlas", "area", "global"):
            pv = np.vstack(P[name])[:, f]
            okk = ok & np.isfinite(pv)
            sst = ((yv[okk] - yv[okk].mean()) ** 2).sum()
            row[f"r2_abs_{name}"] = 1 - ((yv[okk] - pv[okk]) ** 2).sum() / sst
            # remove each insertion's own mean from observation and prediction (profile shape)
            yc = yv[okk].copy()
            pc = pv[okk].copy()
            ii = ins[okk]
            for u in np.unique(ii):
                s = ii == u
                yc[s] -= yc[s].mean()
                pc[s] -= pc[s].mean()
            row[f"r2_shape_{name}"] = 1 - ((yc - pc) ** 2).sum() / (yc ** 2).sum()
        zf = Z[:, f]
        row["z2_mean"] = float(np.nanmean(zf ** 2))
        row["z_abs_gt2_frac"] = float(np.nanmean(np.abs(zf) > 2))
        rows.append(row)
    return pd.DataFrame(rows)
