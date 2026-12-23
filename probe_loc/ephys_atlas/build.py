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
insertion's own block of kernel sums (:meth:`BuildState.loio_atlas`), without rebuilding. Several insertions can be
left out together, for example all probes of one animal. The sums are only copied for the voxels that are needed.

The blocks of the insertions are computed in forked processes (``procs``) and added in the order of the insertions by
the main process. The result does not depend on the number of processes, apart from rounding inside the linear
algebra library.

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
import multiprocessing as mp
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
#: Voxels handled at once: in the distance matrix of one insertion, and when the sums are turned into mean and SD.
#: They limit the memory and do not change the result.
BLOCK_VOXELS, FINAL_VOXELS = 4096, 50_000

_FORK = {}  # function of the running fork_map, inherited by the forked processes


def _fork_call(item):
    return _FORK["func"](item)


def fork_map(func, items, procs: int = 1):
    """``func(item)`` for every item, as a generator in the order of ``items``.

    With ``procs`` > 1 the calls run in forked processes. ``func`` can be a closure over large arrays, which the
    processes share without copies. Without fork (Windows) everything runs in this process.
    """
    items = list(items)
    procs = min(int(procs), len(items))
    if procs <= 1 or "fork" not in mp.get_all_start_methods():
        yield from map(func, items)
        return
    if _FORK:
        raise RuntimeError("fork_map calls cannot be nested")
    _FORK["func"] = func
    try:
        with mp.get_context("fork").Pool(procs) as pool:
            yield from pool.imap(_fork_call, items)
    finally:
        _FORK.clear()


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
    above the grid, the outside distribution. This is the same for every grid. With ``brainwide_v1`` no brain voxel
    lies outside the grid; a point in front of, behind, below or lateral to that box still gets the global in-brain
    distribution and ``inside`` = False, not the outside distribution.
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
    source: dict = dataclasses.field(default_factory=dict)      # file name and checksum, if read from a file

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

def insertion_block(ra: RefArrays, i: int, grid: Grid, vox_area: np.ndarray, params: BuildParams, vox=None):
    """Kernel contribution of one insertion.

    Parameters
    ----------
    vox : flat indices of the voxels to compute (default: every voxel of the grid that the insertion reaches).

    Returns
    -------
    flat : (m,) flat voxel indices touched; with ``vox``, positions in ``vox``
    u : (F, m) saturating insertion weight u_i(v) per feature
    mi : (F, m) local insertion mean m_i(v) (0 where u == 0)
    """
    sel = ra.ins == i
    P, Y, V, A = ra.pos[sel], ra.y[sel], ra.valid[sel], ra.area_code[sel]
    h = params.bandwidth_um
    cut = params.cutoff_sigma * h
    ax = grid.axes_um()
    # box of voxels around the insertion, as index ranges lo <= index < hi
    rng = [(np.searchsorted(ax[a], P[:, a].min() - cut, side="left"),
            np.searchsorted(ax[a], P[:, a].max() + cut, side="right")) for a in range(3)]
    if vox is None:
        ia, ib, ic = (g.ravel() for g in np.meshgrid(*(np.arange(lo, hi) for lo, hi in rng), indexing="ij"))
        flat = (ia * grid.shape[1] + ib) * grid.shape[2] + ic
        out = flat
    else:
        ijk = np.unravel_index(np.asarray(vox, np.int64), grid.shape)
        out = np.flatnonzero(np.all([(k >= lo) & (k < hi) for k, (lo, hi) in zip(ijk, rng)], axis=0))
        ia, ib, ic = (k[out] for k in ijk)
        flat = np.asarray(vox, np.int64)[out]
    F = len(ra.features)
    C = np.c_[ax[0][ia], ax[1][ib], ax[2][ic]]
    Vf = V.astype(np.float64)
    Y0 = np.where(V, Y, 0.0)
    parts = []
    for b in range(0, len(flat), BLOCK_VOXELS):
        d2 = ((C[b:b + BLOCK_VOXELS, None, :] - P[None, :, :]) ** 2).sum(-1)
        near = np.flatnonzero((d2 <= cut * cut).any(axis=1))     # the others have no weight at all
        d2 = d2[near]
        w = np.exp(-d2 / (2 * h * h))
        w[d2 > cut * cut] = 0.0
        if params.cross_area_weight < 1.0:
            same = vox_area[flat[b + near]][:, None] == A[None, :]
            w = np.where(same, w, w * params.cross_area_weight)
        S = w @ Vf                                  # (m, F)
        T = w @ Y0                                  # (m, F)
        keep = S.max(axis=1) > 1e-6 * params.s0
        parts.append((out[b + near[keep]], S[keep], T[keep]))
    if not parts:
        return np.zeros(0, np.int64), np.zeros((F, 0)), np.zeros((F, 0))
    out, S, T = (np.concatenate(p) for p in zip(*parts))
    with np.errstate(invalid="ignore", divide="ignore"):
        mi = np.where(S > 0, T / np.where(S > 0, S, 1.0), 0.0)
    u = 1.0 - np.exp(-S / params.s0)
    return out, u.T, mi.T


@dataclasses.dataclass
class Totals:
    """Sums over insertions: U = sum u, M1 = sum u m, M2 = sum u m^2, Q = sum u^2; all (F, n_vox)."""
    U: np.ndarray
    M1: np.ndarray
    M2: np.ndarray
    Q: np.ndarray

    def take(self, vox):
        """Independent copy of the voxels ``vox`` (flat indices)."""
        return Totals(self.U[:, vox], self.M1[:, vox], self.M2[:, vox], self.Q[:, vox])

    def add_block(self, flat, u, mi, sign=1.0):
        """Add (sign=1) or subtract (sign=-1) the block of one insertion."""
        self.U[:, flat] += sign * u
        self.M1[:, flat] += sign * u * mi
        self.M2[:, flat] += sign * u * mi * mi
        self.Q[:, flat] += sign * u * u


def kernel_totals(ra: RefArrays, grid: Grid, vox_area: np.ndarray, params: BuildParams, procs: int = 1) -> Totals:
    """Sum the blocks of all insertions, always in the order of the insertions (``procs``: see :func:`fork_map`)."""
    F = len(ra.features)
    tot = Totals(*(np.zeros((F, grid.n_vox)) for _ in range(4)))
    for flat, u, mi in fork_map(lambda i: insertion_block(ra, i, grid, vox_area, params), range(len(ra.pids)), procs):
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
class PriorGroup:
    """Sufficient statistics of one area, one division or the whole brain: one row per insertion that has channels
    there, (n, sum y, sum y^2) per feature."""
    ins: np.ndarray            # (I',) insertion indices, increasing
    n: np.ndarray              # (I', F)
    sy: np.ndarray
    syy: np.ndarray

    def __post_init__(self):
        self._all = None

    def stats(self, exclude) -> tuple:
        """:func:`_balanced_stats` without the insertions ``exclude`` (integer array)."""
        keep = ~np.isin(self.ins, exclude)
        if keep.all():
            if self._all is None:
                self._all = _balanced_stats(self.n, self.sy, self.syy)
            return self._all
        return _balanced_stats(self.n[keep], self.sy[keep], self.syy[keep])


@dataclasses.dataclass
class PriorStats:
    """Per-insertion sufficient statistics by area / division / global."""
    area: list                 # one PriorGroup per area code
    div: list                  # one PriorGroup per division
    glob: PriorGroup
    area_div: np.ndarray       # (A,) division index of each area code (-1 unknown)


def prior_stats(ra: RefArrays, areavol: AreaVolume) -> PriorStats:
    """Accumulate (n, sum y, sum y^2) per insertion x area, insertion x division, insertion.

    Channels whose area is not in the area volume (code -1) count for their division and the global level only."""
    y0 = np.where(ra.valid, ra.y, 0.0)
    v = ra.valid.astype(np.float64)

    def group(sel):
        ins = np.unique(ra.ins[sel])
        row = np.searchsorted(ins, ra.ins[sel])
        n, sy, syy = (np.zeros((len(ins), y0.shape[1])) for _ in range(3))
        np.add.at(n, row, v[sel])
        np.add.at(sy, row, y0[sel])
        np.add.at(syy, row, y0[sel] * y0[sel])
        return PriorGroup(ins, n, sy, syy)

    div_names = {d: i for i, d in enumerate(ra.div_names)}
    area_div = np.array([div_names.get(m, -1) for m in areavol.major], np.int64)
    return PriorStats(area=[group(np.flatnonzero(ra.area_code == a)) for a in range(len(areavol.names))],
                      div=[group(np.flatnonzero(ra.div_code == d)) for d in range(len(ra.div_names))],
                      glob=group(np.arange(len(ra.ins))), area_div=area_div)


def hierarchical_priors(ps: PriorStats, exclude_ins, kappa: float):
    """Area-level prior mean / variance (A, F) shrunk area -> division -> global.

    ``exclude_ins``: insertion index or indices to leave out, or None.
    Returns mu_area (A, F), var_area (A, F), and the global (mu, var) (F,).
    """
    exclude = np.atleast_1d(np.asarray([] if exclude_ins is None else exclude_ins, dtype=np.int64))
    mu_g, var_g, _ = ps.glob.stats(exclude)

    def shrink(group, pm, pv):
        m, v, W = group.stats(exclude)
        m, v = np.nan_to_num(m, nan=0.0), np.nan_to_num(v, nan=0.0)
        dfw = np.maximum(W - 1, 0)
        return (W * m + kappa * pm) / (W + kappa), (dfw * v + kappa * pv) / (dfw + kappa)

    div = [shrink(g, mu_g, var_g) for g in ps.div]
    area = [shrink(g, *(div[d] if d >= 0 else (mu_g, var_g))) for g, d in zip(ps.area, ps.area_div)]
    return np.array([a[0] for a in area]), np.array([a[1] for a in area]), mu_g, var_g


def _pid_list(pids) -> list:
    """One insertion id, several, or None -> list."""
    return [] if pids is None else [pids] if isinstance(pids, str) else list(pids)


def outside_distribution(ra: RefArrays, exclude_pid=None):
    """Global 'outside the brain' distribution from histology-void channels (mean, SD, n_ins).

    ``exclude_pid``: insertion id or ids to leave out, or None."""
    drop = [ra.void_pids.index(p) for p in _pid_list(exclude_pid) if p in ra.void_pids]
    keep = ~np.isin(ra.void_ins, drop)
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

def finalize(tot: Totals, codes, mu_area, var_area, sd_floor, params: BuildParams):
    """Mean, predictive SD and n_eff (F, m) from the sums of m voxels and their area codes (m,)."""
    U, M1, M2, Q = tot.U, tot.M1, tot.M2, tot.Q
    U = np.maximum(U, 0.0)  # LOIO subtraction can leave -1e-15
    k = params.shrink_kappa
    with np.errstate(invalid="ignore", divide="ignore"):
        m_loc = np.where(U > 1e-9, M1 / np.where(U > 1e-9, U, 1), 0.0)
        vw = np.where(U > 1e-9, M2 / np.where(U > 1e-9, U, 1) - m_loc ** 2, 0.0)
        df = np.where(U > 1e-9, U - Q / np.where(U > 1e-9, U, 1), 0.0)
        df = np.maximum(df, 0.0)
        var_loc = np.where(df > 1e-3, np.maximum(vw, 0) * U / np.maximum(df, 1e-3), 0.0)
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
    """Reference arrays + kernel totals + prior statistics for one parameter set.

    ``procs``: processes for the kernel sums."""

    def __init__(self, ref: ref_mod.ReferenceSet, grid: Grid, areavol: AreaVolume,
                 params: BuildParams, features=None, ra: RefArrays | None = None, procs: int = 1):
        self.grid, self.areavol, self.params = grid, areavol, params
        self.ra = ra if ra is not None else prepare_ref_arrays(ref, grid, areavol,
                                                               params.selection_margin_um, features)
        self.vox_area = areavol.lookup(grid.centres_um(), fold=False).astype(np.int64)
        self.is_outside = self.vox_area == 0
        self.tot = kernel_totals(self.ra, grid, self.vox_area, params, procs)
        self.ps = prior_stats(self.ra, areavol)
        _, _, mu_g, var_g = hierarchical_priors(self.ps, None, params.hier_kappa)
        self.sd_floor = params.sd_floor_frac * np.sqrt(var_g)
        self.ref_meta = {}

    def insertion_indices(self, pids) -> list:
        """Index of each insertion id that has in-brain channels in the selection (others are skipped)."""
        return [self.ra.pids.index(p) for p in dict.fromkeys(_pid_list(pids)) if p in self.ra.pids]

    def loio_totals(self, pids, vox=None) -> Totals:
        """Totals without one insertion or a list of insertions (exact subtraction of their kernel blocks).

        ``vox``: flat voxel indices; the result then holds only these voxels, in this order (default: all)."""
        tot = self.tot.take(np.arange(self.grid.n_vox) if vox is None else vox)
        for i in self.insertion_indices(pids):
            pos, u, mi = insertion_block(self.ra, i, self.grid, self.vox_area, self.params, vox)
            tot.add_block(pos, u, mi, sign=-1.0)
        return tot

    def predict_voxels(self, vox, exclude_pids=None, params: BuildParams | None = None, level=None):
        """Mean, SD and n_eff (F, m) at the voxels ``vox`` (flat indices) without the insertions ``exclude_pids``.

        ``level``: result of :meth:`global_level` for the same insertions and parameters, to compute it only once."""
        p = params or self.params
        lv = level or self.global_level(exclude_pids, p)
        mean, sd, U = finalize(self.loio_totals(exclude_pids, vox), self.vox_area[vox], lv["mu_area"], lv["var_area"],
                               lv["sd_floor"], p)
        out = self.is_outside[vox]
        mean[:, out], sd[:, out], U[:, out] = lv["outside_mean"][:, None], lv["outside_sd"][:, None], 0.0
        return mean, sd, U

    def global_level(self, exclude_pids=None, params: BuildParams | None = None) -> dict:
        """Everything that does not depend on the voxel, computed without the insertions ``exclude_pids``: area
        priors, global distribution, SD floor and the distribution outside the brain."""
        p = params or self.params
        mu_a, var_a, mu_g, var_g = hierarchical_priors(self.ps, self.insertion_indices(exclude_pids), p.hier_kappa)
        sd_floor = p.sd_floor_frac * np.sqrt(var_g)
        om, osd, _ = outside_distribution(self.ra, exclude_pids)
        return dict(mu_area=mu_a, var_area=var_a, global_mean=mu_g, global_var=var_g, sd_floor=sd_floor,
                    outside_mean=om, outside_sd=np.sqrt(osd ** 2 + sd_floor ** 2))

    def _atlas_from(self, exclude_pids=None, grid: Grid | None = None, meta=None) -> EphysAtlas:
        lv = self.global_level(exclude_pids)
        g = grid or self.grid
        vox = np.arange(self.grid.n_vox) if grid is None else self.grid.flat_indices_of(grid)
        mean, sd, n_eff = (np.empty((len(self.ra.features), len(vox)), np.float32) for _ in range(3))
        for b in range(0, len(vox), FINAL_VOXELS):
            part = slice(b, b + FINAL_VOXELS)
            mean[:, part], sd[:, part], n_eff[:, part] = self.predict_voxels(vox[part], exclude_pids, level=lv)
        return EphysAtlas(grid=g, features=list(self.ra.features), mean=mean, sd=sd, n_eff=n_eff,
                          vox_area=self.vox_area[vox].astype(np.int16), is_outside=self.is_outside[vox],
                          area_names=list(self.areavol.names), global_mean=lv["global_mean"],
                          global_sd=np.sqrt(lv["global_var"] + lv["sd_floor"] ** 2),
                          outside_mean=lv["outside_mean"], outside_sd=lv["outside_sd"], meta=meta or {})

    def atlas(self, meta=None) -> EphysAtlas:
        """The full atlas (all insertions)."""
        return self._atlas_from(meta=meta)

    def loio_atlas(self, pids, grid: Grid | None = None) -> EphysAtlas:
        """Exact atlas without one insertion or a list of insertions (kernel sums, priors, SD floor and outside
        distribution).

        Parameters
        ----------
        pids : insertion id, or several (e.g. all probes of one animal). Ids without channels in the selection
            have no effect; they are listed in ``meta["loio_not_in_reference"]``.
        grid : a box of the grid (:meth:`Grid.sub_grid`), to save time and memory; default the whole grid. The
            values are those of the whole atlas. Points outside the box count as outside the atlas, so it must
            contain every position that will be looked up.
        """
        plist = _pid_list(pids)
        known = set(self.ra.pids) | set(self.ra.void_pids)
        meta = dict(loio_excluded_pids=plist, loio_not_in_reference=[p for p in plist if p not in known])
        if isinstance(pids, str):
            meta["loio_excluded_pid"] = pids
        return self._atlas_from(plist, grid, meta)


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
                           bin_um: float = 100.0, exclude_pids=None):
    """LOIO predictions (atlas, area baseline, global baseline) at the held-out insertion's bins.

    Only the voxels around the insertion's own bins are computed, so this is cheap. ``exclude_pids``: all insertions
    to leave out (default: only ``pid``). Returns a dict with y (B, F), pos (B, 3), and for each kappa
    pred_mean (B, F), pred_sd (B, F); plus area_mean, area_sd, glob_mean, glob_sd (B, F) and area_code (B,). The SDs of
    the two baselines contain the SD floor, like that of the atlas.
    """
    ra, grid = state.ra, state.grid
    exclude = [pid] if exclude_pids is None else _pid_list(exclude_pids)
    b = insertion_bins(ref, pid, ra.features, bin_um)
    y, pos = b["values"], b["extra"]
    idx, w, inside = grid.trilinear(pos)
    need = np.unique(idx)
    li = np.searchsorted(need, idx)
    acode = state.areavol.lookup(pos, fold=False)
    out = dict(pid=pid, y=y, pos=pos, inside=inside, n_channels=b["n"], area_code=acode)
    for k in kappas:
        p = dataclasses.replace(state.params, shrink_kappa=k)
        mean, sd, U = state.predict_voxels(need, exclude, p)
        out[f"pred_mean_k{k}"] = np.einsum("fpk,pk->pf", mean[:, li], w)
        out[f"pred_sd_k{k}"] = np.sqrt(np.einsum("fpk,pk->pf", (sd ** 2)[:, li], w))
        out[f"neff_k{k}"] = np.einsum("fpk,pk->pf", U[:, li], w)
    lv = state.global_level(exclude)
    out["area_mean"] = lv["mu_area"][acode]
    out["area_sd"] = np.sqrt(lv["var_area"][acode] + lv["sd_floor"] ** 2)
    out["glob_mean"] = np.broadcast_to(lv["global_mean"], y.shape).copy()
    out["glob_sd"] = np.broadcast_to(np.sqrt(lv["global_var"] + lv["sd_floor"] ** 2), y.shape).copy()
    return out


def loio_predictions(state: BuildState, ref: ref_mod.ReferenceSet, pids, kappas, procs: int = 1) -> list:
    """:func:`loio_predict_insertion` for every insertion of ``pids``, in this order."""
    return list(fork_map(lambda pid: loio_predict_insertion(state, ref, pid, kappas), pids, procs))


def r2_tables(preds: list, features, pred_key: str, in_brain_only: bool = True, area_codes=None) -> pd.DataFrame:
    """R^2 per feature pooled over held-out insertions, absolute and insertion-mean-removed.

    Rows: feature; columns r2_abs_{atlas,area,global}, r2_shape_{atlas,area,global}, z2_mean
    (mean squared standardised residual of the atlas prediction; ~1 if the SD is calibrated), z2_mean_{area,global}
    (the same for the two baselines), n_bins, n_insertions.

    ``area_codes``: use only bins in these areas. Insertions with fewer than 3 bins left are skipped.
    """
    rows = []
    F = len(features)
    Ys, P = [], {"atlas": [], "area": [], "global": []}
    Zs, ins_id = {"atlas": [], "area": [], "global": []}, []
    for j, d in enumerate(preds):
        ok = d["inside"].copy()
        if in_brain_only:
            ok &= d["area_code"] > 0
        if area_codes is not None:
            ok &= np.isin(d["area_code"], area_codes)
        if ok.sum() < 3:
            continue
        Ys.append(d["y"][ok])
        P["atlas"].append(d[pred_key][ok])
        P["area"].append(d["area_mean"][ok])
        P["global"].append(d["glob_mean"][ok])
        for name, mk, sk in (("atlas", pred_key, pred_key.replace("mean", "sd")), ("area", "area_mean", "area_sd"),
                             ("global", "glob_mean", "glob_sd")):
            Zs[name].append((d["y"][ok] - d[mk][ok]) / d[sk][ok])
        ins_id.append(np.full(ok.sum(), j))
    if not Ys:
        return pd.DataFrame()
    Y = np.vstack(Ys)
    ins = np.concatenate(ins_id)
    P, Zs = ({k: np.vstack(v) for k, v in x.items()} for x in (P, Zs))
    for f in range(F):
        yv = Y[:, f]
        ok = np.isfinite(yv)
        row = dict(feature=features[f], n_bins=int(ok.sum()), n_insertions=int(len(np.unique(ins[ok]))))
        for name in ("atlas", "area", "global"):
            pv = P[name][:, f]
            okk = ok & np.isfinite(pv)
            sst = ((yv[okk] - yv[okk].mean()) ** 2).sum()
            row[f"r2_abs_{name}"] = 1 - ((yv[okk] - pv[okk]) ** 2).sum() / sst if sst > 0 else np.nan
            # remove each insertion's own mean from observation and prediction (profile shape)
            yc = yv[okk].copy()
            pc = pv[okk].copy()
            ii = ins[okk]
            for u in np.unique(ii):
                s = ii == u
                yc[s] -= yc[s].mean()
                pc[s] -= pc[s].mean()
            ssc = (yc ** 2).sum()
            row[f"r2_shape_{name}"] = 1 - ((yc - pc) ** 2).sum() / ssc if ssc > 0 else np.nan
        zf = Zs["atlas"][:, f]
        row["z2_mean"] = float(np.nanmean(zf ** 2))
        row["z_abs_gt2_frac"] = float(np.nanmean(np.abs(zf) > 2))
        for name in ("area", "global"):
            row[f"z2_mean_{name}"] = float(np.nanmean(Zs[name][:, f] ** 2))
        rows.append(row)
    return pd.DataFrame(rows)
