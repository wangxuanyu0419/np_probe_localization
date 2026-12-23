# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Regular 3-D grid of the reference atlas and a volume of brain areas.

:class:`Grid` holds the grid geometry and does the trilinear interpolation. :class:`AreaVolume` is a box
of 10 um voxels with one Allen parent area (layers and strata merged) per voxel. It gives every atlas voxel
its area, finds the brain surface along a probe track, and names the area of a probe site.

Frame
    Allen CCF micrometres, axes (ap, dv, ml): ap increases to posterior, dv to ventral, ml with the array
    index (0 = right). The left half is mirrored ("folded") onto ml <= 5695 um
    (``reference.fold_ml_ccf_um``).
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd

from . import reference as ref_mod

#: Region covered by the atlas ``brainwide_v1``: the whole CCF box on the folded half. The voxel centres lie at
#: multiples of 100 um, so those of ``frontal_v1`` are a subset.
ROI_BRAINWIDE_V1 = dict(name="brainwide_v1", ap_ccf_um=(0.0, 13200.0), dv_ccf_um=(0.0, 8000.0),
                        ml_ccf_um=(0.0, 5700.0), step_um=100.0)
#: Region covered by the atlas ``frontal_v1`` (relative to bregma).
ROI_FRONTAL_V1 = dict(name="frontal_v1", ap_bregma_mm=(0.5, 3.3), ml_abs_mm=(0.0, 2.0),
                      dv_margin_above_brain_mm=0.5, step_um=100.0)


@dataclasses.dataclass
class Grid:
    """Regular 3-D grid in CCF um. Voxel (i, j, k) has centre origin_um + step_um * (i, j, k)."""
    origin_um: tuple          # (ap, dv, ml) CCF um of voxel (0, 0, 0)
    step_um: float
    shape: tuple              # (n_ap, n_dv, n_ml)

    @property
    def n_vox(self) -> int:
        """Number of voxels."""
        return int(np.prod(self.shape))

    def axes_um(self):
        """1-D centre coordinates along each axis (ap, dv, ml)."""
        return [self.origin_um[a] + self.step_um * np.arange(self.shape[a]) for a in range(3)]

    def centres_um(self) -> np.ndarray:
        """(n_vox, 3) voxel centres, C order (ap slowest, ml fastest)."""
        ap, dv, ml = np.meshgrid(*self.axes_um(), indexing="ij")
        return np.c_[ap.ravel(), dv.ravel(), ml.ravel()]

    def to_dict(self) -> dict:
        """JSON-ready description, read back by :meth:`from_dict`."""
        return dict(origin_um=[float(v) for v in self.origin_um], step_um=float(self.step_um),
                    shape=[int(v) for v in self.shape], frame="brainglobe allen_mouse_10um CCF um, "
                    "axes (ap posterior+, dv ventral+, ml index+), ml folded to <= 5695 um")

    @classmethod
    def from_dict(cls, d: dict) -> Grid:
        """Grid from the output of :meth:`to_dict`."""
        return cls(tuple(d["origin_um"]), float(d["step_um"]), tuple(d["shape"]))

    def trilinear(self, points_um: np.ndarray):
        """Trilinear interpolation stencil for points (already folded).

        Parameters
        ----------
        points_um : (..., 3) CCF um.

        Returns
        -------
        idx : (P, 8) int64 flat voxel indices (clipped into the grid)
        w : (P, 8) float32 weights (sum to 1)
        inside : (P,) bool, False where the point lies outside the grid's bounding box (the
            caller must then substitute an uninformative distribution).
        """
        p = np.asarray(points_um, dtype=np.float64).reshape(-1, 3)
        f = (p - np.asarray(self.origin_um)) / self.step_um
        shp = np.asarray(self.shape)
        inside = np.all((f >= 0) & (f <= shp - 1), axis=1) & np.all(np.isfinite(f), axis=1)
        f = np.clip(np.nan_to_num(f), 0, shp - 1 - 1e-9)
        i0 = np.floor(f).astype(np.int64)
        t = (f - i0).astype(np.float32)
        i1 = np.minimum(i0 + 1, shp - 1)
        idx = np.empty((len(p), 8), np.int64)
        w = np.empty((len(p), 8), np.float32)
        n = 0
        for a in (0, 1):
            ia = i1[:, 0] if a else i0[:, 0]
            wa = t[:, 0] if a else 1 - t[:, 0]
            for b in (0, 1):
                ib = i1[:, 1] if b else i0[:, 1]
                wb = t[:, 1] if b else 1 - t[:, 1]
                for c in (0, 1):
                    ic = i1[:, 2] if c else i0[:, 2]
                    wc = t[:, 2] if c else 1 - t[:, 2]
                    idx[:, n] = (ia * shp[1] + ib) * shp[2] + ic
                    w[:, n] = wa * wb * wc
                    n += 1
        return idx, w, inside

    def nearest_flat(self, points_um: np.ndarray):
        """Flat index of the nearest voxel (clipped) and an inside-bounding-box flag."""
        p = np.asarray(points_um, dtype=np.float64).reshape(-1, 3)
        f = np.round((p - np.asarray(self.origin_um)) / self.step_um).astype(np.int64)
        shp = np.asarray(self.shape)
        inside = np.all((f >= 0) & (f < shp), axis=1)
        f = np.clip(f, 0, shp - 1)
        return (f[:, 0] * shp[1] + f[:, 1]) * shp[2] + f[:, 2], inside


    def sub_grid(self, lo_um, hi_um) -> Grid:
        """The box of this grid that contains ``lo_um`` to ``hi_um`` (3-vectors, CCF um), rounded outward to
        whole voxels and cut at the border of this grid. Its voxel centres are voxel centres of this grid."""
        o, shp = np.asarray(self.origin_um), np.asarray(self.shape)
        i0 = np.clip(np.floor((np.asarray(lo_um, float) - o) / self.step_um).astype(int), 0, shp - 1)
        i1 = np.clip(np.ceil((np.asarray(hi_um, float) - o) / self.step_um).astype(int), 0, shp - 1)
        if (i1 < i0).any():
            raise ValueError("empty box: hi_um must not be smaller than lo_um")
        return Grid(tuple(float(v) for v in o + self.step_um * i0), self.step_um,
                    tuple(int(v) for v in i1 - i0 + 1))

    def flat_indices_of(self, sub: Grid) -> np.ndarray:
        """Flat index in this grid of every voxel of ``sub``, in the order of ``sub``.

        Raises ValueError if the voxel centres of ``sub`` are not voxel centres of this grid."""
        i0 = (np.asarray(sub.origin_um) - np.asarray(self.origin_um)) / self.step_um
        r = np.round(i0).astype(np.int64)
        if (sub.step_um != self.step_um or np.abs(i0 - r).max() > 1e-9 or (r < 0).any()
                or (r + np.asarray(sub.shape) > np.asarray(self.shape)).any()):
            raise ValueError("the box is not made of voxels of this grid")
        ia, ib, ic = (r[a] + np.arange(sub.shape[a]) for a in range(3))
        return (((ia[:, None, None] * self.shape[1] + ib[None, :, None]) * self.shape[2]
                 + ic[None, None, :]).ravel())


def interpolate(values_flat: np.ndarray, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Apply a trilinear stencil. values_flat (F, n_vox) -> (F, P)."""
    return np.einsum("fpk,pk->fp", values_flat[:, idx], w, optimize=False)


def brainwide_v1_grid(roi: dict = ROI_BRAINWIDE_V1) -> Grid:
    """Build the ``brainwide_v1`` grid: voxel centres every 100 um over the whole folded CCF box.

    The centres of the 10 um annotation voxels span ap 0 to 13190, dv 0 to 7990 and, on the folded half, ml 0 to
    5690 um; the box is rounded outward to the step. Every brain voxel therefore lies inside it.
    """
    s = roi["step_um"]
    ranges = [roi[k] for k in ("ap_ccf_um", "dv_ccf_um", "ml_ccf_um")]
    return Grid(tuple(float(lo) for lo, _ in ranges), float(s),
                tuple(int(round((hi - lo) / s)) + 1 for lo, hi in ranges))


def frontal_v1_grid(annotation=None, roi: dict = ROI_FRONTAL_V1) -> Grid:
    """Build the ``frontal_v1`` grid from the ROI definition and the brain extent in the annotation.

    AP and ML come from the ROI (relative to bregma at AP 5400 um; ML is a distance from the midline,
    laid out on the folded half: ml_ccf = 5739 - |ML|, rounded outward to the step and extended to the
    midplane). DV spans from 0.5 mm above the highest brain voxel in the box to the
    lowest brain voxel in the box.
    """
    if annotation is None:
        from probe_loc import atlas as atlas_mod
        annotation = atlas_mod.load_atlas().annotation
    s = roi["step_um"]
    b = ref_mod.IBL_BREGMA_CCF_UM
    ap_lo = b["ap"] - roi["ap_bregma_mm"][1] * 1000.0
    ap_hi = b["ap"] - roi["ap_bregma_mm"][0] * 1000.0
    ml_lo = np.floor((b["ml"] - roi["ml_abs_mm"][1] * 1000.0) / s) * s
    ml_hi = np.ceil(ref_mod.CCF_MIDPLANE_ML_UM / s) * s
    sub = np.asarray(annotation[int(ap_lo // 10):int(ap_hi // 10) + 1, :,
                                int(ml_lo // 10):int(ml_hi // 10) + 1]) > 0
    dv_idx = np.where(sub.any(axis=(0, 2)))[0]
    dv_lo = np.floor((dv_idx.min() * 10.0 - roi["dv_margin_above_brain_mm"] * 1000.0) / s) * s
    dv_hi = np.ceil(dv_idx.max() * 10.0 / s) * s
    shape = (int(round((ap_hi - ap_lo) / s)) + 1, int(round((dv_hi - dv_lo) / s)) + 1,
             int(round((ml_hi - ml_lo) / s)) + 1)
    return Grid((float(ap_lo), float(max(dv_lo, 0.0)), float(ml_lo)), float(s), shape)


def region_grid(region: str, annotation=None) -> Grid:
    """Grid of a named region (:data:`REGIONS`)."""
    if region == "brainwide_v1":
        return brainwide_v1_grid()
    if region == "frontal_v1":
        return frontal_v1_grid(annotation)
    raise ValueError(f"unknown region {region!r}; known: {', '.join(REGIONS)}")


#: Region name -> its definition. The first one is the default.
REGIONS = {"brainwide_v1": ROI_BRAINWIDE_V1, "frontal_v1": ROI_FRONTAL_V1}


class AreaVolume:
    """Allen parent-area codes at 10 um in a box around the atlas grid (folded half only).

    Attributes
    ----------
    codes : (n_ap, n_dv, n_ml) int16 parent-area code per 10 um voxel (0 = void).
    names : list of str, code -> parent-area acronym (names[0] == 'void').
    major : list of str, code -> major division.
    origin_um : (3,) CCF um of codes[0, 0, 0].
    """
    VOXEL_UM = 10.0

    def __init__(self, codes, names, major, origin_um):
        self.codes = np.asarray(codes, dtype=np.int16)
        self.names = list(names)
        self.major = list(major)
        self.origin_um = np.asarray(origin_um, dtype=np.float64)
        self._name_to_code = {n: i for i, n in enumerate(self.names)}

    # -- construction / persistence ---------------------------------------------------------
    @classmethod
    def from_annotation(cls, grid: Grid, structures=None, annotation=None, margin_um=1000.0):
        """Cut a box (grid bounding box + margin, dv from 0) out of the annotation and map ids to
        parent-area codes. The box always stops at the midplane on ml (folded half).

        The ids are mapped plane by plane along ap, so the memory needed besides the annotation is little more
        than the result (2 bytes per voxel)."""
        if annotation is None or structures is None:
            from probe_loc import atlas as atlas_mod
            bg = atlas_mod.load_atlas()
            annotation = bg.annotation if annotation is None else annotation
            structures = ref_mod.load_structures(bg) if structures is None else structures
        lut = ref_mod.area_lookup_table(structures)
        ax = grid.axes_um()
        lo = np.array([ax[0][0] - margin_um, 0.0, ax[2][0] - margin_um])
        hi = np.array([ax[0][-1] + margin_um, ax[1][-1] + margin_um, ref_mod.CCF_MIDPLANE_ML_UM])
        shp = np.array(annotation.shape)
        i0 = np.clip(np.floor(lo / 10).astype(int), 0, shp - 1)
        i1 = np.clip(np.ceil(hi / 10).astype(int), 0, shp - 1)
        # index 570 = mirror of 569 (keeps points at the midplane inside)
        i1[2] = int(ref_mod.CCF_MIDPLANE_ML_UM // 10) + 1
        ids = annotation[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1, i0[2]:i1[2] + 1]
        # first pass: number the ids in the order in which they appear
        number_of, codes = {}, np.empty(ids.shape, np.int16)
        for k in range(ids.shape[0]):
            plane = np.asarray(ids[k])
            local, found = pd.factorize(plane.ravel())
            numbers = np.array([number_of.setdefault(int(u), len(number_of)) for u in found], np.int16)
            codes[k] = numbers[local].reshape(plane.shape)
        uniq = sorted(number_of)
        pa = [lut.at[int(u), "parent_area"] if int(u) in lut.index else ref_mod.VOID_AREA for u in uniq]
        names = [ref_mod.VOID_AREA] + sorted(set(pa) - {ref_mod.VOID_AREA})
        code_of = {n: i for i, n in enumerate(names)}
        major_of = {}
        for u, p in zip(uniq, pa):
            if int(u) in lut.index:
                major_of.setdefault(p, lut.at[int(u), "major_division"])
        major = [major_of.get(n, ref_mod.VOID_AREA) for n in names]
        # second pass: number -> code of the parent area
        code_of_number = np.empty(len(uniq), np.int16)
        code_of_number[[number_of[u] for u in uniq]] = [code_of[p] for p in pa]
        for k in range(len(codes)):
            codes[k] = code_of_number[codes[k]]
        return cls(codes, names, major, i0 * 10.0)

    def save(self, path):
        """Write a compressed ``.npz`` file."""
        np.savez_compressed(path, codes=self.codes, origin_um=self.origin_um,
                            names=np.array(json.dumps(self.names)), major=np.array(json.dumps(self.major)))

    @classmethod
    def load(cls, path):
        """Read a file written by :meth:`save`."""
        z = np.load(path, allow_pickle=False)
        return cls(z["codes"], json.loads(str(z["names"])), json.loads(str(z["major"])), z["origin_um"])

    # -- queries ---------------------------------------------------------------------------
    def code(self, name: str) -> int:
        """Code of a parent-area acronym (-1 if absent from this volume)."""
        return self._name_to_code.get(name, -1)

    def lookup(self, points_um: np.ndarray, fold: bool = True) -> np.ndarray:
        """Parent-area code at points (nearest 10 um voxel); 0 (void) outside the box."""
        p = np.asarray(points_um, dtype=np.float64)
        shape = p.shape[:-1]
        p = p.reshape(-1, 3).copy()
        if fold:
            p[:, 2] = ref_mod.fold_ml_ccf_um(p[:, 2])
        i = np.round((p - self.origin_um) / self.VOXEL_UM)
        ok = np.all(np.isfinite(i), axis=1)
        i = np.nan_to_num(i).astype(np.int64)
        shp = np.asarray(self.codes.shape)
        ok &= np.all((i >= 0) & (i < shp), axis=1)
        i = np.clip(i, 0, shp - 1)
        out = self.codes[i[:, 0], i[:, 1], i[:, 2]]
        return np.where(ok, out, 0).reshape(shape)

    def surface_along_lines(self, start_um: np.ndarray, direction: np.ndarray, step_um: float = 10.0,
                            max_um: float = 4000.0):
        """First in-brain point along each line (vectorised).

        Parameters
        ----------
        start_um : (L, 3) CCF um start points (above the brain, unfolded).
        direction : (L, 3) unit vectors (into the brain).

        Returns
        -------
        surface_um : (L, 3) midpoint between the last out-of-brain and the first in-brain sample
            (the midpoint of the crossing);
            NaN where no brain was met within ``max_um``.
        found : (L,) bool
        """
        start_um = np.asarray(start_um, dtype=np.float64)
        direction = np.asarray(direction, dtype=np.float64)
        n = int(np.ceil(max_um / step_um)) + 1
        t = np.arange(n) * step_um
        pts = start_um[:, None, :] + t[None, :, None] * direction[:, None, :]
        inb = self.lookup(pts) > 0
        found = inb.any(axis=1)
        k = np.argmax(inb, axis=1)
        tk = np.where(k > 0, (np.maximum(k, 1) - 0.5) * step_um, 0.0)
        surf = start_um + tk[:, None] * direction
        surf[~found] = np.nan
        return surf, found
