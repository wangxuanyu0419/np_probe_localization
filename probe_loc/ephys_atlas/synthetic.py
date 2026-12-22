# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Synthetic atlases and recordings with known truth. Nothing here is measured data.

Two parts:

* small fixtures for the unit tests (``synthetic_areavol``, ``synthetic_atlas``, ``synthetic_ref_arrays`` ...);
* the demo (:func:`write_demo_inputs`, used by ``examples/synthetic_demo.py``): an invented brain region with five
  invented areas, a reference atlas built with the real builder from simulated single-shank insertions, and a
  simulated four-shank recording at a known position that differs from the plan.

The areas, their borders and all feature values of the demo are invented. The demo shows that the software runs
and what it writes. It is no evidence of how accurate the method is in a real brain.
"""
from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
import pandas as pd

from ..channel_map import wiring as W
from . import build as B
from . import localize as L
from .grid import AreaVolume, Grid

# =============================================================================================
# Small fixtures for the unit tests
# =============================================================================================
# Synthetic region: CCF ap 3000-5000, dv 0-4000, ml 3000-5000 um (below the 5695 um fold plane).
ORIGIN = (3000.0, 0.0, 3000.0)
SURFACE_DV_UM = 1000.0


def synthetic_areavol(two_areas=False):
    """SYNTHETIC area volume: void above dv = 1000 um, area 'X' below (optionally 'Y' for
    ml > 4000 um), 10 um voxels over the synthetic region."""
    shape = (201, 401, 201)
    codes = np.zeros(shape, np.int16)
    codes[:, int(SURFACE_DV_UM / 10):, :] = 1
    names, major = ["void", "X"], ["void", "Isocortex"]
    if two_areas:
        codes[:, int(SURFACE_DV_UM / 10):, 101:] = 2
        names.append("Y")
        major.append("Isocortex")
    return AreaVolume(codes, names, major, np.array(ORIGIN))


def synthetic_grid(step=100.0):
    """Atlas grid over the synthetic region."""
    return Grid(ORIGIN, step, (int(2000 / step) + 1, int(4000 / step) + 1, int(2000 / step) + 1))


def field(P):
    """SYNTHETIC smooth feature fields (F = 4) of position P (..., 3) in CCF um."""
    ap, dv, ml = P[..., 0], P[..., 1], P[..., 2]
    return np.stack([dv / 400.0, (ap - 4000.0) / 300.0, (ml - 4000.0) / 300.0,
                     np.sin(dv / 250.0) + 0.002 * (ap - 4000.0)], axis=-1)


def synthetic_atlas(grid=None, sd=0.3):
    """SYNTHETIC EphysAtlas whose mean equals ``field`` at every voxel (outside = constant)."""
    grid = grid or synthetic_grid()
    C = grid.centres_um()
    m = field(C).T.astype(np.float32)
    outside = C[:, 1] < SURFACE_DV_UM
    m[:, outside] = -5.0
    F = m.shape[0]
    return B.EphysAtlas(grid=grid, features=[f"f{i}" for i in range(F)], mean=m,
                        sd=np.full_like(m, sd), n_eff=np.ones_like(m), vox_area=(~outside).astype(np.int16),
                        is_outside=outside, area_names=["void", "X"], global_mean=np.zeros(F),
                        global_sd=np.full(F, 3.0), outside_mean=np.full(F, -5.0), outside_sd=np.full(F, sd))


def synthetic_ref_arrays(n_side=4, spacing=300.0, noise=0.05, seed=0, centre=(4000.0, 4000.0),
                         feature=lambda P: P[:, 1] / 400.0):
    """SYNTHETIC reference: vertical NP1-like insertions (20 um channel pitch, 2400 um long) on an
    n_side x n_side lattice around ``centre`` (ap, ml), one feature = ``feature`` + noise."""
    rng = np.random.default_rng(seed)
    pos, ins, y = [], [], []
    offs = (np.arange(n_side) - (n_side - 1) / 2) * spacing
    k = 0
    for a in offs:
        for m in offs:
            dv = np.arange(SURFACE_DV_UM, SURFACE_DV_UM + 2400, 20.0)
            P = np.c_[np.full_like(dv, centre[0] + a), dv, np.full_like(dv, centre[1] + m)]
            pos.append(P)
            y.append(feature(P) + noise * rng.standard_normal(len(dv)))
            ins.append(np.full(len(dv), k))
            k += 1
    pos, y, ins = np.vstack(pos), np.concatenate(y)[:, None], np.concatenate(ins)
    return B.RefArrays(pos=pos, y=y, valid=np.isfinite(y), area_code=np.ones(len(y), np.int64),
                       div_code=np.zeros(len(y), np.int64), ins=ins, pids=[f"p{i}" for i in range(k)],
                       features=["f0"], div_names=["Isocortex"], void_y=np.full((5, 1), -5.0),
                       void_ins=np.zeros(5, np.int64), void_pids=["p0"])


def subset_ref_arrays(ra, drop_pid):
    """The same reference without one insertion (renumbered), for the explicit LOIO rebuild."""
    i = ra.pids.index(drop_pid)
    keep = ra.ins != i
    new_ins = ra.ins[keep]
    new_ins = np.where(new_ins > i, new_ins - 1, new_ins)
    vkeep = np.ones(len(ra.void_ins), bool)
    vp = list(ra.void_pids)
    vins = ra.void_ins.copy()
    if drop_pid in vp:
        j = vp.index(drop_pid)
        vkeep = vins != j
        vins = np.where(vins > j, vins - 1, vins)
        vp.pop(j)
    return B.RefArrays(pos=ra.pos[keep], y=ra.y[keep], valid=ra.valid[keep], area_code=ra.area_code[keep],
                       div_code=ra.div_code[keep], ins=new_ins, pids=[p for p in ra.pids if p != drop_pid],
                       features=ra.features, div_names=ra.div_names, void_y=ra.void_y[vkeep],
                       void_ins=vins[vkeep], void_pids=vp)


# =============================================================================================
# Demo
# =============================================================================================
#: Demo region: CCF um of the first voxel (ap, dv, ml) and extent in um.
DEMO_ORIGIN_UM = (3400.0, 0.0, 3500.0)
DEMO_EXTENT_UM = (2000.0, 6000.0, 2100.0)
#: Invented areas from the surface down: name, division (only used for the figure colours and the coarse classes),
#: thickness (um), then the mean AP-band RMS (dB re 1 V), log10 spike rate (spikes/s) and spike polarity.
DEMO_AREAS = (
    ("area_A", "Isocortex", 1200.0, -99.0, 0.6, 0.10),
    ("target", "Isocortex", 1100.0, -97.5, 0.9, 0.30),
    ("area_B", "OLF", 1100.0, -100.0, 0.3, 0.00),
    ("tract", "fiber tracts", 250.0, -103.0, -0.4, -0.30),
    ("area_C", "STR", np.inf, -98.5, 0.7, 0.20),
)
DEMO_TARGET = "target"
DEMO_FEATURES = ("rms_ap_db", "spike_rate_log10", "polarity")
DEMO_OUTSIDE_MEAN = np.array([-106.0, -0.9, 0.0])
#: SD between neighbouring channels, and SD of the offset of a whole insertion.
DEMO_CHANNEL_SD = np.array([1.0, 0.30, 0.30])
DEMO_INSERTION_SD = np.array([1.0, 0.15, 0.10])
DEMO_ANIMAL = "demo"
DEMO_SWEEP = "synthetic"
#: Surgical plan of the demo (an animal file, see configs/animals/README.md).
DEMO_CONFIG = dict(animal_id=DEMO_ANIMAL, probe_center_AP_mm=1.0, probe_center_ML_mm=1.2,
                   insertion_depth_mm_recorded=3.6, hemisphere="right",
                   insertion=dict(pitch_deg=0.0, roll_deg=0.0))
#: True placement minus plan, in the order of ``localize.PARAM_NAMES``: about one prior SD per parameter.
DEMO_TRUE_MINUS_PLAN = dict(ap_um=150.0, ml_um=-100.0, yaw_deg=3.0, pitch_deg=1.5, roll_deg=-1.0,
                            tip_depth_um=-350.0, depth_scale=0.0)


def demo_surface_dv_um(ml_um):
    """Height (CCF dv, um) of the invented brain surface: slightly tilted along ML."""
    return 700.0 + 0.08 * (5600.0 - np.asarray(ml_um, dtype=float))


def demo_area_codes(points_um):
    """Area code (0 = outside the brain, 1.. = ``DEMO_AREAS``) of points (..., 3) in CCF um."""
    P = np.asarray(points_um, dtype=float)
    depth = P[..., 1] - demo_surface_dv_um(P[..., 2])
    tilt = 0.25 * (P[..., 2] - 4550.0) + 0.20 * (P[..., 0] - 4400.0)      # borders are tilted planes
    code = np.where(depth >= 0, 1, 0)
    border = 0.0
    for k, area in enumerate(DEMO_AREAS[:-1]):
        border += area[2]
        code = np.where((depth >= 0) & (depth >= border + tilt), k + 2, code)
    return code


def demo_expected_features(points_um):
    """Expected feature values (..., 3) at points in CCF um: a constant per area plus a weak depth gradient."""
    P = np.asarray(points_um, dtype=float)
    code = demo_area_codes(P)
    means = np.vstack([DEMO_OUTSIDE_MEAN, [a[3:] for a in DEMO_AREAS]])
    slope = np.array([0.3, 0.05, 0.0])                                    # per mm of depth
    out = means[code]
    return out + np.where(code[..., None] > 0, slope * (P[..., 1:2] - 3000.0) / 1000.0, 0.0)


def demo_area_volume() -> AreaVolume:
    """The invented areas as a 10 um volume."""
    axes = [DEMO_ORIGIN_UM[a] + 10.0 * np.arange(int(DEMO_EXTENT_UM[a] / 10) + 1) for a in range(3)]
    dv, ml = np.meshgrid(axes[1], axes[2], indexing="ij")
    codes = np.empty([len(a) for a in axes], np.int16)
    for i, ap in enumerate(axes[0]):
        codes[i] = demo_area_codes(np.stack([np.full(dv.shape, ap), dv, ml], -1))
    return AreaVolume(codes, ["void"] + [a[0] for a in DEMO_AREAS], ["void"] + [a[1] for a in DEMO_AREAS],
                      np.array(DEMO_ORIGIN_UM))


def demo_atlas(areavol: AreaVolume, seed: int = 0, n_side: int = 8):
    """Reference atlas built with the real builder from ``n_side`` x ``n_side`` simulated insertions.

    The insertions are vertical, with one site every 20 um, the channel noise of ``DEMO_CHANNEL_SD`` and one random
    offset per insertion (``DEMO_INSERTION_SD``).
    """
    rng = np.random.default_rng(seed)
    grid = Grid(DEMO_ORIGIN_UM, 100.0, tuple(int(e / 100) + 1 for e in DEMO_EXTENT_UM))
    dv = np.arange(0.0, DEMO_EXTENT_UM[1] + 1, 20.0)
    lattice = [DEMO_ORIGIN_UM[a] + DEMO_EXTENT_UM[a] * (np.arange(n_side) + 0.5) / n_side for a in (0, 2)]
    pos, y, ins = [], [], []
    for k, (ap, ml) in enumerate((a, m) for a in lattice[0] for m in lattice[1]):
        P = np.c_[np.full(len(dv), ap), dv, np.full(len(dv), ml)]
        pos.append(P)
        y.append(demo_expected_features(P) + rng.standard_normal(3) * DEMO_INSERTION_SD
                 + rng.standard_normal((len(dv), 3)) * DEMO_CHANNEL_SD)
        ins.append(np.full(len(dv), k))
    pos, y, ins = np.vstack(pos), np.vstack(y), np.concatenate(ins)
    code = demo_area_codes(pos)
    brain = code > 0
    divisions = sorted({a[1] for a in DEMO_AREAS})
    div = np.array([-1] + [divisions.index(a[1]) for a in DEMO_AREAS])
    pids = [f"synthetic{k:02d}" for k in range(n_side ** 2)]
    ra = B.RefArrays(pos=pos[brain], y=y[brain], valid=np.ones((brain.sum(), 3), bool), area_code=code[brain],
                     div_code=div[code[brain]], ins=ins[brain], pids=pids, features=list(DEMO_FEATURES),
                     div_names=divisions, void_y=y[~brain], void_ins=ins[~brain], void_pids=pids)
    lo, hi = np.quantile(y, [0.005, 0.995], axis=0)
    meta = dict(name="synthetic_demo", note="Synthetic. Not a brain atlas.",
                builder_params=dataclasses.asdict(B.BuildParams()), n_reference_insertions=len(pids),
                clip_bounds={f: (float(lo[j]), float(hi[j])) for j, f in enumerate(DEMO_FEATURES)},
                area_volume_file="synthetic_area_volume.npz")
    return B.BuildState(None, grid, areavol, B.BuildParams(), ra=ra).atlas(meta)


def demo_plan_and_truth():
    """(plan dict, true parameter vector) in ``localize.PARAM_NAMES`` order."""
    from .pipeline import plan_from_config
    plan = plan_from_config(DEMO_CONFIG)
    return plan, np.array([plan[p] + DEMO_TRUE_MINUS_PLAN[p] for p in L.PARAM_NAMES])


def demo_site_positions(theta, areavol, sites=None):
    """CCF positions (n, 3) of probe sites (default: all 5120) for one placement of the demo probe."""
    sites = W.site_table() if sites is None else sites
    pos, _, _ = L.site_positions(np.atleast_2d(theta), sites["shank"].to_numpy(), sites["y_um"].to_numpy(float),
                                 L.ProbeLayout.np2014(), areavol)
    return pos[0]


def demo_recording(areavol: AreaVolume, seed: int = 1, n_recordings: int = 8) -> pd.DataFrame:
    """Simulated feature table of a depth sweep at the true position.

    ``n_recordings`` recordings with the presets "All Shanks 1-96", "97-192" ...; columns and units as written by
    ``probe-loc features``. The values are the expected features at the true site positions, one random offset for
    the whole probe and independent noise per channel.
    """
    rng = np.random.default_rng(seed)
    _, theta = demo_plan_and_truth()
    sites = W.site_table().set_index(["shank", "electrode"])
    offset = rng.standard_normal(3) * DEMO_INSERTION_SD
    tables = []
    for b in range(n_recordings):
        m = W.all_shanks_preset(W.PRESET_STARTS[b])
        st = sites.loc[list(zip(m["shank"], m["electrode"]))].reset_index()
        v = demo_expected_features(demo_site_positions(theta, areavol, st)) + offset
        v = v + rng.standard_normal(v.shape) * DEMO_CHANNEL_SD
        tables.append(pd.DataFrame(dict(
            animal=DEMO_ANIMAL, sweep=DEMO_SWEEP, nwb_file=f"synthetic_{b}.nwb", bank=b, repeat=0,
            channel_index=np.arange(len(st)), shank=st["shank"], column=st["column"], x_um=st["x_um"],
            y_um=st["y_um"], channel_labels=0, rms_ap=10.0 ** (v[:, 0] / 20.0),
            spike_count=np.clip(10.0 ** v[:, 1] - 0.1, 0.0, None), polarity=np.clip(v[:, 2], -1.0, 1.0))))
    return pd.concat(tables, ignore_index=True)


def write_demo_inputs(folder: str, seed: int = 0) -> dict:
    """Write all inputs of the demo and return their paths.

    Returns
    -------
    dict with ``atlas_npz``, ``config_dir`` and ``features_dir``, to be passed to ``pipeline.PipelineSettings`` or
    to the options ``--atlas``, ``--config-dir`` and ``--features-dir`` of ``probe-loc localize``.
    """
    paths = dict(atlas_npz=os.path.join(folder, "atlas", "synthetic_atlas.npz"),
                 config_dir=os.path.join(folder, "configs"), features_dir=os.path.join(folder, "features"))
    for d in (os.path.join(folder, "atlas"), paths["config_dir"], os.path.join(paths["features_dir"], DEMO_ANIMAL)):
        os.makedirs(d, exist_ok=True)
    areavol = demo_area_volume()
    atlas = demo_atlas(areavol, seed)
    areavol.save(os.path.join(folder, "atlas", atlas.meta["area_volume_file"]))
    atlas.save(paths["atlas_npz"])
    with open(os.path.join(paths["config_dir"], DEMO_ANIMAL + ".json"), "w") as fh:
        json.dump(DEMO_CONFIG, fh, indent=2)
    demo_recording(areavol, seed + 1).to_parquet(
        os.path.join(paths["features_dir"], DEMO_ANIMAL, f"{DEMO_ANIMAL}_{DEMO_SWEEP}_channels.parquet"))
    return paths
