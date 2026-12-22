# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""``probe_loc.ephys_atlas.localize`` with a synthetic atlas and area volume.

* The forward model follows the conventions of the package: depth = depth_scale * (tip_depth - height), pitch > 0 moves
  the deep sites anterior, roll > 0 to larger ml index, yaw 0 spaces the shanks along ml.
* A known shift of the plan is recovered when the observation is the atlas itself.
* Depth references: identical for a single shank; "first_contact" and "centre" keep the comb rigid on a sloped surface.
"""
from __future__ import annotations

import numpy as np
import pytest

from probe_loc import trajectory
from probe_loc.ephys_atlas import localize as L
from probe_loc.ephys_atlas import synthetic as S
from probe_loc.ephys_atlas.grid import AreaVolume

# a placement inside the synthetic region (package convention, hemisphere +1):
# ccf ap = 5400 - 1400 = 4000, ccf ml = 5739 - 1739 = 4000
TRUE = dict(ap_um=1400.0, ml_um=1739.0, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0,
            tip_depth_um=2000.0, depth_scale=1.0)


def _theta(d):
    return np.array([[d[p] for p in L.PARAM_NAMES]])


def test_forward_model_vertical_and_depth():
    av = S.synthetic_areavol()
    depth = np.array([0.0, 500.0, 2000.0])
    pos, dfs, found = L.site_positions(_theta(TRUE), np.zeros(3, int), depth, L.ProbeLayout.single_shank(), av)
    assert found.all()
    assert np.allclose(pos[0, :, 0], 4000.0) and np.allclose(pos[0, :, 2], 4000.0)
    # surface at dv 1000 um (+- half a 20 um step); site at ypos = tip_depth sits on the surface
    assert np.allclose(pos[0, 2, 1], S.SURFACE_DV_UM, atol=15.0)
    assert np.allclose(pos[0, :, 1] - pos[0, 2, 1], 2000.0 - depth)
    th = dict(TRUE, depth_scale=0.9)
    _, dfs2, _ = L.site_positions(_theta(th), np.zeros(3, int), depth, L.ProbeLayout.single_shank(), av)
    assert np.allclose(dfs2[0], 0.9 * (2000.0 - depth))


def test_angle_conventions_match_trajectory():
    av = S.synthetic_areavol()
    lay = L.ProbeLayout.single_shank()
    p0, _, _ = L.site_positions(_theta(TRUE), [0], [0.0], lay, av)
    pp, _, _ = L.site_positions(_theta(dict(TRUE, pitch_deg=5.0)), [0], [0.0], lay, av)
    pr, _, _ = L.site_positions(_theta(dict(TRUE, roll_deg=5.0)), [0], [0.0], lay, av)
    assert pp[0, 0, 0] < p0[0, 0, 0] - 50      # pitch > 0: tip anterior (smaller ccf ap)
    assert pr[0, 0, 2] > p0[0, 0, 2] + 50      # roll > 0: tip towards larger ml index
    pos, _, _ = L.site_positions(_theta(TRUE), [0, 3], [0.0, 0.0], L.ProbeLayout.np2014(), av)
    assert np.allclose(pos[0, 1, 2] - pos[0, 0, 2], 750.0) and np.allclose(pos[0, 1, 0], pos[0, 0, 0])


def test_localisation_recovers_known_shift_when_observation_is_atlas():
    av = S.synthetic_areavol()
    atlas = S.synthetic_atlas(sd=0.3)
    lay = L.ProbeLayout.single_shank()
    depth = np.arange(50.0, 2400.0, 100.0)
    pos, _, _ = L.site_positions(_theta(TRUE), np.zeros(len(depth), int), depth, lay, av)
    mu, _, _ = atlas.predict(pos[0])
    obs = L.Observation(values=mu.T.astype(float), shank_id=np.zeros(len(depth), int), depth_um=depth,
                        features=list(atlas.features))
    plan = dict(TRUE, ap_um=TRUE["ap_um"] + 250.0, ml_um=TRUE["ml_um"] - 150.0,
                tip_depth_um=TRUE["tip_depth_um"] + 250.0)
    res = L.localize(obs, atlas, av, plan, layout=lay, fixed=("yaw_deg",), nuisance="none",
                     temperature=1.0, n_per_stage=(1500, 1000, 1000, 1000), n_area_draws=50, seed=3)
    m = res["mean_theta"]
    # ap_um / ml_um are taken at the CCF top (dv = 0) and trade off against pitch / roll, and tip
    # depth trades off against depth scale, so the recovered SITE POSITIONS are what is tested
    pe, _, _ = L.site_positions(m[None], np.zeros(len(depth), int), depth, lay, av)
    pp, _, _ = L.site_positions(_theta(plan), np.zeros(len(depth), int), depth, lay, av)
    err = np.linalg.norm(pe[0] - pos[0], axis=1)
    err_plan = np.linalg.norm(pp[0] - pos[0], axis=1)
    assert np.median(err_plan) > 300                 # the plan really is off
    assert np.median(err) < 60
    assert np.all(np.abs((pe[0] - pos[0]).mean(0)) < 60)   # AP, DV and ML of the centroid
    P = res["area_prob"]
    assert np.allclose(P.sum(1), 1.0)
    assert P.shape == (len(depth), len(av.names))


SLOPE = 0.4     # synthetic surface dv rises 0.4 um per um of ccf ml (300 um over the 750 um comb)


def _sloped_areavol():
    """SYNTHETIC area volume like ``S.synthetic_areavol`` but with the surface at
    dv = 1000 + SLOPE * (ccf_ml - 3000) um (deeper at larger ccf ml)."""
    shape = (201, 401, 201)
    codes = np.zeros(shape, np.int16)
    for j in range(shape[2]):
        codes[:, int(round((S.SURFACE_DV_UM + SLOPE * 10.0 * j) / 10.0)):, j] = 1
    return AreaVolume(codes, ["void", "X"], ["void", "Isocortex"], np.array(S.ORIGIN))


def test_single_shank_bit_identical_in_all_depth_reference_modes():
    rng = np.random.default_rng(0)
    th = _theta(TRUE).repeat(20, 0)
    th[:, 3] += rng.normal(0, 5, 20)       # pitch
    th[:, 4] += rng.normal(0, 5, 20)       # roll
    th[:, 5] += rng.normal(0, 200, 20)     # tip depth
    th[:, 6] = rng.uniform(0.9, 1.1, 20)   # depth scale
    depth = np.arange(0.0, 3000.0, 50.0)
    lay = L.ProbeLayout.single_shank()
    for av in (S.synthetic_areavol(), _sloped_areavol()):
        out = {m: L.site_positions(th, np.zeros(len(depth), int), depth, lay, av, depth_reference=m)
               for m in L.DEPTH_REFERENCES}
        for m in L.DEPTH_REFERENCES:
            assert np.array_equal(out[m][0], out["per_shank"][0]), m
            assert np.array_equal(out[m][1], out["per_shank"][1]), m


@pytest.mark.parametrize("mode", ["first_contact", "centre"])
def test_rigid_comb_tips_coplanar_at_zero_pitch_roll(mode):
    av = _sloped_areavol()
    lay = L.ProbeLayout.np2014()
    sh = np.arange(4)
    pos, below, found, surf = L.site_positions(_theta(TRUE), sh, np.zeros(4), lay, av, depth_reference=mode,
                                               return_surface=True)
    assert found.all()
    assert np.ptp(pos[0, :, 1]) < 1e-6                     # the four lowest sites share one dv
    pos0, below0, _ = L.site_positions(_theta(TRUE), sh, np.zeros(4), lay, av, depth_reference="per_shank")
    # per_shank: each tip sits tip_depth below its own surface -> tips follow the 300 um slope
    assert np.allclose(np.diff(pos0[0, :, 1]), SLOPE * 250.0, atol=25.0)
    assert np.allclose(below0[0], TRUE["tip_depth_um"])
    # rigid comb: the surface heights above the lowest electrode follow the slope (deeper surface
    # -> less tissue above the tip); the in-brain depth of each tip equals its surface height
    h = surf["surface_height_um"][0]
    assert np.allclose(np.diff(h), -SLOPE * 250.0, atol=25.0)
    assert np.allclose(below[0], h)
    if mode == "first_contact":                              # shank 0 meets the brain first
        assert np.isclose(h[0], TRUE["tip_depth_um"]) and np.isclose(pos[0, 0, 1], pos0[0, 0, 1])
    else:                                                    # centre line between shanks 1 and 2
        assert np.isclose(h[1:3].mean(), TRUE["tip_depth_um"], atol=25.0)


def test_rigid_comb_tilt_moves_tips_together():
    """With pitch / roll the rigid comb keeps the tips on one line perpendicular to the insertion
    axis: tip positions differ only along the shank axis (250 um steps), on any surface."""
    av = _sloped_areavol()
    th = _theta(dict(TRUE, pitch_deg=4.0, roll_deg=-3.0))
    pos, _, _ = L.site_positions(th, np.arange(4), np.zeros(4), L.ProbeLayout.np2014(), av)
    ins_dir, shank_axis = trajectory.compute_rigid_axes(th[:, 2], th[:, 3], th[:, 4])
    d = np.diff(pos[0], axis=0)
    assert np.allclose(d @ ins_dir[0], 0.0, atol=1e-6)
    assert np.allclose(d @ shank_axis[0], 250.0)


def test_support_fraction_synthetic():
    inside = np.array([[True, True, False, False], [False, False, False, False]])
    inb = np.array([[True, True, True, False], [False, False, False, False]])
    f = L.support_fraction(inside, inb)
    assert np.allclose(f, [2 / 3, 1.0])                     # no in-brain bin -> nothing to support
    f2 = L.support_fraction(inside, inb, scored=np.array([True, True, False, True]))
    assert np.allclose(f2, [1.0, 1.0])
