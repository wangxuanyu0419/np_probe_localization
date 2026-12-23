# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""The atlas builder on synthetic reference insertions: a known linear field is reproduced where insertions are dense,
voxels without support stay wide, the exact leave-one-insertion-out subtraction equals a rebuild (one insertion or
several, whole grid or a box), forked processes give the serial result, trilinear interpolation, save and load, and
the area volume cut from an annotation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from probe_loc.ephys_atlas import build as B
from probe_loc.ephys_atlas import grid as G
from probe_loc.ephys_atlas import synthetic as S


def _state(ra, **kw):
    p = B.BuildParams(**{**dict(bandwidth_um=150.0, cross_area_weight=1.0, shrink_kappa=0.5), **kw})
    return B.BuildState(None, S.synthetic_grid(), S.synthetic_areavol(), p, ra=ra)


def test_kernel_build_reproduces_linear_field():
    ra = S.synthetic_ref_arrays(n_side=5, spacing=200.0, noise=0.02)
    st = _state(ra, shrink_kappa=0.01)   # (almost) no shrinkage: test the kernel part alone
    at = st.atlas()
    # interior points between the insertions, inside the sampled depth range
    P = np.array([[4000.0, 2000.0, 4000.0], [3900.0, 1800.0, 4100.0], [4100.0, 2600.0, 3900.0]])
    m, sd, inside = at.predict(P)
    assert inside.all()
    assert np.allclose(m[0], P[:, 1] / 400.0, atol=0.15)        # field = dv / 400
    assert np.all(sd[0] < 0.8)


def test_unsupported_voxels_stay_wide():
    ra = S.synthetic_ref_arrays(n_side=3, spacing=200.0, noise=0.02)
    st = _state(ra)
    at = st.atlas()
    supported = np.array([[4000.0, 2000.0, 4000.0]])
    far = np.array([[3100.0, 2000.0, 3100.0]])                  # > 3 bandwidths from any insertion
    _, sd_s, _ = at.predict(supported)
    m_f, sd_f, _ = at.predict(far)
    ne_far = at.n_eff[0][at.grid.nearest_flat(far)[0]]
    assert float(ne_far[0]) < 1e-3
    # area-level total SD of the synthetic field (dv spans 1000-3400 um -> sd ~ 1.7)
    assert sd_f[0, 0] > 1.0 and sd_f[0, 0] > 2 * sd_s[0, 0]
    # its mean is the area mean, not an extrapolation of the local gradient
    assert abs(m_f[0, 0] - ra.y.mean()) < 0.3


def test_loio_subtraction_equals_explicit_rebuild():
    ra = S.synthetic_ref_arrays(n_side=3, spacing=250.0, noise=0.1, seed=3)
    for lam in (1.0, 0.3):
        st = _state(ra, cross_area_weight=lam)
        drop = ra.pids[4]
        loio = st.loio_atlas(drop)
        st2 = _state(S.subset_ref_arrays(ra, drop), cross_area_weight=lam)
        ref = st2.atlas()
        assert np.allclose(loio.mean, ref.mean, atol=1e-4)
        assert np.allclose(loio.sd, ref.sd, atol=1e-4)
        assert np.allclose(loio.n_eff, ref.n_eff, atol=1e-4)


def _same(a, b, **tol):
    for f in ("mean", "sd", "n_eff", "vox_area", "is_outside", "global_mean", "global_sd", "outside_mean",
              "outside_sd"):
        assert np.allclose(getattr(a, f), getattr(b, f), **tol), f


def _with_void(ra):
    """The same reference with channels outside the brain from three insertions, one of them without any other."""
    y = np.random.default_rng(5).normal(-5.0, 1.0, (60, 1))
    ra.void_y, ra.void_ins, ra.void_pids = y, np.repeat([0, 1, 2], 20), ["p1", "p4", "v"]
    return ra


def test_exclusion_of_several_insertions_equals_a_rebuild():
    ra = _with_void(S.synthetic_ref_arrays(n_side=3, spacing=250.0, noise=0.1, seed=3))
    st = _state(ra, cross_area_weight=0.3)
    drop = ["p4", "p1", "p7", "v"]
    left = ra
    for p in drop[:3]:
        left = S.subset_ref_arrays(left, p)
    keep = left.void_ins != left.void_pids.index("v")
    assert not keep.any()                                         # p1, p4 and v had all void channels
    left.void_y, left.void_ins, left.void_pids = left.void_y[keep], left.void_ins[keep], []
    out = st.loio_atlas(drop + ["unknown"])
    assert out.meta["loio_excluded_pids"] == drop + ["unknown"] and out.meta["loio_not_in_reference"] == ["unknown"]
    ref = _state(left, cross_area_weight=0.3).atlas()
    inside = ~out.is_outside
    for f in ("mean", "sd", "n_eff"):
        assert np.allclose(getattr(out, f)[:, inside], getattr(ref, f)[:, inside], atol=1e-5), f
    assert np.allclose(out.global_mean, ref.global_mean) and np.allclose(out.global_sd, ref.global_sd)
    # two of the three insertions with void channels: the outside distribution is that of the third one
    out = st.loio_atlas(["p1", "v"])
    left = S.subset_ref_arrays(ra, "p1")
    keep = left.void_ins == left.void_pids.index("p4")
    left.void_y, left.void_ins, left.void_pids = left.void_y[keep], np.zeros(20, int), ["p4"]
    _same(out, _state(left, cross_area_weight=0.3).atlas(), atol=1e-5)
    _same(st.loio_atlas(["p4"]), st.loio_atlas("p4"), rtol=0, atol=0)          # a list of one, and one id


def test_left_out_atlas_of_a_box():
    st = _state(_with_void(S.synthetic_ref_arrays(n_side=3, spacing=250.0, noise=0.1)), cross_area_weight=0.3)
    box = st.grid.sub_grid((3510.0, 800.0, 3700.0), (4400.0, 2650.0, 4300.0))
    assert box == G.Grid((3500.0, 800.0, 3700.0), 100.0, (10, 20, 7))
    whole, part = st.loio_atlas(["p2", "p4"]), st.loio_atlas(["p2", "p4"], grid=box)
    vox = st.grid.flat_indices_of(box)
    assert np.array_equal(st.grid.centres_um()[vox], box.centres_um())
    for f in ("mean", "sd", "n_eff"):
        assert np.allclose(getattr(part, f), getattr(whole, f)[:, vox], atol=1e-6), f
    P = np.random.default_rng(0).uniform((3500.0, 800.0, 3700.0), (4400.0, 2700.0, 4300.0), (50, 3))
    assert np.allclose(part.predict(P)[0], whole.predict(P)[0], atol=1e-5)
    with pytest.raises(ValueError, match="not made of voxels"):
        st.grid.flat_indices_of(G.Grid((3550.0, 800.0, 3700.0), 100.0, (2, 2, 2)))
    with pytest.raises(ValueError, match="not made of voxels"):
        st.grid.flat_indices_of(G.Grid((3500.0, 800.0, 3700.0), 100.0, (99, 2, 2)))


def test_parallel_equals_serial():
    ra = S.synthetic_ref_arrays(n_side=3, spacing=250.0, noise=0.1, seed=2)
    p = B.BuildParams(bandwidth_um=300.0, shrink_kappa=0.5)
    serial, forked = (B.BuildState(None, S.synthetic_grid(), S.synthetic_areavol(), p, ra=ra, procs=n) for n in (1, 3))
    for f in ("U", "M1", "M2", "Q"):
        assert np.allclose(getattr(serial.tot, f), getattr(forked.tot, f), rtol=1e-12, atol=1e-12), f
    k = 10                                                        # results come back in order, closures work
    assert list(B.fork_map(lambda x: x * k, range(20), 3)) == list(range(0, 200, 10))


def test_small_blocks_do_not_change_the_result(monkeypatch):
    ra = S.synthetic_ref_arrays(n_side=2, spacing=250.0, noise=0.1)
    a = _state(ra).atlas()
    monkeypatch.setattr(B, "BLOCK_VOXELS", 37)
    monkeypatch.setattr(B, "FINAL_VOXELS", 101)
    _same(_state(ra).atlas(), a, atol=1e-6)


def test_brainwide_grid():
    g = G.brainwide_v1_grid()
    assert g == G.region_grid("brainwide_v1") and list(G.REGIONS)[0] == "brainwide_v1"
    assert g.origin_um == (0.0, 0.0, 0.0) and g.shape == (133, 81, 58) and g.step_um == 100.0
    # the centres of all 10 um voxels of the folded CCF box lie inside, and so does the midplane
    corners = np.array([[0.0, 0.0, 0.0], [13190.0, 7990.0, 5695.0]])
    assert g.trilinear(corners)[2].all()
    frontal = G.Grid((2100.0, 300.0, 3700.0), 100.0, (29, 73, 21))            # the grid of frontal_v1
    assert np.array_equal(g.centres_um()[g.flat_indices_of(frontal)], frontal.centres_um())
    with pytest.raises(ValueError, match="unknown region"):
        G.region_grid("elsewhere")


def test_points_outside_the_box():
    """Above the box: outside distribution. Beside, behind or below it: global in-brain distribution."""
    at = S.synthetic_atlas()
    P = np.array([[4000.0, -50.0, 4000.0], [2900.0, 2000.0, 4000.0], [5100.0, 2000.0, 4000.0],
                  [4000.0, 4100.0, 4000.0], [4000.0, 2000.0, 2900.0]])
    m, sd, inside = at.predict(P, fold=False)
    assert not inside.any()
    assert np.allclose(m[:, 0], -5.0) and np.allclose(m[:, 1:], 0.0) and np.allclose(sd[:, 1:], 3.0)


def _old_codes(ids, lut):
    """The first implementation of ``AreaVolume.from_annotation``: one ``np.unique`` over all voxels."""
    uniq, inv = np.unique(ids, return_inverse=True)
    pa = [lut.at[int(u), "parent_area"] if int(u) in lut.index else "void" for u in uniq]
    names = ["void"] + sorted(set(pa) - {"void"})
    major_of = {}
    for u, p in zip(uniq, pa):
        if int(u) in lut.index:
            major_of.setdefault(p, lut.at[int(u), "major_division"])
    codes = np.array([names.index(p) for p in pa], np.int16)[np.asarray(inv).reshape(ids.shape)]
    return codes, names, [major_of.get(n, "void") for n in names]


def test_area_volume_by_planes_equals_one_unique():
    """A small annotation with large ids, an id without structure (77) and layers to merge."""
    from probe_loc.ephys_atlas import reference as R
    big = 312782546
    rows = [(997, "root", "root", [997]), (315, "Isocortex", "Isocortex", [997, 315]),
            (big, "VISa", "Anterior area", [997, 315, big]), (big + 4, "VISa1", "Anterior area, layer 1",
                                                              [997, 315, big, big + 4]),
            (big + 8, "VISa2/3", "Anterior area, layer 2/3", [997, 315, big, big + 8]),
            (477, "STR", "Striatum", [997, 477]), (672, "CP", "Caudoputamen", [997, 477, 672])]
    st = pd.DataFrame([dict(id=i, acronym=a, name=n, path=p, parent=p[-2] if len(p) > 1 else -1)
                       for i, a, n, p in rows]).set_index("id")
    rng = np.random.default_rng(0)
    ann = rng.choice(np.array([0, 0, 997, big + 4, big + 8, 672, 77], np.uint32), size=(60, 50, 600))
    ann[:20] = 0                                                  # planes without brain first
    grid = G.Grid((200.0, 100.0, 5500.0), 100.0, (3, 3, 3))
    av = G.AreaVolume.from_annotation(grid, st, ann, margin_um=100.0)
    lo = (av.origin_um / 10).astype(int)
    box = ann[tuple(slice(o, o + n) for o, n in zip(lo, av.codes.shape))]
    codes, names, major = _old_codes(box, R.area_lookup_table(st))
    assert av.names == names == ["void", "CP", "VISa", "root"] and av.major == major
    assert av.codes.dtype == np.int16 and np.array_equal(av.codes, codes)


def test_trilinear_reproduces_linear_function():
    g = S.synthetic_grid()
    C = g.centres_um()
    vals = (0.001 * C[:, 0] - 0.002 * C[:, 1] + 0.003 * C[:, 2])[None]
    rng = np.random.default_rng(1)
    P = np.c_[rng.uniform(3000, 5000, 20), rng.uniform(0, 4000, 20), rng.uniform(3000, 5000, 20)]
    idx, w, inside = g.trilinear(P)
    assert inside.all() and np.allclose(w.sum(1), 1)
    got = np.einsum("fpk,pk->fp", vals[:, idx], w)[0]
    assert np.allclose(got, 0.001 * P[:, 0] - 0.002 * P[:, 1] + 0.003 * P[:, 2], atol=1e-6)


def test_save_load_roundtrip(tmp_path):
    at = S.synthetic_atlas()
    at.meta = dict(note="synthetic")
    meta = at.save(str(tmp_path / "a.npz"))
    assert meta["npz_bytes"] > 0
    at2 = B.load_atlas(str(tmp_path / "a.npz"))
    assert at2.features == at.features and at2.grid == at.grid
    assert np.allclose(at2.mean, at.mean) and np.allclose(at2.sd, at.sd)
