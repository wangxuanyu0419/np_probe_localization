# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""The atlas builder on synthetic reference insertions: a known linear field is reproduced where insertions are dense,
voxels without support stay wide, the exact leave-one-insertion-out subtraction equals a rebuild, trilinear
interpolation, save and load.
"""
from __future__ import annotations

import numpy as np

from probe_loc.ephys_atlas import build as B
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
