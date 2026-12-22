# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""``probe_loc.ephys_atlas.reference``: coordinate conversions, the fold onto one hemisphere, feature transforms and the
parser of the IBL quality-control list (which must not execute the file). All inputs are synthetic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from probe_loc.ephys_atlas import reference as R


def test_ibl_ccf_roundtrip_and_bregma():
    rng = np.random.default_rng(0)
    x, y, z = rng.uniform(-4e-3, 4e-3, (3, 50))
    ap, dv, ml = R.ibl_xyz_m_to_ccf_um(x, y, z)
    x2, y2, z2 = R.ccf_um_to_ibl_xyz_m(ap, dv, ml)
    assert np.allclose([x, y, z], [x2, y2, z2], atol=1e-12)
    # bregma itself
    assert np.allclose(R.ibl_xyz_m_to_ccf_um(0, 0, 0), (5400, 332, 5739))
    # anterior (+y) -> smaller ccf ap; dorsal (+z) -> smaller ccf dv; +x -> larger ccf ml (verified)
    a1, d1, m1 = R.ibl_xyz_m_to_ccf_um(1e-3, 1e-3, 1e-3)
    assert a1 == pytest.approx(4400) and d1 == pytest.approx(-668) and m1 == pytest.approx(6739)


def test_package_convention_roundtrip_matches_atlas_py():
    from probe_loc import atlas as A
    ap, ml, dv = 1500.0, 700.0, 2500.0
    c = R.package_bregma_to_ccf_um(ap, ml, dv, hemisphere_sign=1.0)
    v = A.bregma_to_ccf_voxel(ap, ml, dv)
    assert np.allclose(c, np.array(v) * A.VOXEL_UM)
    ap2, dv2, ml2 = R.ccf_um_to_package_bregma(*c)
    assert np.allclose([ap2, dv2, ml2], [ap, dv, ml])


def test_fold_is_mirror_about_midplane():
    ml = np.array([3000.0, 5695.0, 5739.0, 8000.0])
    f = R.fold_ml_ccf_um(ml)
    assert np.all(f <= R.CCF_MIDPLANE_ML_UM)
    assert np.allclose(f, [3000.0, 5695.0, 2 * 5695.0 - 5739.0, 2 * 5695.0 - 8000.0])
    assert np.allclose(R.fold_ml_ccf_um(f), f)          # idempotent


def test_convention_difference_is_twice_bregma_offset():
    d = R.convention_difference_um(700.0)
    assert d["difference_ml_um"] == pytest.approx(2 * (5739.0 - 5695.0))
    assert d["difference_ap_um"] == 0 and d["difference_dv_um"] == 0


def test_transform_features_synthetic():
    raw = pd.DataFrame(dict(rms_ap=[1e-5, 1e-4], spike_count=[0.0, 9.9], cor_ratio=[0.3, 5e12],
                            psd_delta=[-90.0, -95.0], psd_lfp=[-100.0, -101.0], peak_val=[-3e-5, 1e-5],
                            peak_time_secs=[2e-4, 1e-4], channel_labels=[0, 1]))
    f = R.transform_features(raw)
    assert "channel_labels" not in f.columns
    assert np.allclose(f["rms_ap_db"], [-100.0, -80.0])
    assert np.allclose(f["spike_rate_log10"], [np.log10(0.1), 1.0])
    assert np.allclose(f["psd_delta_rel"], [10.0, 6.0])
    assert np.allclose(f["peak_val_uv"], [-30.0, 10.0])
    assert np.allclose(f["peak_time_ms"], [0.2, 0.1])
    g = R.transform_features(raw, clip_bounds={"cor_ratio": (0.0, 1.0)})
    assert g["cor_ratio"].max() == 1.0
    spec = {s["feature"] for s in R.feature_transform_spec(raw.columns)}
    assert {"rms_ap_db", "spike_rate_log10", "psd_delta_rel"} <= spec


def test_parse_qc_filter_without_executing(tmp_path):
    src = (
        "raise RuntimeError('must never be executed')\n"
        "VINTAGE = '2026_W42'\nLEVEL = 'L3'\nCOMPONENTS = ('alignment', 'lf', 'ap', 'waveform')\n"
        "pid_qc_filter = {\n 'a': ('bad', 'good', 'good', 'good', 'track'),\n"
        " 'b': ('review', 'good', 'good', 'good', 'track'),\n 'c': ('good', 'good', 'good', 'good', '')}\n")
    p = tmp_path / "pid_qc_filter.py"
    p.write_text(src)
    q = R.parse_pid_qc_filter(str(p))
    assert q["vintage"] == "2026_W42" and len(q["entries"]) == 3
    assert R.excluded_pids_from_qc(q) == {"a"}
    assert R.excluded_pids_from_qc(q, include_review=True) == {"a", "b"}
