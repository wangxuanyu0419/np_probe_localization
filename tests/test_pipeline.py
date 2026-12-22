# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Likelihood of a recording (``observation``) and the complete pipeline (``pipeline``).

All inputs are synthetic: small arrays with known answers, and the simulated recording of the demo.
"""
from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
import pandas as pd
import pytest

from probe_loc.channel_map import io as IO
from probe_loc.channel_map import wiring as W
from probe_loc.ephys_atlas import localize as L
from probe_loc.ephys_atlas import observation as O
from probe_loc.ephys_atlas import pipeline as P
from probe_loc.ephys_atlas import synthetic as S
from probe_loc.ephys_atlas.likelihood import loglik


# ---------------------------------------------------------------------------------------------
# Units, noise, temperature
# ---------------------------------------------------------------------------------------------
def test_atlas_units_clips_to_bounds():
    df = pd.DataFrame(dict(rms_ap=[1e-6, 1e-3], spike_count=[0.0, 500.0], polarity=[-1.0, 1.0]))
    clip = {"rms_ap_db": (-110.0, -80.0), "spike_rate_log10": (-0.5, 1.5), "polarity": (-1.0, 0.9)}
    out = O.atlas_units(df, ["rms_ap", "spike_count", "polarity"], clip)
    assert list(out.columns) == ["rms_ap_db", "spike_rate_log10", "polarity"]
    assert np.allclose(out["rms_ap_db"], [-110.0, -80.0])        # -120 -> -110, -60 -> -80
    assert np.allclose(out["spike_rate_log10"], [-0.5, 1.5])     # log10(0.1) = -1 -> -0.5
    assert np.allclose(out["polarity"], [-1.0, 0.9])


def test_measurement_noise_values_are_fixed():
    """These values enter every result; changing one must be a deliberate decision."""
    assert O.MEASUREMENT_NOISE_SD == {"rms_ap": 0.3320638813422589, "spike_count": 0.0896317204434205,
                                      "cor_ratio": 0.0121002301295786, "polarity": 0.1657506263602415}
    assert O.measurement_noise_sd(["rms_ap", "psd_x"], {"psd_x": 0.5}) == {"rms_ap": 0.3320638813422589,
                                                                          "psd_x": 0.5}
    with pytest.raises(KeyError, match="--noise-sd"):
        O.measurement_noise_sd(["rms_lf"])


def test_feature_set_keys():
    default = ["rms_ap_db", "spike_rate_log10", "polarity"]
    assert O.feature_set_key(default) == "ap"
    assert O.feature_set_key(["rms_ap_db", "psd_gamma_rel"]) == "portable"
    assert O.exact_feature_key(default) == O.exact_feature_key(default[::-1]) == "polarity+rms_ap_db+spike_rate_log10"


def test_calibrated_temperature_and_warning_on_fallback():
    t, key, path = O.calibrated_temperature("offset", ["rms_ap_db", "spike_rate_log10", "polarity"])
    assert (t, key) == (8.0, "offset|polarity+rms_ap_db+spike_rate_log10")
    assert os.path.basename(path) == O.EXACT_TEMPERATURE_FILE
    with pytest.warns(UserWarning, match="no temperature was calibrated"):
        t2, key2, _ = O.calibrated_temperature("offset", ["rms_ap_db", "psd_gamma_rel"])
    assert (t2, key2) == (32.0, "offset|portable")


# ---------------------------------------------------------------------------------------------
# Likelihood arithmetic
# ---------------------------------------------------------------------------------------------
def _toy(M=3, B=12, F=2, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 1, (M, B, F))
    y = mu[0] + 2.0 + rng.normal(0, 0.1, (B, F))
    return y, mu, np.full((M, B, F), 0.5), np.ones((M, B), bool)


def test_recording_loglik_equals_simple_loglik_without_extras():
    y, mu, sd, inb = _toy()
    for mode in ("none", "offset", "offset_gain"):
        a = O.recording_loglik(y, mu, sd, inb, np.zeros(2), None, mode, np.ones(2))
        assert np.allclose(a, loglik(y, mu, sd, mode, np.ones(2)))


def test_offset_is_fitted_on_in_brain_bins_only():
    y, mu, sd, inb = _toy()
    inb[:, 8:] = False
    y[8:] = 50.0                                                  # absurd values above the brain
    out = O.OutsideModel(mean=np.array([50.0, 50.0]), sd=np.ones(2), features=["f0", "f1"], source="recording",
                         threshold_ypos_um=0.0, n_bins=4, n_channels=8)
    _, a = O.recording_loglik(y, mu, sd, inb, np.zeros(2), out, "offset", np.ones(2), return_parts=True)
    assert np.allclose(a["a"][0], 2.0, atol=0.1)                  # offset unaffected by the outside bins
    assert np.allclose(a["pred"][0, 8:], 50.0)                    # outside bins use the outside model
    _, b = O.recording_loglik(y, mu, sd, inb, np.zeros(2), None, "offset", np.ones(2), return_parts=True)
    assert np.allclose(b["a"][0], 2.0, atol=0.1)
    assert np.allclose(b["pred"][0, 8:], mu[0, 8:] + b["a"][0])


def test_noise_adds_in_quadrature():
    y, mu, sd, inb = _toy()
    _, parts = O.recording_loglik(y, mu, sd, inb, np.array([1.2, 0.0]), None, "offset", np.ones(2),
                                  return_parts=True)
    assert np.allclose(parts["scale"][..., 0], np.sqrt(0.5 ** 2 + 1.2 ** 2))
    assert np.allclose(parts["scale"][..., 1], 0.5)


def test_outside_model_from_far_sites_and_fallback():
    y = np.arange(0, 6000, 15.0)
    df = pd.DataFrame(dict(shank=0, y_um=y, x_um=27.0, channel_labels=0,
                           rms_ap=np.where(y > 4600, 10 ** (-99 / 20), 10 ** (-95 / 20)),
                           spike_count=np.where(y > 4600, 2.5, 8.0), polarity=-0.2))
    noise, feats = np.array([0.3, 0.1, 0.2]), ["rms_ap", "spike_count", "polarity"]
    om = O.estimate_outside_model(df, feats, None, 3100.0, noise)
    assert om.source == "recording" and om.threshold_ypos_um == 4600.0     # default margin 1500 um
    assert np.isclose(om.mean[0], -99.0) and np.isclose(om.mean[1], np.log10(2.6))
    assert np.allclose(om.sd, noise)                              # no spread between bins: noise only

    class MiniAtlas:
        outside_mean = np.array([-98.0, 0.4, -0.1])
        outside_sd = np.array([2.0, 0.3, 0.4])

        @staticmethod
        def feature_index(names):
            return np.arange(len(names))
    om2 = O.estimate_outside_model(df[df["y_um"] < 4000], feats, None, 3100.0, noise, atlas=MiniAtlas())
    assert om2.source == "atlas"
    assert np.allclose(om2.sd, np.sqrt(MiniAtlas.outside_sd ** 2 + noise ** 2))


def test_outside_model_bin_mask():
    om = O.OutsideModel(mean=np.zeros(1), sd=np.ones(1), features=["f"], source="recording",
                        threshold_ypos_um=4783.0, n_bins=1, n_channels=1)
    d = np.array([4650.0, 4700.0, 4750.0, 4800.0, 5000.0])
    assert O.outside_model_bin_mask(d, om, 100.0).tolist() == [False, False, True, True, True]
    assert not O.outside_model_bin_mask(d, None, 100.0).any()


# ---------------------------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------------------------
def test_default_settings_are_fixed():
    """The defaults define the published method; changing one must be a deliberate decision."""
    s = P.PipelineSettings("a", "b")
    assert (s.features, s.nuisance) == (("rms_ap", "spike_count", "polarity"), "offset")
    assert (s.n_per_stage, s.n_area_draws, s.seed, s.bin_um) == ((6000, 4000, 4000), 2000, 0, 100.0)
    assert (s.depth_reference, s.shank_order, s.shank_redundancy) == ("first_contact", "S3M", "full")
    assert (s.support_min_fraction, s.outside_margin_um, s.outside_model) == (0.8, 1500.0, "recording")
    assert L.DEFAULT_PRIOR_SD["tip_depth_um"] == 300.0 and L.DEFAULT_PRIOR_SD["ap_um"] == 300.0
    with pytest.raises(ValueError, match="--sweep"):
        P.PipelineSettings("a")


def test_plan_from_config():
    plan = P.plan_from_config(S.DEMO_CONFIG)
    assert (plan["ap_um"], plan["ml_um"], plan["hemisphere_sign"]) == (1000.0, 1200.0, 1.0)
    assert plan["tip_depth_um"] == 3600.0 - W.TIP_TO_LOWEST_ELECTRODE_UM
    left = P.plan_from_config(dict(S.DEMO_CONFIG, hemisphere="Left", insertion=dict(pitch_deg=4)))
    assert left["hemisphere_sign"] == -1.0 and left["pitch_deg"] == 4.0 and left["roll_deg"] == 0.0


def test_shank_order_map_both_hemispheres():
    ident, rev = [0, 1, 2, 3], [3, 2, 1, 0]
    assert P.shank_order_map("S3M", 1.0).tolist() == ident           # right: geometric shank 3 is medial
    assert P.shank_order_map("S0M", 1.0).tolist() == rev
    assert P.shank_order_map("S3M", -1.0).tolist() == rev            # left: geometric shank 0 is medial
    assert P.shank_order_map("S0M", -1.0).tolist() == ident
    assert P.shank_order_map("S3M", 1.0, "ibl").tolist() == rev      # the IBL convention mirrors ML
    assert P.shank_order_map("S3M", -1.0, "ibl").tolist() == ident


@pytest.mark.parametrize("hs", [1.0, -1.0])
def test_medial_hardware_shank_is_closest_to_midplane(hs, demo_result):
    plan = demo_result["plan"]
    th = np.array([[plan[p] for p in L.PARAM_NAMES]])
    for order, medial in (("S3M", 3), ("S0M", 0)):
        g = P.geometric_shank([0, 1, 2, 3], order, hs)
        pos, _, _ = L.site_positions(th, g, np.zeros(4), L.ProbeLayout.np2014(), demo_result["areavol"],
                                     hemisphere_sign=hs)
        assert int(np.argmin(np.abs(pos[0, :, 2] - 5695.0))) == medial, (order, hs)


def test_compare_runs_known_overlap_and_shift():
    sites = W.site_table()[["shank", "electrode", "y_um"]].reset_index(drop=True)
    on0, e = sites["shank"].to_numpy() == 0, sites["electrode"].to_numpy()
    base, var = on0 & (e < 20), on0 & (e >= 10) & (e < 30)

    def run(keep, p):
        return dict(maps={"free": {"map": sites.assign(counted=keep)}}, p_target=np.where(keep, p, 0.0))
    c = P.compare_runs(run(base, 0.5), run(var, 0.25))
    assert c["n_channels"] == 20 and c["n_common_sites"] == 10
    assert np.isclose(c["shank0_shift_um"], 5 * 15.0)                # 5 rows of 15 um
    assert np.isnan(c["shank1_shift_um"]) and c["shank1_n_default"] == 0
    assert np.isclose(c["sum_p_default_map_under_default"], 10.0)
    assert np.isclose(c["sum_p_default_map_under_variant"], 10 * 0.25)
    assert np.isclose(c["sum_p_variant_map_under_variant"], 20 * 0.25)


def test_existing_run_is_not_overwritten(tmp_path):
    P.check_out_dir(str(tmp_path / "new"))
    (tmp_path / "run_summary.json").write_text("{}")
    with pytest.raises(FileExistsError):
        P.check_out_dir(str(tmp_path))
    P.check_out_dir(str(tmp_path), overwrite=True)


# ---------------------------------------------------------------------------------------------
# Complete run on the simulated recording
# ---------------------------------------------------------------------------------------------
def test_end_to_end(demo_result):
    res = demo_result
    s = res["settings"]
    assert res["P"].shape == (5120, len(res["areavol"].names))
    assert np.allclose(res["P"].sum(1), 1.0) and np.allclose(res["Pc"].sum(1), 1.0)
    assert ((res["p_target"] >= 0) & (res["p_target"] <= 1 + 1e-12)).all()
    assert res["recorded"].sum() == 8 * 384
    assert res["outside"].source == "recording"
    for lay in s.layouts:
        W.validate_map(res["maps"][lay]["map"])
    assert res["temperature_star"] == 8.0 and res["temperature_redundancy"] == 4.0 and res["temperature"] == 32.0
    assert res["plan_support"] >= s.support_min_fraction
    # rigid comb: the shank that touches the brain first has the full depth above its lowest electrode
    assert np.allclose(res["surface_height_draws"].max(1), res["draws"][:, 5])


def test_estimate_is_closer_to_the_truth_than_the_plan(demo_result):
    plan, truth = S.demo_plan_and_truth()
    true = truth[L.PARAM_NAMES.index("tip_depth_um")]
    est = demo_result["summary"]["tip_depth_um"]["mean"]
    assert abs(plan["tip_depth_um"] - true) == pytest.approx(350.0)
    assert abs(est - true) < 175.0


def test_same_seed_gives_the_same_result(demo_result, demo_settings):
    again = P.localize_recording(demo_settings)
    assert np.array_equal(again["P"], demo_result["P"])
    assert again["maps"]["free"]["map"].equals(demo_result["maps"]["free"]["map"])


def _loglik_fn(res, **kw):
    """The likelihood of a run with changed options."""
    s = res["settings"]
    noise = np.array([res["noise_sd"][f] for f in s.features])
    args = dict(depth_reference=s.depth_reference, score_mask=~res["excluded_bins"],
                support_min_fraction=s.support_min_fraction)
    args.update(kw)
    obs = args.pop("obs", res["obs"])
    return O.make_recording_loglik_fn(obs, res["geom_shank_bins"], res["atlas"], res["areavol"],
                                      L.ProbeLayout.np2014(), s.nuisance, res["plan"]["hemisphere_sign"],
                                      s.convention, noise, res["outside"], **args)


def test_placements_outside_the_atlas_are_rejected(demo_result):
    m = demo_result["mean_theta"].copy()
    fn, no_rule = demo_result["loglik_fn"], _loglik_fn(demo_result, support_min_fraction=None)
    assert np.isclose(fn(m[None])[0], no_rule(m[None])[0])        # inside the grid the rule has no effect
    m[L.PARAM_NAMES.index("ap_um")] -= 2500.0
    assert fn.support(m[None])[0] < 0.8
    assert np.isfinite(no_rule(m[None])[0]) and fn(m[None])[0] == -np.inf


def test_plan_outside_the_atlas_raises(demo_settings):
    plan = dict(P.plan_from_config(S.DEMO_CONFIG), ap_um=-1500.0)
    with pytest.raises(ValueError, match="PLAN lie inside the atlas grid"):
        P.localize_recording(demo_settings, plan=plan)


def test_outside_model_bins_are_not_scored(demo_result):
    obs, ex = demo_result["obs"], demo_result["excluded_bins"]
    assert ex.any() and (~ex).any()
    assert np.array_equal(ex, obs.depth_um + 50.0 > demo_result["outside"].threshold_ypos_um)
    th = np.vstack([demo_result["mean_theta"], demo_result["draws"][:5]])
    ll = demo_result["loglik_fn"](th)
    v = obs.values.copy()
    v[ex] += 7.0                                                  # changes only bins that are not scored
    assert np.array_equal(_loglik_fn(demo_result, obs=dataclasses.replace(obs, values=v))(th), ll)
    v = obs.values.copy()
    v[np.flatnonzero(~ex)[0]] += 7.0                              # a scored bin does matter
    assert not np.allclose(_loglik_fn(demo_result, obs=dataclasses.replace(obs, values=v))(th), ll)


def test_atlas_without_area_volume_raises(demo_result, demo_settings):
    with pytest.raises(ValueError, match="both atlas and areavol"):
        P.localize_recording(demo_settings, atlas=demo_result["atlas"])
    with pytest.raises(ValueError, match="both atlas and areavol"):
        P.localize_recording(demo_settings, areavol=demo_result["areavol"])


def test_prior_only_returns_the_prior(demo_settings):
    res = P.localize_recording(dataclasses.replace(demo_settings, prior_only=True))
    plan = P.plan_from_config(S.DEMO_CONFIG)
    assert res["summary"]["tip_depth_um"]["mean"] == pytest.approx(plan["tip_depth_um"], abs=30.0)
    assert res["summary"]["tip_depth_um"]["sd"] == pytest.approx(300.0, rel=0.1)


def test_command_line_writes_all_files(demo_inputs, tmp_path, capsys, monkeypatch, no_network):
    """``probe-loc localize`` with figures: files, a valid channel map, and no folder names in the JSON files."""
    defaults = P.PipelineSettings.__init__.__defaults__
    small = tuple((800, 500, 500) if d == (6000, 4000, 4000) else 100 if d == 2000 else d for d in defaults)
    monkeypatch.setattr(P.PipelineSettings.__init__, "__defaults__", small)
    args = ["--animal", S.DEMO_ANIMAL, "--sweep", S.DEMO_SWEEP, "--targets", S.DEMO_TARGET, "--atlas",
            demo_inputs["atlas_npz"], "--config-dir", demo_inputs["config_dir"], "--features-dir",
            demo_inputs["features_dir"], "--out", str(tmp_path / "run")]
    assert P.main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["temperature"] == 32.0
    out = tmp_path / "run"
    names = {p.name for p in out.iterdir()}
    assert {"placement_posterior.json", "run_summary.json", "posterior_draws.npz", "binned_observation.csv",
            "per_site_area_probability.parquet", "channel_map_target_free.imro",
            "channel_map_target_blocks.imro", "channel_map_target_free.json", "channel_map_target_blocks.json"} <= names
    assert {p.name for p in (out / "figures").iterdir()} >= {"probe_areas_map.png", "coronal_slice.png",
                                                             "profile_rms_ap_db.png"}
    m = IO.read_imro(out / "channel_map_target_free.imro")
    W.validate_map(m)
    for p in out.glob("*.json"):
        assert os.path.dirname(demo_inputs["config_dir"]).replace("\\", "/") not in p.read_text().replace("\\\\", "/")
    assert P.main(args) == 2                                      # the run exists: refuse to overwrite
    assert "--overwrite" in capsys.readouterr().err


def test_figures_for_a_left_hemisphere_probe(demo_settings, tmp_path):
    """A probe in the left hemisphere uses the folded atlas, and the figures can be drawn."""
    from probe_loc.ephys_atlas import report
    plan = P.plan_from_config(dict(S.DEMO_CONFIG, hemisphere="left"))
    res = P.localize_recording(dataclasses.replace(demo_settings, shank_order="S0M"), plan=plan)
    assert res["summary"]["ml_um"]["mean"] > 0
    paths = report.figures_for_run(res, str(tmp_path))
    assert len(paths) == 5 and all(os.path.getsize(p) > 10000 for p in paths)


# ---------------------------------------------------------------------------------------------
# Large external data
# ---------------------------------------------------------------------------------------------
@pytest.mark.allen
def test_area_volume_from_allen_annotation():
    """Known facts about the Allen annotation in the frontal grid."""
    from probe_loc.ephys_atlas.grid import AreaVolume, frontal_v1_grid
    av = AreaVolume.from_annotation(frontal_v1_grid())
    assert {"void", "PL", "ILA", "ACAd", "MOs"} <= set(av.names)
    pl = av.lookup(np.array([[3600.0, 2500.0, 5400.0], [3600.0, 2500.0, 2 * 5695.0 - 5400.0]]))
    assert pl[0] == pl[1]                                         # both hemispheres
    assert (av.codes == av.names.index("PL")).sum() > 10000


@pytest.mark.ibl_tables
def test_transforms_agree_on_ibl_rows():
    from probe_loc.ephys_atlas import reference as R
    raw = pd.read_parquet(os.path.join(R.release_dir(), "raw_ephys_features.pqt"))
    cmp = O.compare_transforms(raw)
    assert len(cmp) >= 10
    assert (cmp["n_nan_mismatch"] == 0).all() and (cmp["max_abs_diff"] <= 1e-9).all()
