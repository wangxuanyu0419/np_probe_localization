# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""File formats of ``probe_loc.channel_map.io``: IMRO round trip (own reader and probeinterface's reader),
probeinterface JSON, CSV and the numbering of the references. The probabilities are synthetic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from probe_loc.channel_map import io as IO
from probe_loc.channel_map import select as S
from probe_loc.channel_map import wiring as W


def _synthetic_map(seed=0):
    """A free-layout map from SYNTHETIC random probabilities."""
    rng = np.random.default_rng(seed)
    st = W.site_table()[["shank", "electrode"]].assign(p=rng.random(5120))
    return S.select_channel_map(st), st


@pytest.mark.parametrize("flavor", ["openephys", "spikeglx"])
def test_imro_round_trip_own_reader(tmp_path, flavor):
    m, _ = _synthetic_map(1)
    f = IO.write_imro(m, tmp_path / "x.imro", reference="ext", flavor=flavor)
    text = f.read_text()
    assert text.startswith("(2014,384)" if flavor == "openephys" else "(2013,384)")
    assert text.count("(") == 385 and "\n" not in text
    back = IO.read_imro(f, part_number="NP2014")
    a = m.sort_values("channel").reset_index(drop=True)
    assert np.array_equal(back["channel"], a["channel"])
    assert np.array_equal(back["shank"], a["shank"])
    assert np.array_equal(back["electrode"], a["electrode"])
    assert np.array_equal(back["bank"], a["electrode"] // 384)
    assert set(back["refid"]) == {0}


@pytest.mark.parametrize("flavor", ["openephys", "spikeglx"])
def test_imro_read_by_probeinterface_gives_same_positions(tmp_path, flavor):
    import probeinterface as pi
    m, _ = _synthetic_map(2)
    f = IO.write_imro(m, tmp_path / "y.imro", reference="ext", flavor=flavor)
    try:
        probe = pi.read_imro(f)
    except ValueError as err:  # newer versions of probeinterface do not know the type number 2014 of Open Ephys
        if flavor != "openephys" or "2014" not in str(err):
            raise
        f.write_text(f.read_text().replace("(2014,", "(2013,", 1))  # same entries, other type number
        probe = pi.read_imro(f)
    a = m.sort_values("channel").reset_index(drop=True)
    # probeinterface keeps IMRO entry order (= channel order) and stores the channel ids
    assert np.array_equal(np.asarray(probe.contact_annotations["channel_ids"]), a["channel"])
    assert np.allclose(probe.contact_positions[:, 0], a["x_um"] - W.X0_OPENEPHYS_UM)
    assert np.allclose(probe.contact_positions[:, 1], a["y_um"])
    assert np.array_equal(np.asarray(probe.shank_ids).astype(float).astype(int), a["shank"])


def test_imro_reference_numbering():
    assert IO.reference_id("ext", "openephys") == 0 == IO.reference_id("ext", "spikeglx")
    assert IO.reference_id("tip0", "openephys") == 1
    assert IO.reference_id("tip1", "openephys") == 2
    assert IO.reference_id("gnd", "openephys") == 5
    assert IO.reference_id("tip0", "spikeglx") == 2
    assert IO.reference_id("gnd", "spikeglx") == 1
    assert IO.reference_id("tip0", "spikeglx", "NP2010") == 1
    with pytest.raises(ValueError):
        IO.reference_id("gnd", "openephys", "NP2010")
    with pytest.raises(ValueError):
        IO.reference_id("bank0", "openephys")


def test_imro_reader_rejects_inconsistent_electrode(tmp_path):
    m = W.all_shanks_preset(0)
    text = IO.imro_string(m)
    bad = text.replace("(0 0 0 0 0)", "(0 0 0 0 5)")
    assert bad != text
    f = tmp_path / "bad.imro"
    f.write_text(bad)
    with pytest.raises(ValueError):
        IO.read_imro(f)
    with pytest.raises(ValueError):
        IO.write_imro(m, tmp_path / "bad.txt")


def test_preset_imro_matches_open_ephys_entry_pattern(tmp_path):
    """Preset 'All Shanks 1-96' written as the plugin would (refid 0, bank 0, shank-local el)."""
    text = IO.imro_string(W.all_shanks_preset(0))
    assert "(0 0 0 0 0)" in text and "(48 1 0 0 0)" in text and "(192 2 0 0 0)" in text \
        and "(240 3 0 0 0)" in text


def test_probeinterface_json_round_trip(tmp_path, no_network):
    import probeinterface as pi
    m, _ = _synthetic_map(3)
    f = IO.write_probeinterface_json(m, tmp_path / "z.json")
    pg = pi.read_probeinterface(f)
    pr = pg.probes[0]
    a = m.sort_values("channel").reset_index(drop=True)
    assert np.array_equal(pr.device_channel_indices, a["channel"])
    assert np.allclose(pr.contact_positions[:, 0], a["x_um"] - W.X0_OPENEPHYS_UM)
    assert np.allclose(pr.contact_positions[:, 1], a["y_um"])


@pytest.mark.parametrize("part_number", ["NP2014", "NP2013"])
def test_probe_equals_the_library_probe(part_number):
    """Contacts, ids and outline agree with the library of probeinterface (needs its file: cache or network)."""
    from probeinterface import get_probe
    try:
        full = get_probe("imec", part_number)
    except OSError as err:                                        # URLError is an OSError
        pytest.skip(f"the library of probeinterface cannot be reached: {err}")
    m, _ = _synthetic_map(5)
    ours, a = IO.to_probeinterface(m, part_number), m.sort_values("channel")
    lib = full.get_slice(a["shank"].to_numpy(int) * 1280 + a["electrode"].to_numpy(int))
    assert np.allclose(ours.contact_positions, lib.contact_positions)
    assert np.allclose(ours.probe_planar_contour, lib.probe_planar_contour)
    assert np.allclose(ours.annotations["shank_tips"], lib.annotations["shank_tips"])
    assert np.array_equal(ours.contact_shapes, lib.contact_shapes)
    assert np.array_equal(ours.contact_shape_params, lib.contact_shape_params)
    # older library files write the shank as "1.0" instead of "1"
    assert list(ours.contact_ids) == [c.replace(".0e", "e") for c in lib.contact_ids]
    assert list(ours.shank_ids) == [s.removesuffix(".0") for s in lib.shank_ids]
    assert (ours.model_name, ours.manufacturer) == (lib.model_name, lib.manufacturer)


def test_csv_writer(tmp_path):
    m, _ = _synthetic_map(4)
    f = IO.write_map_csv(m, tmp_path / "m.csv", reference="ext", extra_header={"target": "TEST"})
    head = [ln for ln in f.read_text().splitlines() if ln.startswith("#")]
    assert any("reference: ext" in h for h in head) and any("layout: free" in h for h in head)
    back = pd.read_csv(f, comment="#")
    assert list(back.columns[:7]) == ["channel", "shank", "electrode", "bank", "x_um", "y_um",
                                      "p_target"]
    assert len(back) == 384
