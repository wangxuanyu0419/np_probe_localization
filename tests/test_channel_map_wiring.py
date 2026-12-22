# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""The wiring rule of the Neuropixels 2.0 four-shank probe (``probe_loc.channel_map.wiring``).

It is compared with the library probe of probeinterface (geometry) and with ``data/channel_map_sweep_presets.json``:
the channel configurations that the Open Ephys Neuropix-PXI plugin 1.0.2 stored for its 13 "All Shanks" presets.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from probe_loc.channel_map import wiring as W

FIXTURE = Path(__file__).parent / "data" / "channel_map_sweep_presets.json"


def test_rule_covers_all_sites_exactly_once():
    """Every (channel, shank, bank) reaches one existing site, every site is reached once, and the inverse agrees."""
    ch, sh, bank = (a.ravel() for a in np.meshgrid(np.arange(384), np.arange(4), np.arange(4), indexing="ij"))
    el = W.electrode_of(ch, sh, bank)
    ok = el >= 0
    assert ok.sum() == 5120
    assert np.array_equal(np.sort(sh[ok] * 1280 + el[ok]), np.arange(5120))
    assert np.array_equal(W.channel_of_electrode(sh[ok], el[ok]), ch[ok])


def test_candidate_sets_partition_the_probe():
    st = W.site_table()
    assert len(st) == 5120
    sizes = st.groupby("channel").size()
    assert sorted(sizes.index) == list(range(384))
    assert sizes.min() == 13 and sizes.max() == 14 and sizes.sum() == 5120
    # per channel, per shank: 3 or 4 sites, one per bank, same within-bank offset
    for ch in (0, 47, 48, 200, 383):
        c = W.candidates_for_channel(ch)
        for _, g in c.groupby("shank"):
            assert len(g) in (3, 4)
            assert len(set(g["electrode"] % 384)) == 1
            assert sorted(g["bank"]) == list(range(len(g)))


def test_electrode_of_returns_minus_one_beyond_bank3():
    # channel block whose electrode block in bank 3 would exceed 1279
    ch, s = 0, 0
    assert W.electrode_of(ch, s, 3) == 1152
    # find a (channel, shank) pair whose bank-3 electrode does not exist
    found = False
    for ch in range(384):
        for s in range(4):
            if W.electrode_of(ch, s, 3) == -1:
                found = True
                assert 384 * 3 + 48 * W.BLOCK_MAP[s, ch // 48] + ch % 48 >= 1280
    assert found


def test_exclusive_pairs():
    assert W.exclusive((0, 0), (0, 384))         # same channel, other bank
    assert W.exclusive((0, 0), (2, 96))          # channel 0 on shank 2 is electrode 96
    assert not W.exclusive((0, 0), (0, 1))
    assert not W.exclusive((1, 5), (1, 5))


def test_geometry_matches_probeinterface_library():
    from probeinterface import get_probe
    try:
        pr = get_probe("imec", "NP2014")
    except OSError as err:                                        # URLError is an OSError
        pytest.skip(f"the library of probeinterface cannot be reached: {err}")
    st = W.site_table()
    assert pr.get_contact_count() == 5120
    assert np.allclose(pr.contact_positions[:, 0], st["x_pi_um"])
    assert np.allclose(pr.contact_positions[:, 1], st["y_um"])
    assert np.array_equal(np.asarray(pr.shank_ids).astype(float).astype(int), st["shank"])


def test_part_numbers():
    for pn in ("NP2014", "NP2013", "np2010"):
        W.check_part_number(pn)
    for pn in ("NP2020", "NP2021", "NP1010", "NP2003"):
        with pytest.raises(ValueError):
            W.check_part_number(pn)
    assert W.reference_electrodes("NP2014") == ()
    assert W.reference_electrodes("NP2010") == (127, 511, 895, 1279)
    assert W.site_table("NP2010")["is_reference"].sum() == 16


def _fixture_maps():
    fx = json.loads(FIXTURE.read_text())
    out = []
    for c in fx["configurations"]:
        off = c["electrode_offset_hex"]
        el = [c["electrode_base"] + int(off[2 * i:2 * i + 2], 16) for i in range(384)]
        df = pd.DataFrame(dict(channel=np.arange(384), shank=[int(x) for x in c["shank"]],
                               bank=[int(x) for x in c["bank"]], electrode=el))
        out.append((c["preset"], df))
    return out


def test_rule_reproduces_the_13_presets_of_the_plugin():
    """Every (channel, shank, bank, electrode) stored by the plugin follows the rule."""
    maps = _fixture_maps()
    assert len(maps) == 13
    n_checked = 0
    starts = set()
    for preset, df in maps:
        # bank stored by the plugin = electrode // 384
        assert np.array_equal(df["bank"], df["electrode"] // 384), preset
        # wiring rule reproduces every stored electrode
        assert np.array_equal(W.electrode_of(df["channel"], df["shank"], df["bank"]),
                              df["electrode"]), preset
        W.validate_map(df)
        # and the module's own preset generator gives the identical map
        a, b = map(int, re.match(r"All Shanks (\d+)-(\d+)", preset).groups())
        assert b - a == 95
        starts.add(a - 1)
        gen = W.all_shanks_preset(a - 1)
        assert gen[["channel", "shank", "electrode", "bank"]].equals(
            df[["channel", "shank", "electrode", "bank"]]), preset
        n_checked += len(df)
    assert starts == set(W.PRESET_STARTS)
    assert n_checked == 13 * 384


def test_validate_map_rejects_invalid_maps():
    good = W.all_shanks_preset(0)
    W.validate_map(good)
    bad = good.copy()
    bad.loc[0, "electrode"] = 1                     # electrode 1 is wired to channel 1
    with pytest.raises(ValueError):
        W.validate_map(bad)
    bad = good.copy()
    bad.loc[1, "channel"] = 0                        # channel listed twice
    with pytest.raises(ValueError):
        W.validate_map(bad)
    with pytest.raises(ValueError):
        W.validate_map(good.iloc[:383])
    ref = W.all_shanks_preset(96)                    # contains electrode 127 on every shank
    with pytest.raises(ValueError):
        W.validate_map(ref, "NP2010")
