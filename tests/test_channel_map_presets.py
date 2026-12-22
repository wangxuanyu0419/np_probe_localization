# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Long single-shank presets (``probe_loc.channel_map.presets``): valid wiring, one contiguous run on one shank, IMRO
round trip, range checks and the command line.
"""
from __future__ import annotations

import numpy as np
import pytest

from probe_loc.channel_map import cli as CLI
from probe_loc.channel_map import io as IO
from probe_loc.channel_map import presets as P
from probe_loc.channel_map import wiring as W


@pytest.mark.parametrize("shank", range(4))
@pytest.mark.parametrize("start_row", [0, 1, 192, 300, P.MAX_START_ROW])
def test_long_shank_preset_valid_and_contiguous(shank, start_row):
    m = P.long_shank_preset(shank, start_row)
    W.validate_map(m)                                   # raises if not hardware-valid
    assert len(m) == 384 and sorted(m["channel"]) == list(range(384))
    assert (m["shank"] == shank).all()
    el = np.sort(m["electrode"].to_numpy())
    assert el[0] == 2 * start_row and np.all(np.diff(el) == 1)      # one contiguous run
    rows = el // 2
    assert rows.min() == start_row and rows.max() == start_row + 191
    assert np.all(np.bincount(rows - start_row) == 2)              # both columns of every row
    assert m["y_um"].max() - m["y_um"].min() == pytest.approx(15.0 * 191)
    # the electrode listed under each channel is the one the channel is wired to
    assert np.array_equal(W.electrode_of(m["channel"], m["shank"], m["bank"]), m["electrode"])


def test_default_start_rows_are_2880_um_apart():
    assert P.LONG_SHANK_START_ROWS == (0, 192)
    a, b = (P.long_shank_preset(0, r) for r in P.LONG_SHANK_START_ROWS)
    assert b["y_um"].min() - a["y_um"].min() == pytest.approx(2880.0)
    assert b["y_um"].min() == pytest.approx(a["y_um"].max() + 15.0)   # adjacent, no overlap


@pytest.mark.parametrize("bad", [(-1, 0), (4, 0), (0, -1), (0, P.MAX_START_ROW + 1)])
def test_long_shank_preset_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        P.long_shank_preset(*bad)


def test_type24_reference_electrodes_rejected():
    # electrodes 127 / 511 are on-shank references on NP2010 (inferred from SpikeGLX docs)
    with pytest.raises(ValueError):
        P.long_shank_preset(0, 0, part_number="NP2010")


@pytest.mark.parametrize("flavor", ["openephys", "spikeglx"])
def test_long_shank_imro_round_trip(tmp_path, flavor):
    m = P.long_shank_preset(2, 192)
    f = IO.write_imro(m, tmp_path / "x.imro", flavor=flavor)
    text = f.read_text()
    assert text.startswith("(2014,384)" if flavor == "openephys" else "(2013,384)")
    back = IO.read_imro(f, part_number="NP2014")
    assert np.array_equal(back["channel"], m["channel"])
    assert np.array_equal(back["electrode"], m["electrode"])
    assert (back["shank"] == 2).all()
    assert (back["refid"] == IO.reference_id(IO.DEFAULT_REFERENCE, flavor)).all()


def test_long_shank_imro_read_by_probeinterface(tmp_path):
    pi = pytest.importorskip("probeinterface")
    m = P.long_shank_preset(1, 0)
    f = IO.write_imro(m, tmp_path / "x.imro", flavor="spikeglx")
    probe = pi.read_imro(f)
    ys = np.sort(probe.contact_positions[:, 1])
    assert len(ys) == 384
    assert ys.max() - ys.min() == pytest.approx(15.0 * 191)
    assert len(np.unique(probe.shank_ids)) == 1


def test_write_long_shank_presets_and_cli(tmp_path):
    idx = P.write_long_shank_presets(tmp_path / "py")
    assert len(idx) == 8 and idx["contiguous"].all() and idx["imro_round_trip_ok"].all()
    assert (idx["reference"] == "ext").all() and (idx["n_channels"] == 384).all()
    assert sorted(p.name for p in (tmp_path / "py").glob("*.imro")) == sorted(idx["file"])
    rc = CLI.main(["long-shank", "--out-dir", str(tmp_path / "cli")])
    assert rc == 0
    a = sorted((tmp_path / "py").glob("*.imro"))
    b = sorted((tmp_path / "cli").glob("*.imro"))
    assert [p.name for p in a] == [p.name for p in b]
    assert all(x.read_text() == y.read_text() for x, y in zip(a, b))
