# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""The synthetic demo runs without a network, writes its files and reports the numbers it computed."""
from __future__ import annotations

import importlib.util
import os

from probe_loc.channel_map import io as IO
from probe_loc.channel_map import wiring as W

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "synthetic_demo.py")


def test_demo_fast(tmp_path, capsys, no_network):
    spec = importlib.util.spec_from_file_location("synthetic_demo", PATH)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    assert demo.main(["--fast", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("SYNTHETIC") and "truth" in out
    assert (tmp_path / "demo_result.png").stat().st_size > 20000
    names = {p.name for p in (tmp_path / "localization").iterdir()}
    assert {f"channel_map_target_{lay}.{x}" for lay in ("free", "blocks") for x in ("imro", "csv", "json")} <= names
    assert "run_summary.json" in names
    W.validate_map(IO.read_imro(tmp_path / "localization" / "channel_map_target_free.imro"))
