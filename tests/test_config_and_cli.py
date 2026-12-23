# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Configuration files, environment variables, error messages and the command line."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

import probe_loc
from probe_loc import cli, config
from probe_loc.ephys_atlas import build_cli, fetch_tables
from probe_loc.ephys_atlas import pipeline as P

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOOD = dict(probe_center_AP_mm=1.0, probe_center_ML_mm=1.2, insertion_depth_mm_recorded=3.6)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    for k in (config.CONFIG_DIR_ENV, config.ATLAS_ENV, config.OUTPUT_DIR_ENV, config.FEATURES_DIR_ENV,
              config.EXTERNAL_DATA_ENV, config.NO_DOWNLOAD_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(config.CACHE_DIR_ENV, str(tmp_path / "cache"))      # never the real user folder


def _write(folder, name, content):
    (folder / f"{name}.json").write_text(content if isinstance(content, str) else json.dumps(content))


def test_shipped_example_is_valid():
    c = config.load_animal_config("example", os.path.join(REPO, "configs", "animals"))
    assert P.plan_from_config(c)["tip_depth_um"] == pytest.approx(1000 * c["insertion_depth_mm_recorded"] - 217.0)


def test_config_accepts_unknown_fields(tmp_path):
    _write(tmp_path, "m1", dict(GOOD, notes="free text", nested=dict(a=1), insertion=dict(pitch_deg=None)))
    assert config.load_animal_config("m1", str(tmp_path))["notes"] == "free text"


def test_missing_config_message(tmp_path, monkeypatch):
    _write(tmp_path, "m1", GOOD)
    monkeypatch.setenv(config.CONFIG_DIR_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="available animals: m1"):
        config.load_animal_config("m2")
    with pytest.raises(FileNotFoundError, match="the folder does not exist"):
        config.load_animal_config("m2", str(tmp_path / "nowhere"))


@pytest.mark.parametrize("content, message", [
    ("{not json", "not valid JSON"),
    ({k: v for k, v in GOOD.items() if k != "probe_center_ML_mm"}, "'probe_center_ML_mm' is missing"),
    (dict(GOOD, probe_center_AP_mm="1.0"), "must be a number"),
    (dict(GOOD, insertion=dict(roll_deg="flat")), "insertion.roll_deg"),
    (dict(GOOD, hemisphere="top"), "hemisphere must be"),
    ("[1, 2]", "expected a JSON object"),
])
def test_invalid_config_messages(tmp_path, content, message):
    _write(tmp_path, "m1", content)
    with pytest.raises(ValueError, match=message):
        config.load_animal_config("m1", str(tmp_path))


def test_order_of_option_environment_and_downloaded_atlas(tmp_path, monkeypatch):
    default = config.downloaded_atlas_path()
    assert default.startswith(str(tmp_path / "cache")) and default.endswith("ephys_atlas_brainwide_v1.npz")
    with pytest.raises(FileNotFoundError, match="fetch-atlas"):
        config.atlas_path()                                       # not downloaded yet
    os.makedirs(config.downloaded_atlas_dir())
    for p in (tmp_path / "env", tmp_path / "opt", default[:-4]):
        for ext in (".npz", ".json"):
            with open(str(p) + ext, "w") as fh:
                fh.write("{}")
    assert config.atlas_path() == default
    monkeypatch.setenv(config.ATLAS_ENV, str(tmp_path / "env.npz"))
    assert config.atlas_path() == str(tmp_path / "env.npz")
    assert config.atlas_path(str(tmp_path / "opt.npz")) == str(tmp_path / "opt.npz")
    monkeypatch.setenv(config.ATLAS_ENV, "")                      # empty counts as not set
    assert config.atlas_path() == default


def test_missing_atlas_message(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="synthetic_demo.py"):
        config.atlas_path(str(tmp_path / "y.npz"))
    monkeypatch.setenv(config.ATLAS_ENV, str(tmp_path / "x.npz"))
    with pytest.raises(FileNotFoundError, match="build-atlas"):
        config.atlas_path()                                       # no silent fall-back to the downloaded atlas


def test_option_wins_over_environment(monkeypatch):
    monkeypatch.setenv(config.OUTPUT_DIR_ENV, "env_out")
    assert config.output_root() == "env_out" and config.output_root("opt") == "opt"
    assert config.features_dir() == os.path.join("env_out", "features")


def test_localize_reports_missing_feature_table(tmp_path, demo_inputs, capsys):
    code = P.main(["--animal", "demo", "--sweep", "none", "--atlas", demo_inputs["atlas_npz"], "--config-dir",
                   demo_inputs["config_dir"], "--features-dir", str(tmp_path), "--out", str(tmp_path / "o")])
    assert code == 2 and "probe-loc features" in capsys.readouterr().err


def test_cli_help_version_and_errors(capsys):
    assert cli.main(["--version"]) == 0
    assert probe_loc.__version__ in capsys.readouterr().out
    assert cli.main(["--help"]) == 0
    text = capsys.readouterr().out
    assert all(c in text for c in cli.COMMANDS)
    assert cli.main(["nonsense"]) == 2 and cli.main([]) == 2
    for command in cli.COMMANDS:
        with pytest.raises(SystemExit) as e:
            cli.main([command, "--help"])
        assert e.value.code == 0
        assert "usage: probe-loc " + command in capsys.readouterr().out


def test_module_entry_point():
    r = subprocess.run([sys.executable, "-m", "probe_loc", "--version"], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0 and r.stdout.strip() == f"probe-loc {probe_loc.__version__}"


def test_build_atlas_without_qc_list(tmp_path, capsys):
    assert build_cli.main(["--stage", "checks", "--out", str(tmp_path)]) == 2
    assert "pid_qc_filter.py" in capsys.readouterr().err


def test_build_atlas_regions(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv(config.OUTPUT_DIR_ENV, "o")
    assert build_cli.build_parser().parse_args(["--stage", "final"]).region == "brainwide_v1"
    assert build_cli.default_out_dir() == os.path.join("o", "atlas", "brainwide_v1")
    assert build_cli.main(["--stage", "select", "--out", str(tmp_path)]) == 2      # nothing to select there
    assert "frontal_v1" in capsys.readouterr().err
    p, origin = build_cli.chosen_params(str(tmp_path), "brainwide_v1")
    assert (p.bandwidth_um, p.cross_area_weight, p.shrink_kappa) == (300.0, 0.3, 0.5)
    assert (p.hier_kappa, p.sd_floor_frac, p.cutoff_sigma, p.selection_margin_um) == (3.0, 0.15, 3.0, 1000.0)
    assert "frontal_v1" in origin
    with pytest.raises(FileNotFoundError, match="select"):
        build_cli.chosen_params(str(tmp_path), "frontal_v1")
    (tmp_path / "ephys_atlas_frontal_v1.npz").write_bytes(b"")
    assert build_cli.region_of_dir(str(tmp_path)) == "frontal_v1"


def test_fetch_tables(tmp_path, capsys):
    """Verify-only reports missing files; a small local 'server' is downloaded, checked and never overwritten."""
    assert fetch_tables.main(["--verify-only", "--dest", str(tmp_path / "d")]) == fetch_tables.EXIT_MISSING
    import hashlib
    data = b"x" * 1000
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "t.pqt").write_bytes(data)
    entry = dict(s3_key="t.pqt", local_path="r/t.pqt", bytes=1000, sha256=hashlib.sha256(data).hexdigest(),
                 etag=hashlib.md5(data).hexdigest())
    man = dict(schema_version=1, bucket_url="https://example.invalid/", multipart_chunk_bytes=8388608, files=[entry])
    (tmp_path / "m.json").write_text(json.dumps(man))
    args = ["--manifest", str(tmp_path / "m.json"), "--dest", str(tmp_path / "d"), "--base-url",
            (tmp_path / "server").as_uri()]
    assert fetch_tables.main(args) == 0
    assert (tmp_path / "d" / "r" / "t.pqt").read_bytes() == data
    (tmp_path / "d" / "r" / "t.pqt").write_bytes(b"other")
    assert fetch_tables.main(args) == fetch_tables.EXIT_MISMATCH
    assert (tmp_path / "d" / "r" / "t.pqt").read_bytes() == b"other"
    capsys.readouterr()
