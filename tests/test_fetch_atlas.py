# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""``probe-loc fetch-atlas`` and the one-time download by ``probe-loc localize``, with local servers only."""
from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import threading

import numpy as np
import pytest

from probe_loc import config
from probe_loc.ephys_atlas import fetch_atlas as FA
from probe_loc.ephys_atlas import observation as OB
from probe_loc.ephys_atlas import pipeline as P
from probe_loc.ephys_atlas.build import load_atlas
from probe_loc.ephys_atlas.grid import Grid, brainwide_v1_grid

NAME = "ephys_atlas_brainwide_v1"
DATA = bytes(range(256)) * 12000                                  # 3 MB


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Folder of a pretended release; the package describes the file in it; empty cache folder."""
    folder = tmp_path / "server"
    folder.mkdir()
    (folder / f"{NAME}.npz").write_bytes(DATA)
    described = tmp_path / "package.json"
    described.write_text(json.dumps(dict(npz_file=f"{NAME}.npz", npz_bytes=len(DATA),
                                         npz_sha256=hashlib.sha256(DATA).hexdigest())))
    monkeypatch.setattr(config, "packaged_atlas_json", lambda: str(described))
    monkeypatch.setenv(config.CACHE_DIR_ENV, str(tmp_path / "cache"))
    monkeypatch.delenv(config.ATLAS_ENV, raising=False)
    monkeypatch.delenv(config.NO_DOWNLOAD_ENV, raising=False)
    return folder


def _names(folder):
    return sorted(os.listdir(folder))


def test_download_from_a_web_server_and_repeat(server, tmp_path, capsys):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(server))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as web:
        threading.Thread(target=web.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{web.server_port}/{NAME}.npz"
        assert FA.main(["--url", url]) == 0
        assert FA.main(["--url", url + "x", "--dest", str(tmp_path / "d")]) == FA.EXIT_FAILED
        web.shutdown()
    text = capsys.readouterr()
    target = config.downloaded_atlas_path()
    assert text.out.strip() == target and "100 %" in text.err and "404" in text.err
    for help_text in (FA.RELEASES_URL + " in a browser", "by hand", f"into {tmp_path / 'd'}", "--atlas"):
        assert help_text in text.err                              # the message for 404 says what to do next
    with open(target, "rb") as fh:
        assert fh.read() == DATA
    with open(target[:-4] + ".json") as a, open(config.packaged_atlas_json()) as b:
        assert a.read() == b.read()
    assert _names(config.downloaded_atlas_dir()) == [f"{NAME}.json", f"{NAME}.npz"] and _names(tmp_path / "d") == []
    # again: nothing is downloaded (the server is gone); a lost description is written again
    os.remove(target[:-4] + ".json")
    before = os.stat(target).st_mtime_ns
    assert FA.main(["--url", url]) == 0 and "already present" in capsys.readouterr().err
    assert os.stat(target).st_mtime_ns == before and config.atlas_path() == target


@pytest.mark.parametrize("content", [DATA[:-1], DATA + b"x", b"y" + DATA[1:]])
def test_wrong_file_is_rejected(server, tmp_path, capsys, content):
    (server / f"{NAME}.npz").write_bytes(content)
    args = ["--url", (server / f"{NAME}.npz").as_uri(), "--dest", str(tmp_path / "d")]
    assert FA.main(args) == FA.EXIT_MISMATCH and "not the atlas described" in capsys.readouterr().err
    assert _names(tmp_path / "d") == []                           # no partial file either


def test_wrong_file_in_place_needs_force(server, tmp_path, capsys):
    d = tmp_path / "d"
    d.mkdir()
    (d / f"{NAME}.npz").write_bytes(b"something else")
    args = ["--url", (server / f"{NAME}.npz").as_uri(), "--dest", str(d)]
    assert FA.main(args) == FA.EXIT_MISMATCH and "--force" in capsys.readouterr().err
    assert (d / f"{NAME}.npz").read_bytes() == b"something else"
    assert FA.main([*args, "--force"]) == 0 and (d / f"{NAME}.npz").read_bytes() == DATA


def test_offline(server, tmp_path, capsys, no_network):
    assert FA.main(["--dest", str(tmp_path / "d")]) == FA.EXIT_FAILED
    err = capsys.readouterr().err
    assert "offline" in err and FA.ATLAS_URL in err and _names(tmp_path / "d") == []


def test_localize_downloads_once_or_explains(server, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(FA, "fetch_atlas", lambda: calls.append(1) or "downloaded")
    with pytest.raises(FileNotFoundError, match="fetch-atlas"):
        FA.default_atlas(allow_download=False)
    monkeypatch.setenv(config.NO_DOWNLOAD_ENV, "1")
    with pytest.raises(FileNotFoundError, match="--atlas"):
        FA.default_atlas()
    code = P.main(["--animal", "a", "--sweep", "b"])
    assert code == 2 and "downloads are switched off" in capsys.readouterr().err and not calls
    monkeypatch.setenv(config.NO_DOWNLOAD_ENV, "0")
    assert FA.default_atlas() == "downloaded" and calls == [1]
    assert "downloaded once" in capsys.readouterr().err


def test_atlas_must_match_its_description(demo_inputs, tmp_path):
    for ext in (".npz", ".json"):
        with open(demo_inputs["atlas_npz"][:-4] + ext, "rb") as fh:
            (tmp_path / f"a{ext}").write_bytes(fh.read())
    meta = json.loads((tmp_path / "a.json").read_text())
    meta["npz_sha256"] = "0" * 64
    (tmp_path / "a.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="do not belong together"):
        P.load_atlas_and_areas(str(tmp_path / "a.npz"))


def test_the_description_in_the_package():
    with open(config.packaged_atlas_json(), encoding="utf-8") as fh:
        d = json.load(fh)
    assert d["name"] == config.DEFAULT_ATLAS_NAME and d["npz_file"] == config.DEFAULT_ATLAS_NPZ
    assert FA.ATLAS_URL.endswith("/" + d["npz_file"])
    assert Grid.from_dict(d["grid"]) == brainwide_v1_grid()
    assert len(d["npz_sha256"]) == 64 and d["npz_bytes"] > 1_000_000
    assert {OB.atlas_name(f) for f in OB.DEFAULT_FEATURES} <= set(d["features"]) and len(d["features"]) == 57
    assert set(d["clip_bounds"]) == set(d["features"])
    p = d["builder_params"]
    assert (p["bandwidth_um"], p["cross_area_weight"], p["shrink_kappa"]) == (300.0, 0.3, 0.5)
    assert "frontal_v1" in d["builder_params_origin"] and "10.64898/2026.12.12.773144" in d["source"]


@pytest.mark.atlas_file
def test_the_downloaded_atlas():
    path = config.downloaded_atlas_path()
    with open(config.packaged_atlas_json(), encoding="utf-8") as fh:
        assert FA.sha256_of(path) == json.load(fh)["npz_sha256"]
    at = load_atlas(path)
    assert at.mean.shape == at.sd.shape == at.n_eff.shape == (57, at.grid.n_vox)
    assert np.isfinite(at.mean).all() and np.isfinite(at.sd).all() and (at.sd > 0).all()
