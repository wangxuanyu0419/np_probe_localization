# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Shared fixtures. Tests that need large external data have markers and are skipped if the data are absent."""
from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest

from probe_loc import config
from probe_loc.ephys_atlas import pipeline as P
from probe_loc.ephys_atlas import synthetic as S

#: Small Monte Carlo sizes for the tests.
FAST = dict(n_per_stage=(800, 500, 500), n_area_draws=100)


def _have_allen_atlas() -> bool:
    try:
        from brainglobe_atlasapi import config as bg
        root = Path(bg.get_brainglobe_dir())
    except Exception:                                             # not installed or no configuration
        return False
    return any(any(root.glob(depth + "allen_mouse_10um*")) for depth in ("", "*/", "*/*/"))


def _have_ibl_tables() -> bool:
    return os.path.isfile(os.path.join(config.ibl_ephys_atlas_dir(), "2026_W50", "raw_ephys_features.pqt"))


def pytest_collection_modifyitems(items):
    """Skip marked tests if their data are not on this computer (nothing is downloaded)."""
    have = dict(allen=_have_allen_atlas(), ibl_tables=_have_ibl_tables(),
                atlas_file=os.path.isfile(config.downloaded_atlas_path()))
    why = dict(allen="the Allen atlas (brainglobe allen_mouse_10um) is not installed",
               atlas_file="the reference atlas is not in the user cache folder (probe-loc fetch-atlas)",
               ibl_tables="the IBL feature tables are not in PROBE_LOC_EXTERNAL_DATA/ibl_ephys_atlas")
    for item in items:
        for name, present in have.items():
            if item.get_closest_marker(name) and not present:
                item.add_marker(pytest.mark.skip(reason=why[name]))


@pytest.fixture
def no_network(monkeypatch, tmp_path):
    """Every attempt to reach another computer fails, and the download cache of probeinterface is empty."""
    def refuse(*args, **kwargs):
        raise OSError("this test must not use the network")
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    import probeinterface.library
    monkeypatch.setattr(probeinterface.library, "cache_folder", tmp_path / "empty_cache", raising=False)


@pytest.fixture(scope="session")
def demo_inputs(tmp_path_factory):
    """Synthetic atlas, animal file and feature table of the demo (paths)."""
    return S.write_demo_inputs(str(tmp_path_factory.mktemp("demo")))


@pytest.fixture(scope="session")
def demo_settings(demo_inputs):
    """Settings of a small run on the demo recording."""
    return P.PipelineSettings(animal=S.DEMO_ANIMAL, sweep=S.DEMO_SWEEP, targets=(S.DEMO_TARGET,), **demo_inputs,
                              **FAST)


@pytest.fixture(scope="session")
def demo_result(demo_settings):
    """Result of the small run (shared; do not modify)."""
    return P.localize_recording(demo_settings)
