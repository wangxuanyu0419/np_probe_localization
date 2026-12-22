# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Where the package finds its inputs and writes its outputs.

Every location has a neutral default below the current working directory and can be changed with a
command-line option or an environment variable. Precedence: option (function argument), then the
environment variable, then the default.

==============================  =============================  ==================================
environment variable            default                        content
==============================  =============================  ==================================
``PROBE_LOC_CONFIG_DIR``        ``./configs/animals``          one JSON file per animal
``PROBE_LOC_ATLAS``             none (required)                reference atlas ``.npz`` (+ ``.json``)
``PROBE_LOC_OUTPUT_DIR``        ``./output``                   everything the package writes
``PROBE_LOC_FEATURES_DIR``      ``<output>/features``          per-channel feature tables
``PROBE_LOC_EXTERNAL_DATA``     ``./data/external``            contains ``ibl_ephys_atlas/``
``PROBE_LOC_CACHE_DIR``         user cache folder              area volumes cut from the Allen atlas
==============================  =============================  ==================================

The animal files are described in ``configs/animals/README.md``.
"""
from __future__ import annotations

import json
import os

CONFIG_DIR_ENV = "PROBE_LOC_CONFIG_DIR"
ATLAS_ENV = "PROBE_LOC_ATLAS"
OUTPUT_DIR_ENV = "PROBE_LOC_OUTPUT_DIR"
FEATURES_DIR_ENV = "PROBE_LOC_FEATURES_DIR"
EXTERNAL_DATA_ENV = "PROBE_LOC_EXTERNAL_DATA"
CACHE_DIR_ENV = "PROBE_LOC_CACHE_DIR"

#: Fields an animal file must contain (all numbers).
REQUIRED_ANIMAL_FIELDS = ("probe_center_AP_mm", "probe_center_ML_mm", "insertion_depth_mm_recorded")


def _resolve(option, env: str, default: str) -> str:
    return os.path.expanduser(str(option or os.environ.get(env) or default))


def animals_config_dir(config_dir: str | None = None) -> str:
    """Folder of the animal JSON files."""
    return _resolve(config_dir, CONFIG_DIR_ENV, os.path.join("configs", "animals"))


def output_root(output_dir: str | None = None) -> str:
    """Root folder of everything the package writes."""
    return _resolve(output_dir, OUTPUT_DIR_ENV, "output")


def features_dir(path: str | None = None) -> str:
    """Folder of the per-channel feature tables (``<folder>/<animal>/<animal>_<sweep>_channels.parquet``)."""
    return _resolve(path, FEATURES_DIR_ENV, os.path.join(output_root(), "features"))


def external_data_root() -> str:
    """Folder with external reference data; it contains ``ibl_ephys_atlas/``."""
    return _resolve(None, EXTERNAL_DATA_ENV, os.path.join("data", "external"))


def ibl_ephys_atlas_dir() -> str:
    """Folder of the IBL per-channel feature tables (one sub-folder per release)."""
    return os.path.join(external_data_root(), "ibl_ephys_atlas")


def package_data_dir() -> str:
    """Folder of the small data files installed with the package."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def cache_dir() -> str:
    """User cache folder (``%LOCALAPPDATA%\\probe_loc`` on Windows, else ``$XDG_CACHE_HOME`` or
    ``~/.cache``)."""
    if os.environ.get(CACHE_DIR_ENV):
        return os.path.expanduser(os.environ[CACHE_DIR_ENV])
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    return os.path.join(base or os.path.join(os.path.expanduser("~"), ".cache"), "probe_loc")


def atlas_path(path: str | None = None) -> str:
    """Path of the reference atlas (.npz with a .json file of the same name next to it).

    Raises
    ------
    FileNotFoundError
        If no path is given or a file is missing. The message says how to get an atlas.
    """
    p = path or os.environ.get(ATLAS_ENV)
    how = (f"The reference atlas is not part of this repository. Give its path with --atlas or the "
           f"environment variable {ATLAS_ENV}. To build one from the IBL feature tables run "
           "'probe-loc build-atlas --help'. To try the package without any data run "
           "'python examples/synthetic_demo.py', which makes a small synthetic atlas.")
    if not p:
        raise FileNotFoundError("no reference atlas given. " + how)
    p = os.path.expanduser(str(p))
    sidecar = os.path.splitext(p)[0] + ".json"
    for f in (p, sidecar):
        if not os.path.isfile(f):
            raise FileNotFoundError(f"reference atlas file not found: {f}. " + how)
    return p


def load_animal_config(animal: str, config_dir: str | None = None) -> dict:
    """Read and check ``<config_dir>/<animal>.json`` (schema: ``configs/animals/README.md``).

    Unknown fields are kept and ignored by the package.

    Raises
    ------
    FileNotFoundError
        If the file does not exist; the message lists the animals that do.
    ValueError
        If the file is not valid JSON, or a required field is missing or not a number.
    """
    d = animals_config_dir(config_dir)
    path = os.path.join(d, f"{animal}.json")
    if not os.path.isfile(path):
        known = (sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d)
                 else None)
        found = ("the folder does not exist" if known is None else
                 f"available animals: {', '.join(known) or 'none'}")
        raise FileNotFoundError(
            f"no configuration for animal {animal!r}: {path} not found ({found}). Set the folder with "
            f"--config-dir or {CONFIG_DIR_ENV}; copy configs/animals/example.json to start a new one.")
    try:
        with open(path, encoding="utf-8") as fh:
            c = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(c, dict):
        raise ValueError(f"{path}: expected a JSON object with named fields")
    ins = c.get("insertion") or {}
    values = {f: c.get(f) for f in REQUIRED_ANIMAL_FIELDS}
    for f, v in values.items():
        if v is None:
            raise ValueError(f"{path}: required field {f!r} is missing")
    values.update({f"insertion.{k}": ins.get(k) for k in ("pitch_deg", "roll_deg")})
    for f, v in values.items():
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
            raise ValueError(f"{path}: field {f!r} must be a number, not {v!r}")
    if str(c.get("hemisphere", "right")).lower() not in ("right", "left"):
        raise ValueError(f"{path}: hemisphere must be 'right' or 'left', not {c['hemisphere']!r}")
    return c
