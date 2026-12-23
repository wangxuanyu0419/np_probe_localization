# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Where the package finds its inputs and writes its outputs.

Every location has a neutral default and can be changed with a command-line option or an environment
variable. Precedence: option (function argument), then the environment variable, then the default. The default
of the reference atlas is the file that ``probe-loc fetch-atlas`` puts into the user cache folder; most other
defaults lie below the current working directory.

==============================  =============================  ==================================
environment variable            default                        content
==============================  =============================  ==================================
``PROBE_LOC_CONFIG_DIR``        ``./configs/animals``          one JSON file per animal
``PROBE_LOC_ATLAS``             ``<cache>/atlas`` (download)   reference atlas ``.npz`` (+ ``.json``)
``PROBE_LOC_OUTPUT_DIR``        ``./output``                   everything the package writes
``PROBE_LOC_FEATURES_DIR``      ``<output>/features``          per-channel feature tables
``PROBE_LOC_EXTERNAL_DATA``     ``./data/external``            contains ``ibl_ephys_atlas/``
``PROBE_LOC_CACHE_DIR``         user cache folder              downloaded reference atlas, and area
                                                               volumes cut from the Allen atlas
``PROBE_LOC_NO_DOWNLOAD``       not set                        1: never download the reference atlas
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
NO_DOWNLOAD_ENV = "PROBE_LOC_NO_DOWNLOAD"

#: Fields an animal file must contain (all numbers).
REQUIRED_ANIMAL_FIELDS = ("probe_center_AP_mm", "probe_center_ML_mm", "insertion_depth_mm_recorded")
#: The reference atlas that is used if no other is chosen. Source and licence: THIRD_PARTY_NOTICES.md.
DEFAULT_ATLAS_NAME = "brainwide_v1"
DEFAULT_ATLAS_NPZ = f"ephys_atlas_{DEFAULT_ATLAS_NAME}.npz"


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


def packaged_atlas_json() -> str:
    """Description of the default reference atlas (grid, features, build, size and SHA-256 of the ``.npz`` file). It
    is installed with the package; the ``.npz`` file itself is not."""
    return os.path.join(package_data_dir(), "atlas", DEFAULT_ATLAS_NAME, DEFAULT_ATLAS_NPZ[:-4] + ".json")


def cache_dir() -> str:
    """User cache folder (``%LOCALAPPDATA%\\probe_loc`` on Windows, else ``$XDG_CACHE_HOME`` or
    ``~/.cache``)."""
    if os.environ.get(CACHE_DIR_ENV):
        return os.path.expanduser(os.environ[CACHE_DIR_ENV])
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    return os.path.join(base or os.path.join(os.path.expanduser("~"), ".cache"), "probe_loc")


def downloaded_atlas_dir() -> str:
    """Folder of the downloaded reference atlas: ``atlas`` in :func:`cache_dir`."""
    return os.path.join(cache_dir(), "atlas")


def downloaded_atlas_path() -> str:
    """Path of the reference atlas after ``probe-loc fetch-atlas`` (it may not exist yet)."""
    return os.path.join(downloaded_atlas_dir(), DEFAULT_ATLAS_NPZ)


def downloads_forbidden() -> bool:
    """True if ``PROBE_LOC_NO_DOWNLOAD`` is set to anything but 0 or empty."""
    return os.environ.get(NO_DOWNLOAD_ENV, "").strip() not in ("", "0")


def chosen_atlas(path: str | None = None) -> str | None:
    """The atlas given by the user: ``path`` or ``PROBE_LOC_ATLAS``; None if neither is given."""
    p = path or os.environ.get(ATLAS_ENV)
    return os.path.expanduser(str(p)) if p else None


def atlas_path(path: str | None = None) -> str:
    """Path of the reference atlas (.npz with a .json file of the same name next to it).

    The first of these that is given: ``path`` (the option ``--atlas``), the environment variable
    ``PROBE_LOC_ATLAS``, the downloaded atlas (:func:`downloaded_atlas_path`). Nothing is downloaded here; see
    ``ephys_atlas.fetch_atlas``.

    Raises
    ------
    FileNotFoundError
        If a file of the chosen atlas is missing. The message says how to choose another atlas.
    """
    p = chosen_atlas(path) or downloaded_atlas_path()
    how = (f"Without --atlas and the environment variable {ATLAS_ENV} the downloaded atlas is used; "
           "'probe-loc fetch-atlas' downloads it. To use another atlas give the path of its .npz file, with the "
           ".json file beside it. 'probe-loc build-atlas --help' describes how to build one from the IBL feature "
           "tables. To try the package on invented data run "
           "'python examples/synthetic_demo.py', which makes a small synthetic atlas.")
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
