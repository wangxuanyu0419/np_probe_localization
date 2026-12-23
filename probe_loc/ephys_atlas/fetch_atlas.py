# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Download the reference atlas ``brainwide_v1`` (``probe-loc fetch-atlas``).

The atlas is too large for the repository, so it is a file attached to a release on GitHub. The package contains
its description (``probe_loc/data/atlas/brainwide_v1/ephys_atlas_brainwide_v1.json``), with the size and the SHA-256
of the file. ``probe-loc localize`` calls this module once if no other atlas is chosen and the file is missing.

Destination: ``config.downloaded_atlas_dir()`` (``atlas`` in the user cache folder of the package), or ``--dest``.
Written there: ``ephys_atlas_brainwide_v1.npz`` and, beside it, a copy of the ``.json`` file.

Rules
    * Anonymous HTTPS GET with the standard library; no credentials.
    * A download goes to a temporary file in the destination folder and is renamed only if size and SHA-256 match.
    * A correct file that is already there is not downloaded again. A wrong file is reported and only replaced with
      ``--force``.

Exit codes
    0  the atlas is present and correct
    1  the file that is there, or the downloaded file, does not match the description
    2  the file could not be downloaded or written
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

from .. import config as _config

#: Page with all releases, for a download by hand.
RELEASES_URL = "https://github.com/wangxuanyu0419/np_probe_localization/releases"
#: Address of the file attached to the release that first published this atlas.
ATLAS_URL = f"{RELEASES_URL}/download/v0.3.0/{_config.DEFAULT_ATLAS_NPZ}"
READ_BLOCK_BYTES = 1024 * 1024
EXIT_OK, EXIT_MISMATCH, EXIT_FAILED = 0, 1, 2


class AtlasMismatchError(ValueError):
    """The file does not have the size or the SHA-256 of the description."""


class AtlasDownloadError(FileNotFoundError):
    """The atlas is missing and could not be downloaded."""


def sha256_of(path: str) -> str:
    """SHA-256 of a file, read in blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(READ_BLOCK_BYTES), b""):
            h.update(block)
    return h.hexdigest()


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _check(n_bytes: int, sha256: str, want: dict) -> str:
    """Empty text if size and SHA-256 are those of the description, else what is wrong."""
    if n_bytes != want["npz_bytes"]:
        return f"it has {n_bytes} bytes instead of {want['npz_bytes']}"
    if sha256 != want["npz_sha256"]:
        return f"its SHA-256 is {sha256} instead of {want['npz_sha256']}"
    return ""


def _download(url: str, folder: str, want: dict, timeout_s: float) -> str:
    """Download to a temporary file in ``folder``, check it and return its path."""
    total, done, h = int(want["npz_bytes"]), 0, hashlib.sha256()
    by_hand = (f"With another computer you can download {url} and put it into {folder}, then run "
               "'probe-loc fetch-atlas' again to check it.")
    tmp = os.path.join(folder, f"{want['npz_file']}.{os.getpid()}.part")
    try:
        with open(tmp, "wb") as out, urllib.request.urlopen(url, timeout=timeout_s) as resp:
            shown = -1
            while block := resp.read(READ_BLOCK_BYTES):
                done += len(block)
                if done > total:                                  # not our file: do not fill the disk
                    break
                h.update(block)
                out.write(block)
                percent = 100 * done // total
                if percent // (1 if sys.stderr.isatty() else 10) != shown:
                    shown = percent // (1 if sys.stderr.isatty() else 10)
                    print(f"\r  {done / 1e6:7.1f} of {total / 1e6:.1f} MB ({percent} %)", end="", file=sys.stderr,
                          flush=True)
            print(file=sys.stderr)
    except urllib.error.HTTPError as exc:
        _remove(tmp)
        raise AtlasDownloadError(
            f"the server answered {exc.code} {exc.reason} for {url}. What you can do: open {RELEASES_URL} in a "
            f"browser, download {want['npz_file']} by hand, put it into {folder} and run 'probe-loc fetch-atlas' "
            "again (with the same --dest, if you used one) to check it. Or give 'probe-loc localize' another atlas "
            "with --atlas."
            ) from exc
    except OSError as exc:                                        # URLError, timeouts, disk errors
        _remove(tmp)
        raise AtlasDownloadError(f"could not download {url}: {getattr(exc, 'reason', exc)}. Is this computer "
                                 f"offline? {by_hand}") from exc
    except BaseException:                                         # e.g. Ctrl-C: leave no partial file
        _remove(tmp)
        raise
    wrong = _check(done, h.hexdigest(), want)
    if wrong:
        _remove(tmp)
        raise AtlasMismatchError(f"the file downloaded from {url} is not the atlas described in this package: "
                                 f"{wrong}. It was deleted.")
    return tmp


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def fetch_atlas(dest: str | None = None, url: str = ATLAS_URL, force: bool = False, timeout_s: float = 60.0) -> str:
    """Make sure that the atlas ``brainwide_v1`` and its description are in ``dest``; returns the path of the .npz.

    Raises
    ------
    AtlasDownloadError
        If the file is missing and cannot be downloaded or written.
    AtlasMismatchError
        If the file that is there (without ``force``) or the downloaded file is not the described one.
    """
    dest = os.path.expanduser(dest or _config.downloaded_atlas_dir())
    sidecar = _config.packaged_atlas_json()
    with open(sidecar, "rb") as fh:
        description = fh.read()
    want = json.loads(description)
    target = os.path.join(dest, want["npz_file"])
    try:
        os.makedirs(dest, exist_ok=True)
        if os.path.isfile(target):
            wrong = _check(os.path.getsize(target), sha256_of(target), want)
            if not wrong:
                _say(f"reference atlas already present: {target}")
            elif not force:
                raise AtlasMismatchError(f"{target} is not the atlas described in this package: {wrong}. Use "
                                         "'probe-loc fetch-atlas --force' to replace it.")
        else:
            wrong = "missing"
        if wrong:
            _say(f"downloading the reference atlas ({want['npz_bytes'] / 1e6:.0f} MB)\n  from {url}\n  to   {target}")
            tmp = _download(url, dest, want, timeout_s)
            os.replace(tmp, target)
            _say("  size and SHA-256 are correct")
        beside = os.path.splitext(target)[0] + ".json"
        if not os.path.isfile(beside) or open(beside, "rb").read() != description:
            with open(beside + ".part", "wb") as fh:
                fh.write(description)
            os.replace(beside + ".part", beside)
    except AtlasDownloadError:
        raise
    except OSError as exc:
        raise AtlasDownloadError(f"cannot write the reference atlas to {dest}: {exc}. Choose another folder with "
                                 f"--dest or {_config.CACHE_DIR_ENV}.") from exc
    return target


def default_atlas(allow_download: bool = True) -> str:
    """Path of the downloaded reference atlas; downloads it first if it is missing and this is allowed.

    Not allowed: ``allow_download=False`` or the environment variable ``PROBE_LOC_NO_DOWNLOAD`` set to anything but
    0 or empty."""
    target = _config.downloaded_atlas_path()
    if all(os.path.isfile(f) for f in (target, os.path.splitext(target)[0] + ".json")):
        return target
    if not allow_download or _config.downloads_forbidden():
        raise FileNotFoundError(
            f"the reference atlas {target} is missing and downloads are switched off. Run 'probe-loc fetch-atlas' "
            f"once, or give another atlas with --atlas or {_config.ATLAS_ENV}.")
    _say("The reference atlas is not on this computer yet. It is downloaded once (switch this off with "
         f"--no-download or {_config.NO_DOWNLOAD_ENV}=1).")
    return fetch_atlas()


def build_parser() -> argparse.ArgumentParser:
    """Parser of ``probe-loc fetch-atlas``."""
    ap = argparse.ArgumentParser(
        prog="probe-loc fetch-atlas",
        description="Download the reference atlas brainwide_v1 from the GitHub release and check its size and "
                    "SHA-256. Nothing is downloaded if the correct file is already there.",
        epilog="exit codes: 0 the atlas is present and correct, 1 a file does not match, 2 the download or writing "
               "failed")
    ap.add_argument("--dest", default=None, metavar="DIR",
                    help="destination folder (default: the folder where 'probe-loc localize' looks for it, 'atlas' "
                         f"in the user cache folder or in {_config.CACHE_DIR_ENV}). With another folder, give the "
                         "file to localize with --atlas")
    ap.add_argument("--url", default=ATLAS_URL, help="another address of the same file (http, https or file)")
    ap.add_argument("--force", action="store_true", help="replace a file that does not match")
    ap.add_argument("--timeout", type=float, default=60.0, help="network timeout in seconds (default 60)")
    return ap


def main(argv=None) -> int:
    """Command-line entry point; returns the exit code (module docstring)."""
    a = build_parser().parse_args(argv)
    try:
        print(fetch_atlas(a.dest, a.url, a.force, a.timeout))
    except AtlasMismatchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_MISMATCH
    except AtlasDownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
