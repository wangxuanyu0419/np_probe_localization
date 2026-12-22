# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Download and check the per-channel feature tables of the IBL electrophysiological atlas.

The tables (International Brain Laboratory, release ``2026_W50``, about 530 MB) are the input of
``probe-loc build-atlas``. They are not part of this repository. Their names, sizes and checksums are in
``probe_loc/data/ibl_ephys_atlas/MANIFEST.json``.

STATUS: on 2026-12-22 the public IBL bucket no longer served these files (HTTP 404). The download will work again
only if IBL restores them, or with ``--base-url`` for another copy. If you have the files, put them into the
destination folder and check them with ``--verify-only``.

Files go to ``<dest>/2026_W50/``; the default of ``--dest`` is ``$PROBE_LOC_EXTERNAL_DATA/ibl_ephys_atlas`` or
``./data/external/ibl_ephys_atlas``.

Rules
    * Anonymous HTTPS GET with the standard library; no credentials.
    * A download goes to ``<file>.part`` and is renamed only if size, sha256 and S3 ETag match the manifest.
    * An existing file is never overwritten. If it does not match, this is reported.
    * Files are only hashed, never opened.

Exit codes
    0  every selected file is present and correct
    1  a file does not match the manifest
    2  a file is missing or could not be downloaded
    3  wrong arguments or unreadable manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request

from .. import config as _config

DEFAULT_MANIFEST = os.path.join(_config.package_data_dir(), "ibl_ephys_atlas", "MANIFEST.json")

READ_BLOCK_BYTES = 1024 * 1024          # 1 MiB read size for hashing / streaming
DISK_MARGIN_BYTES = 1024 ** 3           # keep at least 1 GiB free after a download

# Exit codes (see module docstring)
EXIT_OK, EXIT_MISMATCH, EXIT_MISSING, EXIT_USAGE = 0, 1, 2, 3


# ----------------------------------------------------------------------------------------------
# Hashing helpers
# ----------------------------------------------------------------------------------------------
class _Hasher:
    """Incremental sha256 + plain MD5 + S3-multipart-ETag MD5 over one byte stream.

    S3 multipart ETag = md5( md5(part_1) || md5(part_2) || ... ) + "-" + n_parts, where every part
    except the last has exactly ``part_bytes`` bytes. The IBL files were verified with 8 MiB parts
    (the AWS CLI default); the manifest stores the part size it assumes (``multipart_chunk_bytes``).
    """

    def __init__(self, part_bytes: int):
        self.part_bytes = part_bytes
        self.sha256 = hashlib.sha256()
        self.md5 = hashlib.md5()
        self.part_digests: list[bytes] = []
        self._part = hashlib.md5()
        self._part_fill = 0
        self.n_bytes = 0

    def update(self, block: bytes) -> None:
        """Add the next block of the stream."""
        self.sha256.update(block)
        self.md5.update(block)
        self.n_bytes += len(block)
        # Split the block on part boundaries so each part MD5 covers exactly part_bytes bytes.
        view = memoryview(block)
        while len(view):
            take = min(len(view), self.part_bytes - self._part_fill)
            self._part.update(view[:take])
            self._part_fill += take
            view = view[take:]
            if self._part_fill == self.part_bytes:
                self.part_digests.append(self._part.digest())
                self._part = hashlib.md5()
                self._part_fill = 0

    def etag_matches(self, etag: str) -> bool:
        """True if this stream's content matches an S3 ETag (plain MD5 or ``<md5>-<n_parts>``)."""
        etag = etag.strip('"').lower()
        if "-" not in etag:
            return self.md5.hexdigest() == etag
        digests = list(self.part_digests)
        if self._part_fill:  # trailing partial part
            digests.append(self._part.digest())
        want_md5, want_n = etag.split("-", 1)
        combined = hashlib.md5(b"".join(digests)).hexdigest()
        return combined == want_md5 and str(len(digests)) == want_n


def hash_file(path: str, part_bytes: int) -> _Hasher:
    """Hash an on-disk file (sha256, md5, multipart-ETag parts) without interpreting its content."""
    h = _Hasher(part_bytes)
    with open(path, "rb") as f:
        while True:
            block = f.read(READ_BLOCK_BYTES)
            if not block:
                break
            h.update(block)
    return h


# ----------------------------------------------------------------------------------------------
# Manifest handling
# ----------------------------------------------------------------------------------------------
def load_manifest(path: str) -> dict:
    """Read MANIFEST.json and check the fields used here."""
    with open(path, encoding="utf-8") as f:
        man = json.load(f)
    for key in ("bucket_url", "files", "multipart_chunk_bytes"):
        if key not in man:
            raise ValueError(f"manifest {path} has no '{key}' field")
    for entry in man["files"]:
        for key in ("s3_key", "local_path", "bytes", "etag", "sha256"):
            if key not in entry:
                raise ValueError(f"manifest entry {entry!r} has no '{key}' field")
        lp = entry["local_path"]
        # Refuse absolute paths and '..' so a manifest can never write outside --dest.
        if os.path.isabs(lp) or ".." in lp.replace("\\", "/").split("/"):
            raise ValueError(f"unsafe local_path in manifest: {lp!r}")
    return man


# ----------------------------------------------------------------------------------------------
# Verification and download of one entry
# ----------------------------------------------------------------------------------------------
def verify_existing(path: str, entry: dict, part_bytes: int) -> tuple[bool, str, str]:
    """Check an existing file against its manifest entry.

    Returns (ok, message, sha256_hex). Size is checked first (cheap); then the full hash pass
    checks sha256 (if the manifest has one) and the S3 ETag.
    """
    size = os.path.getsize(path)
    if size != entry["bytes"]:
        return False, f"size {size} != manifest {entry['bytes']}", ""
    h = hash_file(path, part_bytes)
    sha = h.sha256.hexdigest()
    if entry["sha256"] and sha != entry["sha256"]:
        return False, f"sha256 {sha} != manifest {entry['sha256']}", sha
    if not h.etag_matches(entry["etag"]):
        return False, f"S3 ETag check failed (manifest {entry['etag']})", sha
    note = "bytes+sha256+ETag ok" if entry["sha256"] else "bytes+ETag ok (sha256 not yet in manifest)"
    return True, note, sha


def download(url: str, target: str, entry: dict, part_bytes: int,
             timeout_s: float) -> tuple[int, str, str]:
    """Stream ``url`` to ``target + '.part'``, verify, then rename to ``target``.

    Returns (status, message, sha256_hex) with status EXIT_OK / EXIT_MISMATCH / EXIT_MISSING.
    """
    part = target + ".part"
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)

    # Refuse to start if the destination file system would end up with < 1 GiB free.
    free = shutil.disk_usage(os.path.dirname(target) or ".").free
    if free < entry["bytes"] + DISK_MARGIN_BYTES:
        return EXIT_MISSING, f"not enough free disk space at {os.path.dirname(target)} ({free} bytes free)", ""

    if os.path.exists(part):  # leftover from an interrupted run; no resume, start clean
        os.remove(part)

    # Plain anonymous GET. No extra headers are added on purpose.
    req = urllib.request.Request(url, method="GET")
    h = _Hasher(part_bytes)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            # If the server sends an ETag (S3 does; file:// does not), it must be the manifest's:
            # a different ETag means the remote object changed and we would fetch different bytes.
            server_etag = (resp.headers.get("ETag") or "").strip('"')
            if server_etag and server_etag != entry["etag"]:
                return (EXIT_MISMATCH, f"server ETag {server_etag} != manifest {entry['etag']} (remote "
                        "object changed?)", "")
            with open(part, "wb") as out:
                while True:
                    block = resp.read(READ_BLOCK_BYTES)
                    if not block:
                        break
                    h.update(block)
                    out.write(block)
    except urllib.error.HTTPError as e:
        _safe_remove(part)
        return EXIT_MISSING, f"HTTP {e.code} {e.reason} for {url}", ""
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        _safe_remove(part)
        return EXIT_MISSING, f"download failed for {url}: {e}", ""

    sha = h.sha256.hexdigest()
    problems = []
    if h.n_bytes != entry["bytes"]:
        problems.append(f"bytes {h.n_bytes} != manifest {entry['bytes']}")
    if entry["sha256"] and sha != entry["sha256"]:
        problems.append(f"sha256 {sha} != manifest {entry['sha256']}")
    if not h.etag_matches(entry["etag"]):
        problems.append(f"S3 ETag check failed (manifest {entry['etag']})")
    if problems:
        _safe_remove(part)
        return EXIT_MISMATCH, "downloaded file rejected: " + "; ".join(problems), sha

    # Last guard against overwriting: another process may have created the target meanwhile.
    if os.path.exists(target):
        _safe_remove(part)
        return EXIT_MISMATCH, "target appeared during download; not overwritten", sha
    os.replace(part, target)
    return EXIT_OK, f"downloaded {h.n_bytes} bytes, verified", sha


def _safe_remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Parser of ``probe-loc fetch-tables``."""
    ap = argparse.ArgumentParser(
        prog="probe-loc fetch-tables",
        description="Download and check the IBL per-channel feature tables (release 2026_W50), the input of "
                    "'probe-loc build-atlas'. On 2026-12-22 the public IBL bucket returned 404 for these files, so "
                    "the download works only if they are restored or with --base-url. Files that you already have "
                    "can be checked with --verify-only.",
        epilog="exit codes: 0 all files present and correct, 1 a file does not match, 2 a file is missing, 3 "
               "wrong arguments")
    ap.add_argument("--dest", default=None,
                    help="destination folder; default: $PROBE_LOC_EXTERNAL_DATA/ibl_ephys_atlas or "
                         "./data/external/ibl_ephys_atlas")
    ap.add_argument("--verify-only", action="store_true", help="only check files that are already there")
    ap.add_argument("--only", action="append", default=[], metavar="PREFIX",
                    help="only files whose path starts with this text, e.g. 2026_W50/channels (repeatable)")
    ap.add_argument("--base-url", default=None,
                    help="another server or file:// folder with the same layout as the bucket")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST,
                    help="checksum manifest (default: the one of the package)")
    ap.add_argument("--timeout", type=float, default=60.0, help="network timeout in seconds (default 60)")
    return ap


def main(argv=None) -> int:
    """Command-line entry point; returns the exit code (module docstring)."""
    args = build_parser().parse_args(argv)
    try:
        man = load_manifest(args.manifest)
    except (OSError, ValueError) as e:  # json.JSONDecodeError is a ValueError
        print(f"error: cannot use manifest: {e}", file=sys.stderr)
        return EXIT_USAGE

    dest = args.dest or _config.ibl_ephys_atlas_dir()
    base_url = (args.base_url or man["bucket_url"]).rstrip("/") + "/"
    part_bytes = int(man["multipart_chunk_bytes"])
    print(f"destination: {os.path.abspath(dest)}")
    print("source     : " + ("none (--verify-only)" if args.verify_only else base_url))

    entries = [e for e in man["files"]
               if not args.only or any(e["local_path"].startswith(s) for s in args.only)]
    if not entries:
        print("error: no file matches --only", file=sys.stderr)
        return EXIT_USAGE

    worst = EXIT_OK
    for entry in entries:
        target = os.path.join(dest, entry["local_path"])
        if os.path.exists(target):
            ok, msg, _ = verify_existing(target, entry, part_bytes)
            status = EXIT_OK if ok else EXIT_MISMATCH
            label = "OK      " if ok else "MISMATCH"
        elif args.verify_only:
            status, msg, label = EXIT_MISSING, "not present", "MISSING "
        else:
            status, msg, _ = download(base_url + entry["s3_key"], target, entry, part_bytes, args.timeout)
            label = {EXIT_OK: "FETCHED ", EXIT_MISMATCH: "REJECTED", EXIT_MISSING: "FAILED  "}[status]
        print(f"{label} {entry['local_path']}: {msg}")
        if status == EXIT_MISMATCH:                              # a mismatch outranks a missing file
            worst = EXIT_MISMATCH
        elif status == EXIT_MISSING and worst == EXIT_OK:
            worst = EXIT_MISSING
    if worst == EXIT_MISSING and not args.verify_only:
        print("Some files could not be downloaded. The public bucket did not serve them on 2026-12-22 either; see "
              "'probe-loc fetch-tables --help'.")
    return worst


if __name__ == "__main__":
    sys.exit(main())
