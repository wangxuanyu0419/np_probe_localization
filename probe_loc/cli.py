# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Command line of the package: ``probe-loc <command> [options]`` or ``python -m probe_loc <command>``.

Each command forwards its options to one module, which also documents them (``probe-loc <command> -h``).
"""
from __future__ import annotations

import importlib
import sys

from . import __version__

#: command -> (module with a ``main(argv) -> int``, one-line help)
COMMANDS = {
    "localize": ("probe_loc.ephys_atlas.pipeline",
                 "localise one probe and write per-site area probabilities and channel maps"),
    "features": ("probe_loc.ephys_atlas.features",
                 "compute the per-channel feature table of a depth sweep from NWB files"),
    "channel-map": ("probe_loc.channel_map.cli",
                    "select a channel map from a table of per-site probabilities, or write presets"),
    "fetch-atlas": ("probe_loc.ephys_atlas.fetch_atlas",
                    "download the reference atlas (localize does this once if it is missing)"),
    "build-atlas": ("probe_loc.ephys_atlas.build_cli",
                    "build the reference atlas from the IBL feature tables"),
    "validate-ibl": ("probe_loc.ephys_atlas.validate_ibl",
                     "leave-one-insertion-out validation and temperature calibration on IBL probes"),
    "fetch-tables": ("probe_loc.ephys_atlas.fetch_tables",
                     "download (if still served) and check the IBL feature tables"),
}


def _usage() -> str:
    width = max(map(len, COMMANDS))
    lines = ["usage: probe-loc <command> [options]", "", "commands:"]
    lines += [f"  {c:<{width}}  {h}" for c, (_, h) in COMMANDS.items()]
    lines += ["", "options:", "  -h, --help     show this message",
              "  --version      show the version", "",
              "Run 'probe-loc <command> --help' for the options of one command."]
    return "\n".join(lines)


def main(argv=None) -> int:
    """Run one command; returns the exit code (2 for a usage error)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0 if argv else 2
    if argv[0] == "--version":
        print(f"probe-loc {__version__}")
        return 0
    if argv[0] not in COMMANDS:
        print(f"probe-loc: unknown command {argv[0]!r}\n\n{_usage()}", file=sys.stderr)
        return 2
    module = importlib.import_module(COMMANDS[argv[0]][0])
    return int(module.main(argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
