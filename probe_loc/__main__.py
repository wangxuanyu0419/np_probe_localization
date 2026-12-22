# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Entry point of ``python -m probe_loc``; see :mod:`probe_loc.cli`."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
