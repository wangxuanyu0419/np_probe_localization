# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Presets with all 384 channels in one uninterrupted run on ONE shank.

A depth sweep with the "All Shanks" presets records 96 electrodes (720 um) per shank and file. LF-band features
that use a median reference over the recorded stretch then differ from those of the IBL atlas, whose probes
record 3.84 mm at once. The presets of this module record 192 rows (2880 um) of one shank per file, rows
``start_row .. start_row + 191``. One set starts at the lowest electrode, a second one 2880 um higher.

They are a proposal: no recording has been made with them, and whether a 2.88 mm reference brings the LF
features close enough to the atlas is not known.

Any 384 consecutive electrodes of one shank can be recorded together: within a bank every offset belongs to
another channel, and 384 consecutive electrodes contain every offset once. The code does not rely on this
argument; every map is checked with ``wiring.validate_map``. The run must fit on the shank (``start_row`` <= 448).
On NP2010 the on-shank reference electrodes make most runs invalid, and ``validate_map`` raises an error.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import io as IO
from . import wiring as W

#: Electrodes (and channels) in one long single-shank preset.
LONG_SHANK_N_ELECTRODES = W.N_CHANNELS                          # 384
#: Rows covered by one preset (2 columns per row).
LONG_SHANK_N_ROWS = LONG_SHANK_N_ELECTRODES // W.COLS_PER_SHANK  # 192 rows = 2880 um
#: Default start rows: from the lowest electrode, and 2880 um higher.
LONG_SHANK_START_ROWS = (0, LONG_SHANK_N_ROWS)
#: Highest start row whose 192-row run still fits on the 640-row shank.
MAX_START_ROW = W.ELECTRODES_PER_SHANK // W.COLS_PER_SHANK - LONG_SHANK_N_ROWS   # 448


def long_shank_preset(shank: int, start_row: int = 0,
                      part_number: str = W.DEFAULT_PART_NUMBER) -> pd.DataFrame:
    """All 384 channels on one shank, contiguous from ``start_row``.

    Parameters
    ----------
    shank : int
        Hardware shank 0..3 (x = 27 + 250*shank um).
    start_row : int
        First row (0 = lowest electrode row; row pitch 15 um). The preset covers rows
        ``start_row .. start_row + 191``, i.e. ``y_um`` from ``15*start_row`` to
        ``15*(start_row + 191)`` (2880 um of shank including the last row). 0..448.
    part_number : str
        Probe part number (default NP2014). The map is validated against its wiring rule.

    Returns
    -------
    DataFrame with 384 rows sorted by channel: ``channel, shank, electrode, bank, x_um, y_um``.
    ``attrs`` carries ``preset``, ``start_row``, ``y_range_um``.

    Raises
    ------
    ValueError
        If the shank or start row is out of range, or the wiring rule rejects the map.
    """
    pn = W.check_part_number(part_number)
    shank = int(shank)
    start_row = int(start_row)
    if not 0 <= shank < W.N_SHANKS:
        raise ValueError(f"shank must be 0..{W.N_SHANKS - 1}")
    if not 0 <= start_row <= MAX_START_ROW:
        raise ValueError(f"start_row must be 0..{MAX_START_ROW} so that {LONG_SHANK_N_ROWS} rows "
                         f"fit on the {W.ELECTRODES_PER_SHANK // W.COLS_PER_SHANK}-row shank")
    e0 = W.COLS_PER_SHANK * start_row
    electrode = np.arange(e0, e0 + LONG_SHANK_N_ELECTRODES)
    sh = np.full(electrode.size, shank)
    channel = W.channel_of_electrode(sh, electrode)
    x, y = W.site_xy_um(sh, electrode)
    m = pd.DataFrame(dict(channel=channel, shank=sh, electrode=electrode,
                          bank=W.bank_of_electrode(electrode), x_um=x, y_um=y))
    m = m.sort_values("channel").reset_index(drop=True)
    W.validate_map(m, pn)            # every channel once, every site wired to its channel
    y0, y1 = float(y.min()), float(y.max())
    m.attrs.update(preset=f"long shank {shank}, rows {start_row}-{start_row + LONG_SHANK_N_ROWS - 1}",
                   start_row=start_row, y_range_um=f"{y0:.0f}-{y1:.0f}")
    return m


def preset_file_stem(shank: int, start_row: int) -> str:
    """File stem of a long-shank preset, e.g. ``long_shank_s0_y0000-2865um``."""
    y0 = W.Y_PITCH_UM * start_row
    y1 = W.Y_PITCH_UM * (start_row + LONG_SHANK_N_ROWS - 1)
    return f"long_shank_s{int(shank)}_y{y0:04.0f}-{y1:04.0f}um"


def write_long_shank_presets(out_dir, shanks=tuple(range(W.N_SHANKS)),
                             start_rows=LONG_SHANK_START_ROWS, *,
                             reference: str = IO.DEFAULT_REFERENCE, flavor: str = "openephys",
                             part_number: str = W.DEFAULT_PART_NUMBER) -> pd.DataFrame:
    """Write one IMRO + CSV file per (shank, start row) and an ``index.csv``.

    Parameters
    ----------
    out_dir : path, created if missing.
    shanks, start_rows : which presets (default 4 shanks x start rows 0 and 192 = 8 files).
    reference, flavor, part_number : as for :func:`probe_loc.channel_map.io.write_imro`
        (default reference "ext").

    Returns
    -------
    DataFrame, one row per preset: ``file, shank, start_row, y_min_um, y_max_um, n_channels,
    n_banks_used, contiguous, imro_round_trip_ok, reference``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r0 in start_rows:
        for s in shanks:
            m = long_shank_preset(s, r0, part_number)
            stem = out_dir / preset_file_stem(s, r0)
            f = IO.write_imro(m, stem.with_suffix(".imro"), reference=reference, flavor=flavor,
                              part_number=part_number)
            IO.write_map_csv(m, stem.with_suffix(".csv"), reference=reference,
                             extra_header=dict(note="long single-shank preset; not tested on "
                                                    "hardware"))
            back = IO.read_imro(f, part_number=part_number)
            ok = bool(np.array_equal(back.sort_values("channel")["electrode"].to_numpy(),
                                     m["electrode"].to_numpy())
                      and (back["shank"] == s).all())
            el = np.sort(m["electrode"].to_numpy())
            rows.append(dict(file=f.name, shank=int(s), start_row=int(r0),
                             y_min_um=float(m["y_um"].min()), y_max_um=float(m["y_um"].max()),
                             n_channels=int(len(m)), n_banks_used=int(m["bank"].nunique()),
                             contiguous=bool(np.all(np.diff(el) == 1)),
                             imro_round_trip_ok=ok, reference=reference))
    idx = pd.DataFrame(rows)
    idx.to_csv(out_dir / "index.csv", index=False)
    return idx
