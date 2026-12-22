# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Probe geometry from an electrode table: site x / y -> shank, column and bank.

Two x encodings of the same NP2014 layout are found in recording files: {8, 40, 258, 290, ...} and
{27, 59, 277, 309, ...} um. Shank and column are therefore taken from the RANK of the unique x values,
never from absolute positions. ``ypos_um`` is the height above the lowest electrode of the shank, not a
depth in the brain.

One bank here means one "All Shanks" recording configuration: 96 channels per shank = 48 rows x 15 um =
720 um. The 1280 electrodes of a shank give 13 full banks and a partial one.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd

__all__ = ["Geometry", "assign_shank_and_column", "detect_banks", "build_geometry"]

ROW_SPACING_UM = 15.0
ROWS_PER_BANK = 48
BANK_SPAN_UM = ROW_SPACING_UM * ROWS_PER_BANK  # 720 um


@dataclasses.dataclass
class Geometry:
    """Per-electrode geometry, in the row order of the electrode table.

    xpos_um, ypos_um: positions as given; shank_index, column_index, bank_index: 0-based integers;
    n_shanks; shank_pitch_um and column_pitch_um: medians measured from x (None if not defined);
    row_grid_residual_um: largest distance of any ypos_um from the 15 um row grid (about 0 for NP2014;
    if it is large, the bank indices are not meaningful).
    """

    n_channels: int
    xpos_um: np.ndarray
    ypos_um: np.ndarray
    shank_index: np.ndarray
    column_index: np.ndarray
    bank_index: np.ndarray
    n_shanks: int
    shank_pitch_um: float | None
    column_pitch_um: float | None
    row_grid_residual_um: float

    def to_dataframe(self) -> pd.DataFrame:
        """One row per electrode: channel_index, shank, column, x_um, y_um, bank."""
        return pd.DataFrame(
            {
                "channel_index": np.arange(self.n_channels),
                "shank": self.shank_index,
                "column": self.column_index,
                "x_um": self.xpos_um,
                "y_um": self.ypos_um,
                "bank": self.bank_index,
            }
        )


def assign_shank_and_column(xpos_um: np.ndarray):
    """0-based shank and column of every electrode from the rank of its x position.

    The sorted unique x values are paired: shank 0 has the two smallest, shank 1 the next two, and so on;
    the column is the position within the pair (0 = smaller x).

    Returns
    -------
    shank_index, column_index : (n,) int arrays
    n_shanks : int
    shank_pitch_um : float, or None for a single shank
    column_pitch_um : float

    Raises
    ------
    ValueError
        If the number of unique x values is odd, i.e. the layout is not "n shanks x 2 columns".
    """
    xpos_um = np.asarray(xpos_um, dtype=float)
    unique_xpos = np.unique(xpos_um)
    if len(unique_xpos) % 2 != 0:
        raise ValueError(
            f"assign_shank_and_column: expected an even number of unique Xpos "
            f"values (N shanks x 2 columns), got {len(unique_xpos)}: "
            f"{unique_xpos.tolist()}. This electrode table does not have two columns per shank."
        )
    n_shanks = len(unique_xpos) // 2

    xpos_rank = np.searchsorted(unique_xpos, xpos_um)
    shank_index = (xpos_rank // 2).astype(int)
    column_index = (xpos_rank % 2).astype(int)

    shank_centers = unique_xpos.reshape(n_shanks, 2).mean(axis=1)
    shank_pitch_um = float(np.median(np.diff(shank_centers))) if n_shanks >= 2 else None
    column_spacings = unique_xpos.reshape(n_shanks, 2)[:, 1] - unique_xpos.reshape(n_shanks, 2)[:, 0]
    column_pitch_um = float(np.median(column_spacings))

    return shank_index, column_index, n_shanks, shank_pitch_um, column_pitch_um


def detect_banks(ypos_um: np.ndarray, row_spacing_um: float = ROW_SPACING_UM,
                  rows_per_bank: int = ROWS_PER_BANK):
    """0-based bank of every electrode: row index (ypos_um / row_spacing_um, rounded) // rows_per_bank.

    Returns
    -------
    bank_index : (n,) int array
    row_grid_residual_um : float
        Largest distance of a ypos_um from the row grid; a warning is given above a quarter row.
    """
    ypos_um = np.asarray(ypos_um, dtype=float)
    row_index = np.round(ypos_um / row_spacing_um)
    residual_um = float(np.max(np.abs(ypos_um - row_index * row_spacing_um))) if len(ypos_um) else 0.0
    if residual_um > row_spacing_um / 4:
        warnings.warn(
            f"detect_banks: Ypos values deviate from the expected "
            f"{row_spacing_um} um row grid by up to {residual_um:.3f} um; "
            f"bank assignment may not be meaningful for this file.",
            stacklevel=2,
        )
    bank_index = (row_index.astype(int) // rows_per_bank).astype(int)
    return bank_index, residual_um


def build_geometry(xpos_um: np.ndarray, ypos_um: np.ndarray) -> Geometry:
    """:class:`Geometry` of an electrode table from its x and y columns (um)."""
    xpos_um = np.asarray(xpos_um, dtype=float)
    ypos_um = np.asarray(ypos_um, dtype=float)
    if xpos_um.shape != ypos_um.shape:
        raise ValueError(
            f"build_geometry: xpos_um shape {xpos_um.shape} != ypos_um shape "
            f"{ypos_um.shape}"
        )

    shank_index, column_index, n_shanks, shank_pitch_um, column_pitch_um = (
        assign_shank_and_column(xpos_um)
    )
    bank_index, row_grid_residual_um = detect_banks(ypos_um)

    return Geometry(
        n_channels=len(xpos_um),
        xpos_um=xpos_um,
        ypos_um=ypos_um,
        shank_index=shank_index,
        column_index=column_index,
        bank_index=bank_index,
        n_shanks=n_shanks,
        shank_pitch_um=shank_pitch_um,
        column_pitch_um=column_pitch_um,
        row_grid_residual_um=row_grid_residual_um,
    )
