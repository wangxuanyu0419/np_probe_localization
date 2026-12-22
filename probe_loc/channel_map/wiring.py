# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Wiring of the Neuropixels 2.0 four-shank probe: which sites can each channel record?

Each shank has 1280 electrodes (640 rows x 2 columns, 15 um row pitch, 32 um column pitch). On one shank they
are grouped into banks of 384 (bank = electrode // 384; bank 3 has only 128 electrodes) and within a bank
into 8 blocks of 48. The 384 channels are grouped into 8 blocks of 48 as well:

    electrode(channel, shank, bank) = 384*bank + 48*BLOCK_MAP[shank][channel // 48] + channel % 48

``BLOCK_MAP[shank]`` is another permutation of the 8 blocks for every shank. Consequences:

* every site (shank, electrode) belongs to exactly ONE channel;
* a channel reaches 3 or 4 sites per shank, 13 or 14 in total;
* the candidate sites of different channels never overlap: they partition the 5120 sites. Two sites
  exclude each other if and only if they share a channel.

Sources
    SpikeGLX (https://github.com/billkarsh/SpikeGLX), ``Src-imro/IMROTbl_T24base.cpp`` (block map and rule) and
    ``IMROTbl.cpp`` (probe types and geometry). The Open Ephys Neuropix-PXI plugin
    (https://github.com/open-ephys-plugins/neuropixels-pxi, version 1.0.2) uses the same rule; the test suite
    compares this module with channel configurations written by the plugin.

Coordinates
    ``x_um`` = 27 + 32*column + 250*shank, as Open Ephys writes it. probeinterface has no 27 um offset
    (``x_pi_um``). ``y_um`` = 15*row = height above the lowest electrode of the shank. The end of the tip is
    217 um below the lowest electrode (probeinterface NP2014 contour).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------
N_SHANKS = 4
ELECTRODES_PER_SHANK = 1280
N_CHANNELS = 384
ELECTRODES_PER_BANK = 384
N_BANKS = 4                  # bank 3 is partial (128 electrodes)
BLOCK_SIZE = 48              # consecutive channels / electrodes per block
BLOCKS_PER_BANK = 8
COLS_PER_SHANK = 2
X_PITCH_UM = 32.0
Y_PITCH_UM = 15.0
SHANK_PITCH_UM = 250.0
X0_OPENEPHYS_UM = 27.0       # centre of the left column in Open Ephys files
TIP_TO_LOWEST_ELECTRODE_UM = 217.0

# Channel block -> electrode block, one row per shank. Table of SpikeGLX Src-imro/IMROTbl_T24base.cpp
# (``blockMap``); licence text in THIRD_PARTY_NOTICES.
BLOCK_MAP = np.array([
    [0, 6, 1, 7, 2, 4, 3, 5],
    [6, 0, 7, 1, 4, 2, 5, 3],
    [2, 4, 3, 5, 0, 6, 1, 7],
    [4, 2, 5, 3, 6, 0, 7, 1],
], dtype=int)


# Part numbers whose 4-shank wiring follows this rule.
#  NP2013 / NP2014: commercial 2.0 multishank (without / with cap), SpikeGLX type 2013.
#  NP2010 / PRB2_4_2_0640_0: pre-commercial phase-1 multishank, SpikeGLX type 24.
# NP2020 / NP2021 (quad base, 1536 channels, "simple bank" mapping) are NOT supported.
SUPPORTED_PART_NUMBERS = ("NP2014", "NP2013", "NP2010", "PRB2_4_2_0640_0")
DEFAULT_PART_NUMBER = "NP2014"

# Type-24 (NP2010) probes have on-shank reference electrodes that cannot be used as
# recording sites: 127, 511, 895 and 1279 on every shank (SpikeGLX help page on imro tables).
# NP2013 / NP2014 have none. Excluding them for NP2010 follows from that page and has not been
# tested on hardware.
_REF_ELECTRODES_TYPE24 = (127, 511, 895, 1279)


def check_part_number(part_number: str) -> str:
    """Return the normalised part number or raise ValueError if the rule does not apply."""
    pn = str(part_number).strip().upper()
    if pn not in SUPPORTED_PART_NUMBERS:
        raise ValueError(
            f"part number {part_number!r} not supported; the 4-shank block wiring rule is "
            f"verified for {SUPPORTED_PART_NUMBERS} only (NP2020/NP2021 quad-base probes use "
            "a different mapping)")
    return pn


def reference_electrodes(part_number: str = DEFAULT_PART_NUMBER) -> tuple:
    """Shank-local electrode indices that are on-shank references (not recordable)."""
    pn = check_part_number(part_number)
    return _REF_ELECTRODES_TYPE24 if pn in ("NP2010", "PRB2_4_2_0640_0") else ()


def electrode_of(channel, shank, bank):
    """Shank-local electrode index reached by ``channel`` on ``shank`` in ``bank``.

    Vectorised. Returns -1 where the electrode would not exist (>= 1280, bank 3 only).
    """
    channel = np.asarray(channel, dtype=int)
    shank = np.asarray(shank, dtype=int)
    bank = np.asarray(bank, dtype=int)
    if np.any((channel < 0) | (channel >= N_CHANNELS)):
        raise ValueError("channel out of range 0..383")
    if np.any((shank < 0) | (shank >= N_SHANKS)):
        raise ValueError("shank out of range 0..3")
    if np.any((bank < 0) | (bank >= N_BANKS)):
        raise ValueError("bank out of range 0..3")
    el = ELECTRODES_PER_BANK * bank + BLOCK_SIZE * BLOCK_MAP[shank, channel // BLOCK_SIZE] \
        + channel % BLOCK_SIZE
    return np.where(el < ELECTRODES_PER_SHANK, el, -1)


def channel_of_electrode(shank, electrode):
    """Acquisition channel (0..383) that site (shank, electrode) is wired to. Vectorised."""
    shank = np.asarray(shank, dtype=int)
    electrode = np.asarray(electrode, dtype=int)
    if np.any((electrode < 0) | (electrode >= ELECTRODES_PER_SHANK)):
        raise ValueError("electrode out of range 0..1279")
    if np.any((shank < 0) | (shank >= N_SHANKS)):
        raise ValueError("shank out of range 0..3")
    within_bank = electrode % ELECTRODES_PER_BANK
    eblock = within_bank // BLOCK_SIZE
    # invert BLOCK_MAP row-wise: channel block cb with BLOCK_MAP[shank, cb] == eblock
    inv = np.argsort(BLOCK_MAP, axis=1)            # inv[s, eb] = cb
    return BLOCK_SIZE * inv[shank, eblock] + electrode % BLOCK_SIZE


def bank_of_electrode(electrode):
    """Bank index (0..3) of a shank-local electrode index."""
    return np.asarray(electrode, dtype=int) // ELECTRODES_PER_BANK


def site_xy_um(shank, electrode):
    """(x_um, y_um) in the Open Ephys convention (see module docstring)."""
    shank = np.asarray(shank, dtype=int)
    electrode = np.asarray(electrode, dtype=int)
    col = electrode % COLS_PER_SHANK
    row = electrode // COLS_PER_SHANK
    x = X0_OPENEPHYS_UM + X_PITCH_UM * col + SHANK_PITCH_UM * shank
    y = Y_PITCH_UM * row
    return x.astype(float), y.astype(float)


def site_table(part_number: str = DEFAULT_PART_NUMBER) -> pd.DataFrame:
    """All 5120 sites of the probe with their wiring and geometry.

    Returns
    -------
    DataFrame with columns ``shank, electrode, bank, row, column, x_um, y_um, x_pi_um,
    channel, is_reference`` (one row per site, shank-major, electrode ascending).
    ``is_reference`` is True for on-shank reference electrodes (type-24 probes only).
    """
    pn = check_part_number(part_number)
    shank = np.repeat(np.arange(N_SHANKS), ELECTRODES_PER_SHANK)
    electrode = np.tile(np.arange(ELECTRODES_PER_SHANK), N_SHANKS)
    x, y = site_xy_um(shank, electrode)
    df = pd.DataFrame(dict(
        shank=shank, electrode=electrode, bank=bank_of_electrode(electrode),
        row=electrode // COLS_PER_SHANK, column=electrode % COLS_PER_SHANK,
        x_um=x, y_um=y, x_pi_um=x - X0_OPENEPHYS_UM,
        channel=channel_of_electrode(shank, electrode),
    ))
    df["is_reference"] = df["electrode"].isin(reference_electrodes(pn))
    return df


def candidates_for_channel(channel: int, part_number: str = DEFAULT_PART_NUMBER) -> pd.DataFrame:
    """All sites (shank, electrode, bank, x_um, y_um) that ``channel`` can be switched to.

    Reference electrodes of type-24 probes are excluded.
    """
    st = site_table(part_number)
    out = st[(st["channel"] == int(channel)) & ~st["is_reference"]]
    return out[["shank", "electrode", "bank", "x_um", "y_um"]].reset_index(drop=True)


def exclusive(site_a, site_b) -> bool:
    """True if two distinct sites (shank, electrode) cannot be recorded together."""
    if tuple(site_a) == tuple(site_b):
        return False
    return int(channel_of_electrode(*site_a)) == int(channel_of_electrode(*site_b))


def all_shanks_preset(start_electrode: int) -> pd.DataFrame:
    """The Open Ephys preset "All Shanks a-b": electrodes start..start+95 on every shank.

    ``start_electrode`` is 0-based (the GUI label is 1-based: "All Shanks 97-192" ->
    start_electrode=96). The 13 presets of the plugin start
    at 0, 96, ..., 1152. Returns a 384-row channel map (channel, shank, electrode, bank).
    """
    if start_electrode % (2 * BLOCK_SIZE) != 0 or not 0 <= start_electrode <= 1152:
        raise ValueError("start_electrode must be a multiple of 96 in 0..1152")
    rows = []
    for s in range(N_SHANKS):
        for e in range(start_electrode, start_electrode + 2 * BLOCK_SIZE):
            rows.append((int(channel_of_electrode(s, e)), s, e, e // ELECTRODES_PER_BANK))
    df = pd.DataFrame(rows, columns=["channel", "shank", "electrode", "bank"])
    return df.sort_values("channel").reset_index(drop=True)


PRESET_STARTS = tuple(range(0, 1153, 96))   # 13 presets, 0-based first electrode


def validate_map(map_df: pd.DataFrame, part_number: str = DEFAULT_PART_NUMBER) -> None:
    """Raise ValueError unless ``map_df`` (channel, shank, electrode) is a hardware-valid map.

    Checks: exactly 384 rows; every channel 0..383 once; every site exists, is not a
    reference electrode, and is wired to the channel it is listed under (which also implies
    that no two listed sites are mutually exclusive).
    """
    pn = check_part_number(part_number)
    need = {"channel", "shank", "electrode"}
    if not need.issubset(map_df.columns):
        raise ValueError(f"map needs columns {sorted(need)}")
    ch = map_df["channel"].to_numpy(int)
    if len(ch) != N_CHANNELS or set(ch.tolist()) != set(range(N_CHANNELS)):
        raise ValueError("map must list every channel 0..383 exactly once")
    sh = map_df["shank"].to_numpy(int)
    el = map_df["electrode"].to_numpy(int)
    if np.any((sh < 0) | (sh >= N_SHANKS) | (el < 0) | (el >= ELECTRODES_PER_SHANK)):
        raise ValueError("site outside 4 x 1280 electrodes")
    if np.any(np.isin(el, reference_electrodes(pn))):
        raise ValueError("map uses an on-shank reference electrode")
    wired = channel_of_electrode(sh, el)
    bad = np.flatnonzero(wired != ch)
    if bad.size:
        i = bad[0]
        raise ValueError(f"{bad.size} sites not wired to their channel, e.g. channel {ch[i]} "
                         f"listed with shank {sh[i]} electrode {el[i]} (wired to {wired[i]})")
    if len(set(zip(sh.tolist(), el.tolist()))) != N_CHANNELS:
        raise ValueError("duplicate site in map")
