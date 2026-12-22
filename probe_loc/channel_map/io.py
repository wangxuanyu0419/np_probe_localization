# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Read and write channel maps.

``write_imro`` / ``read_imro``    IMRO text, "(type,384)(ch shank bank ref electrode)...", compatible with the format
                              read by the Open Ephys Neuropix-PXI plugin ("LOAD FROM IMRO") or by SpikeGLX.
``write_probeinterface_json``   probeinterface JSON, for SpikeInterface or Kilosort.
``write_map_csv``               table: channel, shank, electrode, bank, x_um, y_um, p_target, ...

The two IMRO flavours differ in the header and in the numbering of the reference:

``flavor="openephys"``  header ``(2014,384)`` = digits of the part number; reference 0 = Ext, 1 to 4 = tip of shank
                        0 to 3, 5 = Ground (NP2013 / NP2014 only).
``flavor="spikeglx"``   header ``(2013,384)`` for NP2013 and NP2014, with 0 = ext, 1 = gnd, 2 to 5 = tip0 to
                        tip3; header ``(24,384)`` for NP2010, with 0 = ext, 1 to 4 = tip0 to tip3.

Only "ext" has the same number in both. The numbering was taken from the published source code of both programs
and not tested on hardware.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import wiring as W

DEFAULT_REFERENCE = "ext"
REFERENCES = ("ext", "tip0", "tip1", "tip2", "tip3", "gnd")
FLAVORS = ("openephys", "spikeglx")

# Open Ephys Neuropix-PXI plugin 1.0.2, 4-shank probes
_OE_REF_INDEX = {"ext": 0, "tip0": 1, "tip1": 2, "tip2": 3, "tip3": 4, "gnd": 5}
# SpikeGLX, imro types 2013 and 24
_SGLX_REF_2013 = {"ext": 0, "gnd": 1, "tip0": 2, "tip1": 3, "tip2": 4, "tip3": 5}
_SGLX_REF_24 = {"ext": 0, "tip0": 1, "tip1": 2, "tip2": 3, "tip3": 4}

_OE_HEADER = {"NP2014": 2014, "NP2013": 2013, "NP2010": 2010, "PRB2_4_2_0640_0": 24}
_SGLX_HEADER = {"NP2014": 2013, "NP2013": 2013, "NP2010": 24, "PRB2_4_2_0640_0": 24}

# Drawing of the probe in probeinterface files, um, x without the 27 um offset (values of its NP2013/NP2014 entries).
CONTACT_WIDTH_UM = 12.0
SHANK_WIDTH_UM = 70.0
SHANK_MIDLINE_UM = 8.0       # x of the tip of shank 0
TAPER_START_UM = -11.0       # height at which the shank starts to narrow towards the tip
SHANK_TOP_UM = 9989.0        # upper end of the drawn outline


def reference_id(reference: str, flavor: str = "openephys",
                 part_number: str = W.DEFAULT_PART_NUMBER) -> int:
    """Numeric IMRO reference id of a named reference for one flavour / part number."""
    pn = W.check_part_number(part_number)
    ref = str(reference).strip().lower()
    if ref not in REFERENCES:
        raise ValueError(f"reference must be one of {REFERENCES}")
    if flavor == "openephys":
        table = _OE_REF_INDEX
        if ref == "gnd" and pn not in ("NP2013", "NP2014"):
            raise ValueError("Open Ephys offers 'Ground' only for NP2013/NP2014")
    elif flavor == "spikeglx":
        table = _SGLX_REF_2013 if pn in ("NP2013", "NP2014") else _SGLX_REF_24
    else:
        raise ValueError(f"flavor must be one of {FLAVORS}")
    if ref not in table:
        raise ValueError(f"reference {ref!r} not available for {pn} / {flavor}")
    return table[ref]


def imro_string(map_df: pd.DataFrame, *, reference: str = DEFAULT_REFERENCE,
                flavor: str = "openephys", part_number: str = W.DEFAULT_PART_NUMBER) -> str:
    """IMRO text for a validated 384-channel map (channel, shank, electrode)."""
    pn = W.check_part_number(part_number)
    W.validate_map(map_df, pn)
    rid = reference_id(reference, flavor, pn)
    header = (_OE_HEADER if flavor == "openephys" else _SGLX_HEADER)[pn]
    m = map_df.sort_values("channel")
    parts = [f"({header},{W.N_CHANNELS})"]
    for ch, sh, el in zip(m["channel"].astype(int), m["shank"].astype(int),
                          m["electrode"].astype(int)):
        parts.append(f"({ch} {sh} {el // W.ELECTRODES_PER_BANK} {rid} {el})")
    return "".join(parts)


def write_imro(map_df: pd.DataFrame, path, *, reference: str = DEFAULT_REFERENCE,
               flavor: str = "openephys", part_number: str = W.DEFAULT_PART_NUMBER) -> Path:
    """Write ``map_df`` as an .imro file (single line, no trailing newline, like the plugin).

    ``reference`` sets the probe reference of ALL channels when the file is loaded, so choose it on
    purpose.
    """
    path = Path(path)
    if path.suffix != ".imro":
        raise ValueError("IMRO files must end in .imro (the plugin's file chooser filters *.imro)")
    path.write_text(imro_string(map_df, reference=reference, flavor=flavor, part_number=part_number))
    return path


def read_imro(path, part_number: str | None = None) -> pd.DataFrame:
    """Read a 4-shank IMRO file -> DataFrame(channel, shank, bank, refid, electrode).

    The header type is stored in ``attrs["header_type"]``. The electrode field is checked
    against the wiring rule (``electrode == wiring.electrode_of(channel, shank, bank)``); a
    mismatch raises ValueError, because the acquisition software would silently record the
    wired site, not the listed one.
    """
    text = Path(path).read_text().strip()
    groups = re.findall(r"\(([^()]*)\)", text)
    if not groups:
        raise ValueError("no IMRO entries found")
    head = [h.strip() for h in groups[0].split(",")]
    if len(head) != 2:
        raise ValueError(f"bad IMRO header {groups[0]!r}")
    rows = []
    for g in groups[1:]:
        vals = g.split()
        if len(vals) != 5:
            raise ValueError(f"expected 5 fields (ch shank bank ref electrode), got {g!r}")
        rows.append([int(v) for v in vals])
    df = pd.DataFrame(rows, columns=["channel", "shank", "bank", "refid", "electrode"])
    if len(df) != int(head[1]):
        raise ValueError(f"header says {head[1]} channels, file has {len(df)}")
    expect = W.electrode_of(df["channel"], df["shank"], df["bank"])
    bad = np.flatnonzero(expect != df["electrode"].to_numpy())
    if bad.size:
        raise ValueError(f"{bad.size} IMRO entries list an electrode that channel/shank/bank "
                         f"does not reach (first: {df.iloc[bad[0]].to_dict()})")
    df.attrs["header_type"] = head[0]
    if part_number is not None:
        W.validate_map(df, part_number)
    return df


def to_probeinterface(map_df: pd.DataFrame, part_number: str = W.DEFAULT_PART_NUMBER):
    """probeinterface Probe with the 384 selected contacts in channel order, device_channel_indices = channel.

    Built from the geometry of :mod:`probe_loc.channel_map.wiring`, so nothing is downloaded
    (``probeinterface.get_probe`` would fetch its library file on first use). Positions, contact size, outline,
    contact ids ("s<shank>e<electrode>") and shank ids are those of the library entries NP2013 / NP2014; the test
    suite compares them. Contact x positions follow probeinterface (no 27 um offset).
    """
    from probeinterface import Probe
    pn = W.check_part_number(part_number)
    if pn not in ("NP2013", "NP2014"):
        raise ValueError("probeinterface export implemented for NP2013/NP2014 only")
    W.validate_map(map_df, pn)
    m = map_df.sort_values("channel")
    shank, electrode = m["shank"].to_numpy(int), m["electrode"].to_numpy(int)
    x, y = W.site_xy_um(shank, electrode)
    probe = Probe(ndim=2, si_units="um", model_name=pn, manufacturer="imec")
    probe.set_contacts(positions=np.column_stack([x - W.X0_OPENEPHYS_UM, y]), shapes="square",
                       shape_params={"width": CONTACT_WIDTH_UM}, shank_ids=shank.astype(str))
    probe.set_contact_ids([f"s{s}e{e}" for s, e in zip(shank, electrode)])
    contour, tips = [], []
    for s in range(W.N_SHANKS):
        mid = W.SHANK_PITCH_UM * s + SHANK_MIDLINE_UM
        left, right, tip = mid - SHANK_WIDTH_UM / 2, mid + SHANK_WIDTH_UM / 2, -W.TIP_TO_LOWEST_ELECTRODE_UM
        contour += [[left, SHANK_TOP_UM], [left, TAPER_START_UM], [mid, tip], [right, TAPER_START_UM],
                    [right, SHANK_TOP_UM]]
        tips.append([mid, tip])
    probe.set_planar_contour(contour)
    probe.annotate(shank_tips=tips)
    probe.set_device_channel_indices(m["channel"].to_numpy(int))
    return probe


def write_probeinterface_json(map_df: pd.DataFrame, path,
                              part_number: str = W.DEFAULT_PART_NUMBER) -> Path:
    """Write the map as a probeinterface JSON file (one probe)."""
    from probeinterface import write_probeinterface
    path = Path(path)
    write_probeinterface(path, to_probeinterface(map_df, part_number))
    return path


def write_map_csv(map_df: pd.DataFrame, path, *, reference: str = DEFAULT_REFERENCE,
                  extra_header: dict | None = None) -> Path:
    """Write the map table as CSV, with '# key: value' provenance lines on top."""
    path = Path(path)
    meta = dict(map_df.attrs)
    meta["reference"] = reference
    if extra_header:
        meta.update(extra_header)
    cols = [c for c in ["channel", "shank", "electrode", "bank", "x_um", "y_um", "p_target",
                        "rank", "counted"] if c in map_df.columns]
    with open(path, "w") as fh:
        for k, v in meta.items():
            fh.write(f"# {k}: {v}\n")
        map_df[cols].to_csv(fh, index=False, float_format="%.6g")
    return path


# ---------------------------------------------------------------------------------------------
# Input table
# ---------------------------------------------------------------------------------------------


def read_site_table(path, p_column: str = "p") -> pd.DataFrame:
    """Generic per-site input CSV with columns shank, electrode and ``p_column``."""
    df = pd.read_csv(path, comment="#")
    return df.rename(columns={p_column: "p"})[["shank", "electrode", "p"]]
