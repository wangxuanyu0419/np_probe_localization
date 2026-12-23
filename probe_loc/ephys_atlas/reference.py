# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""IBL reference channels: loading, quality control, atlas position, brain area and feature transforms.

Inputs
    * ``<ibl_ephys_atlas_dir>/2026_W50/{channels.pqt, raw_ephys_features.pqt,
      raw_ephys_features_denoised.pqt, df_all_cols_merged.pqt}``: per-channel feature tables of the
      International Brain Laboratory (IBL), read only (``probe-loc fetch-tables --help``).
    * The IBL list of insertions that failed quality control (``ephysatlas.fixtures.pid_qc_filter`` of
      ``ibleatools``, used here at commit f764b61: vintage 2026_W42, level L3). It is read WITHOUT executing it
      (``ast.literal_eval`` of the dict literal), or from a JSON copy written by :func:`write_qc_filter_json`.
    * The Allen annotation and structure list through ``probe_loc.atlas.load_atlas()``.

Outputs
    In-memory pandas objects (:class:`ReferenceSet`); only the ``write_*`` functions write files.

Coordinates
    IBL tables: x, y, z in metres relative to bregma; y anterior positive, z dorsal positive. Mapping to the
    10 um CCF array:

        ccf_ap_um = 5400 - y_um ;  ccf_dv_um = 332 - z_um ;  ccf_ml_um = 5739 + x_um

    It was checked on the tables: the annotation at the mapped position gives the released ``atlas_id`` for
    88.8 % of all 402 816 channels and 95.5 % of the 41 270 channels in the frontal region, and every
    shift by 10 to 30 um and every scaling tried gave a lower match.

    This package places a probe with ``ccf_ml_um = 5739 - hemisphere_sign * ml_um`` (convention "package", right
    hemisphere = smaller ml index, ``atlas.bregma_to_ccf_voxel``). AP and DV are the same in both. Bregma (5739
    um) lies 44 um beside the midplane of the annotation (5695 um), so the same ML gives distances from the
    midplane that differ by 88 um between the two conventions (:func:`convention_difference_um`).

Brain areas
    Channels (``atlas_id``) and voxels (Allen annotation) get their area through the same function,
    :func:`parent_area_of`. Cortical layers are merged into their area, and the strata of the hippocampal fields CA1,
    CA2 and CA3 into their field (:func:`_is_layer_node`).

Folding of the hemispheres
    All channels are mirrored onto the half with the low ml index (``ccf_ml_um <= 5695``) about the midplane of
    the annotation.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------
RELEASE = "2026_W50"

#: IBL bregma in CCF micrometres (axes ap, dv, ml).
IBL_BREGMA_CCF_UM = {"ap": 5400.0, "dv": 332.0, "ml": 5739.0}

#: Mirror plane of the brainglobe allen_mouse_10um annotation along ml (between index 569 and 570).
CCF_MIDPLANE_ML_UM = 5695.0
CCF_SHAPE_10UM = (1320, 800, 1140)

#: IBL channel-quality codes dropped from the reference (1 = dead, 2 = noisy). 3 = "outside brain"
#: by the ephys detector is KEPT: such channels have a histology label of their own.
EXCLUDED_CHANNEL_LABELS = (1, 2)

# Allen structure ids used for grouping (CCFv3, 2017).
ID_ROOT, ID_ISOCORTEX, ID_FIBER_TRACTS, ID_VS = 997, 315, 1009, 73
#: The hippocampal fields CA1, CA2 and CA3, whose strata are merged.
IDS_CA_FIELDS = (382, 423, 463)
#: Major divisions, checked in this order; the first ancestor found wins.
MAJOR_DIVISIONS = [
    (73, "VS"), (1009, "fiber tracts"), (315, "Isocortex"), (698, "OLF"), (1089, "HPF"),
    (703, "CTXsp"), (477, "STR"), (803, "PAL"), (549, "TH"), (1097, "HY"), (313, "MB"),
    (1065, "HB"), (512, "CB"),
]
VOID_AREA = "void"

# ---------------------------------------------------------------------------------------------
# Feature transforms
# ---------------------------------------------------------------------------------------------
#: Columns of raw_ephys_features.pqt that are not features.
NON_FEATURE_COLUMNS = ("channel_labels", "axial_um", "lateral_um")

#: Raw columns in volts or volt-like linear amplitude units that are converted to dB re 1 unit.
DB_COLUMNS = ("rms_ap", "rms_lf", "rms_lf_csd", "rms_lf_bpr")
#: Raw waveform amplitudes in volts -> microvolts (linear, only to keep numbers O(1..100)).
UV_COLUMNS = ("peak_val", "trough_val", "tip_val")
#: Raw waveform times in seconds -> milliseconds (linear).
MS_COLUMNS = ("peak_time_secs", "trough_time_secs", "tip_time_secs", "recovery_time_secs")
#: Spike rate column (ibleatools >= 0.9.0: mean over snippets of spikes / s, see
#: ibleatools src/ephysatlas/features.py "fcn_rate = x.size / duration_secs").
SPIKE_COLUMN = "spike_count"
SPIKE_RATE_FEATURE = "spike_rate_log10"
SPIKE_RATE_OFFSET = 0.1  # spikes/s added before log10 so silent channels stay finite
#: Derived band powers relative to the 0-90 Hz power (dB differences, insensitive to a common gain).
REL_BANDS = ("delta", "theta", "alpha", "beta", "gamma")
#: Winsorisation quantiles applied to every atlas feature (bounds computed once on the QC'd
#: reference channels and stored in the atlas metadata so other probes are clipped identically).
CLIP_QUANTILES = (0.005, 0.995)


def atlas_feature_name(raw_column: str) -> str:
    """Name of the atlas feature derived from one raw IBL column."""
    if raw_column == SPIKE_COLUMN:
        return SPIKE_RATE_FEATURE
    if raw_column in DB_COLUMNS:
        return raw_column + "_db"
    if raw_column in UV_COLUMNS:
        return raw_column.replace("_val", "_val_uv")
    if raw_column in MS_COLUMNS:
        return raw_column.replace("_secs", "_ms")
    return raw_column


def feature_transform_spec(raw_columns) -> list:
    """Explicit transform table: one dict per atlas feature (name, source, transform, unit).

    Parameters
    ----------
    raw_columns : iterable of str
        Feature columns of ``raw_ephys_features.pqt`` (non-feature columns are skipped).

    Returns
    -------
    list of dict with keys ``feature``, ``source``, ``transform``, ``unit``.
    """
    spec = []
    for c in raw_columns:
        if c in NON_FEATURE_COLUMNS:
            continue
        name = atlas_feature_name(c)
        if c in DB_COLUMNS:
            t = "20*log10(x)  (x linear amplitude, raw table)"
            u = "dB re 1 V (rms_ap, rms_lf) or re 1 raw unit (csd/bpr)"
        elif c == SPIKE_COLUMN:
            t, u = f"log10(x + {SPIKE_RATE_OFFSET})  (x = spikes/s)", "log10(spikes/s)"
        elif c in UV_COLUMNS:
            t, u = "x * 1e6", "uV"
        elif c in MS_COLUMNS:
            t, u = "x * 1e3", "ms"
        elif c.startswith("psd_"):
            t, u = "identity (released in dB)", "dB"
        else:
            t, u = "identity", "as released (dimensionless or native)"
        spec.append(dict(feature=name, source=c, transform=t, unit=u))
    for b in REL_BANDS:
        spec.append(dict(feature=f"psd_{b}_rel", source=f"psd_{b}, psd_lfp",
                         transform=f"psd_{b} - psd_lfp", unit="dB (relative band power)"))
    return spec


def transform_features(raw: pd.DataFrame, clip_bounds: dict | None = None) -> pd.DataFrame:
    """Raw IBL-definition feature columns -> atlas feature space.

    The same function is meant to be applied to features computed on any other probe with the IBL
    feature definitions (raw units: volts, spikes/s, dB for psd_*).

    Parameters
    ----------
    raw : DataFrame
        Columns named as in ``raw_ephys_features.pqt`` (any subset). Non-feature columns ignored.
    clip_bounds : dict feature -> (lo, hi), optional
        Winsorisation bounds (from the atlas metadata). ``None`` = no clipping.

    Returns
    -------
    DataFrame, same index, one column per atlas feature (float64).
    """
    out = {}
    for c in raw.columns:
        if c in NON_FEATURE_COLUMNS:
            continue
        x = pd.to_numeric(raw[c], errors="coerce").astype(np.float64).to_numpy()
        if c in DB_COLUMNS:
            with np.errstate(divide="ignore", invalid="ignore"):
                y = 20.0 * np.log10(np.where(x > 0, x, np.nan))
        elif c == SPIKE_COLUMN:
            y = np.log10(np.clip(x, 0, None) + SPIKE_RATE_OFFSET)
        elif c in UV_COLUMNS:
            y = x * 1e6
        elif c in MS_COLUMNS:
            y = x * 1e3
        else:
            y = x
        y = np.where(np.isfinite(y), y, np.nan)
        out[atlas_feature_name(c)] = y
    for b in REL_BANDS:
        if f"psd_{b}" in raw.columns and "psd_lfp" in raw.columns:
            out[f"psd_{b}_rel"] = (raw[f"psd_{b}"].to_numpy(np.float64)
                                   - raw["psd_lfp"].to_numpy(np.float64))
    df = pd.DataFrame(out, index=raw.index)
    if clip_bounds:
        for f, (lo, hi) in clip_bounds.items():
            if f in df.columns:
                df[f] = df[f].clip(lo, hi)
    return df


def compute_clip_bounds(features: pd.DataFrame, quantiles=CLIP_QUANTILES) -> dict:
    """Per-feature winsorisation bounds (finite quantiles of the reference channels)."""
    q = features.quantile(list(quantiles))
    return {f: (float(q.at[quantiles[0], f]), float(q.at[quantiles[1], f])) for f in features.columns}


# ---------------------------------------------------------------------------------------------
# Coordinate conversions (all in micrometres unless stated; CCF = brainglobe array frame)
# ---------------------------------------------------------------------------------------------

def ibl_xyz_m_to_ccf_um(x_m, y_m, z_m):
    """IBL table coordinates (metres from bregma) -> CCF (ap, dv, ml) um."""
    b = IBL_BREGMA_CCF_UM
    x_um, y_um, z_um = (np.asarray(v, dtype=np.float64) * 1e6 for v in (x_m, y_m, z_m))
    return b["ap"] - y_um, b["dv"] - z_um, b["ml"] + x_um


def ccf_um_to_ibl_xyz_m(ap_ccf_um, dv_ccf_um, ml_ccf_um):
    """Inverse of :func:`ibl_xyz_m_to_ccf_um`."""
    b = IBL_BREGMA_CCF_UM
    return ((np.asarray(ml_ccf_um) - b["ml"]) * 1e-6, (b["ap"] - np.asarray(ap_ccf_um)) * 1e-6,
            (b["dv"] - np.asarray(dv_ccf_um)) * 1e-6)


def package_bregma_to_ccf_um(ap_um, ml_um, dv_um, hemisphere_sign=1.0, bregma_ccf_um=None):
    """Bregma-relative position -> CCF um with the convention of ``atlas.bregma_to_ccf_voxel``.

    ap_um anterior-positive, dv_um ventral-positive (depth below bregma), ml_um a magnitude placed in
    the hemisphere given by ``hemisphere_sign`` (+1 = right = smaller ml index).
    """
    from .. import atlas as atlas_mod
    ap_i, dv_i, ml_i = atlas_mod.bregma_to_ccf_voxel(
        np.asarray(ap_um, dtype=np.float64), hemisphere_sign * np.asarray(ml_um, dtype=np.float64),
        np.asarray(dv_um, dtype=np.float64), bregma_ccf_um)
    return ap_i * atlas_mod.VOXEL_UM, dv_i * atlas_mod.VOXEL_UM, ml_i * atlas_mod.VOXEL_UM


def ccf_um_to_package_bregma(ap_ccf_um, dv_ccf_um, ml_ccf_um, bregma_ccf_um=None):
    """Inverse of :func:`package_bregma_to_ccf_um`; returns (ap_um, dv_um, ml_um_signed) where
    ml_um_signed > 0 on the right (smaller ml index) side."""
    from .. import atlas as atlas_mod
    v = atlas_mod.VOXEL_UM
    return atlas_mod.ccf_voxel_to_bregma_um(np.asarray(ap_ccf_um) / v, np.asarray(dv_ccf_um) / v,
                                             np.asarray(ml_ccf_um) / v, bregma_ccf_um)


def fold_ml_ccf_um(ml_ccf_um):
    """Mirror points on the high-index half onto the low-index half (about the CCF midplane)."""
    ml = np.asarray(ml_ccf_um, dtype=np.float64)
    return np.where(ml > CCF_MIDPLANE_ML_UM, 2.0 * CCF_MIDPLANE_ML_UM - ml, ml)


def convention_difference_um(ml_um_plan=1000.0):
    """Distance from the CCF midplane that each convention gives to the same bregma-relative ML.

    Returns a dict; the AP and DV differences are zero by construction (same bregma AP/DV).
    """
    pkg = CCF_MIDPLANE_ML_UM - (IBL_BREGMA_CCF_UM["ml"] - ml_um_plan)      # package, hemisphere +1
    ibl = (IBL_BREGMA_CCF_UM["ml"] + ml_um_plan) - CCF_MIDPLANE_ML_UM      # IBL, x = +ml_um
    return dict(ml_um_plan=ml_um_plan, package_dist_from_midplane_um=pkg,
                ibl_dist_from_midplane_um=ibl, difference_ml_um=ibl - pkg,
                difference_ap_um=0.0, difference_dv_um=0.0)


# ---------------------------------------------------------------------------------------------
# Allen ontology: parent areas and major divisions
# ---------------------------------------------------------------------------------------------
_LAYER_SUFFIX = re.compile(r"^(1|2|3|4|5|6|2/3|6a|6b|4/5)$")
#: Ends of the acronyms of layers (PL5, VISa2/3), strata (CA1sr) and layers of the dentate gyrus (DG-mo).
_MERGED_SUFFIX = re.compile(r"([1-6]|2/3|4/5|6a|6b|slm|slu|so|sp|sr|-mo|-po|-sg)$")


def load_structures(atlas=None) -> pd.DataFrame:
    """Allen structures (brainglobe allen_mouse_10um) as a DataFrame indexed by id.

    Columns: acronym, name, parent (int, -1 for root), path (list of ancestor ids, root first, the structure last).

    The parent is taken from the path. The field ``parent_structure_id`` of brainglobe-atlasapi 3.0.2 (with pandas
    2) is wrong for 24 structures whose parent id does not fit into 16 bits: the layers of SSp-un, VISa, VISli and
    VISpor. With it their layers would not be merged into the area.
    """
    if atlas is None:
        from .. import atlas as atlas_mod
        atlas = atlas_mod.load_atlas()
    rows = []
    for sid, s in atlas.structures.items():
        path = [int(p) for p in s["structure_id_path"]]
        rows.append(dict(id=int(sid), acronym=s["acronym"], name=s["name"],
                         parent=path[-2] if len(path) > 1 else -1, path=path))
    return pd.DataFrame(rows).set_index("id")


def _is_layer_node(sid: int, st: pd.DataFrame) -> bool:
    """True for a layer or stratum that is merged into its parent.

    One of three rules:

    1. The name contains 'layer', e.g. 'Prelimbic area, layer 5', 'Taenia tecta, dorsal part, layers 1-4',
       'Dentate gyrus, molecular layer' or 'Field CA1, pyramidal layer'.
    2. The structure is a child of CA1, CA2 or CA3 (:data:`IDS_CA_FIELDS`) and its name contains 'stratum', e.g.
       'Field CA1, stratum radiatum' (CA1sr -> CA1). The strata are the layers of these fields. The annotation
       separates them, but the IBL tables label no channel with a stratum, only with CA1, CA2 or CA3. Without this
       rule, channels and voxels of the same field would count as different areas.
    3. Inside the isocortex, the acronym is the parent's acronym plus a layer suffix. This catches 'ACAv6a' -> 'ACAv',
       whose name has no word 'layer'. It is restricted to the isocortex so that CA1 is not merged into CA.
    """
    par = int(st.at[sid, "parent"])
    if par < 0 or par not in st.index:   # never walk to a parent the ontology does not list
        return False
    name = str(st.at[sid, "name"]).lower()
    if "layer" in name:
        return True
    if par in IDS_CA_FIELDS and "stratum" in name:
        return True
    if ID_ISOCORTEX not in st.at[sid, "path"]:
        return False
    acr, pacr = str(st.at[sid, "acronym"]), str(st.at[par, "acronym"])
    return acr.startswith(pacr) and bool(_LAYER_SUFFIX.match(acr[len(pacr):]))


def parent_area_of(sid: int, st: pd.DataFrame) -> str:
    """Acronym of the Allen area, with layers and strata merged (PL5 -> PL, CA1sr -> CA1). Fibre tracts and
    ventricles are kept as their own classes (fa, ccg, VL, ...). 0 / unknown -> 'void'."""
    sid = int(sid)
    if sid == 0 or sid not in st.index:
        return VOID_AREA
    while _is_layer_node(sid, st):
        sid = int(st.at[sid, "parent"])
    return str(st.at[sid, "acronym"])


def merged_into(acronym: str, names) -> str | None:
    """Area in ``names`` into which the layer or stratum ``acronym`` is merged ('PL5' -> 'PL', 'CA1sp' -> 'CA1');
    None if there is none. It uses the acronym alone, so it needs no structure list."""
    m = _MERGED_SUFFIX.search(acronym)
    area = acronym[:m.start()] if m else None
    return area if acronym not in names and area in names else None


def major_division_of(sid: int, st: pd.DataFrame) -> str:
    """First matching entry of MAJOR_DIVISIONS on the ancestor path; 'other' if none; 'void'."""
    sid = int(sid)
    if sid == 0 or sid not in st.index:
        return VOID_AREA
    path = set(st.at[sid, "path"])
    for did, dname in MAJOR_DIVISIONS:
        if did in path:
            return dname
    return "other"


def area_lookup_table(st: pd.DataFrame) -> pd.DataFrame:
    """id -> (acronym, parent_area, major_division) for every structure + id 0 (void)."""
    rows = [dict(id=0, acronym=VOID_AREA, parent_area=VOID_AREA, major_division=VOID_AREA)]
    for sid in st.index:
        rows.append(dict(id=int(sid), acronym=st.at[sid, "acronym"],
                         parent_area=parent_area_of(sid, st), major_division=major_division_of(sid, st)))
    return pd.DataFrame(rows).set_index("id")


# ---------------------------------------------------------------------------------------------
# Insertion QC list (IBL ephysatlas.fixtures.pid_qc_filter), parsed without executing code
# ---------------------------------------------------------------------------------------------

def parse_pid_qc_filter(py_path: str) -> dict:
    """Parse the generated ``pid_qc_filter.py`` with ``ast`` only (no import, no exec).

    Returns dict with keys vintage, level, components, entries {pid: (alignment, lf, ap, waveform,
    tests)} and sha256 of the source file.
    """
    with open(py_path, "rb") as f:
        src = f.read()
    tree = ast.parse(src.decode("utf-8"))
    vals = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("VINTAGE", "LEVEL", "COMPONENTS", "pid_qc_filter"):
                vals[name] = ast.literal_eval(node.value)
    return dict(vintage=vals.get("VINTAGE"), level=vals.get("LEVEL"),
                components=list(vals.get("COMPONENTS", ())),
                entries={k: list(v) for k, v in vals["pid_qc_filter"].items()},
                source_sha256=hashlib.sha256(src).hexdigest())


def write_qc_filter_json(parsed: dict, out_path: str):
    """Write the parsed QC list as JSON."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(parsed, f, indent=1)


def excluded_pids_from_qc(parsed: dict, include_review: bool = False) -> set:
    """Insertions 'bad' (optionally also 'review') on any component (IBL default for channel data)."""
    drop = ("bad", "review") if include_review else ("bad",)
    return {p for p, e in parsed["entries"].items() if any(x in drop for x in e[:4])}


# ---------------------------------------------------------------------------------------------
# Loading the reference set
# ---------------------------------------------------------------------------------------------
@dataclasses.dataclass
class ReferenceSet:
    """QC'd, transformed IBL reference channels.

    channels : DataFrame indexed by (pid, channel) with columns ap_ccf_um, dv_ccf_um, ml_ccf_um
        (folded), ml_ccf_um_unfolded, x_m, y_m, z_m, axial_um, lateral_um, atlas_id, acronym,
        parent_area, major_division, channel_labels, hemisphere_x_sign.
    features : DataFrame (same index) of atlas features (transformed, winsorised).
    feature_spec : list of dict (see :func:`feature_transform_spec`).
    clip_bounds : dict feature -> (lo, hi).
    qc_report : dict of counts of what was dropped and why.
    """
    channels: pd.DataFrame
    features: pd.DataFrame
    feature_spec: list
    clip_bounds: dict
    qc_report: dict


def release_dir(release: str = RELEASE) -> str:
    """Folder of one IBL release (read-only)."""
    from .. import config
    return os.path.join(config.ibl_ephys_atlas_dir(), release)


def load_reference(release: str = RELEASE, qc_filter: dict | None = None,
                   include_review: bool = False, structures: pd.DataFrame | None = None,
                   clip_quantiles=CLIP_QUANTILES) -> ReferenceSet:
    """Load, QC, place, label and transform the IBL reference channels.

    Parameters
    ----------
    release : str
        Release folder below ``ibl_ephys_atlas_dir()``.
    qc_filter : dict or None
        Output of :func:`parse_pid_qc_filter` (or the JSON copy). ``None`` = no insertion QC.
    include_review : bool
        Also drop insertions flagged 'review'.
    structures : DataFrame, optional
        Output of :func:`load_structures` (loaded if None).

    Returns
    -------
    ReferenceSet
    """
    d = release_dir(release)
    ch = pd.read_parquet(os.path.join(d, "channels.pqt"))
    raw = pd.read_parquet(os.path.join(d, "raw_ephys_features.pqt"))
    raw = raw.loc[ch.index]
    report = dict(release=release, n_channels_total=int(len(ch)),
                  n_insertions_total=int(ch.index.get_level_values(0).nunique()))

    # --- insertion QC -------------------------------------------------------------------
    pids = ch.index.get_level_values("pid")
    if qc_filter is not None:
        excl = excluded_pids_from_qc(qc_filter, include_review)
        in_release = excl & set(pids.unique())
        report.update(qc_list_vintage=qc_filter.get("vintage"), qc_list_level=qc_filter.get("level"),
                      qc_list_n_flagged_bad=len(excl), qc_list_n_flagged_in_release=len(in_release),
                      qc_include_review=include_review)
        keep_ins = ~pids.isin(list(in_release))
        report["n_channels_dropped_insertion_qc"] = int((~keep_ins).sum())
        ch, raw = ch[keep_ins], raw[keep_ins]
    else:
        report.update(qc_list_vintage=None, n_channels_dropped_insertion_qc=0)

    # --- channel QC -----------------------------------------------------------------------
    lab = raw["channel_labels"].astype(int)
    bad = lab.isin(EXCLUDED_CHANNEL_LABELS)
    report["n_channels_dropped_label_dead"] = int((lab == 1).sum())
    report["n_channels_dropped_label_noisy"] = int((lab == 2).sum())
    report["n_channels_kept_label_outside3"] = int(((lab == 3) & ~bad).sum())
    ch, raw = ch[~bad.values], raw[~bad.values]

    # --- coordinates ------------------------------------------------------------------------
    ap, dv, ml = ibl_xyz_m_to_ccf_um(ch["x"].values, ch["y"].values, ch["z"].values)
    out = pd.DataFrame(index=ch.index)
    out["ap_ccf_um"], out["dv_ccf_um"] = ap, dv
    out["ml_ccf_um_unfolded"] = ml
    out["ml_ccf_um"] = fold_ml_ccf_um(ml)
    out["hemisphere_x_sign"] = np.sign(ch["x"].values)
    for c in ("x", "y", "z", "axial_um", "lateral_um", "atlas_id", "acronym"):
        out[c if c not in ("x", "y", "z") else c + "_m"] = ch[c].values
    out["channel_labels"] = raw["channel_labels"].astype(int).values

    # --- area labels ------------------------------------------------------------------------
    st = load_structures() if structures is None else structures
    lut = area_lookup_table(st)
    aid = out["atlas_id"].astype(int)
    known = aid.isin(lut.index)
    out["parent_area"] = np.where(known, lut["parent_area"].reindex(aid).values, VOID_AREA)
    out["major_division"] = np.where(known, lut["major_division"].reindex(aid).values, VOID_AREA)
    report["n_channels_void_histology"] = int((out["parent_area"] == VOID_AREA).sum())

    # --- features -----------------------------------------------------------------------------
    feats = transform_features(raw)
    bounds = compute_clip_bounds(feats, clip_quantiles)
    feats = transform_features(raw, bounds)
    report["n_channels_kept"] = int(len(out))
    report["n_insertions_kept"] = int(out.index.get_level_values(0).nunique())
    spec = feature_transform_spec(raw.columns)
    return ReferenceSet(channels=out, features=feats, feature_spec=spec, clip_bounds=bounds,
                        qc_report=report)


def coordinate_match_rate(channels: pd.DataFrame, annotation=None, mask=None,
                          ml_column="ml_ccf_um_unfolded") -> dict:
    """Allen annotation id at each channel's CCF position vs the released ``atlas_id``.

    Nearest-voxel lookup in the 10 um annotation (index = round(um / 10)).
    Returns dict(n, match_rate, match_rate_within_1_voxel).
    """
    if annotation is None:
        from .. import atlas as atlas_mod
        annotation = atlas_mod.load_atlas().annotation
    c = channels if mask is None else channels[mask]
    P = np.c_[c["ap_ccf_um"].values, c["dv_ccf_um"].values, c[ml_column].values]
    aid = c["atlas_id"].values.astype(np.int64)
    shp = np.array(annotation.shape)

    def look(Q):
        i = np.clip(np.round(Q / 10.0).astype(np.int64), 0, shp - 1)
        return np.asarray(annotation[i[:, 0], i[:, 1], i[:, 2]]).astype(np.int64)

    lab = look(P)
    ok = lab == aid
    tol = ok.copy()
    for d in np.vstack([np.eye(3), -np.eye(3)]) * 10.0:
        tol |= look(P + d) == aid
    return dict(n=int(len(c)), match_rate=float(ok.mean()), match_rate_within_1_voxel=float(tol.mean()))


def compare_with_denoised(ref: ReferenceSet, release: str = RELEASE) -> pd.DataFrame:
    """One row per atlas feature that also exists in the released denoised table.

    Compares the transform of the raw table used here with the denoised table on the same kept channels:
    Pearson r, median difference (ours - denoised) and the ratio of robust spreads. The denoised
    table is *smoothed along the probe* and its out-of-brain channels are rewritten, so r < 1 is
    expected everywhere; 'material' differences are flagged where |median diff| > 0.25 robust SD
    or r < 0.7.
    """
    den = pd.read_parquet(os.path.join(release_dir(release), "raw_ephys_features_denoised.pqt"))
    den = den.loc[ref.features.index]
    rows = []
    for s in ref.feature_spec:
        src, f = s["source"], s["feature"]
        if "," in src or src not in den.columns:
            continue
        a = ref.features[f].to_numpy(np.float64)
        b = den[src].to_numpy(np.float64)
        if src == SPIKE_COLUMN:
            # denoised spike_count is log2(rate); convert to log10(rate + 0.1) for the comparison
            with np.errstate(invalid="ignore"):
                b = np.log10(np.power(2.0, b) + SPIKE_RATE_OFFSET)
        elif src in UV_COLUMNS:
            b = b * 1e6
        elif src in MS_COLUMNS:
            b = b * 1e3
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 100:
            continue
        a, b = a[ok], b[ok]
        mad = 1.4826 * np.median(np.abs(a - np.median(a)))
        madb = 1.4826 * np.median(np.abs(b - np.median(b)))
        r = float(np.corrcoef(a, b)[0, 1])
        md = float(np.median(a - b))
        rows.append(dict(feature=f, source=src, n=int(ok.sum()), pearson_r=r, median_diff=md,
                         robust_sd_ours=float(mad), robust_sd_denoised=float(madb),
                         median_diff_in_sd=float(md / mad) if mad > 0 else np.nan,
                         material=bool(abs(md) > 0.25 * mad or r < 0.7)))
    return pd.DataFrame(rows)


def parent_area_vs_beryl(ref: ReferenceSet, structures: pd.DataFrame, release: str = RELEASE) -> pd.DataFrame:
    """Compare the parent-area rule used here with IBL's Beryl mapping (df_all_cols_merged.pqt).

    Returns one row per (atlas_id) where the two differ and Beryl is a real structure.
    """
    m = pd.read_parquet(os.path.join(release_dir(release), "df_all_cols_merged.pqt"),
                        columns=["atlas_id", "Beryl_id"])
    m = m.loc[ref.channels.index]
    mode = m.groupby("atlas_id")["Beryl_id"].agg(lambda s: s.value_counts().index[0])
    rows = []
    for aid, bid in mode.items():
        aid, bid = int(aid), int(bid)
        if aid == 0 or bid in (0, 2000, ID_ROOT) or bid not in structures.index:
            continue
        ours, beryl = parent_area_of(aid, structures), str(structures.at[bid, "acronym"])
        if ours != beryl:
            rows.append(dict(atlas_id=aid, acronym=structures.at[aid, "acronym"], ours=ours,
                             beryl=beryl, n_channels=int((m["atlas_id"] == aid).sum())))
    return pd.DataFrame(rows)
