# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Build a reference atlas from the IBL per-channel feature tables (``probe-loc build-atlas``).

Two regions (``--region``):

    brainwide_v1   the whole brain (default). This is the reference atlas of the package.
    frontal_v1     the medial frontal cortex and its surroundings. The constants of the method were selected here.

Stages, to be run in this order::

    probe-loc build-atlas --stage checks --qc-filter pid_qc_filter.py
    probe-loc build-atlas --stage final --procs 8
    probe-loc build-atlas --stage figures          # optional

The stage ``select`` compares settings of the bandwidth, the cross-area weight and the shrinkage. It exists for
``frontal_v1`` only, between ``checks`` and ``final``. ``brainwide_v1`` uses the constants selected there, without a
new selection; its metadata say so.

Inputs
    * The IBL tables, release ``2026_W50`` (``probe-loc fetch-tables``; not available from the public bucket on
      2026-12-22), in ``$PROBE_LOC_EXTERNAL_DATA/ibl_ephys_atlas/2026_W50/``.
    * The list of insertions that failed the IBL quality control. It is the file ``pid_qc_filter.py`` of the
      package ``ibleatools`` (https://github.com/int-brain-lab/ibleatools, commit f764b61, vintage 2026_W42, level
      L3). It is not included here. It is parsed with ``ast`` and never executed. Give it once; a JSON copy is
      kept in the output folder.
    * The Allen CCFv3 annotation, 10 um (downloaded by ``brainglobe-atlasapi`` on first use, about 35 MB).

Outputs, in ``--out`` (default ``<output>/atlas/<region>``)
    checks   coordinate_check.json, coordinate_offset_scan.csv, raw_vs_denoised.csv, parent_area_vs_beryl.csv,
             loio_test_pids.csv, area_volume_10um.npz, ibl_pid_qc_filter.json
    select   hyperparameter_selection.csv, hyperparameter_selection_per_feature.csv
    final    ephys_atlas_<region>.npz + .json (the atlas), loio_r2.csv, loio_r2_frontal_track.csv,
             loio_r2_by_division.csv, loio_bins_examples.csv
    figures  figures/*.png

LOIO means leave-one-insertion-out: an insertion is predicted by an atlas built without it. The other probes of the
same animal stay in the atlas. To localise a probe you do not need to build an atlas: ``probe-loc fetch-atlas``
downloads the finished ``brainwide_v1``. To use an atlas that you built instead, give
``--atlas <out>/ephys_atlas_<region>.npz`` or set ``PROBE_LOC_ATLAS``.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from .. import atlas as atlas_mod
from .. import config
from . import build as B
from . import grid as G
from . import reference as R

QC_JSON = "ibl_pid_qc_filter.json"
AREAVOL_NPZ = "area_volume_10um.npz"
DEFAULT_REGION = "brainwide_v1"

#: Constants of ``brainwide_v1``: those that the stage "select" chose for ``frontal_v1``.
FRONTAL_V1_CONSTANTS = dict(bandwidth_um=300.0, cross_area_weight=0.3, shrink_kappa=0.5)
CONSTANTS_NOTE = ("bandwidth_um, cross_area_weight and shrink_kappa were selected by leave-one-insertion-out for the "
                  "region frontal_v1 (stage 'select', 36 settings) and are used here unchanged; no selection was "
                  "made with the whole brain. The other constants are fixed by the method.")
SOURCE = ("Saguy A, Yu H, Rai P, et al., International Brain Laboratory. An electrophysiological atlas of the mouse "
          "brain. bioRxiv, 2026. https://doi.org/10.64898/2026.12.12.773144")
LICENCE = ("CC BY 4.0 with attribution to the source. The area labels (vox_area, area_names, is_outside) come from the "
           "Allen CCFv3 annotation, under the Allen Institute terms of use "
           "(https://alleninstitute.org/legal/terms-of-use). The Allen areas were also used to compute the means and "
           "spreads. We therefore advise to treat the whole file as limited to research and other noncommercial use, "
           "unless the Allen Institute permits more. Not under the MIT licence of the code. See "
           "THIRD_PARTY_NOTICES.md.")

# Hyper-parameter grid of the stage "select".
BANDWIDTHS = (100.0, 150.0, 200.0, 300.0)
CROSS_AREA = (1.0, 0.3, 0.1)
KAPPAS = (0.5, 2.0, 8.0)
MIN_ROI_CHANNELS = 20

_G = {}  # shared state for forked workers


def atlas_npz_name(region: str) -> str:
    """File name of the finished atlas of a region."""
    return f"ephys_atlas_{region}.npz"


def default_out_dir(region: str = DEFAULT_REGION) -> str:
    """``<output>/atlas/<region>``."""
    return os.path.join(config.output_root(), "atlas", region)


def region_of_dir(out_dir: str) -> str:
    """Region of the finished atlas in a folder written by the stage "final"."""
    found = [r for r in G.REGIONS if os.path.isfile(os.path.join(out_dir, atlas_npz_name(r)))]
    if len(found) != 1:
        raise FileNotFoundError(f"{out_dir} must contain exactly one finished atlas "
                                f"({' or '.join(map(atlas_npz_name, G.REGIONS))}), found {len(found)}")
    return found[0]


def log(*a):
    """Print with a time stamp."""
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_inputs(out_dir, qc_path=None, region=DEFAULT_REGION):
    """Reference set, grid, area volume (kept in ``out_dir``), Allen structures, brainglobe atlas, QC list."""
    qc_json = os.path.join(out_dir, QC_JSON)
    if not (qc_path or os.path.isfile(qc_json)):
        raise FileNotFoundError(
            "No insertion quality-control list. Pass --qc-filter with the file pid_qc_filter.py of the package "
            "ibleatools (https://github.com/int-brain-lab/ibleatools, commit f764b61), or a JSON copy written by "
            "an earlier run.")
    os.makedirs(out_dir, exist_ok=True)
    if qc_path and qc_path.endswith(".py"):
        qc = R.parse_pid_qc_filter(qc_path)
    else:
        with open(qc_path or qc_json) as fh:
            qc = json.load(fh)
    if qc_path:
        R.write_qc_filter_json(qc, qc_json)
    bg = atlas_mod.load_atlas()
    st = R.load_structures(bg)
    ref = R.load_reference(qc_filter=qc, structures=st)
    grid = G.region_grid(region, bg.annotation)
    areavol_npz = os.path.join(out_dir, AREAVOL_NPZ)
    if os.path.isfile(areavol_npz):
        av = G.AreaVolume.load(areavol_npz)
        unknown = sorted(set(av.names) - set(R.area_lookup_table(st)["parent_area"]))
        if unknown:
            raise ValueError(f"{areavol_npz} was made with other area definitions (it contains "
                             f"{', '.join(unknown[:5])}). Use a new --out folder, or delete the file.")
    else:
        av = G.AreaVolume.from_annotation(grid, st, bg.annotation)
        av.save(areavol_npz)
    return ref, grid, av, st, bg, qc


def roi_test_pids(ref, grid, min_channels=MIN_ROI_CHANNELS):
    """Insertions with >= min_channels QC'd in-brain channels inside the grid box (the ROI)."""
    ch = ref.channels
    ax = grid.axes_um()
    inb = ((ch.ap_ccf_um >= ax[0][0]) & (ch.ap_ccf_um <= ax[0][-1]) & (ch.ml_ccf_um >= ax[2][0])
           & (ch.dv_ccf_um >= ax[1][0]) & (ch.dv_ccf_um <= ax[1][-1]) & (ch.parent_area != R.VOID_AREA))
    n = inb.groupby(level=0).sum()
    return sorted(n.index[n >= min_channels]), n


def frontal_track_pids(ref, min_channels=MIN_ROI_CHANNELS):
    """Insertions with >= min_channels QC'd channels in AP +1.3..+2.3 mm, |ML| <= 1.2 mm (IBL x)."""
    ch = ref.channels
    ap = ch.y_m * 1e3
    sel = (ap >= 1.3) & (ap <= 2.3) & (ch.x_m.abs() * 1e3 <= 1.2)
    n = sel.groupby(level=0).sum()
    return sorted(n.index[n >= min_channels])


# ---------------------------------------------------------------------------------------------
def stage_checks(args):
    """Coordinate check, raw against denoised tables, area names, list of the test insertions."""
    ref, grid, av, st, bg, qc = load_inputs(args.out, args.qc_filter, args.region)
    ann = bg.annotation
    res = dict(convention="ccf_ap = 5400 - y_um, ccf_dv = 332 - z_um, ccf_ml = 5739 + x_um",
               qc_report=ref.qc_report)
    res["all_kept_channels"] = R.coordinate_match_rate(ref.channels, ann)
    ax = grid.axes_um()
    ch = ref.channels
    roi = ((ch.ap_ccf_um >= ax[0][0]) & (ch.ap_ccf_um <= ax[0][-1]) & (ch.ml_ccf_um >= ax[2][0]))
    res[f"roi_{args.region}_channels"] = R.coordinate_match_rate(ch, ann, mask=roi.values)
    # offset / sign scan on a 1-in-5 subsample (shows that the stated convention is the optimum)
    sub = ch.iloc[::5]
    scan = []
    for sx in (+1, -1):
        for dap, ddv, dml in itertools.product((-40, -20, 0, 20, 40), (-40, -20, 0, 20, 40), (-40, -20, 0, 20, 40)):
            if sx == -1 and (dap, ddv) != (0, 0):
                continue
            c = sub.copy()
            c["ap_ccf_um"] = c.ap_ccf_um + dap
            c["dv_ccf_um"] = c.dv_ccf_um + ddv
            c["ml_test"] = (R.IBL_BREGMA_CCF_UM["ml"] + sx * c.x_m * 1e6) + dml
            r = R.coordinate_match_rate(c, ann, ml_column="ml_test")
            scan.append(dict(x_sign=sx, d_ap_um=dap, d_dv_um=ddv, d_ml_um=dml, match_rate=r["match_rate"]))
    scan = pd.DataFrame(scan).sort_values("match_rate", ascending=False)
    scan.to_csv(os.path.join(args.out, "coordinate_offset_scan.csv"), index=False)
    res["offset_scan_best"] = scan.iloc[0].to_dict()
    res["offset_scan_at_zero"] = scan[(scan.x_sign == 1) & (scan.d_ap_um == 0) & (scan.d_dv_um == 0)
                                      & (scan.d_ml_um == 0)].iloc[0].to_dict()
    res["offset_scan_mirrored_sign_best"] = scan[scan.x_sign == -1].iloc[0].to_dict()
    res["package_convention"] = dict(
        source="probe_loc.atlas.bregma_to_ccf_voxel",
        formula="ccf_ap = 5400 - ap_um, ccf_dv = 332 + dv_um(ventral+), ccf_ml = 5739 - hemisphere_sign*ml_um",
        difference=R.convention_difference_um())
    # scaling check (IBL 'Needles'-type DV scaling is NOT used by this table)
    for lab, (sap, sdv, sml) in dict(dv_0952=(1, 0.952, 1), needles_like=(1.087, 0.952, 0.952)).items():
        c = sub.copy()
        c["ap_ccf_um"] = 5400 - c.y_m * 1e6 * sap
        c["dv_ccf_um"] = 332 - c.z_m * 1e6 * sdv
        c["ml_test"] = 5739 + c.x_m * 1e6 * sml
        res[f"scaling_{lab}"] = R.coordinate_match_rate(c, ann, ml_column="ml_test")
    with open(os.path.join(args.out, "coordinate_check.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=B._json_default)
    log("coordinate check", json.dumps(res, default=B._json_default)[:2000])
    den = R.compare_with_denoised(ref)
    den.to_csv(os.path.join(args.out, "raw_vs_denoised.csv"), index=False)
    log("raw vs denoised: material differences\n", den[den.material].to_string())
    pb = R.parent_area_vs_beryl(ref, st)
    pb.to_csv(os.path.join(args.out, "parent_area_vs_beryl.csv"), index=False)
    log("parent area vs Beryl differences:", len(pb), "\n", pb.head(40).to_string())
    pids, n = roi_test_pids(ref, grid)
    fr = frontal_track_pids(ref)
    pd.DataFrame(dict(pid=pids, n_roi_channels=n[pids].values, frontal_track=[p in fr for p in pids])).to_csv(
        os.path.join(args.out, "loio_test_pids.csv"), index=False)
    log("ROI test insertions", len(pids), "frontal-track insertions", len(fr))


# ---------------------------------------------------------------------------------------------
def _select_worker(job):
    """All insertions for one (bandwidth, cross-area weight)."""
    h, lam = job
    ref, grid, av, pids = _G["ref"], _G["grid"], _G["av"], _G["pids"]
    t = time.time()
    st = B.BuildState(ref, grid, av, B.BuildParams(bandwidth_um=h, cross_area_weight=lam), ra=_G["ra"])
    preds = [B.loio_predict_insertion(st, ref, p, KAPPAS) for p in pids]
    rows = []
    for k in KAPPAS:
        tab = B.r2_tables(preds, st.ra.features, f"pred_mean_k{k}")
        tab["bandwidth_um"], tab["cross_area_weight"], tab["shrink_kappa"] = h, lam, k
        rows.append(tab)
    log(f"h={h} lam={lam} done in {time.time() - t:.0f}s")
    return pd.concat(rows)


def stage_select(args):
    """Leave-one-insertion-out score of every hyper-parameter setting."""
    if args.region != "frontal_v1":
        raise ValueError("the stage 'select' exists for --region frontal_v1 only; " + args.region + " uses the "
                         "constants selected there")
    ref, grid, av, st, bg, qc = load_inputs(args.out, args.qc_filter, args.region)
    pids, _ = roi_test_pids(ref, grid)
    ra = B.prepare_ref_arrays(ref, grid, av)
    _G.update(ref=ref, grid=grid, av=av, pids=pids, ra=ra)
    jobs = list(itertools.product(BANDWIDTHS, CROSS_AREA))
    log("select:", len(jobs), "settings x", len(KAPPAS), "kappas,", len(pids), "held-out insertions")
    tab = pd.concat(B.fork_map(_select_worker, jobs, args.procs))
    tab.to_csv(os.path.join(args.out, "hyperparameter_selection_per_feature.csv"), index=False)
    tab["score"] = 0.5 * (tab.r2_abs_atlas + tab.r2_shape_atlas)
    agg = tab.groupby(["bandwidth_um", "cross_area_weight", "shrink_kappa"]).agg(
        score=("score", "mean"), r2_abs_atlas=("r2_abs_atlas", "mean"),
        r2_shape_atlas=("r2_shape_atlas", "mean"), z2_mean=("z2_mean", "median")).reset_index()
    agg = agg.sort_values("score", ascending=False)
    agg.to_csv(os.path.join(args.out, "hyperparameter_selection.csv"), index=False)
    log("selection\n", agg.to_string())


# ---------------------------------------------------------------------------------------------
def chosen_params(out_dir, region="frontal_v1"):
    """(BuildParams, text that says where they come from).

    ``frontal_v1``: best row of ``hyperparameter_selection.csv``. ``brainwide_v1``: :data:`FRONTAL_V1_CONSTANTS`."""
    if region != "frontal_v1":
        return B.BuildParams(**FRONTAL_V1_CONSTANTS), CONSTANTS_NOTE
    path = os.path.join(out_dir, "hyperparameter_selection.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found; run --stage select first")
    b = pd.read_csv(path).iloc[0]
    return (B.BuildParams(bandwidth_um=float(b.bandwidth_um), cross_area_weight=float(b.cross_area_weight),
                          shrink_kappa=float(b.shrink_kappa)),
            "bandwidth_um, cross_area_weight and shrink_kappa: best setting of the stage 'select' for this region")


def r2_by_division(preds, features, pred_key, av) -> pd.DataFrame:
    """:func:`build.r2_tables` for the bins of each major division (column ``major_division``)."""
    major = np.array(av.major)
    tabs = []
    for div in [d for d in dict.fromkeys(av.major) if d != R.VOID_AREA]:
        t = B.r2_tables(preds, features, pred_key, area_codes=np.flatnonzero(major == div))
        if len(t):
            t.insert(0, "major_division", div)
            tabs.append(t)
    return pd.concat(tabs, ignore_index=True)


def stage_final(args):
    """Build and save the atlas and its leave-one-insertion-out accuracy."""
    ref, grid, av, st, bg, qc = load_inputs(args.out, args.qc_filter, args.region)
    p, origin = chosen_params(args.out, args.region)
    log("final params", p)
    state = B.BuildState(ref, grid, av, p, procs=args.procs)
    log("kernel sums done")
    meta = dict(
        name=args.region, release=R.RELEASE, built=time.strftime("%Y-%m-%d %H:%M"), source=SOURCE, licence=LICENCE,
        builder_params=dataclasses.asdict(p), builder_params_origin=origin, s0=p.s0,
        coordinate_convention=dict(
            frame="brainglobe allen_mouse_10um CCFv3 um, array axes (ap, dv, ml)",
            ibl_to_ccf="ccf_ap = 5400 - y_um, ccf_dv = 332 - z_um, ccf_ml = 5739 + x_um (verified)",
            package_to_ccf="probe_loc.atlas.bregma_to_ccf_voxel: ccf_ml = 5739 - hemisphere_sign*ml_um",
            fold="ml folded onto <= 5695 um (annotation midplane); lookups fold automatically"),
        feature_spec=ref.feature_spec, clip_bounds=ref.clip_bounds, qc_report=ref.qc_report,
        roi=G.REGIONS[args.region], n_reference_insertions=len(state.ra.pids),
        n_reference_channels=int(len(state.ra.pos)), n_void_channels=int(len(state.ra.void_y)),
        n_void_insertions=len(state.ra.void_pids), source_manifest_sha256=B.source_manifest_hash(),
        qc_filter=dict(vintage=qc.get("vintage"), level=qc.get("level"),
                       source_sha256=qc.get("source_sha256"), json_copy=QC_JSON),
        area_volume_file=AREAVOL_NPZ,
        outside_distribution_note=("global distribution of histology-void reference channels in the "
                                   "ROI box + 1 mm (insertion-balanced)"))
    at = state.atlas(meta)
    npz = os.path.join(args.out, atlas_npz_name(args.region))
    m = at.save(npz)
    del at
    log("atlas saved", npz, m["npz_bytes"], "bytes")
    pids, _ = roi_test_pids(ref, grid)
    preds = B.loio_predictions(state, ref, pids, [p.shrink_kappa], args.procs)
    key = f"pred_mean_k{p.shrink_kappa}"
    tab = B.r2_tables(preds, state.ra.features, key)
    tab = tab.sort_values("r2_shape_atlas", ascending=False)
    tab.to_csv(os.path.join(args.out, "loio_r2.csv"), index=False)
    fr = set(frontal_track_pids(ref))
    tabf = B.r2_tables([d for d in preds if d["pid"] in fr], state.ra.features, key)
    tabf.to_csv(os.path.join(args.out, "loio_r2_frontal_track.csv"), index=False)
    r2_by_division(preds, state.ra.features, key, av).to_csv(os.path.join(args.out, "loio_r2_by_division.csv"),
                                                             index=False)
    log("LOIO R2 (all ROI test insertions)\n", tab.round(3).to_string())
    # per-bin LOIO predictions of a few features for figures (raw values next to the model output)
    keep = ["rms_ap_db", "spike_rate_log10", "psd_delta_rel", "cor_ratio", "rms_lf_db", "psd_gamma_rel"]
    bins_table(preds, state.ra.features, keep, p.shrink_kappa, av).to_csv(
        os.path.join(args.out, "loio_bins_examples.csv"), index=False)


def bins_table(preds, features, keep, kappa, av) -> pd.DataFrame:
    """One row per held-out 100 um bin: position, area, and for each feature of ``keep`` the observed value, the
    prediction of the atlas with its SD, and the area mean."""
    tabs = []
    for d in preds:
        t = dict(pid=d["pid"], bin=np.arange(len(d["y"])), ap=d["pos"][:, 0], dv=d["pos"][:, 1], ml=d["pos"][:, 2],
                 inside=d["inside"], area=[av.names[c] for c in d["area_code"]])
        for f in keep:
            j = features.index(f)
            t[f"{f}_obs"] = d["y"][:, j]
            t[f"{f}_atlas"] = d[f"pred_mean_k{kappa}"][:, j]
            t[f"{f}_atlas_sd"] = d[f"pred_sd_k{kappa}"][:, j]
            t[f"{f}_area"] = d["area_mean"][:, j]
        tabs.append(pd.DataFrame(t))
    return pd.concat(tabs, ignore_index=True)


def stage_figures(args):
    """Figures of the finished atlas."""
    from . import figures as FIG
    ref, grid, av, st, bg, qc = load_inputs(args.out, args.qc_filter, args.region)
    at = B.load_atlas(os.path.join(args.out, atlas_npz_name(args.region)))
    # four informative features of different kinds (LF power, AP power, AP correlation, spikes)
    FIG.make_atlas_figures(at, av, ref, args.out, features=["rms_lf_db", "cor_ratio", "rms_ap_db", "spike_rate_log10"],
                           planes=FIG.SLICE_PLANES[args.region])


def build_parser() -> argparse.ArgumentParser:
    """Parser of ``probe-loc build-atlas``."""
    ap = argparse.ArgumentParser(
        prog="probe-loc build-atlas", formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    ap.add_argument("--stage", required=True, choices=["checks", "select", "final", "figures"],
                    help="run the stages in this order")
    ap.add_argument("--region", default=DEFAULT_REGION, choices=list(G.REGIONS),
                    help=f"brain region of the atlas (default {DEFAULT_REGION})")
    ap.add_argument("--qc-filter", default=None, metavar="FILE",
                    help="pid_qc_filter.py of ibleatools (parsed, not executed) or its JSON copy; needed only for "
                         "the first stage")
    ap.add_argument("--out", default=None, metavar="DIR",
                    help="output folder (default: $PROBE_LOC_OUTPUT_DIR/atlas/<region> or "
                         "./output/atlas/<region>)")
    ap.add_argument("--procs", type=int, default=4,
                    help="processes of the stages 'select' and 'final' (default 4; one on systems without fork, "
                         "that is Windows). The result does not depend on it")
    return ap


def main(argv=None) -> int:
    """Command-line entry point."""
    args = build_parser().parse_args(argv)
    args.out = args.out or default_out_dir(args.region)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        dict(checks=stage_checks, select=stage_select, final=stage_final,
             figures=stage_figures)[args.stage](args)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
