# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Command line of the channel-map module: ``probe-loc channel-map select | long-shank``.

``select`` reads a table of per-site probabilities (``--site-table``: CSV with the columns shank, electrode and the
probability column named by ``--p-column``), chooses the map and writes to ``--out-dir``, once per layout:

    <label>_<layout>.imro   load in Open Ephys: Neuropix-PXI editor, probe settings, LOAD FROM IMRO
    <label>_<layout>.csv    channel, shank, electrode, bank, x_um, y_um, p_target, rank, counted
    <label>_<layout>.json   probeinterface JSON (NP2013 / NP2014 only)
    <label>_<layout>.png    figure
    <label>_summary.json    numbers of every layout and the best preset
    <label>_presets.csv     the 13 "All Shanks" presets scored on the same input

``probe-loc localize`` writes the same maps for its own result; its ``per_site_area_probability.csv`` can be used as
``--site-table`` to make a map for another area (``--p-column p_ACAd``).

``long-shank`` writes presets with all 384 channels on one shank (:mod:`probe_loc.channel_map.presets`) as
``long_shank_s<k>_y<y0>-<y1>um.imro / .csv`` and an ``index.csv``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import io as IO
from . import presets as PR
from . import report as R
from . import select as S
from . import wiring as W


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="probe-loc channel-map",
                                description="Channel maps for the Neuropixels 2.0 four-shank probe")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select", help="select a channel map and write IMRO/CSV/JSON/PNG")
    s.add_argument("--site-table", type=Path, required=True,
                   help="CSV with one row per site: shank (0..3), electrode (0..1279) and a probability")
    s.add_argument("--p-column", default="p", help="name of the probability column (default p)")
    s.add_argument("--n-channels", type=int, default=W.N_CHANNELS,
                   help="channels counted as covering the target (1..384, default 384)")
    s.add_argument("--layout", choices=["free", "blocks", "both"], default="both",
                   help="free: any site per channel; blocks: one run of 48-electrode blocks per shank; "
                        "default both")
    s.add_argument("--reference", required=True, choices=IO.REFERENCES,
                   help="probe reference written into the IMRO file")
    s.add_argument("--flavor", choices=IO.FLAVORS, default="openephys",
                   help="IMRO header/reference numbering (default openephys)")
    s.add_argument("--part-number", default=W.DEFAULT_PART_NUMBER, choices=W.SUPPORTED_PART_NUMBERS,
                   help="probe part number (default %(default)s)")
    s.add_argument("--out-dir", type=Path, required=True, help="output folder")
    s.add_argument("--label", required=True, help="file prefix, e.g. demo_PL")
    s.add_argument("--note", default="", help="text appended to figure titles / CSV headers")

    ls = sub.add_parser("long-shank", help="write long single-shank sweep presets (384 contiguous "
                                           "channels on one shank) as IMRO/CSV")
    ls.add_argument("--out-dir", type=Path, required=True, help="output folder")
    ls.add_argument("--shanks", type=int, nargs="+", default=list(range(W.N_SHANKS)),
                    help="hardware shanks (default 0 1 2 3)")
    ls.add_argument("--start-rows", type=int, nargs="+", default=list(PR.LONG_SHANK_START_ROWS),
                    help="first row of each preset, 15 um per row (default 0 192, i.e. 0 and "
                         f"2880 um above the lowest electrode; max {PR.MAX_START_ROW})")
    ls.add_argument("--reference", choices=IO.REFERENCES, default=IO.DEFAULT_REFERENCE,
                    help="probe reference written into the IMRO files (default %(default)s)")
    ls.add_argument("--flavor", choices=IO.FLAVORS, default="openephys",
                    help="IMRO header/reference numbering (default openephys)")
    ls.add_argument("--part-number", default=W.DEFAULT_PART_NUMBER, choices=W.SUPPORTED_PART_NUMBERS,
                    help="probe part number (default %(default)s)")
    return p


def run_select(a) -> dict:
    """Run ``select`` with parsed arguments; returns the content of ``<label>_summary.json``."""
    a.out_dir.mkdir(parents=True, exist_ok=True)
    p_target = IO.read_site_table(a.site_table, a.p_column)
    info = dict(source=a.site_table.name, n_sites_covered=int(p_target["p"].notna().sum()))
    target_label = a.p_column
    layouts = ["free", "blocks"] if a.layout == "both" else [a.layout]
    summary = dict(input=info, target=target_label, reference=a.reference, flavor=a.flavor,
                   part_number=a.part_number, note=a.note, layouts={})
    presets = R.compare_presets(p_target, a.n_channels)
    presets.to_csv(a.out_dir / f"{a.label}_presets.csv", index=False, float_format="%.4f")
    best = presets.loc[presets["sum_p_counted"].idxmax()]
    summary["best_preset"] = best.to_dict()
    for lay in layouts:
        m = S.select_channel_map(p_target, a.n_channels, lay, part_number=a.part_number)
        stem = a.out_dir / f"{a.label}_{lay}"
        IO.write_imro(m, stem.with_suffix(".imro"), reference=a.reference, flavor=a.flavor,
                      part_number=a.part_number)
        IO.write_map_csv(m, stem.with_suffix(".csv"), reference=a.reference,
                         extra_header=dict(target=target_label, note=a.note,
                                           source=info.get("source", "")))
        if a.part_number.upper() in ("NP2013", "NP2014"):
            IO.write_probeinterface_json(m, stem.with_suffix(".json"), a.part_number)
        met = R.summarize_map(m, p_target, a.n_channels, a.part_number)
        met["gain_over_best_preset"] = met["expected_target_sites_counted"] - float(best["sum_p_counted"])
        summary["layouts"][lay] = met
        sub = (f"{a.note}\n" if a.note else "") + \
              f"sum of P over map = {met['expected_target_sites_counted']:.1f} " \
              f"(probe total {met['total_target_mass_on_probe']:.1f}); " \
              f"best preset {best['preset']}: {best['sum_p_counted']:.1f}"
        R.plot_channel_map(m, p_target, stem.with_suffix(".png"),
                           title=f"{a.label}: {lay} channel map for {target_label} "
                                 f"({a.n_channels} counted)",
                           subtitle=sub, label_p=f"P({target_label})")
    with open(a.out_dir / f"{a.label}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    return summary


def main(argv=None) -> int:
    """Command-line entry point; returns the exit code."""
    a = build_parser().parse_args(argv)
    if a.command == "select":
        s = run_select(a)
        for lay, met in s["layouts"].items():
            print(f"{lay}: sum p (counted) = {met['expected_target_sites_counted']:.2f}, "
                  f"share = {met['share_captured_counted']:.3f}, upper bound = "
                  f"{met['upper_bound_topN_unconstrained']:.2f}")
        print(f"best preset: {s['best_preset']['preset']} sum p = {s['best_preset']['sum_p_counted']:.2f}")
    elif a.command == "long-shank":
        idx = PR.write_long_shank_presets(a.out_dir, a.shanks, a.start_rows, reference=a.reference,
                                          flavor=a.flavor, part_number=a.part_number)
        print(idx.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
