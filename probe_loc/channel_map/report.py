# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Summary numbers and a figure of a channel map.

* ``summarize_map``: expected number of target sites in the map (sum of p over the counted channels and over all
  384), share of the target sites of the whole probe, the same for the best sites without the wiring rule (an
  upper bound), and per shank the number of sites, depth range and number of uninterrupted runs.
* ``compare_presets``: the 13 "All Shanks" presets of Open Ephys scored the same way.
* ``plot_channel_map``: the four shanks side by side, P(target) as colour, selected sites marked.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import select as S
from . import wiring as W


def _runs(rows: np.ndarray) -> int:
    """Number of contiguous runs in a set of row indices (adjacent rows = same run)."""
    if rows.size == 0:
        return 0
    r = np.unique(rows)
    return int(1 + np.sum(np.diff(r) > 1))


def summarize_map(map_df: pd.DataFrame, p_target: pd.DataFrame, n_channels: int | None = None,
                  part_number: str = W.DEFAULT_PART_NUMBER) -> dict:
    """Summary metrics of a map (see module docstring)."""
    if n_channels is None:
        n_channels = int(map_df.attrs.get("n_channels", W.N_CHANNELS))
    p, n_missing = S.site_probability_vector(p_target, warn=False)
    idx = map_df["shank"].to_numpy(int) * W.ELECTRODES_PER_SHANK + map_df["electrode"].to_numpy(int)
    pm = p[idx]
    counted = (map_df["counted"].to_numpy(bool) if "counted" in map_df.columns
               else np.argsort(np.argsort(-pm)) < n_channels)
    total = float(p.sum())
    ub_n = S.unconstrained_top_n(p_target, n_channels, part_number)
    ub_384 = S.unconstrained_top_n(p_target, W.N_CHANNELS, part_number)
    out = dict(
        n_channels=int(n_channels),
        expected_target_sites_counted=float(pm[counted].sum()),
        expected_target_sites_all384=float(pm.sum()),
        total_target_mass_on_probe=total,
        share_captured_counted=float(pm[counted].sum() / total) if total > 0 else np.nan,
        share_captured_all384=float(pm.sum() / total) if total > 0 else np.nan,
        upper_bound_topN_unconstrained=ub_n,
        upper_bound_share_topN=float(ub_n / total) if total > 0 else np.nan,
        upper_bound_top384_unconstrained=ub_384,
        fraction_of_upper_bound_counted=float(pm[counted].sum() / ub_n) if ub_n > 0 else np.nan,
        n_sites_p_ge_0p5_in_map=int((pm >= 0.5).sum()),
        n_sites_p_ge_0p5_on_probe=int((p >= 0.5).sum()),
        n_missing_sites_set_to_0=int(n_missing),
    )
    rows = map_df["electrode"].to_numpy(int) // W.COLS_PER_SHANK
    y = map_df["y_um"].to_numpy(float) if "y_um" in map_df.columns else rows * W.Y_PITCH_UM
    sh = map_df["shank"].to_numpy(int)
    for s in range(W.N_SHANKS):
        m = sh == s
        out[f"shank{s}_n_sites"] = int(m.sum())
        out[f"shank{s}_n_counted"] = int((m & counted).sum())
        out[f"shank{s}_y_min_um"] = float(y[m].min()) if m.any() else np.nan
        out[f"shank{s}_y_max_um"] = float(y[m].max()) if m.any() else np.nan
        out[f"shank{s}_n_runs"] = _runs(rows[m])
        out[f"shank{s}_sum_p"] = float(pm[m].sum())
    return out


def compare_presets(p_target: pd.DataFrame, n_channels: int = W.N_CHANNELS) -> pd.DataFrame:
    """Score each of the 13 "All Shanks" presets: sum of p over its (counted) sites."""
    rows = []
    for start in W.PRESET_STARTS:
        m = S.preset_map(start, p_target, n_channels)
        rows.append(dict(preset=f"All Shanks {start + 1}-{start + 96}", start_electrode=start,
                         y_min_um=float(m["y_um"].min()), y_max_um=float(m["y_um"].max()),
                         sum_p_counted=float(m.loc[m["counted"], "p_target"].sum()),
                         sum_p_all384=float(m["p_target"].sum())))
    return pd.DataFrame(rows)


def plot_channel_map(map_df: pd.DataFrame, p_target: pd.DataFrame, path, *, title: str,
                     subtitle: str = "", label_p: str = "P(target)",
                     zoom_margin_um: float = 300.0) -> Path:
    """Four shanks at true geometry, colour = P(target), selected sites marked.

    Left panel: the whole 9.6 mm of every shank. Right panel: zoom on the depth range of
    the selected (counted) sites +- ``zoom_margin_um``. Each shank is drawn as its two
    electrode columns (true 250 um shank pitch and true depths; the 32 um column pitch is
    drawn 2x wider so single sites stay visible). Selected sites: black bar right of the
    shank (both panels) and black outline on the site (zoom); selected but not counted:
    grey.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.size": 18})
    p, _ = S.site_probability_vector(p_target, warn=False)
    st = W.site_table()
    widen = 2.0
    col_dx = W.X_PITCH_UM * widen            # plotted column pitch
    w = col_dx * 0.9                          # plotted site width
    h_mm = W.Y_PITCH_UM / 1000.0
    x_plot = (W.SHANK_PITCH_UM * st["shank"] + col_dx * st["column"]).to_numpy(float)
    y_mm = st["y_um"].to_numpy(float) / 1000.0

    key = list(zip(map_df["shank"].astype(int), map_df["electrode"].astype(int)))
    sel = st.set_index(["shank", "electrode"]).loc[key]
    counted = map_df["counted"].to_numpy(bool) if "counted" in map_df.columns \
        else np.ones(len(map_df), bool)
    sel_shank = sel.index.get_level_values(0).to_numpy(int)
    sel_col = sel["column"].to_numpy(int)
    sel_y = sel["y_um"].to_numpy(float) / 1000.0
    bar_x = W.SHANK_PITCH_UM * sel_shank + col_dx + w / 2 + 14.0

    fig = plt.figure(figsize=(13.33, 7.5), dpi=150)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.6, 0.06], wspace=0.25)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])
    yc = sel_y[counted] if counted.any() else sel_y
    zoom = (max(-0.1, yc.min() - zoom_margin_um / 1000), yc.max() + zoom_margin_um / 1000 + h_mm)
    full = (-0.1, W.ELECTRODES_PER_SHANK / 2 * h_mm + 0.1)
    pc = None
    for ax, ylim, outline in ((axes[0], full, False), (axes[1], zoom, True)):
        patches = [Rectangle((x - w / 2, y - h_mm / 2), w, h_mm) for x, y in zip(x_plot, y_mm)]
        pc = PatchCollection(patches, cmap="viridis", linewidth=0)
        pc.set_array(p)
        pc.set_clim(0, 1)
        ax.add_collection(pc)
        for m, colour, lab in ((counted, "black", "selected, counted"),
                               (~counted, "0.6", "selected, not counted")):
            if not m.any():
                continue
            bars = [Rectangle((bx - 5, y - h_mm / 2), 10, h_mm) for bx, y in zip(bar_x[m], sel_y[m])]
            ax.add_collection(PatchCollection(bars, facecolor=colour, edgecolor="none"))
            if outline:
                xs = W.SHANK_PITCH_UM * sel_shank[m] + col_dx * sel_col[m]
                boxes = [Rectangle((x - w / 2, y - h_mm / 2), w, h_mm) for x, y in zip(xs, sel_y[m])]
                ax.add_collection(PatchCollection(boxes, facecolor="none", edgecolor=colour,
                                                  linewidth=0.8))
            ax.plot([], [], "s", color=colour, markersize=12, label=lab)
        ax.set_xlim(-50, W.SHANK_PITCH_UM * 3 + col_dx + 60)
        ax.set_ylim(*ylim)
        ax.set_xticks([W.SHANK_PITCH_UM * s + col_dx / 2 for s in range(W.N_SHANKS)])
        ax.set_xticklabels([f"{s}" for s in range(W.N_SHANKS)])
        ax.set_xlabel("shank")
    axes[0].set_ylabel("height above lowest electrode (mm)")
    axes[0].set_title("whole probe", fontsize=18)
    axes[1].set_title("zoom on selected depths", fontsize=18)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=18,
                   frameon=False)
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label(label_p)
    fig.suptitle(title, fontsize=20)
    if subtitle:
        fig.text(0.01, 0.01, subtitle, fontsize=18, ha="left", va="bottom")
    fig.subplots_adjust(left=0.08, right=0.92, top=0.88, bottom=0.27 if subtitle else 0.18)
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
