# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Figures of one localisation run (the result of ``pipeline.localize_recording``).

All figures are 13.33 x 7.5 in PNG files at 150 dpi with text of at least 18 pt. Per-channel values are drawn as
points wherever a model curve is drawn.

profile_<feature>.png   One panel per shank: per-channel values (small grey points), 100 um bin medians (black
                        points), atlas prediction at the plan and at the posterior mean (lines, with the fitted
                        offset; bins outside the brain use the outside model), brain-surface height of the plan and
                        of the posterior.
probe_areas_map.png     The four shanks at true geometry (250 um pitch): stacked area probabilities along each
                        shank, the selected target map (layouts free and blocks) and the best "All Shanks" preset
                        beside it.
coronal_slice.png       Areas in a coronal slice at the posterior-mean AP, the four shanks of about 50 posterior
                        draws (thin) and of the plan (dashed).

With the rigid comb the surface height above the lowest electrode differs between shanks, so it is drawn per shank.
"""
from __future__ import annotations

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .. import atlas as atlas_mod  # noqa: E402
from ..channel_map.wiring import TIP_TO_LOWEST_ELECTRODE_UM  # noqa: E402
from . import localize as L  # noqa: E402
from . import reference as ref_mod  # noqa: E402

FIGSIZE = (13.33, 7.5)
DPI = 150
SHANK_PITCH_UM = 250.0
FEATURE_LABEL = {"rms_ap_db": "AP-band RMS (dB re 1 V)",
                 "spike_rate_log10": "log10(spike rate + 0.1)",
                 "polarity": "spike polarity",
                 "cor_ratio": "AP correlation ratio"}
DIV_COLOUR = {"Isocortex": "#cfe2f3", "OLF": "#f4cccc", "STR": "#d9ead3", "PAL": "#d9d2e9",
              "fiber tracts": "#bdbdbd", "VS": "#9fc5e8", "CTXsp": "#fff2cc", "HPF": "#ead1dc",
              "TH": "#fce5cd", "HY": "#e6b8af", "MB": "#d0e0e3", "void": "#ffffff"}
# Non-target areas. Excludes the target colour (#e69f00), the colours of the map markers (#0072b2,
# #009e73, #cc79a7) and greys (used for "other areas").
AREA_COLOURS = ["#56b4e9", "#f0e442", "#d55e00", "#882255", "#44aa99", "#117733", "#332288",
                "#88ccee", "#ddcc77", "#aa4499", "#661100", "#6699cc"]


def style():
    """Common matplotlib style (text >= 18 pt)."""
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 18,
                         "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
                         "figure.titlesize": 22, "axes.spines.top": False,
                         "axes.spines.right": False})


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _shank_ml_label(res, ps):
    """'shank k (ML x um)' with the posterior-mean surface ML of hardware shank ps."""
    from .pipeline import placement_record
    if "_rec" not in res:
        res["_rec"] = placement_record(res)
    d = res["_rec"]["derived"]["surface_height_per_shank"][ps]
    return f"shank {ps} (ML {d['surface_ml_um_mean']:.0f} um)"


def _settings_get(s, name, default):
    """Attribute of a PipelineSettings or key of its dict form."""
    return s.get(name, default) if isinstance(s, dict) else getattr(s, name, default)


def _shank_heights(res, theta):
    """(4,) brain-surface height above the lowest electrode per hardware shank at one placement."""
    from .pipeline import geometric_shank
    s = res["settings"]
    hs = res["plan"]["hemisphere_sign"]
    conv = _settings_get(s, "convention", "package")
    ref = _settings_get(s, "depth_reference", "per_shank")
    order = _settings_get(s, "shank_order", "S3M")
    _, _, _, sf = L.site_positions(np.atleast_2d(theta), np.arange(4), np.zeros(4),
                                   L.ProbeLayout.np2014(), res["areavol"], hs, conv,
                                   depth_reference=ref, return_surface=True)
    g = geometric_shank(np.arange(4), order, hs, conv)
    return sf["surface_height_um"][0, g]


def _shank_tips_and_surface(res, theta, av, hs):
    """Per geometric shank: surface entry (K, 3) and physical tip (K, 3), CCF um, for K placements."""
    s = res["settings"]
    conv = _settings_get(s, "convention", "package")
    ref = _settings_get(s, "depth_reference", "per_shank")
    theta = np.atleast_2d(theta)
    # the physical tip lies TIP_TO_LOWEST_ELECTRODE_UM below the lowest electrode (ypos = -217 um)
    pos, _, _, sf = L.site_positions(theta, np.arange(4), np.full(4, -TIP_TO_LOWEST_ELECTRODE_UM),
                                     L.ProbeLayout.np2014(), av, hs, conv, depth_reference=ref,
                                     return_surface=True)
    return [(sf["surface_ccf_um"][:, g, :], pos[:, g, :]) for g in range(4)]


# =============================================================================================
# Figures of one run
# =============================================================================================

def fig_profiles(res, out_dir):
    """One figure per feature: observed vs predicted depth profile on each shank."""
    style()
    s = res["settings"]
    obs = res["obs"]
    fn = res["loglik_fn"]
    plan_theta = np.array([res["prior"].mean])
    pp = fn.predict(plan_theta[0])
    pm = fn.predict(res["mean_theta"])
    h_plan = _shank_heights(res, plan_theta[0])          # per hardware shank (rigid comb: differ)
    h_post = _shank_heights(res, res["mean_theta"])
    ch = res["channels_atlas"]
    paths = []
    ytop = max(h_plan.max(), h_post.max()) + 2500.0
    for j, f in enumerate(obs.features):
        fig, axs = plt.subplots(1, 4, figsize=FIGSIZE, sharey=True)
        for ps, ax in enumerate(axs):
            c = ch[ch["shank"] == ps]
            ax.scatter(c[f], c["y_um"], s=4, color="0.75", label="channel", rasterized=True)
            m = obs.shank == ps
            o = np.argsort(obs.depth_um[m])
            y = obs.depth_um[m][o]
            ax.scatter(obs.values[m, j][o], y, s=22, color="k", label="bin median", zorder=3)
            ax.plot(pp["pred"][m, j][o], y, color="#d55e00", lw=2.5, label="plan")
            ax.plot(pm["pred"][m, j][o], y, color="#0072b2", lw=2.5, label="posterior mean")
            lo = pm["pred"][m, j][o] - pm["scale"][m, j][o]
            hi = pm["pred"][m, j][o] + pm["scale"][m, j][o]
            ax.fill_betweenx(y, lo, hi, color="#0072b2", alpha=0.15, lw=0, label="+-1 SD")
            ax.axhline(h_plan[ps], color="#d55e00", ls="--", lw=1.5)
            ax.axhline(h_post[ps], color="#0072b2", ls="--", lw=1.5)
            if "scored" in pm and not pm["scored"][m].all():
                # bins used for the outside model and not scored: hollow markers
                ns = ~pm["scored"][m][o]
                ax.scatter(obs.values[m, j][o][ns], y[ns], s=22, facecolor="white", edgecolor="k",
                           zorder=4, label="bin, not scored")
            ax.set_title(_shank_ml_label(res, ps), fontsize=18)
            ax.set_ylim(0, ytop)
            ax.tick_params(axis="x", labelsize=18)
        axs[0].set_ylabel("height above lowest electrode (um)")
        fig.supxlabel(FEATURE_LABEL.get(f, f) + "   (dashed lines: brain surface, plan / posterior)",
                      fontsize=18, y=0.135)
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=18, markerscale=2)
        fig.suptitle(f"{s.animal} {s.sweep}: observed and predicted {FEATURE_LABEL.get(f, f)}",
                     fontsize=20)
        fig.tight_layout(rect=(0, 0.18, 1, 0.95))
        paths.append(_save(fig, os.path.join(out_dir, f"profile_{f}.png")))
    return paths


def fig_probe_map(res, out_dir):
    """Stacked area probabilities along the four shanks + selected target maps + best preset."""
    style()
    s = res["settings"]
    P, names, st = res["P"], res["area_names"], res["sites"]
    targets = set(s.targets)
    mass = P.sum(0)
    order = [i for i in np.argsort(-mass) if mass[i] > 0]
    top = [i for i in order if names[i] != "void"][:9]
    colours = {}
    k = 0
    for i in top:
        if names[i] in targets:
            colours[i] = "#e69f00"
        else:
            while AREA_COLOURS[k % len(AREA_COLOURS)] == "#e69f00":
                k += 1
            colours[i] = AREA_COLOURS[k % len(AREA_COLOURS)]
            k += 1
    vcode = names.index("void")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    width = 100.0
    rows = np.arange(640) * 15.0
    h_post = _shank_heights(res, res["mean_theta"])
    h_plan = _shank_heights(res, res["prior"].mean)
    for ps in range(4):
        x0 = ps * SHANK_PITCH_UM
        sel = (st["shank"].to_numpy() == ps) & (st["column"].to_numpy() == 0)
        Ps = P[sel]                       # (640, A) by row
        cum = np.zeros(len(rows))
        groups = [(i, colours[i]) for i in top] + [(None, "0.6"), (vcode, "white")]
        for i, col in groups:
            if i is None:
                v = Ps[:, [j for j in range(P.shape[1]) if j not in top and j != vcode]].sum(1)
            else:
                v = Ps[:, i]
            ax.fill_betweenx(rows, x0 + width * cum, x0 + width * (cum + v), color=col, lw=0, step="mid")
            cum = cum + v
        ax.plot([x0, x0 + width, x0 + width, x0, x0], [0, 0, rows[-1], rows[-1], 0], color="k", lw=0.8)
        rec = res["recorded"][st["shank"].to_numpy() == ps]
        yrec = st["y_um"].to_numpy()[st["shank"].to_numpy() == ps][rec]
        ax.scatter(np.full(len(yrec), x0 - 12), yrec, s=2, color="k", marker="s")
        for lay, dx, col in (("free", 120, "#0072b2"), ("blocks", 150, "#009e73")):
            m = res["maps"][lay]["map"]
            mm = m[(m["shank"] == ps) & m["counted"]]
            ax.scatter(np.full(len(mm), x0 + dx), mm["y_um"], s=6, color=col, marker="s")
        bp = res["maps"]["best_preset"]
        ax.plot([x0 + 180, x0 + 180], [bp["y_min_um"], bp["y_max_um"]], color="#cc79a7", lw=5)
        ax.text(x0 + width / 2, -150, f"shank {ps}", ha="center", va="top", fontsize=18)
        ax.plot([x0 - 25, x0 + 200], [h_post[ps]] * 2, color="#0072b2", ls="--", lw=1.5)
        ax.plot([x0 - 25, x0 + 200], [h_plan[ps]] * 2, color="#d55e00", ls=":", lw=2)
    surf_post, surf_plan = float(h_post.max()), float(h_plan.max())
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color=colours[i], label=names[i]) for i in top]
    handles += [Patch(color="0.6", label="other areas"), Patch(facecolor="white", edgecolor="k",
                                                                label="outside brain")]
    handles += [Line2D([], [], color="#0072b2", marker="s", ls="", label=f"{'+'.join(s.targets)} map, free"),
                Line2D([], [], color="#009e73", marker="s", ls="", label="map, blocks"),
                Line2D([], [], color="#cc79a7", lw=5, label=f"best preset ({bp['preset'].replace('All Shanks ', '')})"),
                Line2D([], [], color="k", marker="s", ls="", markersize=3, label="recorded sites"),
                Line2D([], [], color="#0072b2", ls="--", label="surface, posterior"),
                Line2D([], [], color="#d55e00", ls=":", label="surface, plan")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=18,
              handlelength=1.2)
    ax.set_xlim(-40, 3 * SHANK_PITCH_UM + 200)
    ytop = max(surf_post, surf_plan) + 900
    ax.set_ylim(-400, ytop)
    ax.spines["left"].set_bounds(0, ytop)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("height above lowest electrode (um)")
    ax.set_title(f"{s.animal} {s.sweep}: area probability per site and the "
                 f"{'+'.join(s.targets)} channel map", fontsize=20)
    fig.tight_layout()
    return [_save(fig, os.path.join(out_dir, "probe_areas_map.png"))]


def fig_coronal(res, out_dir, n_draws=50):
    """Coronal section at the posterior-mean AP with the shanks of posterior draws and the plan."""
    style()
    s = res["settings"]
    av = res["areavol"]
    hs = res["plan"]["hemisphere_sign"]
    mean = res["mean_theta"]
    # posterior-mean AP of the array centre at the brain surface -> CCF ap index
    top = L.entry_top_ccf_um(np.array([mean[0]]), np.array([mean[1]]), hs, s.convention)[0]
    ai = int(round((top[0] - av.origin_um[0]) / av.VOXEL_UM))
    ai = int(np.clip(ai, 0, av.codes.shape[0] - 1))
    sl = av.codes[ai]                                   # (dv, ml)
    dv_ccf = av.origin_um[1] + np.arange(sl.shape[0]) * 10.0
    ml_ccf = av.origin_um[2] + np.arange(sl.shape[1]) * 10.0
    _, dv_b, _ = atlas_mod.ccf_voxel_to_bregma_um(0, dv_ccf / 10, 0)
    # ML from bregma, positive on the side of the probe; the volume is folded onto the right hemisphere
    ml_b = (5739.0 if hs > 0 else 2 * ref_mod.CCF_MIDPLANE_ML_UM - 5739.0) - ml_ccf
    rgb = np.ones(sl.shape + (3,))
    for code, (nm, mj) in enumerate(zip(av.names, av.major)):
        m = sl == code
        if not m.any():
            continue
        colr = "#f6b26b" if nm in s.targets else DIV_COLOUR.get(mj, "#eeeeee")
        rgb[m] = matplotlib.colors.to_rgb(colr)
    edge = np.zeros(sl.shape, bool)
    edge[1:, :] |= sl[1:, :] != sl[:-1, :]
    edge[:, 1:] |= sl[:, 1:] != sl[:, :-1]
    rgb[edge] = 0.35
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes((0.08, 0.1, 0.5, 0.8))
    tx = fig.add_axes((0.6, 0.1, 0.38, 0.8))
    tx.axis("off")
    ax.imshow(rgb, extent=(ml_b[0] + 5, ml_b[-1] - 5, dv_b[-1] + 5, dv_b[0] - 5), aspect="equal",
              interpolation="nearest")
    def ml_x(ml_ccf_um):
        """ML from bregma, positive on the side of the probe."""
        return hs * (5739.0 - ml_ccf_um)

    plan_lines = _shank_tips_and_surface(res, res["prior"].mean[None], av, hs)
    x_plan = [ml_x(p[0, 2]) for line in plan_lines for p in line]
    # default window, extended if the planned shanks do not fit into it
    xlim = (min(-300.0, min(x_plan) - 300.0), max(1800.0, max(x_plan) + 300.0))
    ylim = (max(5000.0, max(tip[0, 1] for _, tip in plan_lines) - 332 + 300.0), -200)
    # area labels at the centroids of the larger areas (only those inside the shown window)
    for code, nm in enumerate(av.names):
        if nm == "void":
            continue
        m = sl == code
        if m.sum() < 400:
            continue
        r, c = np.nonzero(m)
        xc, yc = ml_b[int(np.median(c))], dv_b[int(np.median(r))]
        if not (xlim[0] + 100 < xc < xlim[1] - 100 and ylim[1] + 100 < yc < ylim[0] - 100):
            continue
        ax.text(xc, yc, nm, fontsize=18, ha="center", va="center", clip_on=True,
                color="k" if nm not in s.targets else "#7f3b08")
    rng = np.random.default_rng(3)
    draws = res["draws"][rng.choice(len(res["draws"]), min(n_draws, len(res["draws"])), replace=False)]

    # surface entry and physical tip of every shank under the depth reference of the run
    for surf, tip in _shank_tips_and_surface(res, draws, av, hs):
        for a, b in zip(surf, tip):
            ax.plot([ml_x(a[2]), ml_x(b[2])], [a[1] - 332, b[1] - 332], color="#0072b2", lw=0.6,
                    alpha=0.35)
    for surf, tip in plan_lines:
        ax.plot([ml_x(surf[0, 2]), ml_x(tip[0, 2])], [surf[0, 1] - 332, tip[0, 1] - 332],
                color="#d55e00", lw=2.5, ls="--")
    ax.plot([], [], color="#0072b2", lw=2, label=f"{len(draws)} posterior draws")
    ax.plot([], [], color="#d55e00", lw=2.5, ls="--", label="plan")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(f"ML from bregma, {'right' if hs > 0 else 'left'} side (um)")
    ax.set_ylabel("DV below bregma (um)")
    ap_b = 5400.0 - top[0]
    fig.suptitle(f"{s.animal}: coronal section at AP {ap_b / 1000:+.2f} mm (posterior mean); "
                 f"{'+'.join(s.targets)} in orange", fontsize=20)
    tx.legend(*ax.get_legend_handles_labels(), loc="upper left", frameon=False, fontsize=18)
    summ = res["summary"]
    lines = ["posterior mean +- SD (plan)"]
    fmt = dict(ap_um=("AP", "um", 0), ml_um=("ML", "um", 0), yaw_deg=("yaw", "deg", 1),
               pitch_deg=("pitch", "deg", 1), roll_deg=("roll", "deg", 1),
               tip_depth_um=("surface height", "um", 0))
    for p, (lab, u, nd) in fmt.items():
        j = L.PARAM_NAMES.index(p)
        lines.append(f"{lab}: {summ[p]['mean']:.{nd}f} +- {summ[p]['sd']:.{nd}f} {u} "
                     f"({res['prior'].mean[j]:.{nd}f})")
    lines.append("ML 0 = bregma of the atlas, 44 um")
    lines.append("beside the annotation midplane")
    tx.text(0.0, 0.78, "\n".join(lines), fontsize=18, va="top", ha="left", transform=tx.transAxes)
    return [_save(fig, os.path.join(out_dir, "coronal_slice.png"))]


def figures_for_run(res, out_dir):
    """All figures of one run; returns the list of paths."""
    paths = []
    paths += fig_profiles(res, out_dir)
    paths += fig_probe_map(res, out_dir)
    paths += fig_coronal(res, out_dir)
    return paths
