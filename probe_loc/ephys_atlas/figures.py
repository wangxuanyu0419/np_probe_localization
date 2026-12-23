# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Figures of the atlas builder and of the IBL-on-IBL accuracy test.

Used by ``probe-loc build-atlas --stage figures`` (held-out predictability, atlas slices next to the raw reference
channels) and ``probe-loc validate-ibl --figures`` (localisation errors, target picking, calibration, examples).
All figures are 13.33 x 7.5 in PNG files at 150 dpi with text of at least 18 pt, written to ``<out>/figures/``.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import reference as R  # noqa: E402

FIGSIZE = (13.33, 7.5)
DPI = 150
plt.rcParams.update({"font.size": 18, "axes.titlesize": 18, "axes.labelsize": 18,
                     "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
                     "figure.titlesize": 20})

B_AP, B_DV, B_ML = R.IBL_BREGMA_CCF_UM["ap"], R.IBL_BREGMA_CCF_UM["dv"], R.IBL_BREGMA_CCF_UM["ml"]
SHORT = {"rms_ap_db": "AP RMS (dB)", "spike_rate_log10": "log10 rate",
         "cor_ratio": "cor_ratio", "rms_lf_db": "LF RMS (dB)", "psd_delta_rel": "delta rel. (dB)",
         "psd_theta_rel": "theta rel. (dB)", "psd_alpha_rel": "alpha rel. (dB)",
         "psd_beta_rel": "beta rel. (dB)", "psd_gamma_rel": "gamma rel. (dB)"}


#: Planes of the atlas figures per region: coronal at AP (mm), sagittal at ML (mm).
SLICE_PLANES = {"frontal_v1": (("coronal", 1.5), ("coronal", 2.0), ("sagittal", 0.5)),
                "brainwide_v1": (("coronal", 2.0), ("coronal", -2.0), ("sagittal", 1.5))}


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# =============================================================================================
# Atlas
# =============================================================================================

def fig_loio_r2_portable(r2: pd.DataFrame, path, title_suffix=""):
    """Horizontal bars of LOIO R^2 (absolute and mean-removed) for the portable features."""
    from .likelihood import PORTABLE_FEATURES
    t = r2.set_index("feature").loc[[f for f in PORTABLE_FEATURES if f in set(r2.feature)]]
    t = t.sort_values("r2_shape_atlas")
    fig, axs = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    y = np.arange(len(t))
    for ax, kind, ttl in ((axs[0], "abs", "absolute values"), (axs[1], "shape", "insertion mean removed")):
        for k, (name, col) in enumerate((("atlas", "C0"), ("area mean", "C1"), ("global mean", "C7"))):
            key = {"atlas": "atlas", "area mean": "area", "global mean": "global"}[name]
            ax.barh(y + (k - 1) * 0.27, t[f"r2_{kind}_{key}"], height=0.27, color=col, label=name)
        ax.axvline(0, color="k", lw=1)
        ax.set_title(f"LOIO R$^2$, {ttl}")
        ax.set_xlabel("R$^2$")
        ax.set_xlim(min(-0.2, float(np.nanmin(t[[c for c in t.columns if c.startswith('r2_')]].values)) - 0.05), 1)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([SHORT.get(f, f) for f in t.index])
    axs[1].legend(loc="lower right", fontsize=18)
    fig.suptitle("Held-out insertion prediction, portable features" + title_suffix)
    fig.tight_layout()
    return _save(fig, path)


def fig_loio_r2_all(r2: pd.DataFrame, path):
    """All features: absolute vs mean-removed R^2 of the atlas; atlas vs area-mean (shape)."""
    from .likelihood import _AP_BAND
    fam = np.where(r2.feature.isin(list(_AP_BAND)), "AP band / spikes", "LF band")
    fig, axs = plt.subplots(1, 2, figsize=FIGSIZE)
    for f, c in (("AP band / spikes", "C3"), ("LF band", "C0")):
        s = fam == f
        axs[0].scatter(r2.r2_abs_atlas[s], r2.r2_shape_atlas[s], s=60, c=c, label=f)
        axs[1].scatter(r2.r2_shape_area[s], r2.r2_shape_atlas[s], s=60, c=c, label=f)
    o = r2.sort_values("r2_shape_atlas")
    for _, row in pd.concat([o.head(2), o.tail(3)]).iterrows():
        axs[0].annotate(row.feature, (row.r2_abs_atlas, row.r2_shape_atlas), fontsize=18,
                        xytext=(5, 5), textcoords="offset points")
    axs[0].set_xlabel("R$^2$ absolute")
    axs[0].set_ylabel("R$^2$ mean removed")
    axs[0].set_title(f"Atlas, all {len(r2)} features")
    axs[0].legend(fontsize=18, loc="upper left")
    lim = [min(-0.2, r2.r2_shape_area.min()), max(0.8, r2.r2_shape_atlas.max())]
    axs[1].plot(lim, lim, "k--", lw=1)
    axs[1].set_xlabel("area-mean baseline R$^2$ (shape)")
    axs[1].set_ylabel("atlas R$^2$ (shape)")
    axs[1].set_title("Atlas vs area-mean baseline")
    for ax in axs:
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
    fig.tight_layout()
    return _save(fig, path)


def _plane_points(kind, value_mm, atlas, step=25.0):
    """Points (CCF um) of a coronal (AP fixed) or sagittal (ML fixed) plane over the grid box."""
    ax = atlas.grid.axes_um()
    dv = np.arange(ax[1][0], ax[1][-1] + 1, step)
    if kind == "coronal":
        ml = np.arange(ax[2][0], R.CCF_MIDPLANE_ML_UM + 1, step)
        DV, ML = np.meshgrid(dv, ml, indexing="ij")
        P = np.stack([np.full(DV.shape, B_AP - value_mm * 1000), DV, ML], -1)
        hx = (B_ML - ml) / 1000.0
    else:
        ap = np.arange(ax[0][0], ax[0][-1] + 1, step)
        DV, AP = np.meshgrid(dv, ap, indexing="ij")
        P = np.stack([AP, DV, np.full(DV.shape, B_ML - value_mm * 1000)], -1)
        hx = (B_AP - ap) / 1000.0
    hy = (dv - B_DV) / 1000.0
    return P, hx, hy


def _outline(areavol, P):
    """Boolean image of Allen parent-area boundaries on the plane points."""
    c = areavol.lookup(P)
    b = np.zeros(c.shape, bool)
    b[1:, :] |= c[1:, :] != c[:-1, :]
    b[:, 1:] |= c[:, 1:] != c[:, :-1]
    return b, c


def fig_slices(atlas, areavol, ref, feature, path, slab_um=150.0, planes=SLICE_PLANES["frontal_v1"]):
    """Mean (top) and n_eff (bottom) on three planes (default AP +1.5 and AP +2.0, coronal, and ML 0.5 mm,
    sagittal), raw reference channels within +-slab_um of the plane drawn on the same colour scale."""
    whole = atlas.grid.shape[1] > 80                       # whole brain: show every depth, smaller points
    ch = ref.channels
    vals = ref.features[feature]
    ax_ = atlas.grid.axes_um()
    inroi = ((ch.ap_ccf_um.between(ax_[0][0], ax_[0][-1])) & (ch.ml_ccf_um >= ax_[2][0]))
    lo, hi = np.nanpercentile(vals[inroi], [2, 98])
    fi = atlas.feature_index([feature])
    fig, axs = plt.subplots(2, 3, figsize=FIGSIZE)
    for j, (kind, v) in enumerate(planes):
        P, hx, hy = _plane_points(kind, v, atlas)
        m, s, _ = atlas.predict(P, fi)
        # n_eff by trilinear interpolation of the stored n_eff
        idx, w, _ = atlas.grid.trilinear(P.reshape(-1, 3))
        ne = np.einsum("pk,pk->p", np.asarray(atlas.n_eff[fi[0]], np.float32)[idx], w).reshape(P.shape[:2])
        bd, codes = _outline(areavol, P)
        ext = [hx[0], hx[-1], hy[-1], hy[0]]
        a = axs[0, j]
        # outside-brain voxels carry the global 'outside' distribution; blank them for readability
        im = a.imshow(np.ma.masked_where(codes == 0, m[0]), extent=ext, aspect="auto", cmap="viridis",
                      vmin=lo, vmax=hi, origin="upper")
        a.imshow(np.ma.masked_where(~bd, bd), extent=ext, aspect="auto", cmap="gray_r", vmin=0, vmax=1,
                 origin="upper", alpha=0.8, interpolation="nearest")
        if kind == "coronal":
            near = ((ch.ap_ccf_um - (B_AP - v * 1000)).abs() <= slab_um) & (ch.ml_ccf_um >= ax_[2][0])
            px, py = (B_ML - ch.ml_ccf_um[near]) / 1000, (ch.dv_ccf_um[near] - B_DV) / 1000
            a.set_xlabel("ML (mm)")
            a.set_title(f"AP {v:+} mm")
        else:
            near = (((ch.ml_ccf_um - (B_ML - v * 1000)).abs() <= slab_um)
                    & ch.ap_ccf_um.between(ax_[0][0], ax_[0][-1]))
            px, py = (B_AP - ch.ap_ccf_um[near]) / 1000, (ch.dv_ccf_um[near] - B_DV) / 1000
            a.set_xlabel("AP (mm)")
            a.set_title(f"ML {v} mm")
        a.scatter(px, py, c=vals[near], cmap="viridis", vmin=lo, vmax=hi, s=4 if whole else 14, edgecolors="k",
                  linewidths=0.1 if whole else 0.3)
        a.set_xlim(ext[0], ext[1])
        if kind != "coronal":
            a.invert_xaxis()
        a.set_ylim(hy[-1] if whole else min(hy[-1], 6.5), max(hy[0], -0.5))
        if j == 0:
            a.set_ylabel("DV below bregma (mm)")
        fig.colorbar(im, ax=a, fraction=0.05, pad=0.02)
        b = axs[1, j]
        im2 = b.imshow(ne, extent=ext, aspect="auto", cmap="magma", vmin=0, vmax=max(3, np.nanmax(ne)),
                       origin="upper")
        b.imshow(np.ma.masked_where(~bd, bd), extent=ext, aspect="auto", cmap="gray", vmin=0, vmax=1,
                 origin="upper", alpha=0.6, interpolation="nearest")
        b.set_ylim(hy[-1] if whole else min(hy[-1], 6.5), max(hy[0], -0.5))
        if kind != "coronal":
            b.invert_xaxis()
        b.set_xlabel("ML (mm)" if kind == "coronal" else "AP (mm)")
        if j == 0:
            b.set_ylabel("DV below bregma (mm)")
        cb = fig.colorbar(im2, ax=b, fraction=0.05, pad=0.02)
        if j == 2:
            cb.set_label("n_eff (insertions)")
    fig.suptitle(f"{feature}: atlas mean with raw channels within {slab_um:.0f} um (top), n_eff (bottom)")
    fig.tight_layout()
    return _save(fig, path)


def make_atlas_figures(atlas, areavol, ref, out, features=None, planes=SLICE_PLANES["frontal_v1"]):
    """All atlas figures; returns the list of paths."""
    fd = os.path.join(out, "figures")
    r2 = pd.read_csv(os.path.join(out, "loio_r2.csv"))
    paths = [fig_loio_r2_portable(r2, os.path.join(fd, "loio_r2_portable.png")),
             fig_loio_r2_all(r2, os.path.join(fd, "loio_r2_all_features.png"))]
    if features is None:
        from .likelihood import PORTABLE_FEATURES
        p = r2[r2.feature.isin(PORTABLE_FEATURES)].sort_values("r2_shape_atlas", ascending=False)
        features = list(p.feature.head(4))
    for f in features:
        paths.append(fig_slices(atlas, areavol, ref, f, os.path.join(fd, f"slices_{f}.png"), planes=planes))
    print("\n".join(paths))
    return paths


# =============================================================================================
# Accuracy test
# =============================================================================================
NUIS_COL = {"none": "C0", "offset": "C1", "offset_gain": "C2"}
FS_ORDER = ["all", "portable", "lfp", "ap"]


def fig_errors(rows: pd.DataFrame, path, title):
    """Median |error| (bar) and 90th percentile (whisker) per quantity, plan vs variants."""
    qs = [("centroid_ap_err_um", "AP of centroid (um)"), ("centroid_ml_err_um", "ML of centroid (um)"),
          ("along_err_um", "depth along track (um)"), ("err_pitch_deg", "pitch (deg)"),
          ("err_roll_deg", "roll (deg)"), ("chan3d_err_um", "per-channel 3-D (um)")]
    fig, axs = plt.subplots(2, 3, figsize=FIGSIZE)
    for a, (col, lab) in zip(axs.ravel(), qs):
        pl = rows[rows.variant == "plan"][col].abs()
        a.bar(0, pl.median(), color="0.6", width=0.8)
        a.plot([0, 0], [pl.median(), pl.quantile(0.9)], "k-", lw=1.5)
        for gi, fs in enumerate(FS_ORDER):
            for k, nu in enumerate(("none", "offset", "offset_gain")):
                e = rows[rows.variant == f"{nu}|{fs}"][col].abs()
                if not len(e):
                    continue
                x = 1 + gi + (k - 1) * 0.27
                a.bar(x, e.median(), width=0.27, color=NUIS_COL[nu])
                a.plot([x, x], [e.median(), e.quantile(0.9)], "k-", lw=1.5)
        a.set_xticks(range(5))
        a.set_xticklabels(["plan", "all", "port", "lfp", "ap"])
        a.set_title(lab)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="0.6", label="plan (prior mean)")] +
               [Patch(color=c, label=f"nuisance: {n}") for n, c in NUIS_COL.items()],
               loc="lower center", ncol=4, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, path)


USE_VARIANTS = [("plan", "plan", "0.6"), ("none|all", "same probe: none, all", "C0"),
                ("offset_gain|portable", "offset+gain, portable", "C2")]


def fig_usecase(use: pd.DataFrame, path, title):
    """Precision of the K most probable target channels and ROC AUC, plan vs two variants."""
    targets = list(dict.fromkeys(use.target))
    short = {"OLF(DP+TT+AON)": "OLF"}
    fig, axs = plt.subplots(1, 2, figsize=FIGSIZE)
    for a, col, lab in ((axs[0], "precision_at_k", "precision of top-K channels"),
                        (axs[1], "auc", "ROC AUC of P(target)")):
        for k, (v, name, c) in enumerate(USE_VARIANTS):
            vals, ns = [], []
            for t in targets:
                s = use[(use.variant == v) & (use.target == t)]
                vals.append(s[col].mean())
                ns.append(s.pid.nunique())
            a.bar(np.arange(len(targets)) + (k - 1) * 0.27, vals, width=0.27, color=c, label=name)
        a.set_xticks(range(len(targets)))
        a.set_xticklabels([f"{short.get(t, t)}\nn={n}" for t, n in zip(targets, ns)])
        a.set_ylim(0.4 if col == "auc" else 0, 1)
        a.set_title(lab)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, path)


def fig_calibration(calib: pd.DataFrame, rel_keys, rel_vals, rows: pd.DataFrame, path):
    """Coverage vs temperature (calibration half), reliability curve, posterior/prior SD ratio."""
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE)
    vs = (("none|all", "C0", "none, all"), ("offset|portable", "C1", "offset, portable"),
          ("offset_gain|portable", "C2", "offset+gain, portable"))
    for v, c, _ in vs:
        s = calib[calib.variant == v].sort_values("temperature")
        axs[0].semilogx(s.temperature, s.cov68, "-o", color=c)
        axs[0].semilogx(s.temperature, s.cov95, "--s", color=c)
        if "is_T_star" in s:   # chosen temperature T* (open black ring)
            st = s[s.is_T_star.astype(bool)]
            axs[0].plot(st.temperature, st.cov68, "o", ms=16, mfc="none", mec="k", mew=2)
    axs[0].axhline(0.68, color="k", lw=0.8)
    axs[0].axhline(0.95, color="k", lw=0.8)
    axs[0].set_xlabel("temperature T")
    axs[0].set_ylabel("68 % solid, 95 % dashed")
    axs[0].set_title("Coverage, ring = T*")
    for k, c in (("plan", "0.5"), ("none|all", "C0"), ("offset_gain|portable", "C2")):
        if k not in list(rel_keys):
            continue
        r = rel_vals[list(rel_keys).index(k)]
        ok = r[0] > 0
        axs[1].plot(r[1][ok] / r[0][ok], r[2][ok] / r[0][ok], "-o", color=c)
    axs[1].plot([0, 1], [0, 1], "k--", lw=1)
    axs[1].set_xlabel("predicted P(area)")
    axs[1].set_ylabel("observed frequency")
    axs[1].set_title("Area reliability")
    params = ["ap_um", "ml_um", "pitch_deg", "roll_deg", "tip_depth_um", "depth_scale"]
    lab = ["AP", "ML", "pitch", "roll", "tip", "scale"]
    for k, (v, c) in enumerate((("none|all", "C0"), ("offset_gain|portable", "C2"))):
        s = rows[rows.variant == v]
        axs[2].bar(np.arange(6) + (k - 0.5) * 0.4, [s[f"sdratio_{p}"].median() for p in params], width=0.4,
                   color=c)
    axs[2].axhline(1, color="k", lw=1)
    axs[2].set_xticks(range(6))
    axs[2].set_xticklabels(lab, rotation=60)
    axs[2].set_title("posterior SD / prior SD")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color="0.5", marker="o", label="plan")] +
               [Line2D([], [], color=c, marker="o", label=n) for _, c, n in vs],
               loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(fig, path)


def _runs(labels, axial):
    """Contiguous runs of equal labels along the probe (sorted by axial position)."""
    o = np.argsort(axial)
    lab, ax_ = np.asarray(labels)[o], np.asarray(axial)[o]
    out, s = [], 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[s]:
            out.append((lab[s], ax_[s], ax_[i - 1]))
            s = i
    return out


def fig_example(ex: dict, pid: str, key: str, path, features=None):
    """Observed bins of 4 features with the nuisance-corrected atlas prediction at plan, MAP and
    truth, plus the true / plan / posterior most-probable area along the probe (text labels)."""
    feats = list(ex["features"])
    features = features or [f for f in ("rms_ap_db", "spike_rate_log10", "psd_delta_rel", "rms_lf_db")
                            if f in feats][:4]
    if len(features) < 4:
        features = (features + [f for f in feats if f not in features])[:4]
    fig, axs = plt.subplots(1, 5, figsize=FIGSIZE, sharey=True, gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.5]))
    d = ex["depth_um"]
    for a, f in zip(axs[:4], features):
        j = feats.index(f)
        a.plot(ex["y"][:, j], d, "ko", ms=5, label="observed bins (raw)")
        for lab, c, ls in (("plan", "0.5", "--"), ("map", "C0", "-"), ("truth", "C2", "-")):
            a.plot(ex[f"pred_{lab}"][:, j], d, ls, color=c, lw=2.5,
                   label=f"atlas at {lab.upper() if lab == 'map' else lab}")
        a.set_title(SHORT.get(f, f))
        a.tick_params(axis="x", labelrotation=45)
    axs[0].set_ylabel("distance from tip (um)")
    h, lb = axs[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=4, frameon=False)
    a = axs[4]
    ax_um = np.asarray(ex["axial_um"])
    strips = [("true", np.asarray(ex["true_area"]).astype(str))]
    if "area_names" in ex:
        names = np.array(ex["area_names"])
        strips += [("plan", names[np.argmax(ex["p_plan"], 1)]), ("post.", names[np.argmax(ex["p_post"], 1)])]
    cats = list(dict.fromkeys(np.concatenate([s for _, s in strips])))
    cmap = plt.get_cmap("tab20")
    col = {c: cmap(i % 20) for i, c in enumerate(cats)}
    for xi, (_, lab_arr) in enumerate(strips):
        for name, lo, hi in _runs(lab_arr, ax_um):
            a.add_patch(plt.Rectangle((xi - 0.45, lo - 10), 0.9, hi - lo + 20, color=col[name], lw=0))
            if hi - lo >= 250:
                a.text(xi, 0.5 * (lo + hi), name, ha="center", va="center", rotation=90, fontsize=18)
    a.set_xticks(range(len(strips)))
    a.set_xticklabels([s for s, _ in strips])
    a.set_xlim(-0.5, len(strips) - 0.5)
    a.set_title("area")
    fig.suptitle(f"Insertion {pid[:8]}, {key}: raw bins vs atlas prediction")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, path)


def make_validation_figures(out, area_names):
    """All figures of the accuracy test from the tables in ``out``.

    area_names : names of the area codes (``AreaVolume.names``), for the labels of the example figures.
    """
    fd = os.path.join(out, "figures")
    rows = pd.read_csv(os.path.join(out, "pass2_rows.csv"))
    use = pd.read_csv(os.path.join(out, "pass2_usecase.csv"))
    calib = pd.read_csv(os.path.join(out, "temperature_calibration.csv"))
    rel = np.load(os.path.join(out, "pass2_reliability.npz"), allow_pickle=False)
    paths = [fig_errors(rows[rows.frontal], os.path.join(fd, "errors_frontal.png"),
                        "Absolute error, frontal-track insertions (bar = median, line = 90th pct)"),
             fig_errors(rows, os.path.join(fd, "errors_all_roi.png"),
                        "Absolute error, all ROI insertions (bar = median, line = 90th pct)"),
             fig_usecase(use[use.frontal], os.path.join(fd, "usecase_frontal.png"),
                         "Choosing the K channels most likely in the target, frontal-track insertions"),
             fig_usecase(use, os.path.join(fd, "usecase_all_roi.png"),
                         "Choosing the K channels most likely in the target, all ROI insertions"),
             fig_calibration(calib, rel["keys"], rel["vals"], rows, os.path.join(fd, "calibration.png"))]
    ex = np.load(os.path.join(out, "pass2_examples.npz"), allow_pickle=False)
    keys = sorted({k.split("__")[0] for k in ex.files})
    fr = rows[rows.frontal & (rows.variant == "plan")].drop_duplicates("pid").sort_values("true_ml_um")
    fr = [p for p in fr.pid if p in keys]
    pick = [fr[int(i)] for i in np.linspace(0, len(fr) - 1, min(6, len(fr)))] if fr else keys[:6]
    for pid in pick:
        key = "offset_gain|portable"
        d = {k.split("__")[2]: ex[k] for k in ex.files if k.startswith(f"{pid}__{key}__")}
        if not d:
            continue
        d["area_names"] = list(area_names)
        paths.append(fig_example(d, pid, key, os.path.join(fd, f"example_{pid[:8]}.png")))
    print("\n".join(paths))
    return paths
