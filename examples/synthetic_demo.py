# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Complete run of the localiser on synthetic data: no recording and no download needed.

    python examples/synthetic_demo.py                      # about half a minute
    python examples/synthetic_demo.py --out my_folder --figure my_figure.png

What it does
    1. Invents a brain region with five areas, builds a reference atlas from 64 simulated insertions with the real
       atlas builder, and simulates a depth sweep of a four-shank probe whose true position differs from the plan
       (shallower by 350 um, moved by 150 um in AP and 100 um in ML, tilted by 1 to 1.5 deg and rotated by 3 deg).
    2. Runs the same code as ``probe-loc localize``: posterior of the probe position, area probability of all 5120
       sites, channel map of 384 sites for the area "target".
    3. Compares the result with the known truth, prints the numbers and draws one figure.

Everything here is SYNTHETIC. The areas and feature values are invented, and the simulation follows the assumptions
of the model. The demo shows that the software works and what it writes. It is not evidence of accuracy in a brain.
The likelihood temperature is the default of the package, which was calibrated for another atlas.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from probe_loc.ephys_atlas import pipeline
from probe_loc.ephys_atlas import synthetic as S

COLOUR = dict(truth="black", plan="#d55e00", estimate="#0072b2", target="#f0c36d")
FAST_SAMPLES = dict(n_per_stage=(1500, 1000, 1000), n_area_draws=300)


def run_demo(out: str, fast: bool = False):
    """Write the synthetic inputs, localise, and compare with the truth.

    ``fast`` uses fewer Monte Carlo samples (for the tests). Returns (result dict, dict of numbers).
    """
    inputs = S.write_demo_inputs(os.path.join(out, "inputs"))
    s = pipeline.PipelineSettings(animal=S.DEMO_ANIMAL, sweep=S.DEMO_SWEEP, targets=(S.DEMO_TARGET,), **inputs,
                                  **(FAST_SAMPLES if fast else {}))
    res, _ = pipeline.run(s, os.path.join(out, "localization"), figures=False, overwrite=True)

    plan, theta = S.demo_plan_and_truth()
    areavol, sites = res["areavol"], res["sites"]
    code = areavol.names.index(S.DEMO_TARGET)
    in_target = areavol.lookup(S.demo_site_positions(theta, areavol, sites)) == code

    def true_share(maps, layout="free"):
        """Share of the chosen sites that truly lie in the target."""
        m = maps[layout]["map"]
        m = m[m["counted"]]
        return float(in_target[m["shank"].to_numpy(int) * 1280 + m["electrode"].to_numpy(int)].mean())

    # the same map selection without the recording: only the plan and its uncertainty
    prior = pipeline.localize_recording(pipeline.dataclasses.replace(s, prior_only=True))
    height = res["summary"]["tip_depth_um"]
    names = pipeline.L.PARAM_NAMES
    numbers = dict(
        surface_height_true_um=float(theta[names.index("tip_depth_um")]),
        surface_height_plan_um=float(plan["tip_depth_um"]),
        surface_height_estimate_um=float(height["mean"]), surface_height_estimate_sd_um=float(height["sd"]),
        n_sites_in_target=int(in_target.sum()), share_free=true_share(res["maps"]),
        share_blocks=true_share(res["maps"], "blocks"), share_plan_only=true_share(prior["maps"]))
    res["theta_true"], res["in_target"] = theta, in_target
    return res, numbers


def report(res: dict, n: dict) -> str:
    """The printed summary."""
    plan, theta, summ = res["plan"], res["theta_true"], res["summary"]
    lines = ["SYNTHETIC demo: invented areas and simulated signals, no evidence of accuracy in a real brain.", "",
             f"{'parameter':<34}{'truth':>9}{'plan':>9}{'estimate':>10}{'SD':>8}"]
    label = dict(tip_depth_um="surface above lowest electrode, um", ap_um="AP of the probe, um",
                 ml_um="ML of the probe, um", pitch_deg="pitch, deg", roll_deg="roll, deg", yaw_deg="yaw, deg")
    for p, text in label.items():
        d = 1 if p.endswith("deg") else 0
        true = theta[pipeline.L.PARAM_NAMES.index(p)]
        lines.append(f"{text:<34}{true:>9.{d}f}{plan[p]:>9.{d}f}{summ[p]['mean']:>10.{d}f}{summ[p]['sd']:>8.{d}f}")
    lines += ["", f"sites that truly lie in the target area: {n['n_sites_in_target']} of 5120",
              "share of the chosen channels that truly lie in the target area:",
              f"  channel map from the recording, layout free     {100 * n['share_free']:5.1f} %",
              f"  channel map from the recording, layout blocks   {100 * n['share_blocks']:5.1f} %",
              f"  channel map from the plan alone, layout free    {100 * n['share_plan_only']:5.1f} %"]
    return "\n".join(lines)


def figure(res: dict, n: dict, path: str) -> str:
    """One figure: coronal section with the probe, depth profile of one shank, chosen sites on the probe."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.spines.top": False,
                         "axes.spines.right": False})
    av, sites = res["areavol"], res["sites"]
    placements = dict(truth=res["theta_true"], plan=res["prior"].mean, estimate=res["mean_theta"])
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 8), width_ratios=[0.85, 0.85, 1.25],
                                  layout="constrained")

    # --- section through the invented region at the true AP
    pos = {k: S.demo_site_positions(t, av, sites) for k, t in placements.items()}
    sec = av.codes[int(round((pos["truth"][:, 0].mean() - av.origin_um[0]) / 10))]
    shade = dict(void="white", tract="#8c8c8c", target=COLOUR["target"], area_A="#ececec", area_B="#d9d9d9",
                 area_C="#ececec")
    rgb = np.array([matplotlib.colors.to_rgb(shade[k]) for k in av.names])[sec]
    ml = (av.origin_um[2] + 10.0 * np.arange(sec.shape[1])) / 1000.0
    a.imshow(rgb, extent=(ml[0], ml[-1], sec.shape[0] / 100.0, 0), aspect="equal", interpolation="nearest")
    for k, name in enumerate(av.names[1:], start=1):
        rows = np.nonzero(sec[:520, -1] == k)[0]
        a.text(ml[-1] + 0.06, rows.mean() / 100.0, name.replace("_", " "), va="center")
    for k in ("plan", "truth", "estimate"):
        for sh in range(4):
            m = sites["shank"].to_numpy() == sh
            p = pos[k][m][[0, -1]] / 1000.0
            a.plot(p[:, 2], p[:, 1], color=COLOUR[k], lw=2.5 if k != "estimate" else 2,
                   ls={"plan": "--", "truth": "-", "estimate": "-"}[k], label=k if sh == 0 else None)
    a.set_xlim(ml[0], ml[-1])
    a.set_ylim(5.2, 0.2)
    a.set_xlabel("medio-lateral position (mm)")
    a.set_ylabel("depth in the section (mm)")
    a.set_title("A. Probe in the\nsynthetic section")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=14, frameon=False)

    # --- one feature on one shank
    obs, shank = res["obs"], 1
    ch = res["channels_atlas"]
    j = obs.features.index("spike_rate_log10")
    m = ch["shank"].to_numpy() == shank
    b.scatter(ch["spike_rate_log10"][m], ch["y_um"][m] / 1000.0, s=6, color="0.72", label="channel")
    m = obs.shank == shank
    y = obs.depth_um[m] / 1000.0
    b.scatter(obs.values[m, j], y, s=26, color="black", zorder=3, label="100 µm median")
    pred = res["loglik_fn"].predict(res["mean_theta"])["pred"][m, j]
    b.plot(pred, y, color=COLOUR["estimate"], lw=2.5, label="atlas at estimate")
    for k in ("plan", "truth", "estimate"):
        h = _surface_height(res, placements[k], shank) / 1000.0
        b.axhline(h, color=COLOUR[k], ls="--" if k == "plan" else "-", lw=2, label=f"brain surface, {k}")
    b.set_ylim(-0.05, 5.8)
    b.set_xlabel("log10 spike rate")
    b.set_ylabel("height above the lowest electrode (mm)")
    b.set_title("B. Signal along shank 1\nand brain surface on this shank")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=14, frameon=False)

    # --- chosen sites on the probe
    chosen = res["maps"]["free"]["map"]
    chosen = chosen[chosen["counted"]]
    p_target = res["p_target"]
    for sh in range(4):
        on = (sites["shank"].to_numpy() == sh) & (sites["column"].to_numpy() == 0)
        y = sites["y_um"].to_numpy()[on] / 1000.0
        c.fill_betweenx(y, sh, sh + 0.22, where=res["in_target"][on], color=COLOUR["target"], lw=0,
                        label="truly in target" if sh == 0 else None)
        c.plot([sh, sh + 0.22, sh + 0.22, sh, sh], [0, 0, 5.8, 5.8, 0], color="0.4", lw=1)
        c.plot(sh + 0.26 + 0.34 * p_target[on], y, color=COLOUR["estimate"], lw=2,
               label="estimated probability (0 to 1)" if sh == 0 else None)
        k = chosen[chosen["shank"] == sh]
        c.scatter(sh + 0.055 + 0.11 * (k["electrode"] % 2), k["y_um"] / 1000.0, s=9, color="black", marker="s",
                  zorder=3, label="chosen sites (384)" if sh == 0 else None)
    c.set_xticks(np.arange(4) + 0.11, [f"shank {k}" for k in range(4)])
    c.set_xlim(-0.12, 3.7)
    c.set_ylim(-0.05, 5.8)
    c.set_ylabel("height above the lowest electrode (mm)")
    c.set_title(f"C. Channel map: {100 * n['share_free']:.0f} % of the chosen\nsites are truly in the target")
    c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=14, frameon=False)
    fig.suptitle("Synthetic demo: invented areas and simulated signals\n"
                 "Brain surface above the lowest electrode, on the shank that touches the brain first: "
                 f"plan {n['surface_height_plan_um']:.0f}, truth {n['surface_height_true_um']:.0f}, "
                 f"estimate {n['surface_height_estimate_um']:.0f} ± {n['surface_height_estimate_sd_um']:.0f} µm",
                 fontsize=15)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _surface_height(res, theta, shank):
    """Height (um) of the brain surface above the lowest electrode of one shank."""
    L = pipeline.L
    _, _, _, surf = L.site_positions(np.atleast_2d(theta), np.arange(4), np.zeros(4), L.ProbeLayout.np2014(),
                                     res["areavol"], return_surface=True)
    return float(surf["surface_height_um"][0, shank])


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Localise a simulated four-shank probe in an invented brain region.")
    ap.add_argument("--out", default=os.path.join("output", "synthetic_demo"),
                    help="output folder (default output/synthetic_demo); earlier demo files are overwritten")
    ap.add_argument("--figure", default=None, help="figure file (default <out>/demo_result.png)")
    ap.add_argument("--fast", action="store_true", help="fewer Monte Carlo samples: a quick check, less precise")
    args = ap.parse_args(argv)
    t0 = time.time()
    res, numbers = run_demo(args.out, args.fast)
    print(report(res, numbers))
    fig = figure(res, numbers, args.figure or os.path.join(args.out, "demo_result.png"))
    print(f"\nfigure     : {fig}\nchannel map: "
          f"{os.path.join(args.out, 'localization', f'channel_map_{S.DEMO_TARGET}_free.imro')}\n"
          f"run time   : {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
