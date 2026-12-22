# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Choose the 384 recorded sites that are most likely in the target area.

Input
    ``p_target``: DataFrame with one row per site, columns ``shank`` (0..3, hardware shank), ``electrode`` (0..1279
    on the shank) and ``p`` (probability in [0, 1]). Sites that are missing or have NaN count as p = 0; their
    number is given in a warning and in ``attrs["n_missing_sites"]`` of the result.

Output
    DataFrame with 384 rows, one per channel: ``channel, shank, electrode, bank, x_um, y_um, p_target, rank,
    counted``. ``counted`` is True for the ``n_channels`` channels with the highest ``p_target`` (rank 1 =
    highest). Settings are stored in ``DataFrame.attrs``.

Layouts
    ``"free"``    Exact maximum of the summed probability under the wiring rule.
    ``"blocks"``  Every shank gets ONE run (possibly empty) of 48-electrode blocks (360 um each), so the map has
                  at most four depth bands without gaps. Exact maximum within these layouts. The 13 "All
                  Shanks" presets of Open Ephys are of this kind, so "blocks" is never worse than the best
                  preset.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import wiring as W

LAYOUTS = ("free", "blocks")
_N_SITES = W.N_SHANKS * W.ELECTRODES_PER_SHANK
_FULL_BLOCKS_PER_SHANK = W.ELECTRODES_PER_SHANK // W.BLOCK_SIZE   # 26 (1248 electrodes)


# ---------------------------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------------------------
def site_probability_vector(p_target: pd.DataFrame, *, warn: bool = True):
    """Return (p, n_missing): p is a length-5120 float array indexed shank*1280 + electrode.

    Missing sites and NaN probabilities become 0 and are counted in ``n_missing``.
    Raises ValueError on duplicated sites, out-of-range indices or p outside [0, 1].
    """
    need = {"shank", "electrode", "p"}
    if not need.issubset(p_target.columns):
        raise ValueError(f"p_target needs columns {sorted(need)}, got {list(p_target.columns)}")
    sh = p_target["shank"].to_numpy()
    el = p_target["electrode"].to_numpy()
    if np.any(pd.isna(sh)) or np.any(pd.isna(el)):
        raise ValueError("p_target has NaN shank/electrode")
    sh = sh.astype(int)
    el = el.astype(int)
    if np.any((sh < 0) | (sh >= W.N_SHANKS) | (el < 0) | (el >= W.ELECTRODES_PER_SHANK)):
        raise ValueError("p_target has sites outside shank 0..3 / electrode 0..1279")
    idx = sh * W.ELECTRODES_PER_SHANK + el
    if len(np.unique(idx)) != len(idx):
        raise ValueError("p_target lists a site more than once")
    pv = p_target["p"].to_numpy(dtype=float)
    finite = pv[np.isfinite(pv)]
    if finite.size and (finite.min() < -1e-9 or finite.max() > 1 + 1e-9):
        raise ValueError("p must lie in [0, 1]")
    p = np.full(_N_SITES, np.nan)
    p[idx] = np.clip(pv, 0.0, 1.0)
    n_missing = int(np.isnan(p).sum())
    if n_missing and warn:
        warnings.warn(f"{n_missing} of {_N_SITES} sites have no probability (absent or NaN); "
                      "treated as p = 0", stacklevel=3)
    return np.nan_to_num(p, nan=0.0), n_missing


def _smoothed_row_score(p: np.ndarray, smooth_um: float) -> np.ndarray:
    """Per-site neighbourhood score: mean p over rows within +-smooth_um on the same shank."""
    half = int(round(smooth_um / W.Y_PITCH_UM))
    rows_per_shank = W.ELECTRODES_PER_SHANK // W.COLS_PER_SHANK
    out = np.empty_like(p)
    kernel = np.ones(2 * half + 1)
    for s in range(W.N_SHANKS):
        ps = p[s * W.ELECTRODES_PER_SHANK:(s + 1) * W.ELECTRODES_PER_SHANK]
        row_mean = ps.reshape(rows_per_shank, W.COLS_PER_SHANK).mean(axis=1)
        num = np.convolve(row_mean, kernel, mode="same")
        den = np.convolve(np.ones(rows_per_shank), kernel, mode="same")
        out[s * W.ELECTRODES_PER_SHANK:(s + 1) * W.ELECTRODES_PER_SHANK] = \
            np.repeat(num / den, W.COLS_PER_SHANK)
    return out


def _target_centroid_um(p: np.ndarray, y_um: np.ndarray) -> np.ndarray:
    """p-weighted mean depth (y_um) per shank; falls back to the probe-wide centroid, then 0."""
    cent = np.zeros(W.N_SHANKS)
    tot = p.sum()
    glob = float((p * y_um).sum() / tot) if tot > 0 else 0.0
    for s in range(W.N_SHANKS):
        sl = slice(s * W.ELECTRODES_PER_SHANK, (s + 1) * W.ELECTRODES_PER_SHANK)
        m = p[sl].sum()
        cent[s] = float((p[sl] * y_um[sl]).sum() / m) if m > 0 else glob
    return cent


# ---------------------------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------------------------
def select_channel_map(p_target: pd.DataFrame, n_channels: int = W.N_CHANNELS,
                       layout: str = "free", *, part_number: str = W.DEFAULT_PART_NUMBER,
                       smooth_um: float = 150.0, tie_tol: float = 1e-9) -> pd.DataFrame:
    """Choose one site per acquisition channel to maximise the summed P(target).

    Parameters
    ----------
    p_target : DataFrame (shank, electrode, p), one row per site; see module docstring.
    n_channels : int, 1..384
        How many of the 384 recorded channels are "counted" as covering the target. The probe always records
        384 channels; the remaining 384 - n_channels channels are still assigned a site and flagged ``counted=False``.
    layout : "free" or "blocks" (module docstring).
    part_number : probe part number (wiring.SUPPORTED_PART_NUMBERS).
    smooth_um : half-width in um of the depth window used for the neighbourhood tie-break.
    tie_tol : two candidate values closer than this count as tied.

    Optimality of ``layout="free"``
    -------------------------------
    The wiring rule gives every site exactly one channel, so the 384 candidate sets
    C_0..C_383 partition the 5120 sites, and a valid map is exactly one site per set. The
    objective sum_c p(site_c) is separable over channels with no coupling constraint, so
    choosing the argmax of p inside every C_c maximises the total, and no valid map can do
    better (any other map is site-wise <= in every channel). The same argument shows that
    the vector of chosen values dominates every other valid map element-wise, hence the sum
    of its n largest values is also maximal for EVERY n_channels <= 384 at once.

    Tie-breaking (only among candidates within ``tie_tol`` of the channel's best p, so the
    optimum is unaffected): (1) higher neighbourhood score = mean p over rows within
    +-smooth_um on the same shank (prefers sites inside, not at the fringe of, high-p
    regions -> contiguous bands); (2) smaller distance from the shank's own p-weighted target
    depth (keeps each shank's sites in one band around the target and puts the "filler"
    channels whose candidates are all p = 0 next to the target rather than anywhere);
    (3) deeper site (smaller electrode index), then lower shank index: a fixed, deterministic last
    resort.

    ``layout="blocks"`` is exact within its family (dynamic programming over shanks with an
    8-bit mask of used channel blocks); ties are broken by the smaller summed distance of the
    runs' centres from the shank target depths, then by the first-found (deeper) run.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    n_channels = int(n_channels)
    if not 1 <= n_channels <= W.N_CHANNELS:
        raise ValueError(f"n_channels must be in 1..{W.N_CHANNELS} (the probe records "
                         f"{W.N_CHANNELS} channels at a time); got {n_channels}")
    pn = W.check_part_number(part_number)
    p, n_missing = site_probability_vector(p_target)
    sites = W.site_table(pn)
    y_um = sites["y_um"].to_numpy()
    usable = ~sites["is_reference"].to_numpy()
    score = _smoothed_row_score(p, smooth_um)
    cent = _target_centroid_um(p, y_um)
    dist = np.abs(y_um - cent[sites["shank"].to_numpy()])

    if layout == "free":
        chosen = _select_free(p, score, dist, sites, usable, tie_tol)
    else:
        chosen = _select_blocks(p, dist, sites, tie_tol)

    out = sites.iloc[chosen][["channel", "shank", "electrode", "bank", "x_um", "y_um"]].copy()
    out["p_target"] = p[chosen]
    out["_score"] = score[chosen]
    out["_dist"] = dist[chosen]
    out = out.sort_values("channel").reset_index(drop=True)
    order = np.lexsort((out["channel"].to_numpy(), out["_dist"].to_numpy(),
                        -out["_score"].to_numpy(), -np.round(out["p_target"].to_numpy(), 9)))
    rank = np.empty(len(out), dtype=int)
    rank[order] = np.arange(1, len(out) + 1)
    out["rank"] = rank
    out["counted"] = out["rank"] <= n_channels
    out = out.drop(columns=["_score", "_dist"])
    W.validate_map(out, pn)
    out.attrs.update(dict(layout=layout, n_channels=n_channels, part_number=pn,
                          n_missing_sites=n_missing, smooth_um=smooth_um, tie_tol=tie_tol))
    return out


def _select_free(p, score, dist, sites, usable, tie_tol):
    """Per-channel argmax with the documented tie-break; returns 384 site indices."""
    ch_of_site = sites["channel"].to_numpy()
    electrode = sites["electrode"].to_numpy()
    shank = sites["shank"].to_numpy()
    chosen = np.empty(W.N_CHANNELS, dtype=int)
    for c in range(W.N_CHANNELS):
        cand = np.flatnonzero((ch_of_site == c) & usable)
        best = p[cand].max()
        tied = cand[p[cand] >= best - tie_tol]
        # lexsort: last key is primary
        k = np.lexsort((shank[tied], electrode[tied], dist[tied], -score[tied]))
        chosen[c] = tied[k[0]]
    return chosen


def _block_runs():
    """Enumerate, per shank, every single contiguous run of aligned 48-electrode blocks.

    Yields (shank, start_block, length, channel_block_mask, site_indices). Only the 26 full
    blocks (electrodes 0..1247) are used: the 27th block is partial (1248..1279, 32 sites)
    and would leave 16 channels without a site.
    """
    inv = np.argsort(W.BLOCK_MAP, axis=1)          # electrode block -> channel block
    runs = []
    for s in range(W.N_SHANKS):
        for g0 in range(_FULL_BLOCKS_PER_SHANK):
            for k in range(1, W.BLOCKS_PER_BANK + 1):
                if g0 + k > _FULL_BLOCKS_PER_SHANK:
                    break
                mask = 0
                idx = []
                for g in range(g0, g0 + k):
                    mask |= 1 << int(inv[s, g % W.BLOCKS_PER_BANK])
                    e0 = g * W.BLOCK_SIZE
                    idx.extend(range(s * W.ELECTRODES_PER_SHANK + e0,
                                     s * W.ELECTRODES_PER_SHANK + e0 + W.BLOCK_SIZE))
                runs.append((s, g0, k, mask, np.array(idx)))
    return runs


def _select_blocks(p, dist, sites, tie_tol):
    """Exact optimum over 'one contiguous block run per shank' layouts (DP over shanks)."""
    full = (1 << W.BLOCKS_PER_BANK) - 1
    runs = _block_runs()
    dec = int(round(-np.log10(tie_tol))) if tie_tol > 0 else 12
    # dp[mask] = (value, -distance, list_of_runs); start with the empty assignment
    dp = {0: (0.0, 0.0, [])}
    for s in range(W.N_SHANKS):
        # (channel-block mask, summed p, summed distance from the shank target depth, run)
        options = [(0, 0.0, 0.0, None)] + [
            (r[3], float(p[r[4]].sum()), float(dist[r[4]].sum()), r)
            for r in runs if r[0] == s]
        new = {}
        for mask, (val, ndist, chosen) in dp.items():
            for m, v, d, r in options:
                if mask & m:
                    continue
                key = mask | m
                cand = (val + v, ndist - d, chosen + ([r] if r is not None else []))
                old = new.get(key)
                if old is None or (round(cand[0], dec), cand[1]) > (round(old[0], dec), old[1]):
                    new[key] = cand
        dp = new
    if full not in dp:
        raise RuntimeError("no valid block layout found (should not happen)")
    chosen_runs = dp[full][2]
    site_idx = np.concatenate([r[4] for r in chosen_runs])
    ch = sites["channel"].to_numpy()[site_idx]
    if len(site_idx) != W.N_CHANNELS or len(set(ch.tolist())) != W.N_CHANNELS:
        raise RuntimeError("block layout does not cover every channel once")
    order = np.argsort(ch)
    return site_idx[order]


# ---------------------------------------------------------------------------------------------
# Reference quantities
# ---------------------------------------------------------------------------------------------
def unconstrained_top_n(p_target: pd.DataFrame, n: int,
                        part_number: str = W.DEFAULT_PART_NUMBER) -> float:
    """Sum of the n largest site probabilities ignoring the wiring rule (an upper bound)."""
    p, _ = site_probability_vector(p_target, warn=False)
    usable = ~W.site_table(part_number)["is_reference"].to_numpy()
    return float(np.sort(p[usable])[::-1][:int(n)].sum())


def preset_map(start_electrode: int, p_target: pd.DataFrame | None = None,
               n_channels: int = W.N_CHANNELS) -> pd.DataFrame:
    """One of the 13 Open Ephys "All Shanks" presets as a map, optionally with p and ranks."""
    m = W.all_shanks_preset(start_electrode)
    x, y = W.site_xy_um(m["shank"], m["electrode"])
    m["x_um"], m["y_um"] = x, y
    if p_target is not None:
        p, _ = site_probability_vector(p_target, warn=False)
        m["p_target"] = p[m["shank"] * W.ELECTRODES_PER_SHANK + m["electrode"]]
        order = np.lexsort((m["channel"].to_numpy(), -np.round(m["p_target"].to_numpy(), 9)))
        rank = np.empty(len(m), dtype=int)
        rank[order] = np.arange(1, len(m) + 1)
        m["rank"] = rank
        m["counted"] = m["rank"] <= int(n_channels)
    return m
