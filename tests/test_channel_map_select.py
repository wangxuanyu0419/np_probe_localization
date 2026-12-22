# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""``probe_loc.channel_map.select``: valid maps, optimality against brute force, ``n_channels`` and missing values.
The probabilities are synthetic.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from probe_loc.channel_map import select as S
from probe_loc.channel_map import wiring as W


def _synthetic_p(seed: int, kind: str = "random") -> pd.DataFrame:
    """SYNTHETIC per-site probability table (5120 rows) for tests."""
    rng = np.random.default_rng(seed)
    st = W.site_table()[["shank", "electrode", "y_um"]].copy()
    if kind == "random":
        p = rng.random(len(st))
    elif kind == "band":   # smooth band of high p at a shank-specific depth
        centre = rng.uniform(1000, 8000, size=4)[st["shank"]]
        p = np.exp(-0.5 * ((st["y_um"] - centre) / rng.uniform(200, 800)) ** 2)
    elif kind == "plateau":  # flat p = 1 over 1.5 mm on every shank, 0 elsewhere
        p = ((st["y_um"] >= 1500) & (st["y_um"] < 3000)).astype(float)
    else:
        raise ValueError(kind)
    st["p"] = np.round(p, 6)
    return st[["shank", "electrode", "p"]]


@pytest.mark.parametrize("seed,kind", [(0, "random"), (1, "band"), (2, "band"), (3, "plateau")])
@pytest.mark.parametrize("layout", ["free", "blocks"])
def test_maps_are_valid(seed, kind, layout):
    p = _synthetic_p(seed, kind)
    m = S.select_channel_map(p, layout=layout)
    W.validate_map(m)                          # each channel once, sites exist, wired correctly
    assert len(m) == 384 and sorted(m["channel"]) == list(range(384))
    assert len(set(zip(m["shank"], m["electrode"]))) == 384
    pairs = list(zip(m["shank"], m["electrode"]))
    # no two chosen sites are mutually exclusive (pairwise check on a sample + channel check)
    assert len(set(W.channel_of_electrode(m["shank"], m["electrode"]).tolist())) == 384
    for a, b in itertools.islice(itertools.combinations(pairs, 2), 2000):
        assert not W.exclusive(a, b)


def test_free_is_optimal_against_brute_force_small_cases():
    """SYNTHETIC: nonzero p only on the candidates of 4 random channels -> enumerate all maps."""
    rng = np.random.default_rng(7)
    st = W.site_table()
    for _ in range(5):
        chans = rng.choice(384, size=4, replace=False)
        p = np.zeros(5120)
        mask = st["channel"].isin(chans).to_numpy()
        p[mask] = rng.random(mask.sum())
        df = st[["shank", "electrode"]].assign(p=p)
        m = S.select_channel_map(df)
        cand = [np.flatnonzero(st["channel"].to_numpy() == c) for c in chans]
        best_total = max(sum(p[i] for i in combo) for combo in itertools.product(*cand))
        assert m["p_target"].sum() == pytest.approx(best_total, abs=1e-12)
        # top-n optimality, n = 2: best achievable sum of the 2 largest chosen values
        best_top2 = max(sum(sorted((p[i] for i in combo), reverse=True)[:2])
                        for combo in itertools.product(*cand))
        m2 = S.select_channel_map(df, n_channels=2)
        assert m2.loc[m2["counted"], "p_target"].sum() == pytest.approx(best_top2, abs=1e-12)


def test_free_beats_every_preset_and_blocks_and_never_exceeds_upper_bound():
    for seed, kind in [(10, "random"), (11, "band"), (12, "band")]:
        p = _synthetic_p(seed, kind)
        free = S.select_channel_map(p)["p_target"].sum()
        blocks = S.select_channel_map(p, layout="blocks")["p_target"].sum()
        presets = max(S.preset_map(s, p)["p_target"].sum() for s in W.PRESET_STARTS)
        ub = S.unconstrained_top_n(p, 384)
        assert free >= blocks - 1e-9
        assert blocks >= presets - 1e-9
        assert free <= ub + 1e-9


def _brute_force_blocks(p: np.ndarray) -> float:
    """Exhaustive search over all 'one contiguous run per shank' layouts (147375 of them)."""
    runs = S._block_runs()
    opts = [[(0, 0.0)] + [(r[3], float(p[r[4]].sum())) for r in runs if r[0] == s]
            for s in range(4)]
    best = -1.0

    def rec(s, mask, val):
        nonlocal best
        if s == 4:
            if mask == 255:
                best = max(best, val)
            return
        for m, v in opts[s]:
            if not mask & m:
                rec(s + 1, mask | m, val + v)
    rec(0, 0, 0.0)
    return best


@pytest.mark.parametrize("seed,kind", [(20, "random"), (21, "band")])
def test_blocks_is_optimal_within_its_family(seed, kind):
    """SYNTHETIC: the DP result equals exhaustive enumeration of all block layouts."""
    df = _synthetic_p(seed, kind)
    p, _ = S.site_probability_vector(df)
    m = S.select_channel_map(df, layout="blocks")
    assert m["p_target"].sum() == pytest.approx(_brute_force_blocks(p), abs=1e-9)
    # every shank's selection is a single contiguous run of whole 48-electrode blocks
    for _, g in m.groupby("shank"):
        e = np.sort(g["electrode"].to_numpy())
        assert len(e) % 48 == 0 and e[0] % 48 == 0
        assert np.array_equal(e, np.arange(e[0], e[0] + len(e)))


def test_n_channels_handling():
    p = _synthetic_p(30, "band")
    m384 = S.select_channel_map(p)
    m364 = S.select_channel_map(p, n_channels=364)
    # the same sites are chosen (the per-channel optimum does not depend on n)
    assert m384[["channel", "shank", "electrode"]].equals(m364[["channel", "shank", "electrode"]])
    assert m364["counted"].sum() == 364 and m384["counted"].all()
    top364 = np.sort(m364["p_target"].to_numpy())[::-1][:364].sum()
    assert m364.loc[m364["counted"], "p_target"].sum() == pytest.approx(top364)
    assert m364.attrs["n_channels"] == 364
    for bad in (0, 385, -1):
        with pytest.raises(ValueError):
            S.select_channel_map(p, n_channels=bad)


def test_nan_and_missing_sites_are_zero_with_warning():
    p = _synthetic_p(40, "band")
    p.loc[p.index[:10], "p"] = np.nan          # 10 NaN
    p = p.iloc[:-5]                             # 5 sites absent
    with pytest.warns(UserWarning, match="15 of 5120 sites"):
        m = S.select_channel_map(p)
    assert m.attrs["n_missing_sites"] == 15
    W.validate_map(m)
    vec, n = S.site_probability_vector(p, warn=False)
    assert n == 15 and np.all(vec[:10] == 0) and np.all(vec[-5:] == 0)


def test_bad_inputs_raise():
    p = _synthetic_p(50, "random")
    with pytest.raises(ValueError):
        S.select_channel_map(pd.concat([p, p.iloc[:1]]))          # duplicate site
    q = p.copy()
    q.loc[0, "p"] = 1.5
    with pytest.raises(ValueError):
        S.select_channel_map(q)
    q = p.copy()
    q.loc[0, "electrode"] = 1280
    with pytest.raises(ValueError):
        S.select_channel_map(q)
    with pytest.raises(ValueError):
        S.select_channel_map(p, layout="other")


def test_tie_break_gives_contiguous_bands_on_a_plateau():
    """SYNTHETIC plateau: many exact ties; the map should still be one band per shank."""
    p = _synthetic_p(60, "plateau")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = S.select_channel_map(p)
    assert m["p_target"].sum() == pytest.approx(384.0)
    for s, g in m.groupby("shank"):
        rows = np.unique(g["electrode"].to_numpy() // 2)
        assert 1 + np.sum(np.diff(rows) > 1) <= 2, f"shank {s} fragmented"
    # determinism
    m2 = S.select_channel_map(p)
    assert m.equals(m2)


def test_all_zero_input_gives_valid_map():
    st = W.site_table()[["shank", "electrode"]].assign(p=0.0)
    m = S.select_channel_map(st)
    W.validate_map(m)
    assert m["p_target"].sum() == 0
