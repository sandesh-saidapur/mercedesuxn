"""Rank problems and compare them with other brands, with uncertainty."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

SHARES = """
SELECT theme, count(*) AS reviews, sum(hit) AS mentions,
       avg(hit) AS share,
       avg(CASE WHEN hit = 1 THEN 5 - rating END) AS stars_lost,
       100 * sum(hit * (5 - rating)) / count(*) AS impact
FROM (UNPIVOT scoped ON {themes} INTO NAME theme VALUE hit)
GROUP BY theme ORDER BY impact DESC, theme
"""


def rank_themes(scoped: pd.DataFrame, themes: list[str], draws: int = 2000, seed: int = 0) -> pd.DataFrame:
    """impact = stars lost to this theme per 100 reviews (share of reviews x average gap to 5 stars)."""
    with duckdb.connect() as con:
        con.register("scoped", scoped[["rating", *themes]])
        table = con.execute(SHARES.format(themes=", ".join(themes))).df().set_index("theme")
    lost = scoped[themes].to_numpy() * (5 - scoped["rating"].to_numpy())[:, None]
    rng = np.random.default_rng(seed)
    n = len(scoped)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    impact = 100 * weights @ lost / n
    rank = (-impact).argsort(axis=1).argsort(axis=1) + 1
    extra = pd.DataFrame(
        {
            "impact_low": np.percentile(impact, 2.5, axis=0),
            "impact_high": np.percentile(impact, 97.5, axis=0),
            "rank_low": np.percentile(rank, 2.5, axis=0).astype(int),
            "rank_high": np.percentile(rank, 97.5, axis=0).astype(int),
            "top3_chance": (rank <= 3).mean(axis=0),
        },
        index=themes,
    )
    return table.join(extra)


def compare_brands(
    df: pd.DataFrame, themes: list[str], home: str, draws: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Share of reviews per theme and brand, using the home brand's country mix for every brand.

    Without this step a brand with many German reviews would not be comparable to one with many British ones.
    Only countries where all brands have reviews are used.
    """
    counts = df.groupby(["country", "brand"]).size().unstack(fill_value=0)
    counts = counts[(counts > 0).all(axis=1)]
    weight = counts[home] / counts[home].sum()
    rng = np.random.default_rng(seed)
    rows, samples = [], {}
    for brand in counts.columns:
        share, boot = 0, 0
        for country, w in weight.items():
            x = df.loc[(df.brand == brand) & (df.country == country), themes].to_numpy()
            n = len(x)
            share = share + w * x.mean(axis=0)
            boot = boot + w * (rng.multinomial(n, np.full(n, 1 / n), size=draws) @ x) / n
        samples[brand] = boot
        for k, t in enumerate(themes):
            low, high = np.percentile(boot[:, k], [2.5, 97.5])
            rows.append((t, brand, int(counts[brand].sum()), share[k], low, high))
    out = pd.DataFrame(rows, columns=["theme", "brand", "reviews", "share", "low", "high"])
    others = np.mean([samples[b] for b in samples if b != home], axis=0)
    gap = samples[home] - others
    gaps = pd.DataFrame(
        {
            "theme": themes,
            "gap_low": np.percentile(gap, 2.5, axis=0),
            "gap_high": np.percentile(gap, 97.5, axis=0),
        }
    )
    return out.merge(gaps, on="theme")
