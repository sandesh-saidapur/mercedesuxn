"""Update watch: did a problem become more frequent, with a new app version or at any other time?

Two checks run side by side, both country by country with the same exact test:
- release: every app version against the versions before it (each review names its version);
- weekly: every Monday, the last four weeks against the half year before, because servers, map data or
  partner apps can change without a new app version.
An alert is raised only if the increase is unlikely to be chance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import hypergeom

BASELINE = 3  # number of earlier versions that form the comparison
MIN_REVIEWS = 40  # smaller releases are merged into the next one
MIN_HITS = 3  # never alert on one or two reviews
FDR = 0.10
WINDOW_DAYS = 28
HISTORY_DAYS = 182


def releases(df: pd.DataFrame) -> pd.DataFrame:
    """Group versions into releases in order of first appearance; hotfixes join the version they belong to."""
    v = df.groupby("version")["date"].agg(first="min", reviews="size").sort_values("first")
    v["release"] = ""
    pending: list[str] = []
    for version in v.index:
        pending.append(version)
        if v.loc[pending, "reviews"].sum() >= MIN_REVIEWS:
            v.loc[pending, "release"] = pending[-1]
            pending = []
    return v[v["release"] != ""]


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Adjusted p-values that control the share of false alerts."""
    order = np.argsort(p)
    adjusted = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1)
    return out


def _log_choose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def _hypergeom_pmf(new: int, old: int, hits: int) -> np.ndarray:
    """P(k of the hits are in the new reviews) for k = 0..hits. Faster than scipy.stats for single calls."""
    k = np.arange(hits + 1)
    possible = (k <= new) & (hits - k <= old)
    pmf = np.zeros(hits + 1)
    j = k[possible]
    pmf[possible] = np.exp(_log_choose(new, j) + _log_choose(old, hits - j) - _log_choose(new + old, hits))
    return pmf


def stratified_p(new: np.ndarray, new_hits: np.ndarray, old: np.ndarray, old_hits: np.ndarray) -> float:
    """Exact one-sided test that the new reviews contain more hits, given each country's own totals.

    Under "nothing changed" the hits of one country fall on new and old reviews at random (hypergeometric).
    The distribution of their sum over all countries is the convolution of the single distributions.
    """
    if new_hits.sum() == 0:
        return 1.0
    dist = np.ones(1)
    for n, a, m, b in zip(new, new_hits, old, old_hits, strict=True):
        if a + b:  # a country without hits does not change the distribution
            dist = np.convolve(dist, _hypergeom_pmf(int(n), int(m), int(a + b)))
    return float(min(dist[int(new_hits.sum()) :].sum(), 1.0))


def check(new: pd.DataFrame, old: pd.DataFrame, signals: list[str]) -> pd.DataFrame:
    """Test every signal, adjusted for the number of signals. Both frames must hold the same countries."""
    n, m = new.groupby("country").size(), old.groupby("country").size()
    a, b = new.groupby("country")[signals].sum(), old.groupby("country")[signals].sum()
    m, b = m.reindex(n.index), b.reindex(n.index)
    p = np.array([stratified_p(n, a[s].to_numpy(), m, b[s].to_numpy()) for s in signals])
    q = benjamini_hochberg(p)
    hits = a.sum().to_numpy()
    # Expected share if every country had kept its old rate.
    base = (b.div(m, axis=0).mul(n, axis=0).sum() / n.sum()).to_numpy()
    return pd.DataFrame(
        {
            "signal": signals,
            "hits": hits,
            "reviews": len(new),
            "share": hits / len(new),
            "base_share": base,
            "p": p,
            "q": q,
            "alert": (q < FDR) & (hits >= MIN_HITS) & (hits / len(new) > base),
        }
    )


def _shared(new: pd.DataFrame, old: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Only countries with reviews on both sides count."""
    both = set(new["country"]) & set(old["country"])
    return new[new["country"].isin(both)], old[old["country"].isin(both)]


def release_pairs(df: pd.DataFrame) -> list[tuple]:
    """(version, first day, new reviews, comparison reviews) for every release with enough history."""
    rel = releases(df)
    df = df.assign(release=df["version"].map(rel["release"].to_dict())).dropna(subset=["release"])
    order = list(dict.fromkeys(rel["release"]))
    out = []
    for i in range(BASELINE, len(order)):
        new, old = _shared(df[df.release == order[i]], df[df.release.isin(order[i - BASELINE : i])])
        out.append((order[i], rel.loc[rel.release == order[i], "first"].min(), new, old))
    return out


def weekly_pairs(df: pd.DataFrame, since: str | pd.Timestamp | None = None) -> list[tuple]:
    """(Monday of the check, first day, new reviews, comparison reviews) for every Monday with enough data."""
    start = df["date"].min() + pd.Timedelta(days=WINDOW_DAYS + HISTORY_DAYS)
    start = max(start, pd.Timestamp(since)) if since is not None else start
    out = []
    for monday in pd.date_range(start, df["date"].max() + pd.Timedelta(days=1), freq="W-MON"):
        first = monday - pd.Timedelta(days=WINDOW_DAYS)
        recent = df[(df.date >= first) & (df.date < monday)]
        before = df[(df.date < first) & (df.date >= first - pd.Timedelta(days=HISTORY_DAYS))]
        new, old = _shared(recent, before)
        if len(new) >= MIN_REVIEWS and len(old) >= BASELINE * MIN_REVIEWS:
            out.append((f"{monday:%Y-%m-%d}", first, new, old))
    return out


def backtest(pairs: list[tuple], signals: list[str]) -> pd.DataFrame:
    """Replay every past check as if its reviews had just come in."""
    parts = [
        check(new, old, signals).assign(period=name, first_day=day, base_reviews=len(old))
        for name, day, new, old in pairs
    ]
    return pd.concat(parts, ignore_index=True)


def episodes(history: pd.DataFrame, gap: int = 1) -> pd.DataFrame:
    """Join alerts of the same signal that are at most `gap` checks apart, so one problem counts once.

    Weekly checks look back four weeks, so alerts up to four checks apart share reviews: use gap=4 there.
    """
    order = {p: i for i, p in enumerate(history["period"].drop_duplicates())}
    rows = []
    for signal, g in history[history["alert"]].groupby("signal", sort=False):
        step = g["period"].map(order)
        for _, run in g.groupby((step.diff() > gap).cumsum()):
            peak = run.loc[run["q"].idxmin()]
            rows.append(
                {
                    "signal": signal,
                    "first_alert": run["period"].iloc[0],
                    "last_alert": run["period"].iloc[-1],
                    "from_day": run["first_day"].iloc[0],
                    "hits": int(peak["hits"]),
                    "reviews": int(peak["reviews"]),
                    "base_share": peak["base_share"],
                    "q": peak["q"],
                }
            )
    columns = ["signal", "first_alert", "last_alert", "from_day", "hits", "reviews", "base_share", "q"]
    return pd.DataFrame(rows, columns=columns).sort_values("from_day", ignore_index=True)


def false_alarms(
    df: pd.DataFrame, signals: list[str], make_pairs, gap: int = 1, shuffles: int = 40, seed: int = 0
) -> dict:
    """Replay the checks on data without a real change: opinions are shuffled over time within countries.

    Returns the share of checks with an alert and the number of alert episodes per replay.
    """
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    groups = list(df.groupby("country").indices.values())
    values = df[signals].to_numpy()
    checks, found = [], []
    for _ in range(shuffles):
        mixed = values.copy()
        for idx in groups:
            mixed[idx] = values[rng.permutation(idx)]
        history = backtest(make_pairs(df.assign(**dict(zip(signals, mixed.T, strict=True)))), signals)
        checks.append(history.groupby("period")["alert"].any().mean())
        found.append(len(episodes(history, gap)))
    return {"per_check": float(np.mean(checks)), "episodes": float(np.mean(found))}


def detection_chance(
    base: float, factor: float, reviews: int, signals: int, draws: int = 20000, seed: int = 0
) -> float:
    """Chance of an alert if a theme becomes `factor` times as frequent, with `reviews` reviews per release.

    Simulates the real rule for one country: the baseline is itself an estimate from BASELINE releases,
    and the strictest step of the correction for several signals applies.
    """
    rng = np.random.default_rng(seed)
    old = BASELINE * reviews
    a = rng.binomial(reviews, min(base * factor, 1), draws)
    b = rng.binomial(old, base, draws)
    p = hypergeom.sf(a - 1, reviews + old, a + b, reviews)
    return float(np.mean((p < FDR / signals) & (a >= MIN_HITS)))
