"""Build the published results: CSV tables and one HTML dashboard. No review text is written."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from jinja2 import Environment, PackageLoader

from . import watch
from .classify import ThemeModel, load_gold, report
from .embed import embed
from .pipeline import assign_themes, comparable, load_reviews
from .rank import compare_brands, rank_themes
from .themes import Taxonomy, load_taxonomy

MIN_TEST_TEXTS = 100  # labelled reviews can disappear from the feed; do not report accuracy on a small rest
SCOPES = {
    "europa": None,
    "dach": ["de", "at", "ch"],
    "rest": ["gb", "fr", "it", "es", "nl", "be", "pl", "pt", "se"],
}


def accuracy(df: pd.DataFrame, tax: Taxonomy, labels: Path, cache: Path) -> tuple[pd.DataFrame, list[float]]:
    """Train on the development half of the labels and measure on the test half (empty if too small)."""
    gold, y = load_gold(labels, df, tax)
    dev = (gold.split == "dev").to_numpy()
    if (~dev).sum() < MIN_TEST_TEXTS:
        return pd.DataFrame(), []
    vectors = embed(gold.passage.tolist(), cache)
    model = ThemeModel(tax).fit(vectors[dev], gold.passage[dev], gold.rating[dev], y[dev])
    pred, truth = model.predict(vectors[~dev], gold.passage[~dev], gold.rating[~dev]), y[~dev]
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(truth), (2000, len(truth)))
    tp = (truth & pred).sum(axis=1)[draws].sum(axis=1)
    total = (truth + pred).sum(axis=1)[draws].sum(axis=1)
    ci = np.percentile(2 * tp / total, [2.5, 97.5])
    return report(truth, pred, tax.names), [float(c) for c in ci]


def explain(alerts: list[dict], check: str, signal: str, period: str) -> str:
    """Find the note a person wrote about an alert."""
    for a in alerts:
        if a["check"] == check and a["signal"] == signal:
            if str(a.get("period", "")) == period or (
                "from" in a and str(a["from"]) <= period <= str(a["to"])
            ):
                return a["note"]
    return ""


def run_watch(own, recent, make_pairs, signals: list[str], gap: int, notes: list[dict], name: str) -> dict:
    """Replay one kind of check and prepare it for the dashboard. `recent` is used to measure false alarms."""
    history = watch.backtest(make_pairs(own), signals)
    noise = watch.false_alarms(recent, signals, make_pairs, gap)
    found = watch.episodes(history, gap).to_dict("records")
    items = [
        {
            "name": period,
            "day": f"{g.first_day.iloc[0]:%Y-%m-%d}",
            "reviews": int(g.reviews.iloc[0]),
            "base_reviews": int(g.base_reviews.iloc[0]),
            "signals": {
                x.signal: {
                    "hits": int(x.hits),
                    "share": x.share,
                    "base": x.base_share,
                    "p": x.p,
                    "alert": bool(x.alert),
                }
                for x in g.itertuples()
            },
        }
        for period, g in history.groupby("period", sort=False)
    ]
    return {
        "history": history,
        "checks": len(items),
        "items": items[-52:] if name == "weekly" else [i for i in items if i["day"] >= "2025"],
        "episodes": [
            {
                **e,
                "from_day": f"{e['from_day']:%Y-%m-%d}",
                "note": explain(notes, name, e["signal"], e["first_alert"]),
            }
            for e in found
            if f"{e['from_day']:%Y}" >= "2025"
        ],
        "all_episodes": len(found),
        "false_alarms": noise["episodes"],
    }


def build(root: Path, db: Path | None = None, out: Path | None = None) -> dict:
    db, out = db or root / "data/reviews.duckdb", out or root / "results"
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((root / "config/sources.yaml").read_text())
    findings = yaml.safe_load((root / "config/findings.yaml").read_text())
    tax = load_taxonomy(root / "config/themes.yaml")
    labels, cache = root / "labels/gold.csv", db.parent / "embeddings.npz"
    home, countries = (
        config["home"],
        next(a["countries"] for a in config["apps"] if a["brand"] == config["home"]),
    )

    df = assign_themes(load_reviews(db), tax, labels, cache)
    own = df[(df.brand == home) & df.country.isin(countries)].copy()
    year = own[own.date >= own.date.max() - pd.Timedelta(days=365)]

    scopes, ranks, comparisons = {}, [], []
    for name, only in SCOPES.items():
        part = year if only is None else year[year.country.isin(only)]
        ranking = rank_themes(part, tax.names)
        rivals = df[
            df.brand.isin([home, *config["compare_with"]]) & df.country.isin(config["compare_countries"])
        ]
        rivals = comparable(rivals if only is None else rivals[rivals.country.isin(only)])
        versus = compare_brands(rivals, tax.names, home)
        ranks.append(ranking.reset_index().assign(scope=name))
        comparisons.append(versus.assign(scope=name))
        scopes[name] = {
            "reviews": len(part),
            "nav_reviews": int(part.any_theme.sum()),
            "rank": ranking.reset_index().to_dict("records"),
            "brands": versus.groupby("brand")["reviews"].first().to_dict(),
            "compare": versus.to_dict("records"),
        }

    own["low_rating"] = (own.rating <= 2).astype(int)
    signals = ["low_rating", "any_theme", *tax.names]
    recent = own[own.date >= own.date.max() - pd.Timedelta(days=365 + watch.HISTORY_DAYS + watch.WINDOW_DAYS)]
    checks = {
        "release": run_watch(own, own, watch.release_pairs, signals, 1, findings["alerts"], "release"),
        "weekly": run_watch(own, recent, watch.weekly_pairs, signals, 4, findings["alerts"], "weekly"),
    }
    history = pd.concat(c.pop("history").assign(check=name) for name, c in checks.items())
    base = float(year[tax.names].mean().median())
    volumes = [50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000]
    acc, ci = accuracy(df, tax, labels, cache)

    data = {
        "home": home,
        "as_of": f"{own.date.max():%Y-%m-%d}",
        "from": f"{year.date.min():%Y-%m-%d}",
        "themes": {
            n: {
                "label": tax.labels[n],
                "owner": tax.owners[n],
                "action": tax.actions[n],
                "measure": tax.measures[n],
                "evidence": tax.evidence[n],
            }
            for n in tax.names
        },
        "scopes": scopes,
        "watch": checks,
        "germany_from": f"{own.loc[own.country == 'de', 'date'].min():%Y-%m-%d}",
        "spot_check": findings["spot_check"],
        "power": {
            "base": base,
            "volumes": volumes,
            "factors": {
                str(f): [watch.detection_chance(base, f, n, len(signals)) for n in volumes] for f in (2, 3, 5)
            },
        },
        "accuracy": acc.reset_index(names="theme").to_dict("records"),
        "accuracy_ci": ci,
        "labelled": int(len(pd.read_csv(labels))),
    }

    pd.concat(ranks).round(4).to_csv(out / "ranking.csv", index=False)
    pd.concat(comparisons).round(4).to_csv(out / "brand_comparison.csv", index=False)
    history.to_csv(out / "update_watch.csv", index=False, float_format="%.4g")
    acc.round(3).to_csv(out / "accuracy.csv", index_label="theme")
    env = Environment(loader=PackageLoader("navradar", "templates"), autoescape=False)
    payload = json.dumps(data, ensure_ascii=False, default=float).replace("</", "<\\/")
    (out / "dashboard.html").write_text(env.get_template("dashboard.html").render(payload=payload))
    return data
