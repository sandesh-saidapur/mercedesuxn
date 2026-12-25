"""Shared steps: load reviews, assign themes, choose comparable time windows."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .classify import ThemeModel, load_gold
from .embed import embed, passages_frame
from .themes import Taxonomy

FEED_CAP = 450  # a feed close to its limit of 500 reviews has probably cut off older ones
EUROPE = ["de", "at", "ch", "gb", "fr", "it", "es", "nl", "be", "pl", "pt", "se"]


def load_reviews(db: Path) -> pd.DataFrame:
    with duckdb.connect(str(db), read_only=True) as con:
        df = con.execute("SELECT * FROM reviews ORDER BY review_id").df()
    df["date"] = pd.to_datetime(df["date"])
    return df


def assign_themes(df: pd.DataFrame, tax: Taxonomy, labels: Path, cache: Path) -> pd.DataFrame:
    """Add one 0/1 column per theme. A review has a theme if any of its passages has it."""
    gold, y = load_gold(labels, df, tax)
    model = ThemeModel(tax).fit(embed(gold.passage.tolist(), cache), gold.passage, gold.rating, y)
    passages = passages_frame(df)
    passages["rating"] = df["rating"].to_numpy()[passages.review_pos]
    relevant = passages[model.gate(passages.passage)]
    vectors = embed(relevant.passage.tolist(), cache)
    pred = model.predict(vectors, relevant.passage, relevant.rating)
    out = np.zeros((len(df), len(tax.names)), dtype=int)
    np.maximum.at(out, relevant.review_pos.to_numpy(), pred)
    result = df.copy()
    result[tax.names] = out
    result["any_theme"] = out.max(axis=1)
    return result


def comparable(df: pd.DataFrame, days: int = 365) -> pd.DataFrame:
    """Keep, per country, only the period in which every brand's feed is complete (at most `days` back)."""
    parts = []
    earliest = df["date"].max() - pd.Timedelta(days=days)
    for _, g in df.groupby("country"):
        feeds = g.groupby("brand")["date"].agg(["size", "min"])
        starts = feeds.loc[feeds["size"] >= FEED_CAP, "min"]
        parts.append(g[g["date"] >= max([earliest, *starts])])
    return pd.concat(parts)
