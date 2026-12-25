import numpy as np
import pandas as pd
import pytest

from navradar.pipeline import comparable
from navradar.rank import compare_brands, rank_themes


def test_impact_is_stars_lost_per_100_reviews():
    df = pd.DataFrame({"rating": [1, 5, 3, 5], "a": [1, 0, 1, 0], "b": [0, 1, 0, 0]})
    table = rank_themes(df, ["a", "b"], draws=200)
    assert table.loc["a", "impact"] == pytest.approx(100 * (4 + 2) / 4)
    assert table.loc["b", "impact"] == 0
    assert list(table.index) == ["a", "b"]
    assert table.loc["a", "impact_low"] <= table.loc["a", "impact"] <= table.loc["a", "impact_high"]


def test_brands_are_compared_with_the_same_country_mix():
    # Both brands have the same share in each country, but BMW has far more reviews from France.
    rows = []
    for brand, de, fr in (("Mercedes-Benz", 100, 100), ("BMW", 100, 900)):
        rows += [(brand, "de", int(i % 2 == 0)) for i in range(de)]
        rows += [(brand, "fr", int(i % 10 == 0)) for i in range(fr)]
    df = pd.DataFrame(rows, columns=["brand", "country", "a"])
    out = compare_brands(df, ["a"], "Mercedes-Benz", draws=200).set_index("brand")
    assert out.loc["BMW", "share"] == pytest.approx(out.loc["Mercedes-Benz", "share"]) == pytest.approx(0.3)
    assert out.gap_low.iloc[0] < 0 < out.gap_high.iloc[0]


def test_comparable_starts_where_the_capped_feed_starts():
    def feed(brand, n, start):
        dates = pd.date_range(start, "2026-12-01", periods=n)
        return pd.DataFrame({"brand": brand, "country": "de", "date": dates})

    df = pd.concat([feed("BMW", 500, "2026-10-01"), feed("Mercedes-Benz", 100, "2026-01-01")])
    out = comparable(df)
    assert out.date.min() >= pd.Timestamp("2026-10-01")
    assert set(out.brand) == {"BMW", "Mercedes-Benz"}
    assert np.isclose((out.brand == "BMW").sum(), 500)
