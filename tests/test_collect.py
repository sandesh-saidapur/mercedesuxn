import pandas as pd

from navradar.collect import COLUMNS, parse_feed, store


def entry(i, rating="4", text="gut"):
    label = {
        "id": str(i),
        "updated": "2026-09-06T10:00:00-07:00",
        "im:rating": rating,
        "im:version": "1.71.0",
    }
    return {k: {"label": v} for k, v in label.items()} | {
        "title": {"label": " Navi "},
        "content": {"label": text},
        "author": {"name": {"label": "Private Person"}},
    }


def frame(rows):
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def test_parse_drops_author_and_app_entry():
    rows = parse_feed({"feed": {"entry": [{"im:name": {"label": "app"}}, entry(1)]}}, "X", "de")
    assert [set(r) for r in rows] == [set(COLUMNS)]
    assert rows[0]["title"] == "Navi" and rows[0]["date"] == "2026-09-06" and rows[0]["rating"] == 4


def test_parse_single_entry_and_empty_feed():
    assert len(parse_feed({"feed": {"entry": entry(1)}}, "X", "de")) == 1
    assert parse_feed({"feed": {}}, "X", "de") == []


def test_store_is_incremental_and_replaces_edits(tmp_path):
    import duckdb

    db = tmp_path / "d" / "r.duckdb"
    first = frame(parse_feed({"feed": {"entry": [entry(1), entry(2)]}}, "X", "de"))
    assert store(first, db) == 2
    second = frame(parse_feed({"feed": {"entry": [entry(2, "1", "schlecht"), entry(3)]}}, "X", "de"))
    assert store(second, db) == 1
    with duckdb.connect(str(db)) as con:
        got = con.execute("SELECT review_id, rating, text FROM reviews ORDER BY 1").fetchall()
    assert got == [("1", 4, "gut"), ("2", 1, "schlecht"), ("3", 4, "gut")]
