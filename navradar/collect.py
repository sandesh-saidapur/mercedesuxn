"""Download public App Store reviews and add them to a local DuckDB database.

Author names are never stored. Runs are incremental: a review is identified by its ID,
and an edited review replaces the older copy.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import httpx
import pandas as pd
import yaml

FEED = "https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json"
PAGE_SIZE = 50
COLUMNS = ["review_id", "brand", "country", "date", "rating", "version", "title", "text"]


def parse_feed(payload: dict, brand: str, country: str) -> list[dict]:
    """Turn one feed page into rows. The feed returns a dict, not a list, when it holds one entry."""
    entries = payload.get("feed", {}).get("entry", [])
    if isinstance(entries, dict):
        entries = [entries]
    return [
        {
            "review_id": e["id"]["label"],
            "brand": brand,
            "country": country,
            "date": e["updated"]["label"][:10],
            "rating": int(e["im:rating"]["label"]),
            "version": e["im:version"]["label"],
            "title": e["title"]["label"].strip(),
            "text": e["content"]["label"].strip(),
        }
        for e in entries
        if "im:rating" in e
    ]


def _fetch(client: httpx.Client, brand: str, app_id: int, country: str, page: int, tries: int = 4):
    url = FEED.format(country=country, page=page, app_id=app_id)
    for attempt in range(tries):
        try:
            r = client.get(url)
            r.raise_for_status()
            return parse_feed(r.json(), brand, country), None
        except (httpx.HTTPError, ValueError) as err:
            status = getattr(getattr(err, "response", None), "status_code", type(err).__name__)
            error = f"{brand}/{country}/page {page}: {status}"
            if status in (403, 429):  # throttled: stop now, the second pass tries again after a pause
                break
            time.sleep(0.5 * 2**attempt)
    return [], error


def download(config: dict, workers: int = 6, pause: float = 15) -> tuple[pd.DataFrame, list[str]]:
    """Fetch page 1 everywhere, then further pages only where page 1 was full."""
    feeds = [(a["brand"], a["app_id"], c) for a in config["apps"] for c in a["countries"]]
    rows, errors = [], []

    def collect(pool, client, jobs):
        """Return the feeds whose page was full. Failed pages get a second try after a pause."""
        full, failed = [], []
        for attempt in (1, 2):
            results = pool.map(lambda j: _fetch(client, *j), jobs)
            for job, (got, err) in zip(jobs, results, strict=True):
                rows.extend(got)
                if err:
                    failed.append((job, err))
                elif len(got) == PAGE_SIZE:
                    full.append(job[:3])
            if not failed or attempt == 2:
                break
            time.sleep(pause)  # the feed throttles bursts
            jobs, failed = [job for job, _ in failed], []
        errors.extend(err for _, err in failed)
        return full

    limits = httpx.Limits(max_connections=workers)
    with httpx.Client(timeout=15, limits=limits) as client, ThreadPoolExecutor(workers) as pool:
        full = collect(pool, client, [(*f, 1) for f in feeds])
        collect(pool, client, [(*f, p) for f in full for p in range(2, config["max_pages"] + 1)])
    df = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("review_id")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df, errors


def store(df: pd.DataFrame, db: Path) -> int:
    """Insert or replace by review ID and return how many reviews were new."""
    db.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db)) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS reviews (
                 review_id VARCHAR PRIMARY KEY, brand VARCHAR, country VARCHAR, date DATE,
                 rating INTEGER, version VARCHAR, title VARCHAR, text VARCHAR)"""
        )
        known = {r[0] for r in con.execute("SELECT review_id FROM reviews").fetchall()}
        con.register("incoming", df[COLUMNS])
        con.execute("INSERT OR REPLACE INTO reviews SELECT * FROM incoming")
    return len(set(df["review_id"]) - known)


def run(config_path: Path, db: Path, only: list[str] | None = None) -> None:
    config = yaml.safe_load(config_path.read_text())
    if only:
        config["apps"] = [a for a in config["apps"] if a["brand"] in only]
    df, errors = download(config)
    db.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(db.with_name("last_download.csv"), index=False)  # kept in case the database step fails
    new = store(df, db)
    print(f"downloaded {len(df)} reviews, {new} new, {len(errors)} failed pages")
    for e in errors[:10]:
        print("  failed:", e)
