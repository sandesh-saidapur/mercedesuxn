import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from navradar import pipeline, report
from navradar.collect import COLUMNS, store

ROOT = Path(__file__).resolve().parent.parent


def test_full_report_on_a_fresh_copy(tmp_path, monkeypatch):
    """A fresh copy has none of the labelled reviews. The report must still work and hold no text."""
    rng = np.random.default_rng(0)
    texts = ["Leider fehlen Zwischenziele in der Route", "Karten-Update bricht ab", "Tolle App", "Geheimtext"]
    rows = []
    for brand in ("Mercedes-Benz", "BMW", "Audi"):
        for i in range(700):
            day = pd.Timestamp("2025-06-01") + pd.Timedelta(days=i // 2)
            rows.append(
                {
                    "review_id": f"{brand}{i}",
                    "brand": brand,
                    "country": ["de", "at", "ch", "gb", "fr", "it", "es"][i % 7],
                    "date": day.date(),
                    "rating": int(rng.integers(1, 6)),
                    "version": f"1.{i // 100}.0",
                    "title": "Test",
                    "text": texts[int(rng.integers(0, 4))],
                }
            )
    db = tmp_path / "data/reviews.duckdb"
    store(pd.DataFrame(rows)[COLUMNS], db)
    for folder in ("config", "labels"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    for module in (pipeline, report):
        monkeypatch.setattr(module, "embed", lambda texts, cache: np.zeros((len(texts), 8)))

    data = report.build(tmp_path, db)

    page = (tmp_path / "results/dashboard.html").read_text()
    payload = json.loads(re.search(r'id="data">(.*?)</script>', page, re.S).group(1))
    assert payload["scopes"]["europa"]["rank"][0]["mentions"] > 0
    assert payload["accuracy"] == []
    assert data["watch"]["weekly"]["checks"] > 10
    for file in (tmp_path / "results").iterdir():
        assert "Geheimtext" not in file.read_text()
