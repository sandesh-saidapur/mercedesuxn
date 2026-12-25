import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def make_reviews():
    """Synthetic reviews: `rates` gives the probability of the signal per version."""

    def make(rates, per_version=200, countries=("de", "fr"), seed=0):
        rng = np.random.default_rng(seed)
        rows, day = [], pd.Timestamp("2025-01-06")
        for version, rate in rates.items():
            for i in range(per_version):
                rows.append(
                    {
                        "review_id": f"{version}-{i}",
                        "brand": "Mercedes-Benz",
                        "country": countries[i % len(countries)],
                        "date": day + pd.Timedelta(days=int(30 * i / per_version)),
                        "version": version,
                        "rating": int(rng.integers(1, 6)),
                        "broken": int(rng.random() < rate),
                        "other": int(rng.random() < 0.05),
                    }
                )
            day += pd.Timedelta(days=30)
        return pd.DataFrame(rows)

    return make
