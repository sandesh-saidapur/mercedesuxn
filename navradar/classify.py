"""Assign navigation themes to passages and measure how well that works against labelled excerpts."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .embed import full_text
from .themes import Taxonomy, keyword_matrix, mentions_navigation


def load_gold(labels: Path, reviews: pd.DataFrame, tax: Taxonomy) -> tuple[pd.DataFrame, np.ndarray]:
    """Rebuild the labelled excerpts from local review texts. The label file holds no text itself.

    Excerpts whose review is missing or was edited since labelling are dropped.
    """
    gold = pd.read_csv(labels, keep_default_na=False)
    hashes = [hashlib.sha256(i.encode()).hexdigest()[:16] for i in reviews["review_id"]]
    texts = dict(zip(hashes, full_text(reviews), strict=True))
    cut = [
        texts.get(h, "")[s : s + n] for h, s, n in zip(gold.review_hash, gold.start, gold.length, strict=True)
    ]
    gold["passage"] = cut
    stars = dict(zip(hashes, reviews["rating"], strict=True))
    gold["rating"] = [stars.get(h, 0) for h in gold.review_hash]
    same = [
        hashlib.sha256(c.encode()).hexdigest()[:12] == t for c, t in zip(cut, gold.text_hash, strict=True)
    ]
    gold = gold[same].reset_index(drop=True)
    y = np.array([[n in t.split("|") for n in tax.names] for t in gold.themes], dtype=int)
    y = y.reshape(-1, len(tax.names))
    return gold, y


class ThemeModel:
    """One logistic regression per theme on the embedding, the keyword hits and the star rating."""

    def __init__(
        self, tax: Taxonomy, alpha: float = 0.3, keyword_weight: float = 0.5, threshold: float = 0.5
    ):
        self.tax, self.alpha = tax, alpha
        self.keyword_weight, self.threshold = keyword_weight, threshold
        self.models: list[LogisticRegression | None] = []

    def _features(self, vectors: np.ndarray, texts: pd.Series, ratings: np.ndarray) -> np.ndarray:
        # The star rating helps to tell praise ("sending addresses works great") from a problem.
        stars = (np.asarray(ratings, dtype=float)[:, None] - 3) / 2
        return np.hstack([vectors, self.keyword_weight * keyword_matrix(texts, self.tax), stars])

    def fit(self, vectors: np.ndarray, texts: pd.Series, ratings: np.ndarray, y: np.ndarray) -> ThemeModel:
        """Themes with fewer than two examples fall back to the keyword rules alone."""
        x = self._features(vectors, texts, ratings) if len(y) else None
        self.models = [
            LogisticRegression(alpha=self.alpha, class_weight="balanced", max_iter=2000).fit(x, y[:, k])
            if 2 <= y[:, k].sum() < len(y)
            else None
            for k in range(len(self.tax.names))
        ]
        return self

    def scores(self, vectors: np.ndarray, texts: pd.Series, ratings: np.ndarray) -> np.ndarray:
        x = self._features(vectors, texts, ratings)
        keywords = keyword_matrix(texts, self.tax)
        p = np.column_stack(
            [
                m.predict_proba(x)[:, 1] if m else keywords[:, k].astype(float)
                for k, m in enumerate(self.models)
            ]
        )
        return p * self.gate(texts)[:, None]

    def gate(self, texts: pd.Series) -> np.ndarray:
        """Only passages that mention navigation or charging stops at all can receive a theme."""
        return mentions_navigation(texts, self.tax) | (keyword_matrix(texts, self.tax).sum(axis=1) > 0)

    def predict(self, vectors: np.ndarray, texts: pd.Series, ratings: np.ndarray) -> np.ndarray:
        return (self.scores(vectors, texts, ratings) >= self.threshold).astype(int)


def prf(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    tp, fp, fn = (y & pred).sum(), ((1 - y) & pred).sum(), (y & (1 - pred)).sum()
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9), "support": int(y.sum())}


def report(y: np.ndarray, pred: np.ndarray, names: list[str]) -> pd.DataFrame:
    rows = {n: prf(y[:, k], pred[:, k]) for k, n in enumerate(names)}
    rows["all themes (micro)"] = prf(y, pred)
    rows["any theme"] = prf(y.max(axis=1), pred.max(axis=1))
    return pd.DataFrame(rows).T
