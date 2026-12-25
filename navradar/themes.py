"""Keyword layer: multi-label theme matches for each review."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class Taxonomy:
    names: list[str]
    texts: dict[str, dict]  # theme -> language -> label, owner, action, measure, evidence
    patterns: dict[str, re.Pattern]
    nav_words: re.Pattern


def _texts(theme: dict) -> dict[str, str]:
    return {k: theme[k] for k in ("label", "owner", "action", "measure")} | {
        "evidence": theme.get("evidence", "")
    }


def load_taxonomy(path: Path) -> Taxonomy:
    raw = yaml.safe_load(path.read_text())
    themes = raw["themes"]
    flags = re.IGNORECASE
    return Taxonomy(
        names=list(themes),
        texts={k: {"de": _texts(v), "en": _texts(v["en"])} for k, v in themes.items()},
        patterns={
            k: re.compile("|".join(f"(?:{p})" for p in v["keywords"]), flags) for k, v in themes.items()
        },
        nav_words=re.compile(raw["nav_words"], flags),
    )


def keyword_matrix(texts: pd.Series, tax: Taxonomy) -> np.ndarray:
    """Rows are reviews, columns are themes in taxonomy order, values are 0 or 1."""
    return np.array([[bool(tax.patterns[n].search(t)) for n in tax.names] for t in texts], dtype=int)


def mentions_navigation(texts: pd.Series, tax: Taxonomy) -> np.ndarray:
    return np.array([bool(tax.nav_words.search(t)) for t in texts])
