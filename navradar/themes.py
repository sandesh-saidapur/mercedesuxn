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
    labels: dict[str, str]
    owners: dict[str, str]
    actions: dict[str, str]
    measures: dict[str, str]
    evidence: dict[str, str]
    patterns: dict[str, re.Pattern]
    nav_words: re.Pattern


def load_taxonomy(path: Path) -> Taxonomy:
    raw = yaml.safe_load(path.read_text())
    themes = raw["themes"]
    flags = re.IGNORECASE
    return Taxonomy(
        names=list(themes),
        labels={k: v["label"] for k, v in themes.items()},
        owners={k: v["owner"] for k, v in themes.items()},
        actions={k: v["action"] for k, v in themes.items()},
        measures={k: v["measure"] for k, v in themes.items()},
        evidence={k: v.get("evidence", "") for k, v in themes.items()},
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
