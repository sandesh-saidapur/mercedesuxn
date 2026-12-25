"""Split reviews into short passages and compute multilingual embeddings, cached by passage text."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # reads at most 128 tokens
MAX_CHARS = 330


def full_text(df: pd.DataFrame) -> pd.Series:
    return (df["title"].fillna("") + ". " + df["text"].fillna("")).str.replace(r"\s+", " ", regex=True)


def split_passages(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Group whole sentences into passages of at most `limit` characters. Longer sentences are cut."""
    pieces = []
    for sentence in re.split(r"(?<=[.!?…])\s+", text.strip()):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].strip()
        pieces.append(sentence)
    passages = [""]
    for piece in pieces:
        joined = f"{passages[-1]} {piece}".strip()
        if len(joined) <= limit:
            passages[-1] = joined
        else:
            passages.append(piece)
    return passages


def passages_frame(df: pd.DataFrame) -> pd.DataFrame:
    """One row per passage with the position of its review in df."""
    rows = [(i, p) for i, t in enumerate(full_text(df)) for p in split_passages(t)]
    return pd.DataFrame(rows, columns=["review_pos", "passage"])


def encode(texts: list[str], name: str = MODEL) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name)
    return model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)


def embed(texts: list[str], cache: Path, encoder=encode) -> np.ndarray:
    """Return one unit vector per text, computing only texts that are not in the cache."""
    keys = [hashlib.sha1(t.encode()).hexdigest()[:20] for t in texts]
    known: dict[str, np.ndarray] = {}
    if cache.exists():
        with np.load(cache) as z:
            known = dict(zip(z["keys"].tolist(), z["vectors"], strict=True))
    missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in known}
    if missing:
        known.update(zip(missing, encoder(list(missing.values())), strict=True))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, keys=np.array(list(known)), vectors=np.stack(list(known.values())).astype("float32"))
    return np.stack([known[k] for k in keys])
