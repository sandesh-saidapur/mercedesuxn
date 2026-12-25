from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from navradar.classify import ThemeModel, load_gold
from navradar.embed import full_text, passages_frame
from navradar.themes import keyword_matrix, load_taxonomy, mentions_navigation

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(ROOT / "config/themes.yaml")


# Invented sentences, no real reviews.
@pytest.mark.parametrize(
    "text, theme",
    [
        ("Leider kann man keine Zwischenziele eingeben", "route_editing"),
        ("Please let me add more than one stop", "route_editing"),
        ("Ich möchte Ladestationen nach Anbieter filtern", "charging_planning"),
        ("L'adresse envoyée: impossible d'envoyer une adresse à la voiture", "send_to_car"),
        ("Adressen an das Fahrzeug senden klappt nicht", "send_to_car"),
        ("Das Karten-Update bricht immer ab", "map_update"),
        ("De navigatie stuurt mij via een omweg", "routing"),
        ("The map is blank since yesterday, map won't load", "map_display"),
    ],
)
def test_keywords_match_their_theme(tax, text, theme):
    hits = keyword_matrix(pd.Series([text]), tax)[0]
    assert theme in [n for n, h in zip(tax.names, hits, strict=True) if h]


def test_reviews_without_navigation_get_no_theme(tax):
    texts = pd.Series(["Die Standheizung geht nicht", "Great car, love the app"])
    assert keyword_matrix(texts, tax).sum() == 0
    assert not mentions_navigation(texts, tax).any()


def test_model_works_with_missing_themes(tax):
    """After a fresh download most labelled reviews are gone, so some themes have no examples."""
    texts = pd.Series(["Zwischenziele fehlen", "Alles super", "Keine Zwischenziele möglich", "Navi ist gut"])
    y = np.zeros((4, len(tax.names)), dtype=int)
    y[[0, 2], tax.names.index("route_editing")] = 1
    vectors, stars = np.eye(4, 8), np.array([2, 5, 2, 5])
    model = ThemeModel(tax).fit(vectors, texts, stars, y)
    pred = model.predict(
        np.zeros((2, 8)), pd.Series(["Karten-Update bricht ab", "Tolle App"]), np.array([1, 5])
    )
    assert pred[0, tax.names.index("map_update")] == 1
    assert pred[1].sum() == 0


def test_long_reviews_are_split_without_losing_words():
    df = pd.DataFrame({"title": ["Navi"], "text": [" ".join(f"Satz{i} ist hier." for i in range(120))]})
    passages = passages_frame(df).passage
    assert len(passages) > 1
    assert set(" ".join(passages).split()) >= set(full_text(df).iloc[0].split())


def test_label_file_holds_no_text():
    labels = pd.read_csv(ROOT / "labels/gold.csv", keep_default_na=False)
    assert list(labels.columns) == [
        "review_hash", "start", "length", "text_hash", "pool", "themes", "split",
    ]  # fmt: skip
    assert labels.review_hash.str.fullmatch(r"[0-9a-f]{16}").all()


def test_missing_reviews_are_dropped_from_the_labels(tax):
    none = pd.DataFrame({"review_id": ["x"], "title": ["a"], "text": ["b"], "rating": [3]})
    gold, y = load_gold(ROOT / "labels/gold.csv", none, tax)
    assert len(gold) == len(y) == 0


def test_every_text_exists_in_both_languages(tax):
    for name, text in tax.texts.items():
        for field, german in text["de"].items():
            assert bool(german) == bool(text["en"][field]), f"{name}.{field}"
            assert not german or german != text["en"][field] or field == "owner", f"{name}.{field}"
    for alert in yaml.safe_load((ROOT / "config/findings.yaml").read_text())["alerts"]:
        assert alert["note"] and alert["note_en"]
