"""Open the published dashboard in headless Chrome: every view, in both languages."""

import re
import shutil
import subprocess
from html import unescape
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parent.parent / "results/dashboard.html"
MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CHROME = shutil.which("google-chrome") or shutil.which("chromium") or (MAC if Path(MAC).exists() else None)

# view -> number of cards and charts
VIEWS = {"ueberblick": (5, 0), "produkt": (2, 2), "entwicklung": (4, 2), "methode": (3, 0)}
GERMAN = r"\b(?:der|die|das|und|nicht|mit|von|Bewertungen|Sterne|Alarm|Prüfung|Thema|Als Tabelle)\b|[äöüß]"
ENGLISH = r"\b(?:the|and|with|of|reviews|mentions|alert|theme|Show as table)\b"


def rendered(url: str, profile: Path) -> str:
    command = [CHROME, "--headless", "--disable-gpu", "--no-sandbox", "--no-first-run"]
    command += [f"--user-data-dir={profile}", "--virtual-time-budget=3000", "--dump-dom", url]
    return subprocess.run(command, capture_output=True, text=True, timeout=60).stdout


@pytest.mark.skipif(CHROME is None, reason="Chrome is not installed")
@pytest.mark.parametrize("language", ["de", "en"])
@pytest.mark.parametrize("view", VIEWS)
def test_view_is_complete_and_in_one_language(view, language, tmp_path):
    query = "?lang=en" if language == "en" else ""
    page = rendered(f"{PAGE.as_uri()}{query}#{view}", tmp_path)
    assert f'<html lang="{language}">' in page
    panel = next(s for s in re.findall(r"<section .*?</section>", page, re.S) if 'hidden=""' not in s[:120])
    cards, charts = VIEWS[view]
    assert panel.count('class="card"') == cards
    assert panel.count("<svg") == charts
    labels = " ".join(re.findall(r'aria-label="([^"]*)"', panel))
    text = unescape(re.sub(r"<[^>]+>", " ", panel) + " " + labels)
    assert not re.search(r"undefined|NaN|\[object", text)
    foreign = GERMAN if language == "en" else ENGLISH
    assert not re.findall(foreign, text)
