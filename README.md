# Navigations-Radar

Finds navigation problems in public app reviews, ranks them, and warns when one suddenly becomes more frequent.

An independent student project. It is not affiliated with Mercedes-Benz, BMW or Audi, and uses only public reviews.

![Weekly check for the theme "sending a destination to the car", with an alert in February 2026](docs/update-watch.jpg)

**Dashboard:** [German](https://sandesh-saidapur.github.io/mercedesuxn/) · [English](https://sandesh-saidapur.github.io/mercedesuxn/?lang=en), with views for leadership, product and engineering. It is a single file, [`results/dashboard.html`](results/dashboard.html), which also works offline.

## What it found

2,402 reviews of the Mercedes-Benz app from twelve European countries, 23 December 2025 to 23 December 2026. 106 of them (4.4 %) name a navigation problem.

| | Problem | Mentions | Average rating | Found by reading the reviews |
|---|---|---|---|---|
| 1 | Sending a destination from phone to car | 29 | 3.0 | Six people in four countries report the same fault within five weeks: a place shared from Google Maps arrives with a wrong address. |
| 2 | Changing the route | 21 | 3.4 | 16 of the 21 want intermediate stops in the app. |
| 3 | Adapting the charging plan | 21 | 3.5 | A provider filter now seems to exist. Still open: keeping the choice, price, more providers. |

- **Compared with BMW and Audi**, only "changing the route" is noticeably more frequent (1.5 % of reviews against 0.3 % each). With eleven themes compared, treat this as a hint, not as proof.
- **The Google Maps fault** would have raised an alert on Monday, 23 February 2026. A check that looks only at app versions misses it, because that version was already two months old.

## How it works

1. **Collect.** Download public App Store reviews and add new ones to a local DuckDB database. Author names are never stored.
2. **Sort.** Search patterns in ten languages, a multilingual language model and the star rating assign each text to eleven navigation themes.
3. **Rank.** Impact = stars lost to a theme per 100 reviews. Resampling shows how certain each rank is. Brands are compared over the same period and with the same mix of countries.
4. **Watch.** Two checks use the same exact test, country by country, with a correction for testing many themes:
   - every app version against the three before it
   - every Monday, the last four weeks against the half year before

| Quality check | Result |
|---|---|
| Theme recognition on 203 held-out texts | F1 0.83 (95 % range 0.77 to 0.89) |
| Recognising any navigation problem | F1 0.90 |
| Matches behind the top three, read again | 65 of 71 correct |
| False alarms when nothing changes | about 0.5 in 50 versions, about 1 per year in the weekly check |

## Limits

- **The labels were made by an AI**, which also wrote the search patterns. The accuracy is therefore probably too optimistic, and a person should review `labels/gold.csv`.
- **The weekly check was added after the Google Maps fault had been noticed.** It shows the fault was visible early. It is not an independent test of the method.
- **The reviews are about the phone app**, not directly about navigation in the car, and reviewers are not typical customers.
- **Numbers are small.** With about 150 reviews per version, the watch notices only very large jumps. The dashboard shows how this improves with more data.
- **Apple serves at most 500 reviews per country.** For Germany this reaches back only to July 2026.
- **Owners, actions and measures in the dashboard are proposals**, not knowledge about any company.

## Run it

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv run python -m navradar run
```

`collect` only downloads, `report` only rebuilds the results. `uv run pytest` runs the tests.

A new download returns the newest reviews, so the numbers will differ from the ones above. Review texts are not published here. Labelled reviews that are no longer in the feed are skipped, themes left without examples use the search patterns alone, and accuracy is only reported while at least 100 test texts remain.

| Path | Content |
|---|---|
| `config/` | Apps and countries, themes with search patterns, notes on alerts |
| `navradar/` | The pipeline |
| `labels/gold.csv` | 424 labels as hashes and positions, without text |
| `results/` | Dashboard and CSV tables |
