# World Cup 2026 Prediction Pipeline

Computes the two statistical tracks the dashboard can't run in the browser
(Dixon-Coles and XGBoost), on a real scraped/fetched dataset, and writes a
`predictions.json` that the dashboard auto-fetches. No hand-typed predictions.

You run this in Claude Code (or locally) once per matchday. It's one command.

```
bootstrap.py     download a historical international results training set (one time)
pipeline.py      the matchday command: fetch -> fit -> train -> predict -> predictions.json
config.py        team-name canonicalization + model settings
dixon_coles.py   Dixon-Coles maximum-likelihood model
xgb_model.py     Elo + form features + XGBoost classifier
scrape.py        football-data.org API + FotMob Playwright scraper
```

## Setup

```bash
pip install -r requirements.txt
playwright install chromium          # only needed for the FotMob scraper
python bootstrap.py                  # builds data/results.csv (~47k matches)
```

Get a free football-data.org token (https://www.football-data.org), then:

```bash
export FOOTBALL_DATA_TOKEN="your_token_here"
```

That token pulls the live World Cup results and fixtures. Without it the pipeline
still runs off `data/results.csv` and `data/fixtures.csv`, you just have to keep
fixtures up to date yourself.

## Run it each matchday

```bash
python pipeline.py
```

This folds the latest finished World Cup results into the training set, refits
Dixon-Coles, retrains XGBoost, predicts the upcoming fixtures, and writes
`predictions.json`. Then publish it:

```bash
git add predictions.json && git commit -m "predictions update" && git push
```

The dashboard reads the raw GitHub URL of that file. Raw GitHub allows
cross-origin reads, so the artifact can fetch it directly with no CORS wall.

## Driving the FotMob scraper from Claude Code

FotMob changes its page structure often, so the extraction in `scrape.py` is a
starting point. Open Claude Code in this folder (with the Playwright MCP added)
and use a prompt like:

> Run `scrape.scrape_fotmob_stats` for these match ids: [...]. If the stats come
> back empty, open one of the FotMob match pages with Playwright, inspect the JSON
> the page loads, and fix the field paths in `scrape.py` so fouls, corners, yellow
> cards, xG and the referee come through. Then re-run and save to matchstats.json.

That's the point of having Playwright in Claude Code: it can look at the live page
and repair the scraper when the site shifts, which I can't do blind.

## predictions.json contract

The dashboard matches each entry on `date` + `home` + `away` (canonical names) and
fills the Dixon-Coles and XGBoost columns.

```json
{
  "generatedAt": "2026-06-16T12:00:00Z",
  "source": "wc26-pipeline",
  "predictions": [
    {
      "date": "2026-06-16",
      "home": "Argentina",
      "away": "Algeria",
      "stage": "Group J",
      "dixon": { "wdl": {"home":0.62,"draw":0.23,"away":0.15},
                 "expGoals":2.7, "over25":0.55, "topScore":"2-0" },
      "xgb":   { "wdl": {"home":0.58,"draw":0.25,"away":0.17} }
    }
  ]
}
```

## Honest notes

- The historical set is the backbone. With `bootstrap.py` you get tens of thousands
  of internationals, which is enough to fit both models properly. Without it they
  will be weak.
- International football has far less signal than club football and the World Cup is
  only ~100 games, so expect modest, noisy edges. The dashboard scores both models
  against the Elo baseline so you can see whether they actually beat it.
- Scraping FotMob is against its terms of service for heavy use. Keep it low-volume
  and personal, and prefer the football-data.org API for anything it can provide.
- Team names must agree across sources. Add any mismatches you hit to `TEAM_ALIASES`
  in `config.py`.
