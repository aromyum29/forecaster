"""
pipeline.py
The single entrypoint you run each matchday (in Claude Code, or locally):

    python pipeline.py

Steps:
  1. Load historical international results from data/results.csv (your training set).
  2. Pull the latest World Cup results + upcoming fixtures from football-data.org,
     fold finished results into the training set so the models keep learning.
  3. Fit Dixon-Coles and train XGBoost on the combined history.
  4. Predict every upcoming fixture with both models.
  5. Write predictions.json (the file the dashboard auto-fetches).

Then commit predictions.json to your public GitHub repo (see README).
"""
import json
import datetime as dt

import pandas as pd

import config
from dixon_coles import DixonColes
from xgb_model import XGBModel
import scrape


def load_history():
    if config.RESULTS_CSV.exists():
        df = pd.read_csv(config.RESULTS_CSV)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        if "neutral" not in df.columns:
            df["neutral"] = False
        df["home"] = df["home"].map(config.canon)
        df["away"] = df["away"].map(config.canon)
        return df.dropna(subset=["date", "home", "away", "home_goals", "away_goals"])
    print("No data/results.csv found. See README for how to bootstrap the training set.")
    return pd.DataFrame(columns=["date", "home", "away", "home_goals", "away_goals", "neutral"])


def merge_results(history, api_results):
    if not api_results:
        return history
    add = pd.DataFrame(api_results)
    add["date"] = pd.to_datetime(add["date"], errors="coerce")
    add = add[["date", "home", "away", "home_goals", "away_goals", "neutral"]]
    merged = pd.concat([history, add], ignore_index=True)
    merged = merged.drop_duplicates(subset=["date", "home", "away"], keep="last")
    return merged.sort_values("date")


def get_fixtures(api_fixtures):
    if api_fixtures:
        return api_fixtures
    if config.FIXTURES_CSV.exists():
        df = pd.read_csv(config.FIXTURES_CSV)
        return df.to_dict("records")
    return []


def main():
    history = load_history()
    api_matches = scrape.fetch_wc_matches()
    api_results, api_fixtures = scrape.split_results_fixtures(api_matches)
    history = merge_results(history, api_results)

    if len(history) < 50:
        print(f"Only {len(history)} historical matches. Models will be weak until you "
              f"load a proper results.csv (see README).")
    if history.empty:
        print("No training data; aborting.")
        return

    print(f"Training on {len(history)} matches...")
    dc = DixonColes().fit(history)
    xgbm = XGBModel().fit(history)

    fixtures = get_fixtures(api_fixtures)
    print(f"Predicting {len(fixtures)} upcoming fixtures...")

    preds = []
    for f in fixtures:
        home, away = config.canon(f["home"]), config.canon(f["away"])
        neutral = bool(f.get("neutral", True))
        preds.append({
            "date": str(f.get("date", "")),
            "home": home,
            "away": away,
            "stage": f.get("stage", "Group"),
            "dixon": dc.predict(home, away, neutral),
            "xgb": xgbm.predict(home, away, neutral),
        })

    out = {
        "generatedAt": dt.datetime.utcnow().isoformat() + "Z",
        "source": "wc26-pipeline",
        "predictions": preds,
    }
    config.PREDICTIONS_JSON.write_text(json.dumps(out, indent=2))
    print(f"Wrote {config.PREDICTIONS_JSON} ({len(preds)} fixtures).")
    print("Now commit it: git add predictions.json && git commit -m update && git push")


if __name__ == "__main__":
    main()
