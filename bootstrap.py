"""
bootstrap.py
One-time setup: download a public dataset of international football results
(~47k matches since 1872, maintained by martj42) and save it as data/results.csv
in the column format the pipeline expects.

    python bootstrap.py

After this you have a real training set. Each matchday, pipeline.py folds in the
latest World Cup results on top of it.
"""
import pandas as pd
import config

SRC = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"


def main():
    print("Downloading international results history...")
    df = pd.read_csv(SRC)
    df = df.rename(columns={
        "home_team": "home", "away_team": "away",
        "home_score": "home_goals", "away_score": "away_goals",
    })
    df = df[["date", "home", "away", "home_goals", "away_goals", "neutral"]].copy()
    df["home"] = df["home"].map(config.canon)
    df["away"] = df["away"].map(config.canon)
    df = df.dropna(subset=["home_goals", "away_goals"])
    df.to_csv(config.RESULTS_CSV, index=False)
    print(f"Saved {len(df)} matches to {config.RESULTS_CSV}")


if __name__ == "__main__":
    main()
