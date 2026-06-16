"""
xgb_model.py
Elo ratings + rolling form features, fed to an XGBoost multiclass classifier
that outputs win / draw / loss probabilities.

Elo is computed in one chronological pass so each match is featured with the
ratings as they stood BEFORE kickoff (no leakage). The same pass keeps rolling
goals and points so we can build form features.
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import xgboost as xgb

import config


def _expected(rh, ra):
    return 1.0 / (1.0 + 10 ** (-(rh - ra) / 400.0))


def _mov(diff):
    d = abs(diff)
    if d <= 1:
        return 1.0
    if d == 2:
        return 1.5
    return (11.0 + d) / 8.0


class XGBModel:
    def __init__(self, form_window: int = config.FORM_WINDOW):
        self.form_window = form_window
        self.model = None
        self.elo = {}
        self.form = {}        # team -> deque of (points, gf, ga)
        self.cols = ["elo_diff", "elo_h", "elo_a", "home_adv",
                     "ppg_h", "ppg_a", "gf_h", "ga_h", "gf_a", "ga_a"]

    def _team_form(self, team):
        dq = self.form.get(team)
        if not dq:
            return 1.0, 1.2, 1.2  # neutral priors: ppg, gf, ga
        pts = np.mean([x[0] for x in dq])
        gf = np.mean([x[1] for x in dq])
        ga = np.mean([x[2] for x in dq])
        return pts, gf, ga

    def _row(self, home, away, neutral):
        rh = self.elo.get(config.canon(home), config.ELO_SEED)
        ra = self.elo.get(config.canon(away), config.ELO_SEED)
        ph, gfh, gah = self._team_form(config.canon(home))
        pa, gfa, gaa = self._team_form(config.canon(away))
        return [rh - ra, rh, ra, 0 if neutral else 1, ph, pa, gfh, gah, gfa, gaa]

    def _update(self, home, away, hg, ag, neutral):
        h, a = config.canon(home), config.canon(away)
        rh = self.elo.get(h, config.ELO_SEED)
        ra = self.elo.get(a, config.ELO_SEED)
        exp = _expected(rh + (0 if neutral else config.ELO_HOME_ADV), ra)
        score = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        delta = config.ELO_K * _mov(hg - ag) * (score - exp)
        self.elo[h] = rh + delta
        self.elo[a] = ra - delta
        self.form.setdefault(h, deque(maxlen=self.form_window)).append(
            (3 if hg > ag else 1 if hg == ag else 0, hg, ag))
        self.form.setdefault(a, deque(maxlen=self.form_window)).append(
            (3 if ag > hg else 1 if ag == hg else 0, ag, hg))

    def fit(self, df):
        df = df.dropna(subset=["home", "away", "home_goals", "away_goals"]).copy()
        df = df.sort_values("date")
        df["home"] = df["home"].map(config.canon)
        df["away"] = df["away"].map(config.canon)
        neutral_col = df["neutral"] if "neutral" in df.columns else pd.Series([False] * len(df))

        X, y = [], []
        self.elo, self.form = {}, {}
        for (_, r), neu in zip(df.iterrows(), neutral_col):
            X.append(self._row(r["home"], r["away"], bool(neu)))   # features BEFORE the match
            hg, ag = r["home_goals"], r["away_goals"]
            y.append(0 if hg > ag else 1 if hg == ag else 2)
            self._update(r["home"], r["away"], hg, ag, bool(neu))  # then update ratings/form

        X = np.array(X, dtype=float)
        y = np.array(y)
        self.model = xgb.XGBClassifier(
            objective="multi:softprob", num_class=3, n_estimators=300,
            max_depth=4, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, min_child_weight=3, eval_metric="mlogloss",
        )
        self.model.fit(X, y)
        return self

    def predict(self, home, away, neutral=True):
        x = np.array([self._row(home, away, neutral)], dtype=float)
        p = self.model.predict_proba(x)[0]
        return {"wdl": {"home": round(float(p[0]), 4), "draw": round(float(p[1]), 4), "away": round(float(p[2]), 4)}}

    def current_elo(self):
        return dict(sorted(self.elo.items(), key=lambda kv: -kv[1]))
