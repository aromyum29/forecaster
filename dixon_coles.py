"""
dixon_coles.py
A proper Dixon-Coles model: team attack/defence strengths, home advantage,
the low-score (rho) correction, and exponential time decay on older matches.

Fits by maximum likelihood. Predicts a full scoreline matrix and collapses it
into win/draw/loss, expected goals, over 2.5 and the single likeliest score.
"""
import numpy as np
from math import factorial
from scipy.optimize import minimize
from scipy.special import gammaln

import config


class DixonColes:
    def __init__(self, xi: float = config.DIXON_COLES_XI):
        self.xi = xi
        self.teams = []
        self.idx = {}
        self.attack = {}
        self.defence = {}
        self.rho = 0.0
        self.hfa = 0.25
        self._mean_def = 0.0

    # ---- likelihood ----
    @staticmethod
    def _tau(gh, ga, lam, mu, rho):
        tau = np.ones_like(lam, dtype=float)
        m = (gh == 0) & (ga == 0); tau[m] = 1.0 - lam[m] * mu[m] * rho
        m = (gh == 0) & (ga == 1); tau[m] = 1.0 + lam[m] * rho
        m = (gh == 1) & (ga == 0); tau[m] = 1.0 + mu[m] * rho
        m = (gh == 1) & (ga == 1); tau[m] = 1.0 - rho
        return tau

    def _unpack(self, params, n):
        # attack has n-1 free params; the nth is fixed by sum(attack)=0 for identifiability
        atk = np.empty(n)
        atk[: n - 1] = params[: n - 1]
        atk[n - 1] = -params[: n - 1].sum()
        dfc = params[n - 1 : 2 * n - 1]
        rho = params[2 * n - 1]
        hfa = params[2 * n]
        return atk, dfc, rho, hfa

    def _nll(self, params, n, ih, ia, gh, ga, w, neutral):
        atk, dfc, rho, hfa = self._unpack(params, n)
        lam = np.exp(atk[ih] + dfc[ia] + hfa * (1.0 - neutral))
        mu = np.exp(atk[ia] + dfc[ih])
        lam = np.clip(lam, 1e-6, 30)
        mu = np.clip(mu, 1e-6, 30)
        ll = (gh * np.log(lam) - lam - gammaln(gh + 1.0)) + (ga * np.log(mu) - mu - gammaln(ga + 1.0))
        tau = self._tau(gh, ga, lam, mu, rho)
        ll = ll + np.log(np.clip(tau, 1e-9, None))
        return -np.sum(w * ll)

    # ---- fit ----
    def fit(self, df):
        """df columns: home, away, home_goals, away_goals, date (datetime), neutral (bool)."""
        df = df.dropna(subset=["home", "away", "home_goals", "away_goals"]).copy()
        df["home"] = df["home"].map(config.canon)
        df["away"] = df["away"].map(config.canon)
        self.teams = sorted(set(df["home"]) | set(df["away"]))
        self.idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)

        ih = df["home"].map(self.idx).to_numpy()
        ia = df["away"].map(self.idx).to_numpy()
        gh = df["home_goals"].to_numpy(dtype=float)
        ga = df["away_goals"].to_numpy(dtype=float)
        neutral = df.get("neutral", False)
        neutral = np.asarray(neutral, dtype=float) if hasattr(neutral, "__len__") else np.zeros(len(df))

        # time-decay weights relative to the most recent match
        days = (df["date"].max() - df["date"]).dt.days.to_numpy().astype(float)
        w = np.exp(-self.xi * days)

        x0 = np.concatenate([np.zeros(n - 1), np.zeros(n), [-0.05], [0.25]])
        res = minimize(
            self._nll, x0, args=(n, ih, ia, gh, ga, w, neutral),
            method="L-BFGS-B", options={"maxiter": 500},
        )
        atk, dfc, rho, hfa = self._unpack(res.x, n)
        self.attack = {t: atk[i] for t, i in self.idx.items()}
        self.defence = {t: dfc[i] for t, i in self.idx.items()}
        self.rho = float(rho)
        self.hfa = float(hfa)
        self._mean_def = float(np.mean(dfc))
        return self

    # ---- predict ----
    def _strength(self, team):
        team = config.canon(team)
        a = self.attack.get(team, 0.0)              # unseen team -> neutral attack
        d = self.defence.get(team, self._mean_def)  # unseen team -> average defence
        return a, d

    def predict(self, home, away, neutral=True):
        ah, dh = self._strength(home)
        aa, da = self._strength(away)
        lam = np.exp(ah + da + (0.0 if neutral else self.hfa))
        mu = np.exp(aa + dh)
        lam, mu = min(lam, 8.0), min(mu, 8.0)

        mx = config.MAX_GOALS
        i = np.arange(mx + 1)
        fact = np.array([factorial(int(k)) for k in i], dtype=float)
        ph = np.exp(-lam) * lam ** i / fact
        pa = np.exp(-mu) * mu ** i / fact
        M = np.outer(ph, pa)
        # apply DC correction to the four low-score cells
        M[0, 0] *= 1.0 - lam * mu * self.rho
        M[0, 1] *= 1.0 + lam * self.rho
        M[1, 0] *= 1.0 + mu * self.rho
        M[1, 1] *= 1.0 - self.rho
        M = np.clip(M, 0, None)
        M /= M.sum()

        home_w = np.tril(M, -1).sum()
        draw = np.trace(M)
        away_w = np.triu(M, 1).sum()
        over = 1.0 - sum(M[a, b] for a in range(mx + 1) for b in range(mx + 1) if a + b <= 2)
        bi = np.unravel_index(np.argmax(M), M.shape)

        return {
            "wdl": {"home": round(float(home_w), 4), "draw": round(float(draw), 4), "away": round(float(away_w), 4)},
            "expGoals": round(float(lam + mu), 2),
            "over25": round(float(over), 4),
            "topScore": f"{bi[0]}-{bi[1]}",
        }
