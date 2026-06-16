"""
scrape.py
Two data sources:

1) football-data.org  -> clean JSON results and fixtures for the World Cup.
   Free, reliable, no scraping. Needs a free API token in FOOTBALL_DATA_TOKEN.

2) FotMob via Playwright -> richer match stats (fouls, corners, cards, xG, referee)
   for the Matchup Lab. FotMob is a JS app, so we drive a real browser and read the
   data it loads. FotMob changes its structure often; the selectors / endpoint below
   are a starting point. Run this inside Claude Code with the Playwright MCP and let
   it adapt the extraction against the live page if the shape has drifted.

Scraping FotMob is against its terms of service for heavy use. Keep volume low and
personal; prefer the football-data.org API for anything it can give you.
"""
import os
import json
import datetime as dt

import requests

import config

FD_BASE = "https://api.football-data.org/v4"


# ---------------------------------------------------------------- football-data.org
def fetch_wc_matches():
    """Return all World Cup matches (finished + scheduled) as normalized dicts."""
    token = os.environ.get(config.FOOTBALL_DATA_TOKEN_ENV)
    if not token:
        print("No FOOTBALL_DATA_TOKEN set; skipping API fetch.")
        return []
    url = f"{FD_BASE}/competitions/{config.WC_COMPETITION_CODE}/matches"
    r = requests.get(url, headers={"X-Auth-Token": token}, timeout=30)
    r.raise_for_status()
    out = []
    for m in r.json().get("matches", []):
        ft = m.get("score", {}).get("fullTime", {})
        out.append({
            "date": m["utcDate"][:10],
            "home": config.canon(m["homeTeam"]["name"]),
            "away": config.canon(m["awayTeam"]["name"]),
            "stage": m.get("stage", "").replace("_", " ").title(),
            "status": m.get("status"),
            "home_goals": ft.get("home"),
            "away_goals": ft.get("away"),
            "neutral": True,  # World Cup: treat as neutral unless a host plays at home
        })
    return out


def split_results_fixtures(matches):
    results, fixtures = [], []
    for m in matches:
        if m["status"] == "FINISHED" and m["home_goals"] is not None:
            results.append(m)
        elif m["status"] in ("SCHEDULED", "TIMED"):
            fixtures.append(m)
    return results, fixtures


# ---------------------------------------------------------------- FotMob (Playwright)
def scrape_fotmob_match(match_id, page):
    """
    Pull match stats from FotMob for one match id, using an already-open Playwright page.
    Reads FotMob's internal matchDetails JSON from inside the browser context so the
    request carries the session's own headers (more robust than hitting the API blind).
    Returns {fouls, corners, homeYellows, awayYellows, referee, xg_home, xg_away} best effort.
    """
    api = f"https://www.fotmob.com/api/matchDetails?matchId={match_id}"
    page.goto(f"https://www.fotmob.com/match/{match_id}", wait_until="domcontentloaded")
    data = page.evaluate(
        """async (url) => { const r = await fetch(url); return await r.json(); }""", api
    )
    out = {"fouls": None, "corners": None, "homeYellows": None, "awayYellows": None,
           "referee": None, "xg_home": None, "xg_away": None}
    try:
        info = data.get("general", {})
        out["referee"] = (info.get("referee") or {}).get("text") or info.get("refereeName")
        # match stats live under content.stats; structure shifts, so search defensively
        stats_blocks = (data.get("content", {}).get("stats", {}) or {}).get("Periods", {})
        all_stats = []
        for period in stats_blocks.values():
            for grp in period.get("stats", []):
                all_stats.extend(grp.get("stats", []))

        def find(title):
            for s in all_stats:
                if title.lower() in str(s.get("title", "")).lower():
                    return s.get("stats")  # usually [home, away]
            return None

        fouls = find("Fouls")
        if fouls:
            out["fouls"] = _num(fouls[0]) + _num(fouls[1]) if len(fouls) == 2 else None
        corners = find("Corners")
        if corners:
            out["corners"] = _num(corners[0]) + _num(corners[1]) if len(corners) == 2 else None
        yc = find("Yellow")
        if yc and len(yc) == 2:
            out["homeYellows"], out["awayYellows"] = _num(yc[0]), _num(yc[1])
        xg = find("Expected goals")
        if xg and len(xg) == 2:
            out["xg_home"], out["xg_away"] = _num(xg[0]), _num(xg[1])
    except Exception as e:  # noqa
        print(f"  fotmob parse issue for {match_id}: {e}")
    return out


def _num(v):
    try:
        return float(str(v).replace("%", "").strip())
    except (ValueError, TypeError):
        return None


def scrape_fotmob_stats(match_ids):
    """Open one browser, loop match ids. Returns {match_id: stats}. Needs `playwright install chromium`."""
    from playwright.sync_api import sync_playwright
    results = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        for mid in match_ids:
            try:
                results[str(mid)] = scrape_fotmob_match(mid, page)
            except Exception as e:  # noqa
                print(f"  failed {mid}: {e}")
        browser.close()
    return results
