"""
config.py
Central settings for the World Cup 2026 prediction pipeline.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

# Input / output files
RESULTS_CSV = DATA / "results.csv"          # historical international results (training data)
FIXTURES_CSV = DATA / "fixtures.csv"         # upcoming WC fixtures to predict
PREDICTIONS_JSON = ROOT / "predictions.json"  # the file the dashboard auto-fetches
MATCHSTATS_JSON = ROOT / "matchstats.json"    # scraped fouls/corners/cards for the Matchup Lab

# football-data.org (free API). Set the token in your environment:
#   export FOOTBALL_DATA_TOKEN="xxxx"
FOOTBALL_DATA_TOKEN_ENV = "FOOTBALL_DATA_TOKEN"
WC_COMPETITION_CODE = "WC"  # FIFA World Cup on football-data.org

# Model settings
DIXON_COLES_XI = 0.0018   # time-decay per day (~1yr half-life). Higher = forget faster.
ELO_K = 40                # World Cup carries high weight in Elo updates
ELO_HOME_ADV = 55         # Elo points for a genuine home side (skipped on neutral grounds)
ELO_SEED = 1500           # starting rating for an unseen team
FORM_WINDOW = 6           # matches used for rolling form features

# How many goals to enumerate when building a Dixon-Coles scoreline matrix
MAX_GOALS = 10

# Canonicalize team names so football-data.org, FotMob and your CSV agree.
# Map every alias -> the single name your dashboard uses.
TEAM_ALIASES = {
    "United States": "USA", "United States of America": "USA", "US": "USA",
    "Korea Republic": "South Korea", "Republic of Korea": "South Korea", "South Korea": "South Korea",
    "Korea DPR": "North Korea",
    "IR Iran": "Iran", "Iran (Islamic Republic of)": "Iran",
    "Türkiye": "Türkiye", "Turkey": "Türkiye",
    "Côte d'Ivoire": "Ivory Coast", "Cote d'Ivoire": "Ivory Coast", "Ivory Coast": "Ivory Coast",
    "Czech Republic": "Czechia", "Czechia": "Czechia",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina", "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "DR Congo": "DR Congo", "Congo DR": "DR Congo", "Democratic Republic of the Congo": "DR Congo",
    "Cabo Verde": "Cape Verde", "Cape Verde": "Cape Verde",
    "Curacao": "Curaçao", "Curaçao": "Curaçao",
    "Republic of Ireland": "Ireland",
    "China PR": "China",
}

def canon(name: str) -> str:
    if name is None:
        return name
    n = " ".join(str(name).strip().split())
    return TEAM_ALIASES.get(n, n)
