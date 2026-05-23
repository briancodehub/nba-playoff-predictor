import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import (
    CommonTeamRoster,
    LeagueDashPlayerStats,
    LeagueDashTeamStats,
    LeagueGameFinder,
)
from nba_api.stats.static import teams as nba_teams

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

FEATURE_COLS = [
    "W_PCT", "PTS", "FG_PCT", "FG3_PCT", "FT_PCT",
    "REB", "AST", "TOV", "STL", "BLK", "PLUS_MINUS",
]

_REQUEST_DELAY = 0.65  # seconds between nba_api calls


def fetch_team_stats(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    slug = season_type.replace(" ", "_")
    cache_path = CACHE_DIR / f"team_stats_{season}_{slug}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

    time.sleep(_REQUEST_DELAY)
    endpoint = LeagueDashTeamStats(
        season=season,
        season_type_all_star=season_type,
        per_mode_detailed="PerGame",
        timeout=30,
    )
    df = endpoint.get_data_frames()[0]
    df.to_csv(cache_path, index=False)
    return df


def fetch_playoff_games(season: str) -> pd.DataFrame:
    cache_path = CACHE_DIR / f"playoff_games_{season}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

    time.sleep(_REQUEST_DELAY)
    finder = LeagueGameFinder(
        season_nullable=season,
        season_type_nullable="Playoffs",
        league_id_nullable="00",
        timeout=30,
    )
    df = finder.get_data_frames()[0]
    df.to_csv(cache_path, index=False)
    return df


def fetch_team_roster(team_id: int, season: str) -> list[dict]:
    """Return [{player_id, name, position}, ...] for the team/season roster."""
    cache_path = CACHE_DIR / f"roster_v2_{team_id}_{season}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path).to_dict("records")

    time.sleep(_REQUEST_DELAY)
    endpoint = CommonTeamRoster(team_id=team_id, season=season, timeout=30)
    df = endpoint.get_data_frames()[0][["PLAYER_ID", "PLAYER", "POSITION"]]
    df = df.rename(columns={"PLAYER_ID": "player_id", "PLAYER": "name", "POSITION": "position"})
    df.to_csv(cache_path, index=False)
    return df.to_dict("records")


def fetch_player_stats(season: str) -> pd.DataFrame:
    """Per-game regular-season averages for all players (PLAYER_ID, PTS, REB, AST, etc.)."""
    cache_path = CACHE_DIR / f"player_stats_{season}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

    time.sleep(_REQUEST_DELAY)
    endpoint = LeagueDashPlayerStats(
        season=season,
        season_type_all_star="Regular Season",
        per_mode_detailed="PerGame",
        timeout=30,
    )
    df = endpoint.get_data_frames()[0]
    df.to_csv(cache_path, index=False)
    return df


def get_all_teams() -> list[dict]:
    return nba_teams.get_teams()
