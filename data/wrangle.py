from __future__ import annotations

import numpy as np
import pandas as pd

from data.fetch import FEATURE_COLS, fetch_playoff_games, fetch_team_stats

DEFAULT_TRAIN_SEASONS = [
    "2015-16", "2016-17", "2017-18", "2018-19", "2019-20",
    "2020-21", "2021-22", "2022-23", "2023-24", "2024-25",
]


def build_training_data(seasons: list[str] = DEFAULT_TRAIN_SEASONS):
    """Return (X, y) arrays built from historical playoff game results."""
    records: list[tuple[np.ndarray, int]] = []

    for season in seasons:
        team_stats = fetch_team_stats(season)
        playoff_games = fetch_playoff_games(season)

        if playoff_games.empty:
            continue

        # Fill nulls so arithmetic stays clean
        team_stats[FEATURE_COLS] = team_stats[FEATURE_COLS].fillna(0.0)
        stats_map: dict[int, np.ndarray] = {
            int(row["TEAM_ID"]): row[FEATURE_COLS].to_numpy(dtype=float)
            for _, row in team_stats.iterrows()
        }

        for game_id, group in playoff_games.groupby("GAME_ID"):
            winners = group[group["WL"] == "W"]
            losers = group[group["WL"] == "L"]

            if len(winners) != 1 or len(losers) != 1:
                continue

            w_id = int(winners.iloc[0]["TEAM_ID"])
            l_id = int(losers.iloc[0]["TEAM_ID"])

            if w_id not in stats_map or l_id not in stats_map:
                continue

            w_vec = stats_map[w_id]
            l_vec = stats_map[l_id]

            # Two symmetric records per game for balanced training
            records.append((w_vec - l_vec, 1))
            records.append((l_vec - w_vec, 0))

    if not records:
        raise ValueError(
            f"No training data found for seasons: {seasons}. "
            "The playoff data may not be available yet for these seasons."
        )

    X = np.vstack([r[0] for r in records])
    y = np.array([r[1] for r in records])
    return X, y


def get_team_stats_row(team_id: int, stats_df: pd.DataFrame) -> dict | None:
    row = stats_df[stats_df["TEAM_ID"] == team_id]
    if row.empty:
        return None
    return row.iloc[0][FEATURE_COLS].fillna(0.0).infer_objects(copy=False).to_dict()


def matchup_features(team1_stats: dict, team2_stats: dict) -> np.ndarray:
    diff = np.array([team1_stats[c] - team2_stats[c] for c in FEATURE_COLS])
    return diff.reshape(1, -1)
