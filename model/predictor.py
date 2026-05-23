from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).parent / "playoff_predictor.joblib"


def train_model(X: np.ndarray, y: np.ndarray) -> tuple[Pipeline, dict]:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")

    pipeline.fit(X, y)
    joblib.dump(pipeline, MODEL_PATH)

    return pipeline, {"cv_accuracy": float(scores.mean()), "cv_std": float(scores.std())}


def load_model() -> Pipeline | None:
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def predict_matchup(model: Pipeline, features: np.ndarray) -> float:
    """Return P(team1 wins) given a (1, n_features) differential feature vector."""
    return float(model.predict_proba(features)[0][1])


def get_feature_coefficients(model: Pipeline, feature_names: list[str]) -> dict[str, float]:
    lr: LogisticRegression = model.named_steps["lr"]
    return dict(zip(feature_names, lr.coef_[0].tolist()))


def series_probabilities(p: float) -> list[dict]:
    """Return probability of each best-of-7 outcome given per-game win prob p."""
    from math import comb
    q = 1 - p
    outcomes = []
    for k in range(4):          # k = losses for winner (0, 1, 2, 3)
        p1 = comb(3 + k, k) * (p ** 4) * (q ** k)
        p2 = comb(3 + k, k) * (q ** 4) * (p ** k)
        outcomes.append({"label": f"4–{k}", "games": 4 + k, "prob_t1": p1, "prob_t2": p2})
    return outcomes


def simulate_series(
    p: float,
    t1_pts: float,
    t2_pts: float,
) -> list[dict]:
    """Simulate a best-of-7 series game by game with randomised scores.

    Uses no fixed seed so results differ on every call.
    Each game score is drawn from N(avg_pts ± home_edge, sigma=10),
    clamped to a realistic NBA range, and winner is always the higher scorer.
    """
    wins = [0, 0]
    games = []

    while wins[0] < 4 and wins[1] < 4:
        game_num = len(games) + 1
        t1_wins_game = np.random.random() < p

        if t1_wins_game:
            raw_t1 = int(np.random.normal(t1_pts + 4, 10))
            raw_t2 = int(np.random.normal(t2_pts - 4, 10))
            wins[0] += 1
        else:
            raw_t1 = int(np.random.normal(t1_pts - 4, 10))
            raw_t2 = int(np.random.normal(t2_pts + 4, 10))
            wins[1] += 1

        # Clamp to realistic NBA scoring range
        t1_score = max(85, min(145, raw_t1))
        t2_score = max(85, min(145, raw_t2))

        # Guarantee the right team wins; avoid ties
        if t1_wins_game and t1_score <= t2_score:
            t1_score = t2_score + np.random.randint(1, 9)
        elif not t1_wins_game and t2_score <= t1_score:
            t2_score = t1_score + np.random.randint(1, 9)

        games.append({
            "game": game_num,
            "t1_score": int(t1_score),
            "t2_score": int(t2_score),
            "t1_wins": t1_wins_game,
            "t1_wins_total": wins[0],
            "t2_wins_total": wins[1],
        })

    return games


def _distribute_pts(total: int, weights: np.ndarray) -> np.ndarray:
    """Randomly distribute `total` points across players using given weights."""
    raw = np.random.multinomial(total, weights / weights.sum())
    return raw


def simulate_box_score(
    players1: list[str],
    players2: list[str],
    t1_score: int,
    t2_score: int,
    t1_avg: dict,
    t2_avg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return simulated per-player box scores for both teams in one game.

    Uses each team's season-average REB/AST/STL/BLK/TOV to scale
    per-player distributions; points are distributed via exponential usage weights.
    t1_avg / t2_avg are team stat dicts with keys matching FEATURE_COLS.
    """

    def make_box(players: list[dict], team_score: int, avg: dict) -> pd.DataFrame:
        n = min(len(players), 12)
        roster = players[:n]

        # Exponential usage: first player = star
        usage = np.random.exponential(1.0, n)
        usage = np.sort(usage)[::-1]
        usage = usage / usage.sum()

        pts_arr = _distribute_pts(team_score, usage)

        # Minutes proportional to usage, clamped
        mins_arr = np.clip((usage * 240).astype(int), 4, 42)

        rows = []
        for i, p in enumerate(roster):
            name = p["name"] if isinstance(p, dict) else p
            pid  = p.get("player_id", 0) if isinstance(p, dict) else 0
            pts = int(pts_arr[i])
            mins = int(mins_arr[i])

            # FT: ~20% of points
            ft_pts = max(0, int(np.random.normal(pts * 0.20, 1)))
            ftm = ft_pts
            fta = max(ftm, ftm + np.random.randint(0, 3))

            # 3-pointers: ~25% of field goal points
            fg_pts = max(0, pts - ft_pts)
            fg3m = max(0, int(np.random.normal(fg_pts * 0.12, 0.8)))
            fg3a = max(fg3m, fg3m + np.random.randint(0, 3))

            # 2-pointers: remainder
            fg2_pts = max(0, fg_pts - fg3m * 3)
            fg2m = fg2_pts // 2
            fg2a = max(fg2m, int(fg2m / max(0.45, np.random.uniform(0.38, 0.56))))

            fgm = fg2m + fg3m
            fga = fg2a + fg3a

            # Other stats scaled by usage share
            reb = max(0, int(np.random.normal(avg.get("REB", 44) * usage[i], 1.5)))
            ast = max(0, int(np.random.normal(avg.get("AST", 25) * usage[i], 1.2)))
            stl = max(0, np.random.poisson(max(0.05, avg.get("STL", 8) * usage[i])))
            blk = max(0, np.random.poisson(max(0.05, avg.get("BLK", 5) * usage[i])))
            tov = max(0, np.random.poisson(max(0.05, avg.get("TOV", 14) * usage[i])))

            rows.append({
                "player_id": int(pid),
                "Player": name,
                "MIN": mins,
                "PTS": pts,
                "REB": reb,
                "AST": ast,
                "STL": stl,
                "BLK": blk,
                "TOV": tov,
                "FG": f"{fgm}/{fga}",
                "3P": f"{fg3m}/{fg3a}",
                "FT": f"{ftm}/{fta}",
            })

        df = pd.DataFrame(rows)
        # Totals row
        totals = {
            "player_id": 0,
            "Player": "TEAM",
            "MIN": 240,
            "PTS": team_score,
            "REB": df["REB"].sum(),
            "AST": df["AST"].sum(),
            "STL": df["STL"].sum(),
            "BLK": df["BLK"].sum(),
            "TOV": df["TOV"].sum(),
            "FG": f"{df['FG'].apply(lambda x: int(x.split('/')[0])).sum()}/{df['FG'].apply(lambda x: int(x.split('/')[1])).sum()}",
            "3P": f"{df['3P'].apply(lambda x: int(x.split('/')[0])).sum()}/{df['3P'].apply(lambda x: int(x.split('/')[1])).sum()}",
            "FT": f"{df['FT'].apply(lambda x: int(x.split('/')[0])).sum()}/{df['FT'].apply(lambda x: int(x.split('/')[1])).sum()}",
        }
        return pd.concat([df, pd.DataFrame([totals])], ignore_index=True)

    df1 = make_box(players1, t1_score, t1_avg)
    df2 = make_box(players2, t2_score, t2_avg)
    return df1, df2
