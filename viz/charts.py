import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="darkgrid", palette="muted")

NBA_BLUE = "#1d428a"
NBA_RED = "#c8102e"

FEATURE_LABELS = {
    "W_PCT": "Win %",
    "PTS": "Pts/G",
    "FG_PCT": "FG%",
    "FG3_PCT": "3P%",
    "FT_PCT": "FT%",
    "REB": "Rebounds",
    "AST": "Assists",
    "TOV": "Turnovers",
    "STL": "Steals",
    "BLK": "Blocks",
    "PLUS_MINUS": "Net Rating",
}


def plot_win_probability(prob_t1: float, team1: str, team2: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 2))

    ax.barh(0, prob_t1, color=NBA_BLUE, height=0.6)
    ax.barh(0, 1 - prob_t1, left=prob_t1, color=NBA_RED, height=0.6)

    # Percentage labels inside bars
    if prob_t1 > 0.12:
        ax.text(prob_t1 / 2, 0, f"{prob_t1:.1%}",
                ha="center", va="center", fontsize=15, fontweight="bold", color="white")
    if (1 - prob_t1) > 0.12:
        ax.text(prob_t1 + (1 - prob_t1) / 2, 0, f"{1 - prob_t1:.1%}",
                ha="center", va="center", fontsize=15, fontweight="bold", color="white")

    ax.axvline(0.5, color="white", linestyle="--", linewidth=2, alpha=0.8)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=11)

    p1 = mpatches.Patch(color=NBA_BLUE, label=team1)
    p2 = mpatches.Patch(color=NBA_RED, label=team2)
    ax.legend(handles=[p1, p2], loc="upper center", bbox_to_anchor=(0.5, -0.5),
              ncol=2, frameon=False, fontsize=11)

    fig.tight_layout(pad=0.5)
    return fig


def plot_stat_comparison(t1: dict, t2: dict, team1: str, team2: str) -> plt.Figure:
    # Split into two panels to avoid mixed-scale issues (counts vs 0–1 decimals)
    count_feats = ["PTS", "REB", "AST", "TOV", "STL", "BLK", "PLUS_MINUS"]
    pct_feats = ["FG_PCT", "FG3_PCT", "FT_PCT"]

    fig, (ax_c, ax_p) = plt.subplots(1, 2, figsize=(14, 5),
                                      gridspec_kw={"width_ratios": [7, 3]})
    fig.suptitle("Regular Season Stats Comparison", fontsize=14, fontweight="bold", y=1.02)
    width = 0.35

    for ax, feats, ylabel, title in [
        (ax_c, count_feats, "Per-Game Value", "Counting Stats"),
        (ax_p, pct_feats, "Percentage (%)", "Shooting Efficiency"),
    ]:
        labels = [FEATURE_LABELS[f] for f in feats]
        x = np.arange(len(labels))

        vals1 = [t1[f] * (100 if f.endswith("_PCT") else 1) for f in feats]
        vals2 = [t2[f] * (100 if f.endswith("_PCT") else 1) for f in feats]

        bars1 = ax.bar(x - width / 2, vals1, width, label=team1, color=NBA_BLUE, alpha=0.88)
        bars2 = ax.bar(x + width / 2, vals2, width, label=team2, color=NBA_RED, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, pad=6)
        ax.legend(fontsize=9)
        ax.tick_params(axis="y", labelsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_feature_importance(coefs: dict[str, float]) -> plt.Figure:
    df = pd.DataFrame({
        "Feature": [FEATURE_LABELS.get(k, k) for k in coefs],
        "Coefficient": list(coefs.values()),
    }).sort_values("Coefficient")

    colors = [NBA_RED if c < 0 else NBA_BLUE for c in df["Coefficient"]]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(df["Feature"], df["Coefficient"], color=colors)
    ax.axvline(0, color="white", linewidth=1.2)
    ax.set_title("Feature Importance (Logistic Regression Coefficients)")
    ax.set_xlabel("Coefficient")
    fig.tight_layout()
    return fig


def plot_series_prediction(
    outcomes: list[dict], team1: str, team2: str, prob_t1: float
) -> plt.Figure:
    labels = [o["label"] for o in outcomes]
    p1_vals = [o["prob_t1"] * 100 for o in outcomes]
    p2_vals = [o["prob_t2"] * 100 for o in outcomes]

    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 5))

    bars1 = ax.bar(x - width / 2, p1_vals, width, label=team1, color=NBA_BLUE, alpha=0.88, zorder=3)
    bars2 = ax.bar(x + width / 2, p2_vals, width, label=team2, color=NBA_RED, alpha=0.88, zorder=3)

    # Value labels on every bar
    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.5:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4,
                        f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Gold outline on the single most-likely bar
    all_vals = p1_vals + p2_vals
    max_idx = int(np.argmax(all_vals))
    highlight = bars1[max_idx] if max_idx < 4 else bars2[max_idx - 4]
    highlight.set_edgecolor("#FFD700")
    highlight.set_linewidth(3)

    # Series win total callout
    p_t1_wins = sum(o["prob_t1"] for o in outcomes)
    p_t2_wins = sum(o["prob_t2"] for o in outcomes)
    series_winner = team1 if p_t1_wins >= p_t2_wins else team2
    series_pct = max(p_t1_wins, p_t2_wins)
    ax.set_title(
        f"Best-of-7 Series Probabilities  ·  {series_winner} win series {series_pct:.0%}",
        fontsize=13, fontweight="bold", pad=10,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"Series {l}\n({o['games']} games)" for l, o in zip(labels, outcomes)],
        fontsize=10,
    )
    ax.set_ylabel("Probability (%)", fontsize=11)
    ax.set_ylim(0, max(all_vals) * 1.28)
    ax.yaxis.grid(True, alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=10)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(X: np.ndarray, feature_names: list[str]) -> plt.Figure:
    labels = [FEATURE_LABELS.get(f, f) for f in feature_names]
    df = pd.DataFrame(X, columns=labels)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap (Training Data Differentials)")
    fig.tight_layout()
    return fig
