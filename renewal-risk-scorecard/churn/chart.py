"""One chart for the README: where the expected ARR loss comes from."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BAR = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def arr_lost_by_driver(playbook: pd.DataFrame, path: Path) -> pd.Series:
    """Attribute each at risk account's expected ARR loss to its primary (first) risk driver."""
    at_risk = playbook[playbook["risk_tier"] != "Low"].copy()
    at_risk["primary_driver"] = at_risk["top_risk_drivers"].str.split("; ").str[0]
    totals = at_risk.groupby("primary_driver")["arr_at_risk"].sum().sort_values()

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(totals) + 1.4), dpi=150)
    bars = ax.barh(totals.index, totals.values / 1e6, color=BAR, height=0.6)
    for bar, value in zip(bars, totals.values):
        ax.text(bar.get_width() + totals.max() / 1e6 * 0.01, bar.get_y() + bar.get_height() / 2,
                (f"${value / 1e6:.1f}M" if value >= 1e6 else f"${value / 1e3:,.0f}K"), va="center", fontsize=9, color=TEXT)

    ax.set_title("Expected ARR lost by primary risk driver", loc="left", fontsize=12, color=TEXT, pad=12)
    ax.set_xlabel("Expected ARR lost ($M), High and Medium risk accounts", fontsize=9, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlim(0, totals.max() / 1e6 * 1.15)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return totals
