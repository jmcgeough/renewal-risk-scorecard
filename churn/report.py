"""Write the renewal risk report as Markdown, readable on GitHub or pasted into an email."""

import pandas as pd

from .model import FEATURE_LABELS


def money(x: float) -> str:
    return f"${x:,.0f}"


def to_markdown(metrics: dict, coefficients: pd.Series, fc: dict, playbook: pd.DataFrame) -> str:
    lines = [
        "# Renewal Risk Scorecard",
        "",
        f"**{fc['accounts']} accounts** renewing in the next 180 days, worth **{money(fc['renewing_arr'])}** in ARR.",
        "",
        "## Renewal forecast",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| ARR up for renewal | {money(fc['renewing_arr'])} |",
        f"| Expected renewed ARR | {money(fc['expected_renewed_arr'])} |",
        f"| Expected ARR lost | {money(fc['renewing_arr'] - fc['expected_renewed_arr'])} |",
        f"| Expected gross revenue retention | {fc['expected_gross_retention']:.1%} |",
        "",
        "## Risk tiers",
        "",
        "| Tier | Accounts | ARR | Expected ARR lost |",
        "|---|---|---|---|",
    ]
    for t, row in fc["by_tier"].iterrows():
        lines.append(f"| {t} | {int(row['accounts'])} | {money(row['arr'])} | {money(row['expected_arr_lost'])} |")

    lines += ["", "High risk: 50%+ chance of churn. Medium: 25 to 50%. Low: under 25%.", "",
              "## Act now: high risk accounts renewing within 90 days", "",
              "| Account | ARR | Days to renewal | Churn risk | Top risk drivers | Next step |", "|---|---|---|---|---|---|"]
    for _, r in fc["urgent_high_risk"].head(10).iterrows():
        lines.append(f"| {r['account_name']} ({r['account_id']}) | {money(r['arr'])} | {r['days_to_renewal']} | "
                     f"{min(r['churn_risk'], 0.99):.0%} | {r['top_risk_drivers']} | {r['recommended_action']} |")

    lines += ["", "## Most common risk drivers (High and Medium accounts)", "", "| Driver | Accounts |", "|---|---|"]
    lines += [f"| {d} | {c} |" for d, c in fc["top_drivers"].items()]

    lines += ["", "## Book of business by CSM", "",
              "| CSM | Accounts | ARR | High risk accounts | Expected ARR lost |", "|---|---|---|---|---|"]
    for csm, r in fc["by_csm"].iterrows():
        lines.append(f"| {csm} | {int(r['accounts'])} | {money(r['arr'])} | {int(r['high_risk'])} | {money(r['expected_arr_lost'])} |")

    lines += ["", "## Model performance (held out test set)", "",
              "| Metric | Logistic regression | Gradient boosting |", "|---|---|---|",
              f"| ROC AUC | {metrics['logistic_auc']} | {metrics['gradient_boosting_auc']} |",
              f"| Precision in top 20% riskiest | {metrics['logistic_precision_top20']:.0%} | {metrics['gradient_boosting_precision_top20']:.0%} |",
              "",
              f"Chosen model: **{metrics['chosen_model']}**. Baseline churn rate is {metrics['baseline_churn_rate']:.0%}, "
              f"so flagging the top 20% riskiest accounts finds churners **{metrics['lift_top20']}x** more often than picking at random.",
              "", "## What drives renewal", "", "| Signal | Effect on renewal odds |", "|---|---|"]
    for f, c in coefficients.sort_values().items():
        direction = "Raises" if c > 0 else "Lowers"
        lines.append(f"| {FEATURE_LABELS[f]} | {direction} ({c:+.2f}) |")
    lines += ["", "Coefficients are on standardized values, so larger numbers mean a bigger effect.", ""]
    return "\n".join(lines)
