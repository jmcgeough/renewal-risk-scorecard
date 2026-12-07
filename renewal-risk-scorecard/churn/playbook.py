"""Turn model output into something a CSM can act on this week."""

import pandas as pd

from .model import FEATURE_LABELS

TIERS = [(0.50, "High"), (0.25, "Medium"), (0.0, "Low")]

# What each risk driver means in plain English, and the play to run
PLAYS = {
    "seat_utilization": ("Low seat utilization", "Run an adoption push and right size seats before the renewal conversation"),
    "usage_trend_90d": ("Usage is declining", "Book a usage review call to find what changed and remove blockers"),
    "logins_per_user_30d": ("Users rarely log in", "Send role based enablement and set up in app guides"),
    "features_adopted": ("Few features adopted", "Run a workshop on the 2 or 3 features that fit their use case"),
    "support_tickets_90d": ("High support volume", "Review open tickets with Support and share a resolution plan"),
    "sev1_tickets_90d": ("Recent Sev 1 incidents", "Escalate: exec apology, root cause summary and prevention plan"),
    "nps_score": ("Low NPS", "Close the loop on their feedback with a call from the CSM manager"),
    "exec_sponsor": ("No executive sponsor", "Secure an exec sponsor and schedule an executive business review"),
    "champion_left": ("Champion left the company", "Map the new decision makers and re-establish a champion"),
    "late_payment": ("Late payment history", "Align with Finance and confirm budget and procurement timeline"),
    "tenure_months": ("New customer", "Run an onboarding health check and confirm the success plan"),
}


def tier(risk: float) -> str:
    for cutoff, label in TIERS:
        if risk >= cutoff:
            return label
    return "Low"


def build_playbook(scored: pd.DataFrame, contributions: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    out = scored.copy()
    out["risk_tier"] = out["churn_risk"].map(tier)
    reasons, actions = [], []
    for idx in out.index:
        negatives = contributions.loc[idx].sort_values()
        negatives = negatives[negatives < -0.1].head(top_n)
        reasons.append("; ".join(PLAYS[f][0] for f in negatives.index) or "No major risk signals")
        actions.append(PLAYS[negatives.index[0]][1] if len(negatives) else "Standard renewal motion; ask for expansion")
    out["top_risk_drivers"] = reasons
    out["recommended_action"] = actions
    # Prioritize by dollars at risk, then by urgency
    out["arr_at_risk"] = (out["arr"] * out["churn_risk"]).round(0)
    order = {"High": 0, "Medium": 1, "Low": 2}
    out = out.sort_values(by=["risk_tier", "arr_at_risk", "days_to_renewal"],
                          key=lambda s: s.map(order) if s.name == "risk_tier" else (-s if s.name == "arr_at_risk" else s))
    return out


def forecast(playbook: pd.DataFrame) -> dict:
    total = playbook["arr"].sum()
    expected = (playbook["arr"] * playbook["renewal_probability"]).sum()
    by_tier = (playbook.groupby("risk_tier")
               .agg(accounts=("account_id", "count"), arr=("arr", "sum"), expected_arr_lost=("arr_at_risk", "sum"))
               .reindex(["High", "Medium", "Low"]).fillna(0))
    by_csm = (playbook.groupby("csm_owner")
              .agg(accounts=("account_id", "count"), arr=("arr", "sum"),
                   high_risk=("risk_tier", lambda s: int((s == "High").sum())),
                   expected_arr_lost=("arr_at_risk", "sum"))
              .sort_values("expected_arr_lost", ascending=False))
    window_90 = playbook[(playbook["days_to_renewal"] <= 90) & (playbook["risk_tier"] == "High")]
    drivers = (playbook.loc[playbook["risk_tier"] != "Low", "top_risk_drivers"].str.split("; ").explode()
               .value_counts().drop("No major risk signals", errors="ignore"))
    return {
        "accounts": int(len(playbook)),
        "renewing_arr": float(total),
        "expected_renewed_arr": float(expected),
        "expected_gross_retention": float(expected / total) if total else 0.0,
        "by_tier": by_tier,
        "by_csm": by_csm,
        "urgent_high_risk": window_90,
        "top_drivers": drivers.head(6),
    }
