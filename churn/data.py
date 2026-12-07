"""Generate a realistic, fictional SaaS customer dataset.

Two files are produced:
  data/historical_renewals.csv  past renewals with the outcome known (used to train the model)
  data/upcoming_renewals.csv    accounts renewing in the next 180 days (the ones we score)

The outcome is driven by the same signals a CSM watches: seat utilization, usage trend,
support pain, NPS, executive sponsorship, champion turnover and late payments.
A fixed seed makes every run identical, so the numbers in the README are reproducible.
"""

import numpy as np
import pandas as pd

SEED = 7
PLANS = {"Starter": (8_000, 25_000), "Growth": (25_000, 90_000), "Enterprise": (90_000, 400_000)}
INDUSTRIES = ["Healthcare", "Insurance", "Biotech", "Financial Services", "Retail", "Manufacturing", "Technology"]
CSMS = ["Alex Rivera", "Brooke Tan", "Chris Okoye", "Dana Whitfield"]
NAME_A = ["Summit", "Harbor", "Cedar", "Pacific", "Granite", "Bluefin", "Silverline", "Redwood",
          "Lakeshore", "Orchard", "Brightpath", "Northwind", "Ironwood", "Meridian", "Copperleaf", "Sierra"]
NAME_B = ["Health", "Labs", "Analytics", "Insurance", "Logistics", "Foods", "Systems", "Partners",
          "Diagnostics", "Benefits", "Group", "Therapeutics", "Capital", "Networks"]


def _accounts(n: int, rng: np.random.Generator, id_start: int) -> pd.DataFrame:
    plan = rng.choice(list(PLANS), size=n, p=[0.45, 0.38, 0.17])
    arr = np.array([rng.uniform(*PLANS[p]) for p in plan]).round(-2)
    seats = np.maximum(5, (arr / rng.uniform(600, 1100, n)).astype(int))

    # Hidden "health" drives most signals, so they move together the way they do in real life.
    health = rng.normal(0, 1, n)

    utilization = np.clip(0.62 + 0.17 * health + rng.normal(0, 0.12, n), 0.05, 1.0)
    active_seats = np.maximum(1, (seats * utilization).round()).astype(int)
    usage_trend = np.clip(0.02 + 0.14 * health + rng.normal(0, 0.12, n), -0.7, 0.6)
    logins = np.clip(14 + 6 * health + rng.normal(0, 4, n), 0, None).round(1)
    features = np.clip((5 + 1.8 * health + rng.normal(0, 1.4, n)).round(), 0, 10).astype(int)
    tickets = rng.poisson(np.clip(4 - 1.6 * health + 0.00002 * arr, 0.3, None))
    sev1 = rng.binomial(tickets, np.clip(0.08 - 0.04 * health, 0.01, 0.4))
    nps = np.clip((7.2 + 1.4 * health + rng.normal(0, 1.3, n)).round(), 0, 10).astype(int)
    exec_sponsor = rng.random(n) < np.clip(0.35 + 0.15 * health + np.where(plan == "Enterprise", 0.3, 0), 0.05, 0.95)
    champion_left = rng.random(n) < 0.12
    late_payment = rng.random(n) < np.clip(0.1 - 0.06 * health, 0.02, 0.4)
    tenure = rng.integers(3, 72, n)

    names = [f"{rng.choice(NAME_A)} {rng.choice(NAME_B)}" for _ in range(n)]
    return pd.DataFrame({
        "account_id": [f"ACC-{id_start + i:05d}" for i in range(n)],
        "account_name": names,
        "industry": rng.choice(INDUSTRIES, n),
        "plan": plan,
        "csm_owner": rng.choice(CSMS, n),
        "arr": arr,
        "seats_purchased": seats,
        "seats_active": active_seats,
        "seat_utilization": (active_seats / seats).round(3),
        "usage_trend_90d": usage_trend.round(3),
        "logins_per_user_30d": logins,
        "features_adopted": features,
        "support_tickets_90d": tickets,
        "sev1_tickets_90d": sev1,
        "nps_score": nps,
        "exec_sponsor": exec_sponsor,
        "champion_left": champion_left,
        "late_payment": late_payment,
        "tenure_months": tenure,
    })


def _renewal_probability(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    logit = (
        2.6
        + 3.2 * (df["seat_utilization"] - 0.6)
        + 3.5 * df["usage_trend_90d"]
        + 0.25 * (df["nps_score"] - 7)
        + 0.18 * (df["features_adopted"] - 5)
        - 0.12 * df["support_tickets_90d"]
        - 0.55 * df["sev1_tickets_90d"]
        + 0.7 * df["exec_sponsor"]
        - 1.3 * df["champion_left"]
        - 1.0 * df["late_payment"]
        + 0.012 * df["tenure_months"]
        + rng.normal(0, 0.5, len(df))
    )
    return 1 / (1 + np.exp(-logit))


def generate(n_history: int = 1800, n_upcoming: int = 250, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    history = _accounts(n_history, rng, 10000)
    history["renewed"] = (rng.random(n_history) < _renewal_probability(history, rng)).astype(int)
    upcoming = _accounts(n_upcoming, rng, 50000)
    upcoming["days_to_renewal"] = rng.integers(5, 180, n_upcoming)
    return history, upcoming


if __name__ == "__main__":
    from pathlib import Path

    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    hist, up = generate()
    hist.to_csv(out / "historical_renewals.csv", index=False)
    up.to_csv(out / "upcoming_renewals.csv", index=False)
    print(f"Wrote {len(hist)} historical and {len(up)} upcoming accounts to {out}")
    print(f"Historical renewal rate: {hist['renewed'].mean():.1%}")
