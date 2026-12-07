"""Score upcoming renewals and write the scorecard.

Usage:
    python renewal_risk.py                                         uses the sample data
    python renewal_risk.py history.csv upcoming.csv                uses your own exports
    python renewal_risk.py history.csv upcoming.csv results_folder choose where results go
"""

import json
import sys
from pathlib import Path

import pandas as pd

from churn.chart import arr_lost_by_driver
from churn.model import driver_contributions, score, train
from churn.playbook import build_playbook, forecast
from churn.report import money, to_markdown

ROOT = Path(__file__).resolve().parent

OUTPUT_COLUMNS = [
    "account_id", "account_name", "csm_owner", "plan", "industry", "arr", "days_to_renewal",
    "renewal_probability", "churn_risk", "risk_tier", "arr_at_risk", "top_risk_drivers", "recommended_action",
]


def main() -> None:
    history_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "historical_renewals.csv"
    upcoming_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "upcoming_renewals.csv"
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    history = pd.read_csv(history_path)
    upcoming = pd.read_csv(upcoming_path)

    model = train(history)
    scored = score(model, upcoming)
    playbook = build_playbook(scored, driver_contributions(model, upcoming))
    fc = forecast(playbook)

    playbook[OUTPUT_COLUMNS].to_csv(out_dir / "renewal_playbook.csv", index=False)
    (out_dir / "renewal_scorecard.md").write_text(to_markdown(model.metrics, model.coefficients, fc, playbook), encoding="utf-8")
    arr_lost_by_driver(playbook, out_dir / "arr_lost_by_driver.png")
    (out_dir / "model_metrics.json").write_text(json.dumps(model.metrics, indent=2), encoding="utf-8")

    lost = fc["renewing_arr"] - fc["expected_renewed_arr"]
    high = fc["by_tier"].loc["High"]
    print(f"\nRenewal Risk Scorecard: {fc['accounts']} accounts, {money(fc['renewing_arr'])} ARR renewing")
    print(f"  Expected gross retention {fc['expected_gross_retention']:.1%}  |  expected ARR lost {money(lost)}")
    print(f"  High risk: {int(high['accounts'])} accounts, {money(high['arr'])} ARR  |  "
          f"{len(fc['urgent_high_risk'])} renew within 90 days")
    print(f"  Model: {model.name}, AUC {model.metrics['logistic_auc' if model.name.startswith('Log') else 'gradient_boosting_auc']}, "
          f"{model.metrics['lift_top20']}x lift in the top 20%")
    print(f"\nFull report: {out_dir / 'renewal_scorecard.md'}\n")


if __name__ == "__main__":
    main()
