# Renewal Risk Scorecard

**Predict which customers will churn at renewal, explain why for each account, give the CSM a next step, and roll it all up into a renewal forecast in dollars.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-machine%20learning-F7931E) ![pandas](https://img.shields.io/badge/pandas-data-150458) ![tests](https://img.shields.io/badge/tests-8%20passing-brightgreen)

![Expected ARR lost by primary risk driver](output/arr_lost_by_driver.png)

## The business problem

Most churn is visible months before the renewal date. Usage drops, a champion leaves, a Sev 1 incident goes badly. But the signals live in different systems (product analytics, the support desk, NPS surveys, billing), and CSMs with 50+ accounts can't watch all of them.

The result: teams find out an account is at risk when the customer says no, and the renewal forecast is a gut call.

This project answers three questions every Customer Success and RevOps leader asks:

1. **Which renewals are at risk, and how much ARR is on the line?**
2. **Why is each account at risk?** Not just a score, but the specific signals behind it.
3. **What should the CSM do about it this week?**

## Results on the sample book of business

250 fictional accounts renewing in the next 180 days, $19.1M ARR, scored with a model trained on 1,800 past renewals.

```
Renewal Risk Scorecard: 250 accounts, $19,050,400 ARR renewing
  Expected gross retention 70.4%  |  expected ARR lost $5,632,411
  High risk: 49 accounts, $5,692,100 ARR  |  24 renew within 90 days
  Model: Logistic regression, AUC 0.903, 3.16x lift in the top 20%
```

**What a CSM sees** (from `output/renewal_scorecard.md`):

| Account | ARR | Days to renewal | Churn risk | Top risk drivers | Next step |
|---|---|---|---|---|---|
| Brightpath Therapeutics | $388,400 | 49 | 91% | Usage is declining; Recent Sev 1 incidents; Champion left the company | Book a usage review call to find what changed and remove blockers |
| Northwind Insurance | $387,000 | 67 | 83% | Low seat utilization; Usage is declining; High support volume | Run an adoption push and right size seats before the renewal conversation |
| Sierra Foods | $381,600 | 79 | 78% | Recent Sev 1 incidents; High support volume; Usage is declining | Escalate: exec apology, root cause summary and prevention plan |

**The takeaway for leadership:** $4.9M of the $5.6M expected loss sits in just 78 High and Medium risk accounts, and Sev 1 incidents are the single biggest driver. That points to a Support and Engineering fix, not just more CSM outreach.

## How it works

| Step | What happens |
|---|---|
| 1. Train | Learns from past renewals which signals separate customers who renewed from those who churned. |
| 2. Compare models | Tests an explainable model (logistic regression) against a stronger black box (gradient boosting) on a held out 25% of accounts. |
| 3. Score | Gives every upcoming renewal a renewal probability and a risk tier: High (50%+ churn risk), Medium (25 to 50%), Low (under 25%). |
| 4. Explain | Breaks each score into its drivers, so every at risk account shows the top 3 reasons in plain English. |
| 5. Recommend | Maps the main driver to a specific play (adoption push, exec sponsor, ticket escalation, and so on). |
| 6. Forecast | Rolls up expected renewed ARR, expected gross retention, ARR at risk by tier and by CSM, and a 90 day "act now" list. |

### Signals used

Seat utilization, 90 day usage trend, logins per user, features adopted, support tickets, Sev 1 tickets, NPS, executive sponsor, champion departure, late payments, and tenure.

## Model performance

Measured on 450 accounts the model never saw during training:

| Metric | Logistic regression | Gradient boosting |
|---|---|---|
| ROC AUC | **0.903** | 0.897 |
| Precision in the top 20% riskiest | **74%** | 73% |

The baseline churn rate is 24%. If a CSM team works the 20% of accounts the model flags as riskiest, 74% of them really are churn risks: **3.2x better than picking accounts at random.**

**Why logistic regression won:** the black box was no more accurate, and logistic regression can explain every prediction driver by driver. A CSM can't act on "the model says 83%." They can act on "usage is down and the champion left." The code switches to gradient boosting automatically only if it beats logistic regression by at least 0.02 AUC.

### What moves renewal odds

| Lowers renewal odds | Raises renewal odds |
|---|---|
| Sev 1 tickets (strongest) | Seat utilization (strongest) |
| Champion left | Usage trend |
| Support ticket volume | NPS score |
| Late payment | Executive sponsor |

## Output files

| File | Who uses it |
|---|---|
| `renewal_scorecard.md` | CS and RevOps leaders: forecast, risk tiers, act now list, CSM breakdown |
| `renewal_playbook.csv` | CSMs: every account with probability, tier, ARR at risk, drivers and next step, sorted by priority |
| `arr_lost_by_driver.png` | Leadership: where the expected loss comes from |
| `model_metrics.json` | Analysts: model comparison for tracking over time |

## Quick start

```bash
git clone https://github.com/jmcgeough/renewal-risk-scorecard.git
cd renewal-risk-scorecard
pip install -r requirements.txt

python renewal_risk.py                                   # run on the sample data
python renewal_risk.py history.csv upcoming.csv          # run on your own exports
python -m pytest                                         # run the tests
python -m churn.data                                     # regenerate the sample data
```

To use your own data, export past renewals (with a `renewed` column of 1 or 0) and upcoming renewals from your CRM and product analytics, using the column names in `data/historical_renewals.csv`.

## Project structure

```
renewal-risk-scorecard/
├── renewal_risk.py          # command line entry point
├── churn/
│   ├── data.py              # fictional sample data generator
│   ├── model.py             # training, model comparison, driver explanations
│   ├── playbook.py          # risk tiers, CSM actions, renewal forecast
│   ├── report.py            # Markdown scorecard
│   └── chart.py             # README chart
├── data/                    # sample data (fictional)
├── output/                  # generated results
└── tests/
```

## Design choices

* **Explainable over clever.** A slightly more accurate black box isn't worth it if a CSM can't tell the customer what to fix.
* **Prioritize by dollars, not just risk.** Accounts are sorted by expected ARR lost, so a 60% risk on $380K comes before a 95% risk on $15K.
* **Every score comes with a next step.** A risk list without actions just becomes another dashboard nobody opens.
* **Forecast in ARR, not accounts.** Leadership plans in dollars, so the output is expected renewed ARR and gross retention.

## Ideas for what's next

* Pull signals directly from Salesforce, Gainsight or HubSpot and product analytics on a weekly schedule
* Write the risk tier and drivers back to the CRM account record
* Track forecast accuracy against actual renewals each quarter
* Add expansion likelihood, so the same scorecard flags upsell opportunities

## About

Built by **Jake McGeough**, a GTM and sales operations professional with 9+ years across pharma, biotech and insurance, and a graduate of the MIT Professional Education Applied Data Science Program. This project combines the two: a real machine learning model, framed the way a renewals or CS Ops team actually works.

[LinkedIn](https://linkedin.com/in/jacob-mcgeough) · [More projects](https://github.com/jmcgeough)

*All accounts, companies and people in this repo are fictional.*

© 2026 Jacob McGeough. All rights reserved.
