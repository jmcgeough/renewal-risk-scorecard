# Renewal Risk Scorecard

**250 accounts** renewing in the next 180 days, worth **$19,050,400** in ARR.

## Renewal forecast

| Metric | Value |
|---|---|
| ARR up for renewal | $19,050,400 |
| Expected renewed ARR | $13,417,989 |
| Expected ARR lost | $5,632,411 |
| Expected gross revenue retention | 70.4% |

## Risk tiers

| Tier | Accounts | ARR | Expected ARR lost |
|---|---|---|---|
| High | 49 | $5,692,100 | $4,306,221 |
| Medium | 29 | $1,491,600 | $549,953 |
| Low | 172 | $11,866,700 | $776,243 |

High risk: 50%+ chance of churn. Medium: 25 to 50%. Low: under 25%.

## Act now: high risk accounts renewing within 90 days

| Account | ARR | Days to renewal | Churn risk | Top risk drivers | Next step |
|---|---|---|---|---|---|
| Brightpath Therapeutics (ACC-50106) | $388,400 | 49 | 91% | Usage is declining; Recent Sev 1 incidents; Champion left the company | Book a usage review call to find what changed and remove blockers |
| Northwind Insurance (ACC-50204) | $387,000 | 67 | 83% | Low seat utilization; Usage is declining; High support volume | Run an adoption push and right size seats before the renewal conversation |
| Sierra Foods (ACC-50152) | $381,600 | 79 | 78% | Recent Sev 1 incidents; High support volume; Usage is declining | Escalate: exec apology, root cause summary and prevention plan |
| Summit Analytics (ACC-50178) | $274,800 | 6 | 99% | Recent Sev 1 incidents; Low seat utilization; Usage is declining | Escalate: exec apology, root cause summary and prevention plan |
| Pacific Labs (ACC-50043) | $380,300 | 32 | 69% | High support volume; Usage is declining; Late payment history | Review open tickets with Support and share a resolution plan |
| Pacific Logistics (ACC-50183) | $261,500 | 80 | 96% | Recent Sev 1 incidents; Usage is declining; Low seat utilization | Escalate: exec apology, root cause summary and prevention plan |
| Sierra Group (ACC-50154) | $168,400 | 79 | 60% | Usage is declining; Low seat utilization; Recent Sev 1 incidents | Book a usage review call to find what changed and remove blockers |
| Meridian Health (ACC-50143) | $81,600 | 56 | 89% | Low seat utilization; Usage is declining; Champion left the company | Run an adoption push and right size seats before the renewal conversation |
| Granite Foods (ACC-50056) | $106,000 | 6 | 62% | Low seat utilization; Late payment history; New customer | Run an adoption push and right size seats before the renewal conversation |
| Summit Diagnostics (ACC-50163) | $50,800 | 49 | 99% | Low seat utilization; Usage is declining; Low NPS | Run an adoption push and right size seats before the renewal conversation |

## Most common risk drivers (High and Medium accounts)

| Driver | Accounts |
|---|---|
| Usage is declining | 53 |
| Low seat utilization | 47 |
| Recent Sev 1 incidents | 36 |
| Low NPS | 24 |
| High support volume | 18 |
| Champion left the company | 16 |

## Book of business by CSM

| CSM | Accounts | ARR | High risk accounts | Expected ARR lost |
|---|---|---|---|---|
| Dana Whitfield | 70 | $5,347,500 | 13 | $1,918,665 |
| Alex Rivera | 69 | $5,092,500 | 12 | $1,553,546 |
| Chris Okoye | 60 | $5,133,900 | 17 | $1,198,434 |
| Brooke Tan | 51 | $3,476,500 | 7 | $961,772 |

## Model performance (held out test set)

| Metric | Logistic regression | Gradient boosting |
|---|---|---|
| ROC AUC | 0.903 | 0.897 |
| Precision in top 20% riskiest | 74% | 73% |

Chosen model: **Logistic regression**. Baseline churn rate is 24%, so flagging the top 20% riskiest accounts finds churners **3.16x** more often than picking at random.

## What drives renewal

| Signal | Effect on renewal odds |
|---|---|
| Sev 1 tickets | Lowers (-0.64) |
| Champion left | Lowers (-0.37) |
| Support tickets | Lowers (-0.34) |
| Late payment | Lowers (-0.26) |
| Logins per user | Raises (+0.03) |
| Tenure | Raises (+0.25) |
| Features adopted | Raises (+0.32) |
| Executive sponsor | Raises (+0.34) |
| NPS score | Raises (+0.42) |
| Usage trend (90 days) | Raises (+0.72) |
| Seat utilization | Raises (+0.73) |

Coefficients are on standardized values, so larger numbers mean a bigger effect.
