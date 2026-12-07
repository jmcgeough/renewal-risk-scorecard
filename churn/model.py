"""Train and evaluate the renewal model.

Two models are compared on a held out test set:
  * Logistic regression: simple, and every prediction can be explained driver by driver
  * Gradient boosting: a stronger "black box" benchmark

If the black box is not meaningfully better, we keep logistic regression, because a CSM
needs to know WHY an account is at risk, not just that it is.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "seat_utilization", "usage_trend_90d", "logins_per_user_30d", "features_adopted",
    "support_tickets_90d", "sev1_tickets_90d", "nps_score", "exec_sponsor",
    "champion_left", "late_payment", "tenure_months",
]

# Readable names for the scorecard and the README
FEATURE_LABELS = {
    "seat_utilization": "Seat utilization",
    "usage_trend_90d": "Usage trend (90 days)",
    "logins_per_user_30d": "Logins per user",
    "features_adopted": "Features adopted",
    "support_tickets_90d": "Support tickets",
    "sev1_tickets_90d": "Sev 1 tickets",
    "nps_score": "NPS score",
    "exec_sponsor": "Executive sponsor",
    "champion_left": "Champion left",
    "late_payment": "Late payment",
    "tenure_months": "Tenure",
}

MIN_AUC_GAIN_FOR_BLACK_BOX = 0.02


@dataclass
class TrainedModel:
    pipeline: object
    name: str
    metrics: dict
    coefficients: pd.Series
    train_means: pd.Series


def _matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES].astype(float)


def precision_at_top(y_true: np.ndarray, risk: np.ndarray, share: float = 0.2) -> float:
    """Of the accounts we would flag (top 20% riskiest), what share actually churned?"""
    k = max(1, int(len(risk) * share))
    top = np.argsort(-risk)[:k]
    return float((y_true[top] == 0).mean())


def train(history: pd.DataFrame, seed: int = 7) -> TrainedModel:
    X, y = _matrix(history), history["renewed"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)

    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    boosted = GradientBoostingClassifier(random_state=seed)
    logistic.fit(X_train, y_train)
    boosted.fit(X_train, y_train)

    p_log = logistic.predict_proba(X_test)[:, 1]
    p_gb = boosted.predict_proba(X_test)[:, 1]
    auc_log, auc_gb = roc_auc_score(y_test, p_log), roc_auc_score(y_test, p_gb)

    churn_rate = float((y_test == 0).mean())
    metrics = {
        "test_accounts": int(len(y_test)),
        "baseline_churn_rate": round(churn_rate, 3),
        "logistic_auc": round(auc_log, 3),
        "gradient_boosting_auc": round(auc_gb, 3),
        "logistic_precision_top20": round(precision_at_top(y_test, 1 - p_log), 3),
        "gradient_boosting_precision_top20": round(precision_at_top(y_test, 1 - p_gb), 3),
    }

    use_black_box = auc_gb - auc_log >= MIN_AUC_GAIN_FOR_BLACK_BOX
    chosen = boosted if use_black_box else logistic
    metrics["chosen_model"] = "Gradient boosting" if use_black_box else "Logistic regression"
    metrics["lift_top20"] = round(metrics[("gradient_boosting" if use_black_box else "logistic") + "_precision_top20"] / churn_rate, 2)

    # Refit the chosen model on all history before scoring upcoming renewals
    chosen.fit(X, y)
    if use_black_box:
        coefs = pd.Series(chosen.feature_importances_, index=FEATURES)
    else:
        coefs = pd.Series(chosen[-1].coef_[0], index=FEATURES)
    return TrainedModel(chosen, metrics["chosen_model"], metrics, coefs, X.mean())


def score(model: TrainedModel, accounts: pd.DataFrame) -> pd.DataFrame:
    out = accounts.copy()
    out["renewal_probability"] = model.pipeline.predict_proba(_matrix(accounts))[:, 1].round(3)
    out["churn_risk"] = (1 - out["renewal_probability"]).round(3)
    return out


def driver_contributions(model: TrainedModel, accounts: pd.DataFrame) -> pd.DataFrame:
    """Per account, how much each feature pushes renewal odds up (+) or down (−).

    For logistic regression this is exact: coefficient times the account's standardized value.
    """
    X = _matrix(accounts)
    if model.name == "Logistic regression":
        scaler = model.pipeline[0]
        z = (X - scaler.mean_) / scaler.scale_
        return z * model.coefficients
    # Fallback for the black box: importance times distance from the average account
    return (X - model.train_means) / X.std().replace(0, 1) * model.coefficients
