"""Application PD scorecard.

Trained with scikit-learn (logistic regression) on synthetic data and exported to a plain
JSON file of coefficients, so serving needs only numpy and never unpickles anything.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from loanpilot.paths import project_root
from loanpilot.schemas import Application, Decision, RiskScore
from loanpilot.tools.finance import affordability

MODEL_PATH = project_root() / "models" / "pd_scorecard.json"

FEATURES = [
    "bureau_score",
    "is_ntc",
    "foir",
    "ltv",
    "self_employed",
    "age",
    "enquiries_3m",
    "dpd30_6m",
    "stability_years",
    "log_income",
]

REASON_TEXT = {
    "bureau_score": "Low bureau score",
    "is_ntc": "No credit history (new to credit)",
    "foir": "High repayment burden (FOIR)",
    "ltv": "High loan-to-value",
    "self_employed": "Self-employed income profile",
    "age": "Applicant age",
    "enquiries_3m": "Many recent credit enquiries",
    "dpd30_6m": "Recent 30+ DPD",
    "stability_years": "Short job / business tenure",
    "log_income": "Lower income level",
}


def featurize(app: Application) -> dict[str, float]:
    aff = affordability(app)
    stability = app.business_vintage_years if app.employment_type == "self_employed" else app.current_job_years
    return {
        "bureau_score": float(app.bureau_score if app.bureau_score is not None else 700),
        "is_ntc": float(app.bureau_score is None),
        "foir": aff.foir,
        "ltv": aff.ltv,
        "self_employed": float(app.employment_type == "self_employed"),
        "age": float(app.age),
        "enquiries_3m": float(app.enquiries_3m),
        "dpd30_6m": float(app.max_dpd_6m >= 30),
        "stability_years": float(min(stability or 0.0, 15.0)),
        "log_income": math.log(app.monthly_income),
    }


def true_default_logit(f: dict[str, float]) -> float:
    """Data-generating process used only by the synthetic data generator."""
    return (
        -3.75
        - 0.014 * (f["bureau_score"] - 730)
        + 0.6 * f["is_ntc"]
        + 3.2 * (f["foir"] - 0.40)
        + 2.0 * (f["ltv"] - 0.75)
        + 0.35 * f["self_employed"]
        + 0.012 * (f["age"] - 38)
        + 0.18 * f["enquiries_3m"]
        + 1.1 * f["dpd30_6m"]
        - 0.06 * f["stability_years"]
        - 0.35 * (f["log_income"] - math.log(80_000))
    )


def band_for(pd: float) -> Decision:
    """HL-6.1."""
    if pd > 0.08:
        return Decision.DECLINE
    if pd >= 0.04:
        return Decision.REFER
    return Decision.APPROVE


@lru_cache(maxsize=1)
def _load(path: str = str(MODEL_PATH)) -> dict:
    p = Path(path)
    if not p.exists():
        train_and_export(p)
    return json.loads(p.read_text())


def score(app: Application) -> RiskScore:
    m = _load()
    f = featurize(app)
    x = np.array([f[k] for k in m["features"]])
    z = (x - np.array(m["mean"])) / np.array(m["scale"])
    contrib = z * np.array(m["coef"])
    logit = float(contrib.sum() + m["intercept"])
    pd = 1 / (1 + math.exp(-logit))
    order = np.argsort(-contrib)
    reasons = [REASON_TEXT[m["features"][i]] for i in order[:3] if contrib[i] > 0.05]
    return RiskScore(pd=round(pd, 4), band=band_for(pd), reason_codes=reasons)


def train_and_export(path: Path = MODEL_PATH, n: int = 60_000, seed: int = 7) -> dict:
    """Fit the scorecard on synthetic applicants and write coefficients + holdout metrics."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    from loanpilot.synth import random_application

    rng = np.random.default_rng(seed)
    rows, ys = [], []
    for _ in range(n):
        app = random_application(rng)
        f = featurize(app)
        p = 1 / (1 + math.exp(-true_default_logit(f)))
        rows.append([f[k] for k in FEATURES])
        ys.append(int(rng.random() < p))
    X, y = np.array(rows), np.array(ys)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(Xtr), ytr)
    p_te = clf.predict_proba(scaler.transform(Xte))[:, 1]
    auc = roc_auc_score(yte, p_te)
    # KS statistic
    order = np.argsort(p_te)
    ys_sorted = yte[order]
    cum_bad = np.cumsum(ys_sorted) / ys_sorted.sum()
    cum_good = np.cumsum(1 - ys_sorted) / (1 - ys_sorted).sum()
    ks = float(np.max(np.abs(cum_bad - cum_good)))
    model = {
        "features": FEATURES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "metrics": {
            "holdout_auc": round(float(auc), 4),
            "holdout_ks": round(ks, 4),
            "train_rows": int(len(ytr)),
            "default_rate": round(float(y.mean()), 4),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2))
    _load.cache_clear()
    return model
