import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

FEATURE_COLS = [
    "present_class",
    "home_work",
    "project_submit",
    "quiz_avg",
    "study_hours_wk",
    "submission_delay_days",
    "lms_logins_month",
    "prev_overall_score",
]

FEATURE_LABELS = {
    "present_class": "Class Attendance",
    "home_work": "Homework Completion",
    "project_submit": "Project Timeliness",
    "quiz_avg": "Quiz Average",
    "study_hours_wk": "Weekly Study Hours",
    "submission_delay_days": "Submission Delay (Days)",
    "lms_logins_month": "LMS Logins / Month",
    "prev_overall_score": "Previous Score",
}

MODEL_BUNDLE_PATH = "student_ml_bundle.joblib"


def train_models(df: pd.DataFrame, save_path: str = MODEL_BUNDLE_PATH) -> dict:
    """Train ensemble risk classifiers + gradient boosting score forecaster."""
    X = df[FEATURE_COLS]
    y_risk = df["at_risk_next_month"].astype(int)
    y_score = df["next_month_score"].astype(float)
    groups = df["student_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, val_idx = next(splitter.split(X, y_risk, groups))

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_risk_train, y_risk_val = y_risk.iloc[train_idx], y_risk.iloc[val_idx]
    y_score_train, y_score_val = y_score.iloc[train_idx], y_score.iloc[val_idx]

    clf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=260,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
        )),
    ])
    clf.fit(X_train, y_risk_train)

    et_clf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesClassifier(n_estimators=180, random_state=42)),
    ])
    et_clf.fit(X_train, y_risk_train)

    reg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(
            max_iter=220,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
        )),
    ])
    reg.fit(X_train, y_score_train)

    rf_probs = clf.predict_proba(X_val)[:, 1]
    et_probs = et_clf.predict_proba(X_val)[:, 1]
    val_probs = 0.7 * rf_probs + 0.3 * et_probs
    val_preds_cls = (val_probs >= 0.5).astype(int)
    val_preds_reg = reg.predict(X_val)

    fpr, tpr, _ = roc_curve(y_risk_val, val_probs)
    cm = confusion_matrix(y_risk_val, val_preds_cls)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_risk_val, val_probs)), 3),
        "f1": round(float(f1_score(y_risk_val, val_preds_cls, zero_division=0)), 3),
        "accuracy": round(float(accuracy_score(y_risk_val, val_preds_cls)), 3),
        "mae": round(float(mean_absolute_error(y_score_val, val_preds_reg)), 2),
        "r2": round(float(r2_score(y_score_val, val_preds_reg)), 3),
        "val_students": int(df.iloc[val_idx]["student_id"].nunique()),
        "roc_fpr": np.round(fpr, 4).tolist(),
        "roc_tpr": np.round(tpr, 4).tolist(),
        "confusion_matrix": cm.tolist(),
        "feature_importances": {
            FEATURE_LABELS[k]: round(float(v), 3)
            for k, v in zip(FEATURE_COLS, clf.named_steps["model"].feature_importances_)
        },
    }

    bundle = {
        "classifier": clf,
        "extratrees": et_clf,
        "regressor": reg,
        "features": FEATURE_COLS,
        "metrics": metrics,
    }
    joblib.dump(bundle, save_path)
    return bundle


def load_or_train_models(df: pd.DataFrame, path: str = MODEL_BUNDLE_PATH) -> dict:
    """Load saved bundle or retrain automatically if schema/metrics changed."""
    if os.path.exists(path):
        try:
            bundle = joblib.load(path)
            if (
                bundle.get("features") == FEATURE_COLS
                and "roc_fpr" in bundle.get("metrics", {})
            ):
                return bundle
        except Exception:
            pass
    return train_models(df, save_path=path)


def build_recommendations(row: dict) -> list[str]:
    """Generate actionable mentor interventions from weak engagement signals."""
    tips = []
    if row.get("submission_delay_days", 0) > 4.0:
        tips.append("Set milestone check-ins 48h early to eliminate project submission lag.")
    if row.get("project_submit", 100) < 68:
        tips.append("Schedule a peer code/design review prior to final capstone upload.")
    if row.get("present_class", 100) < 72:
        tips.append("Send automated lecture reminders and curated recording summaries.")
    if row.get("home_work", 100) < 70:
        tips.append("Assign two targeted 30-minute guided practice drills per week.")
    if row.get("lms_logins_month", 20) < 10:
        tips.append("Book a 1:1 mentor sync to re-establish weekly LMS study momentum.")
    if not tips:
        tips.append("Strong momentum — consider inviting this student to a peer-mentor track.")
    return tips[:3]


def predict_student(bundle: dict, row: dict) -> dict:
    """Predict risk probability, next-month score, confidence, and action tips."""
    X_one = pd.DataFrame([{col: row.get(col, 0.0) for col in bundle["features"]}])
    rf_prob = float(bundle["classifier"].predict_proba(X_one)[0, 1])
    et_prob = float(bundle["extratrees"].predict_proba(X_one)[0, 1])
    risk_prob = 0.7 * rf_prob + 0.3 * et_prob

    pred_score = float(bundle["regressor"].predict(X_one)[0])
    agreement = 1.0 - min(1.0, abs(rf_prob - et_prob) * 1.8)

    if risk_prob >= 0.65:
        risk_label, risk_color = "High Risk", "#F43F5E"
    elif risk_prob >= 0.35:
        risk_label, risk_color = "Medium Risk", "#F59E0B"
    else:
        risk_label, risk_color = "Low Risk", "#10B981"

    return {
        "risk_probability": round(risk_prob * 100, 1),
        "risk_label": risk_label,
        "risk_color": risk_color,
        "predicted_next_score": round(float(np.clip(pred_score, 0, 100)), 1),
        "model_confidence": round(agreement * 100, 0),
        "recommendations": build_recommendations(row),
    }


def score_cohort(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Score every student's latest month for triage tables and CSV export."""
    latest = df.sort_values("month_num").groupby("student_id", as_index=False).last()
    X = latest[bundle["features"]]
    rf_prob = bundle["classifier"].predict_proba(X)[:, 1]
    et_prob = bundle["extratrees"].predict_proba(X)[:, 1]
    probs = 0.7 * rf_prob + 0.3 * et_prob
    preds = bundle["regressor"].predict(X)

    latest["risk_pct"] = np.round(probs * 100, 1)
    latest["forecast_score"] = np.round(np.clip(preds, 0, 100), 1)
    latest["risk_tier"] = np.where(
        latest["risk_pct"] >= 65, "High Risk",
        np.where(latest["risk_pct"] >= 35, "Medium Risk", "Low Risk"),
    )
    return latest.sort_values("risk_pct", ascending=False)