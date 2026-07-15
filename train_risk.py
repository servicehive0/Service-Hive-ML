"""
ServiceHive — Cancellation Risk Classifier
=============================================

A real, hand-trained multi-class classification model that flags a
provider's in-flight job (accepted or in-progress) as low / medium / high
cancellation risk — WITHOUT calling an LLM. Replaces the Groq-based
assessCancellationRisk() used in ProviderDashboard.jsx's active-jobs tab.

This is a genuinely different classification task from the Bid Success
Predictor (train.py) — 3 classes instead of 2 (multi-class, not binary),
and a different domain (job lifecycle risk, not bid competitiveness).

Data: SYNTHETIC. Encodes the realistic assumption from the existing LLM
prompt this replaces ("a job accepted long ago with no OTP verification
is riskier; a job with recent progress is safer") — hours since accepted
and lack of OTP verification both push risk up, while a provider's own
completed-job history (reliability signal) pulls it back down.

Run:
    python train_risk.py
Produces:
    risk_model.pkl
    risk_metrics.json
"""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib

RANDOM_SEED = 42
N_SAMPLES = 5000

FEATURE_COLUMNS = ["hours_since_accepted", "otp_verified", "provider_total_jobs", "price_ratio"]
CLASSES = ["low", "medium", "high"]


def generate_synthetic_data(n=N_SAMPLES, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    hours_since_accepted = np.clip(rng.exponential(20, n), 0, 240)
    otp_verified = rng.binomial(1, 0.45, n)  # ~45% of active jobs have started work
    provider_total_jobs = np.clip(rng.exponential(15, n), 0, 200).round()
    # price_ratio: this job's price vs. the provider's typical price — a job
    # priced unusually high relative to the provider's norm sometimes signals
    # a rushed/mismatched bid more prone to falling through.
    price_ratio = np.clip(rng.normal(1.0, 0.3, n), 0.3, 3.0)

    # Higher score = higher cancellation risk.
    risk_score = (
        0.025 * hours_since_accepted        # longer pending -> riskier
        - 2.2 * otp_verified                # OTP verified (work started) -> much safer
        - 0.02 * provider_total_jobs        # experienced provider -> safer
        + 0.8 * (price_ratio - 1.0)         # priced above their norm -> riskier
    )
    noise = rng.normal(0, 0.8, n)
    score = risk_score + noise

    # Bucket into 3 classes via score thresholds (tuned so the classes come
    # out reasonably balanced rather than one class dominating).
    labels = np.where(score < 0.3, "low", np.where(score < 1.3, "medium", "high"))

    df = pd.DataFrame({
        "hours_since_accepted": hours_since_accepted.round(1),
        "otp_verified": otp_verified,
        "provider_total_jobs": provider_total_jobs.astype(int),
        "price_ratio": price_ratio.round(3),
        "risk": labels,
    })
    return df


def load_real_data():
    """
    STUB. Once ServiceHive has enough historical cancelled-vs-completed
    jobs, pull from `service_requests` (status transitions, otp_verified,
    created_at/accepted timestamps) joined with `provider_profiles`
    (total_jobs) and `bids` (price) — label = whether the job was
    eventually cancelled (high risk realized) vs completed normally.
    """
    raise NotImplementedError("No real cancellation history yet — using generate_synthetic_data().")


def train_and_evaluate(df):
    X = df[FEATURE_COLUMNS]
    y = df["risk"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y)

    # class_weight="balanced" compensates for "low" risk naturally dominating
    # the dataset (most active jobs really are low-risk, same as reality) so
    # the model doesn't just learn to always predict "low".
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_SEED, class_weight="balanced"),
    }

    results = {}
    best_name, best_model, best_f1 = None, None, -1

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="macro")
        rec = recall_score(y_test, preds, average="macro")
        f1 = f1_score(y_test, preds, average="macro")
        cm = confusion_matrix(y_test, preds, labels=CLASSES).tolist()

        results[name] = {
            "accuracy": round(acc, 4),
            "precision_macro": round(prec, 4),
            "recall_macro": round(rec, 4),
            "f1_macro": round(f1, 4),
            "confusion_matrix": cm,
            "confusion_matrix_labels": CLASSES,
        }
        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds))

        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1

    print(f"\nSelected model: {best_name} (macro F1 = {best_f1:.4f})")
    return best_name, best_model, results


def main():
    print(f"Generating {N_SAMPLES} synthetic active-job samples...")
    df = generate_synthetic_data()
    print("Class distribution:")
    print(df["risk"].value_counts())

    best_name, best_model, results = train_and_evaluate(df)

    joblib.dump({"model": best_model, "features": FEATURE_COLUMNS, "classes": CLASSES, "model_name": best_name}, "risk_model.pkl")
    print("\nSaved trained model -> risk_model.pkl")

    metrics_out = {
        "data_source": "synthetic",
        "n_samples": N_SAMPLES,
        "feature_columns": FEATURE_COLUMNS,
        "classes": CLASSES,
        "models_compared": results,
        "selected_model": best_name,
    }
    with open("risk_metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("Saved metrics -> risk_metrics.json")

    print("\nSample predictions:")
    samples = pd.DataFrame([
        {"hours_since_accepted": 2, "otp_verified": 1, "provider_total_jobs": 40, "price_ratio": 1.0},   # started work, reliable provider
        {"hours_since_accepted": 60, "otp_verified": 0, "provider_total_jobs": 3, "price_ratio": 1.6},   # pending a long time, new provider, overpriced
        {"hours_since_accepted": 10, "otp_verified": 0, "provider_total_jobs": 20, "price_ratio": 1.0},  # moderate case
    ])
    preds = best_model.predict(samples[FEATURE_COLUMNS])
    for i, p in enumerate(preds):
        print(f"  {samples.iloc[i].to_dict()} -> {p}")


if __name__ == "__main__":
    main()
