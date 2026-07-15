"""
ServiceHive — Bid Success Predictor
====================================

Trains a real, hand-trained ML model (not an LLM) that predicts the
probability a customer will ACCEPT a given provider's bid on a service
request, using the same numeric features already flowing through the app:
    rating, total_jobs, experience_years, distance_km, price

Framing: binary classification (accepted = 1, rejected = 0).

Data: SYNTHETIC. ServiceHive's real `bids` table doesn't yet have enough
accepted/rejected history to train on (fresh install / recently reset).
The synthetic generator below encodes realistic marketplace intuition
(higher rating, more completed jobs, closer distance, and fairer pricing
each independently raise acceptance odds) PLUS random noise, so the model
has to genuinely learn the relationship rather than memorize a lookup
table. When real `bids` data accumulates, replace `generate_synthetic_data()`
with `load_real_data()` (stub included below) — the rest of the pipeline
(feature columns, train/test split, model, evaluation) does not change.

Run:
    python train.py
Produces:
    model.pkl     — the trained scikit-learn model (used by app.py)
    metrics.json  — accuracy / precision / recall / F1 / confusion matrix
"""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
import joblib

RANDOM_SEED = 42
N_SAMPLES = 6000

FEATURE_COLUMNS = [
    "rating",
    "total_jobs",
    "experience_years",
    "distance_km",
    "price_ratio",  # this bid's price / the average price among competing bids on the same request
]


def generate_synthetic_data(n=N_SAMPLES, seed=RANDOM_SEED):
    """
    Builds n synthetic (features, label) rows.

    Each row simulates one bid competing on a request. `price_ratio` is
    price relative to the OTHER bids on the same request (< 1 = cheaper
    than average, > 1 = pricier) since absolute price alone isn't
    meaningful across different job sizes.

    Acceptance probability is built from a weighted combination of the
    features passed through a logistic (sigmoid) function, then a real
    coin-flip (np.random.binomial) is used to decide the actual label —
    so two bids with identical features can still land on different
    outcomes, exactly like real customer behavior. This keeps the
    dataset non-trivial: a model can't just memorize a lookup table, it
    has to learn the underlying weighted relationship.
    """
    rng = np.random.default_rng(seed)

    rating = np.clip(rng.normal(4.0, 0.6, n), 1.0, 5.0)
    total_jobs = np.clip(rng.exponential(15, n), 0, 200).round()
    experience_years = np.clip(rng.exponential(3, n), 0, 20)
    distance_km = np.clip(rng.exponential(4, n), 0.1, 40)
    price_ratio = np.clip(rng.normal(1.0, 0.25, n), 0.4, 2.5)

    # Hand-picked weights encoding realistic marketplace intuition —
    # NOT fit to the data, this is the "ground truth" generator.
    z = (
        1.8 * (rating - 3.0)          # higher rating -> more likely accepted
        + 0.03 * total_jobs            # more completed jobs -> more trust
        + 0.08 * experience_years      # more experience -> slight boost
        - 0.25 * distance_km           # farther away -> less likely
        - 2.2 * (price_ratio - 1.0)    # pricier than competitors -> less likely
        - 1.0                          # baseline offset
    )
    prob_accept = 1 / (1 + np.exp(-z))
    label = rng.binomial(1, prob_accept)

    df = pd.DataFrame({
        "rating": rating.round(2),
        "total_jobs": total_jobs.astype(int),
        "experience_years": experience_years.round(1),
        "distance_km": distance_km.round(2),
        "price_ratio": price_ratio.round(3),
        "accepted": label,
    })
    return df


def load_real_data():
    """
    STUB for future use once ServiceHive's `bids` table has enough
    accepted/rejected history. Pull rows via the Supabase REST API
    (same project used by the apps — see Service-Hive-Flutter/lib/core/config.dart
    for the URL/anon key) joined with `provider_profiles` for
    rating/total_jobs/experience and `service_requests` for lat/lng to
    compute distance_km, then label accepted=1 / rejected=0 from
    `bids.status`. Left unimplemented here since real data isn't
    available yet — swap the call in main() below when it is.
    """
    raise NotImplementedError(
        "No real bids data yet — using generate_synthetic_data() instead. "
        "Implement this once the bids table has enough accepted/rejected history."
    )


def train_and_evaluate(df):
    X = df[FEATURE_COLUMNS]
    y = df["accepted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_SEED),
    }

    results = {}
    best_name, best_model, best_f1 = None, None, -1

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        cm = confusion_matrix(y_test, preds).tolist()

        results[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm,  # [[TN, FP], [FN, TP]]
        }

        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds, target_names=["rejected", "accepted"]))

        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1

    print(f"\nSelected model: {best_name} (highest F1 = {best_f1:.4f})")

    # Logistic Regression's coefficients double as a plain-English
    # explanation of what the model learned — worth screenshotting for
    # the presentation regardless of which model "wins" on F1.
    lr = models["logistic_regression"]
    coef_table = dict(zip(FEATURE_COLUMNS, lr.coef_[0].round(4).tolist()))
    print("\nLogistic Regression coefficients (higher = pushes toward 'accepted'):")
    for feat, coef in coef_table.items():
        print(f"  {feat:20s} {coef:+.4f}")

    return best_name, best_model, results, coef_table


def main():
    print(f"Generating {N_SAMPLES} synthetic bid samples...")
    df = generate_synthetic_data()
    print(f"Acceptance rate in generated data: {df['accepted'].mean():.1%}")

    best_name, best_model, results, coef_table = train_and_evaluate(df)

    joblib.dump({"model": best_model, "features": FEATURE_COLUMNS, "model_name": best_name}, "model.pkl")
    print("\nSaved trained model -> model.pkl")

    metrics_out = {
        "data_source": "synthetic",
        "n_samples": N_SAMPLES,
        "feature_columns": FEATURE_COLUMNS,
        "models_compared": results,
        "selected_model": best_name,
        "logistic_regression_coefficients": coef_table,
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("Saved metrics -> metrics.json")


if __name__ == "__main__":
    main()
