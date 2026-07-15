"""
ServiceHive — Demand Trend Classifier
========================================

A real, hand-trained classification model that labels a (city, area,
service) combination's demand trend as rising / steady / falling, from
its recent-vs-older request volume — WITHOUT calling an LLM. Replaces
the Groq-based predictDemand() used in AdminDashboard.jsx's "AI
Insights" tab.

Framing: 3-class classification directly on the two raw counts
(recent_count, older_count) — deliberately WITHOUT handing the model a
precomputed growth_ratio feature, so it has to learn the ratio
relationship itself rather than just thresholding a feature we already
did the math for. Labels also have a 25% random flip near the
rising/steady and steady/falling boundaries (mirroring how a human
admin might call a genuinely borderline case differently), so this
isn't a trivially learnable rule and accuracy meaningfully reflects
real classification difficulty rather than reconstructing a formula.

Data: SYNTHETIC. `recent_count` / `older_count` pairs generated across a
wide range of volumes and growth ratios, including zero-older-count
"new demand" spikes.

Run:
    python train_demand.py
Produces:
    demand_model.pkl
    demand_metrics.json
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

FEATURE_COLUMNS = ["recent_count", "older_count"]
CLASSES = ["falling", "steady", "rising"]


def generate_synthetic_data(n=N_SAMPLES, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    older_count = rng.integers(0, 40, n)
    # Generate recent_count via a growth multiplier so the full range of
    # falling/steady/rising ratios is represented, including the
    # older_count == 0 edge case (brand-new demand spike -> always "rising").
    growth_mult = rng.lognormal(mean=0, sigma=0.6, size=n)  # centered ~1.0, right-skewed
    recent_count = np.where(
        older_count == 0,
        rng.integers(1, 15, n),
        np.round(older_count * growth_mult).astype(int),
    )
    recent_count = np.clip(recent_count, 0, 100)

    growth_ratio = np.where(older_count == 0, 999.0, recent_count / np.maximum(older_count, 1))

    # Label by ratio thresholds, PLUS a chance to mislabel borderline cases
    # (ratios near the 0.7/1.3 boundaries) — mirrors how a human admin
    # skimming the numbers might call a borderline case differently, and
    # means the model can't perfectly reconstruct labels from a clean
    # threshold rule on features it isn't even given (growth_ratio itself
    # is deliberately excluded from FEATURE_COLUMNS below — only the raw
    # recent/older counts are provided, forcing the model to learn the
    # ratio relationship rather than being handed it).
    rng2 = np.random.default_rng(seed + 1)
    base_labels = np.where(growth_ratio >= 1.3, "rising", np.where(growth_ratio <= 0.7, "falling", "steady"))
    near_boundary = (np.abs(growth_ratio - 1.3) < 0.15) | (np.abs(growth_ratio - 0.7) < 0.1)
    flip = near_boundary & (rng2.random(n) < 0.25)
    classes_arr = np.array(["falling", "steady", "rising"])
    labels = np.where(flip, rng2.choice(classes_arr, n), base_labels)

    df = pd.DataFrame({
        "recent_count": recent_count.astype(int),
        "older_count": older_count.astype(int),
        "trend": labels,
    })
    return df


def load_real_data():
    """
    STUB. Once ServiceHive has enough `service_requests` history, group
    by (city, area, service_name) with a recent (e.g. last 14 days) vs
    older window count, exactly matching the grouping logic already in
    AdminDashboard.jsx's fetchInsights(). Label can stay the same
    ratio-threshold rule, or be swapped for an actual "did next-period
    volume increase" ground truth once enough time-series history exists.
    """
    raise NotImplementedError("No real longitudinal request-volume history yet — using generate_synthetic_data().")


def train_and_evaluate(df):
    X = df[FEATURE_COLUMNS]
    y = df["trend"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y)

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_SEED),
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
    print(f"Generating {N_SAMPLES} synthetic (recent_count, older_count) -> trend samples...")
    df = generate_synthetic_data()
    print("Class distribution:")
    print(df["trend"].value_counts())

    best_name, best_model, results = train_and_evaluate(df)

    joblib.dump({"model": best_model, "features": FEATURE_COLUMNS, "classes": CLASSES, "model_name": best_name}, "demand_model.pkl")
    print("\nSaved trained model -> demand_model.pkl")

    metrics_out = {
        "data_source": "synthetic",
        "n_samples": N_SAMPLES,
        "feature_columns": FEATURE_COLUMNS,
        "classes": CLASSES,
        "models_compared": results,
        "selected_model": best_name,
    }
    with open("demand_metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("Saved metrics -> demand_metrics.json")

    print("\nSample predictions:")
    samples = pd.DataFrame([
        {"recent_count": 25, "older_count": 10},   # clear rising (2.5x)
        {"recent_count": 12, "older_count": 13},   # steady (~0.92x)
        {"recent_count": 3,  "older_count": 20},   # clear falling (0.15x)
    ])
    preds = best_model.predict(samples[FEATURE_COLUMNS])
    for i, p in enumerate(preds):
        print(f"  {samples.iloc[i].to_dict()} -> {p}")


if __name__ == "__main__":
    main()
