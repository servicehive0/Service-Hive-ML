"""
ServiceHive — Provider Rating Predictor
==========================================

A real, hand-trained REGRESSION model (not classification, not an LLM)
that predicts a provider's expected star rating (1.0-5.0) from their
track record — total completed jobs, years of experience, average
response time, and cancellation count. Useful for a brand-new provider
who has zero reviews yet: instead of showing "No rating" (which looks
untrustworthy to customers), the platform can show a data-driven
expected rating based on providers with a similar profile.

This is a genuinely different ML task from the other two ServiceHive
models (bid-acceptance is classification, sentiment is NLP text
classification) — regression predicts a continuous number, not a
category, and uses a different evaluation methodology (MAE/RMSE/R²
instead of accuracy/precision/recall).

Data: SYNTHETIC. Encodes the realistic assumption that more completed
jobs and more experience correlate with higher ratings (survivorship —
bad providers get fewer repeat bookings and drop off), while frequent
cancellations pull rating down, all plus random noise so it's not a
trivial formula.

Run:
    python train_rating.py
Produces:
    rating_model.pkl
    rating_metrics.json
"""

import json
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
import joblib

RANDOM_SEED = 42
N_SAMPLES = 4000

FEATURE_COLUMNS = ["total_jobs", "experience_years", "avg_response_minutes", "cancellations"]


def generate_synthetic_data(n=N_SAMPLES, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    total_jobs = np.clip(rng.exponential(20, n), 0, 300).round()
    experience_years = np.clip(rng.exponential(3.5, n), 0, 25)
    avg_response_minutes = np.clip(rng.exponential(30, n), 2, 240)
    # Cancellations correlated with low experience/few jobs (newer,
    # less-established providers cancel more) plus noise.
    cancellations = np.clip(
        rng.poisson(3 / (1 + total_jobs / 20)), 0, 20
    )

    base_rating = (
        3.0
        + 0.25 * np.log1p(total_jobs)         # diminishing returns — going from 0->10 jobs matters
        + 0.06 * experience_years              #   more than 100->110
        - 0.004 * avg_response_minutes          # slower response -> lower rating
        - 0.08 * cancellations
    )
    noise = rng.normal(0, 0.35, n)
    rating = np.clip(base_rating + noise, 1.0, 5.0)

    df = pd.DataFrame({
        "total_jobs": total_jobs.astype(int),
        "experience_years": experience_years.round(1),
        "avg_response_minutes": avg_response_minutes.round(1),
        "cancellations": cancellations.astype(int),
        "rating": rating.round(2),
    })
    return df


def load_real_data():
    """
    STUB. Pull from Supabase `provider_profiles` (total_jobs, experience,
    rating already exist there per Service-Hive-Flutter/lib/providers/
    provider_list_provider.dart) once enough providers have real ratings
    (currently near-zero after the recent activity-data reset).
    avg_response_minutes/cancellations would need new tracking columns.
    """
    raise NotImplementedError("No real provider history yet — using generate_synthetic_data().")


def train_and_evaluate(df):
    X = df[FEATURE_COLUMNS]
    y = df["rating"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)

    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, max_depth=6, random_state=RANDOM_SEED),
    }

    results = {}
    best_name, best_model, best_mae = None, None, float("inf")

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        preds = np.clip(preds, 1.0, 5.0)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results[name] = {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2_score": round(r2, 4)}
        print(f"\n=== {name} ===")
        print(f"  MAE  (avg error in stars): {mae:.3f}")
        print(f"  RMSE:                      {rmse:.3f}")
        print(f"  R^2  (variance explained): {r2:.3f}")

        if mae < best_mae:
            best_name, best_model, best_mae = name, model, mae

    print(f"\nSelected model: {best_name} (lowest MAE = {best_mae:.4f} stars)")

    if best_name == "linear_regression":
        coef_table = dict(zip(FEATURE_COLUMNS, best_model.coef_.round(4).tolist()))
        print("\nLinear Regression coefficients:")
        for feat, coef in coef_table.items():
            print(f"  {feat:22s} {coef:+.4f}")
    else:
        coef_table = dict(zip(FEATURE_COLUMNS, best_model.feature_importances_.round(4).tolist()))
        print("\nRandom Forest feature importances:")
        for feat, imp in coef_table.items():
            print(f"  {feat:22s} {imp:.4f}")

    return best_name, best_model, results, coef_table


def main():
    print(f"Generating {N_SAMPLES} synthetic provider-history samples...")
    df = generate_synthetic_data()
    print(f"Rating distribution: mean={df['rating'].mean():.2f}, std={df['rating'].std():.2f}")

    best_name, best_model, results, coef_table = train_and_evaluate(df)

    joblib.dump({"model": best_model, "features": FEATURE_COLUMNS, "model_name": best_name}, "rating_model.pkl")
    print("\nSaved trained model -> rating_model.pkl")

    metrics_out = {
        "data_source": "synthetic",
        "n_samples": N_SAMPLES,
        "feature_columns": FEATURE_COLUMNS,
        "task_type": "regression",
        "models_compared": results,
        "selected_model": best_name,
        "feature_influence": coef_table,
    }
    with open("rating_metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("Saved metrics -> rating_metrics.json")

    print("\nSample predictions:")
    samples = pd.DataFrame([
        {"total_jobs": 2, "experience_years": 0.5, "avg_response_minutes": 60, "cancellations": 1},   # brand-new provider
        {"total_jobs": 50, "experience_years": 4, "avg_response_minutes": 15, "cancellations": 0},    # established, responsive
        {"total_jobs": 10, "experience_years": 1, "avg_response_minutes": 120, "cancellations": 5},   # struggling
    ])
    preds = np.clip(best_model.predict(samples[FEATURE_COLUMNS]), 1.0, 5.0)
    for i, p in enumerate(preds):
        print(f"  {samples.iloc[i].to_dict()} -> predicted rating: {p:.2f}")


if __name__ == "__main__":
    main()
