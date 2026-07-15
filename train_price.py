"""
ServiceHive — Service Price Estimator
========================================

A real, hand-trained REGRESSION model that predicts a fair PKR price
range for a job, from its service type and city — WITHOUT calling an
LLM. Replaces the Groq-based price estimation in AiPriceEstimatorModal.jsx
/ ai_price_estimator_screen.dart for the numeric part of that feature
(the "what will this roughly cost" question), while free-text advice
("factors affecting price", tips) stays a job for the LLM version if kept.

This is a genuinely different regression task from the Provider Rating
Predictor (train_rating.py) — different domain (pricing, not reputation),
different feature types (categorical service/city instead of numeric
history), and it's trained with a One-Hot-Encoding + Linear Regression
pipeline to demonstrate a different scikit-learn technique.

Data: SYNTHETIC, anchored to each service's real `starting_price` (see
Service-Hive-React's services table / ServicesPage.jsx `s.startingPrice`)
plus a realistic city cost-of-living multiplier and job-complexity noise.
Swap `generate_synthetic_data()` for `load_real_data()` (stub included)
once enough real accepted bids exist per (service, city) to train on
directly.

Run:
    python train_price.py
Produces:
    price_model.pkl
    price_metrics.json
"""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

RANDOM_SEED = 42
N_SAMPLES = 5000

# Mirrors ServiceHive's real service catalog and starting prices (see
# Service-Hive-React/src/pages/ServicesPage.jsx `s.startingPrice`) — the
# base a real job of that type tends to start from before city/complexity
# adjustments.
SERVICE_BASE_PRICE = {
    "Electrician": 800,
    "Plumber": 700,
    "AC Repair": 1500,
    "Painter": 1200,
    "Cleaner": 1000,
    "Carpenter": 900,
    "Appliance Repair": 1100,
    "Pest Control": 1300,
    "Gardener": 600,
    "CCTV Installation": 2500,
}

# Relative cost-of-living multiplier by city — bigger cities command
# higher labor rates.
CITY_MULTIPLIER = {
    "Karachi": 1.15,
    "Lahore": 1.10,
    "Islamabad": 1.20,
    "Rawalpindi": 1.05,
    "Faisalabad": 0.95,
    "Multan": 0.90,
    "Peshawar": 0.90,
    "Quetta": 0.85,
}

FEATURE_COLUMNS = ["service_type", "city", "complexity"]


def generate_synthetic_data(n=N_SAMPLES, seed=RANDOM_SEED):
    """
    complexity is a 1-5 scale standing in for how involved the described
    job is (a real pipeline would derive this from description length /
    keyword count / AI-assisted labeling — kept as a plain numeric input
    here since the point is the price-regression technique, not NLP
    feature extraction, which is already covered by train_sentiment.py).
    """
    rng = np.random.default_rng(seed)
    services = list(SERVICE_BASE_PRICE.keys())
    cities = list(CITY_MULTIPLIER.keys())

    service_type = rng.choice(services, n)
    city = rng.choice(cities, n)
    complexity = rng.integers(1, 6, n)  # 1 (simple) .. 5 (complex)

    base = np.array([SERVICE_BASE_PRICE[s] for s in service_type])
    mult = np.array([CITY_MULTIPLIER[c] for c in city])
    complexity_factor = 1 + (complexity - 1) * 0.35  # each complexity step adds ~35%

    noise = rng.normal(1.0, 0.12, n)  # +/-12% real-world variance
    price = base * mult * complexity_factor * noise
    price = np.clip(price, 300, 15000).round(-1)  # round to nearest 10 PKR

    df = pd.DataFrame({
        "service_type": service_type,
        "city": city,
        "complexity": complexity,
        "price": price,
    })
    return df


def load_real_data():
    """
    STUB. Pull accepted bids from Supabase: `bids` joined to
    `service_requests` for (service_name, city), status = 'accepted',
    label = `bids.price`. `complexity` doesn't exist as a real column yet
    — would need either a manual tag or an LLM-assisted one-time labeling
    pass over `service_requests.description` before this is usable.
    """
    raise NotImplementedError("No real accepted-bid pricing history yet — using generate_synthetic_data().")


def train_and_evaluate(df):
    X = df[FEATURE_COLUMNS]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)

    # One-hot encode the two categorical columns (service_type, city);
    # complexity passes through as-is since it's already numeric.
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["service_type", "city"]),
    ], remainder="passthrough")

    candidates = {
        "linear_regression": Pipeline([("prep", preprocessor), ("reg", LinearRegression())]),
        "random_forest": Pipeline([("prep", preprocessor), ("reg", RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_SEED))]),
    }

    results = {}
    best_name, best_pipeline, best_mae = None, None, float("inf")

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        preds = np.clip(preds, 300, 15000)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results[name] = {"mae_pkr": round(mae, 1), "rmse_pkr": round(rmse, 1), "r2_score": round(r2, 4)}
        print(f"\n=== {name} ===")
        print(f"  MAE  (avg error in PKR): Rs {mae:,.0f}")
        print(f"  RMSE:                    Rs {rmse:,.0f}")
        print(f"  R^2  (variance explained): {r2:.3f}")

        if mae < best_mae:
            best_name, best_pipeline, best_mae = name, pipeline, mae

    print(f"\nSelected model: {best_name} (lowest MAE = Rs {best_mae:,.0f})")
    return best_name, best_pipeline, results


def main():
    print(f"Generating {N_SAMPLES} synthetic (service, city, complexity) -> price samples...")
    df = generate_synthetic_data()
    print(f"Price range: Rs {df['price'].min():.0f} - Rs {df['price'].max():.0f}, mean Rs {df['price'].mean():.0f}")

    best_name, best_pipeline, results = train_and_evaluate(df)

    joblib.dump({
        "pipeline": best_pipeline,
        "model_name": best_name,
        "services": list(SERVICE_BASE_PRICE.keys()),
        "cities": list(CITY_MULTIPLIER.keys()),
    }, "price_model.pkl")
    print("\nSaved trained model -> price_model.pkl")

    metrics_out = {
        "data_source": "synthetic",
        "n_samples": N_SAMPLES,
        "feature_columns": FEATURE_COLUMNS,
        "task_type": "regression",
        "models_compared": results,
        "selected_model": best_name,
    }
    with open("price_metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("Saved metrics -> price_metrics.json")

    print("\nSample predictions:")
    samples = pd.DataFrame([
        {"service_type": "Electrician", "city": "Karachi", "complexity": 2},
        {"service_type": "AC Repair", "city": "Islamabad", "complexity": 4},
        {"service_type": "Cleaner", "city": "Multan", "complexity": 1},
    ])
    preds = np.clip(best_pipeline.predict(samples[FEATURE_COLUMNS]), 300, 15000)
    for i, p in enumerate(preds):
        row = samples.iloc[i].to_dict()
        margin = p * 0.18  # +/-18% presented as a range, same spirit as the LLM version's min/max
        print(f"  {row} -> Rs {round(p - margin, -1):.0f} - Rs {round(p + margin, -1):.0f}")


if __name__ == "__main__":
    main()
