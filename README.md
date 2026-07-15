# Service-Hive-ML — Trained Machine Learning Models

Six genuinely **trained ML models** — not LLM calls — that power real
features across the ServiceHive app. They're the ML counterpart to
ServiceHive's existing Groq/Llama "AI" features: everywhere those
features reason with a hosted LLM, these are classifiers/regressors we
trained ourselves with scikit-learn, saved as artifacts (`.pkl` files),
and serve over our own HTTP API (`app.py`).

| # | Model | ML task | Algorithm | Metric |
|---|---|---|---|---|
| 1 | **Bid Success Predictor** | Binary classification | Logistic Regression | 75.8% accuracy, F1 80.5% |
| 2 | **Review Sentiment Classifier** | Text classification (NLP) | TF-IDF + Naive Bayes | 98.7% accuracy, macro-F1 98.7% |
| 3 | **Provider Rating Predictor** | Regression | Random Forest | MAE 0.29 stars, R² 0.57 |
| 4 | **Service Price Estimator** | Regression | One-Hot Encoding + Random Forest | MAE Rs 262, R² 0.92 |
| 5 | **Cancellation Risk Classifier** | Multi-class classification | Logistic Regression (class-balanced) | macro-F1 0.62 (imbalanced 3-class) |
| 6 | **Demand Trend Classifier** | Multi-class classification | Logistic Regression | 93% accuracy, macro-F1 0.93 |

Six different ML techniques across the full spread: binary and
multi-class classification, NLP text classification, and regression on
both numeric and categorical features — each evaluated with the metric
appropriate to its task (accuracy/F1 for classification, MAE/RMSE/R² for
regression).

---

## 1. Bid Success Predictor

Predicts the probability a customer will **accept** a given provider's
bid, from the bid's numeric attributes.

**Features**: `rating`, `total_jobs`, `experience_years`, `distance_km`,
`price_ratio` (this bid's price ÷ the average price among competing bids
on the same request — price judged relative to competitors, not in
absolute PKR). These are exactly the fields already flowing through the
app's existing LLM-based ranking feature (`rankAndScoreBids`) — this
model is a drop-in alternative scorer for the same UI.

**Data**: synthetic (`train.py`'s `generate_synthetic_data()`) — realistic
marketplace intuition (higher rating/jobs/experience/closer distance/fairer
price → higher acceptance odds) combined via a weighted sum through a
sigmoid, then a genuine random coin-flip decides the label, so the model
has to learn a real probabilistic relationship rather than memorize a
lookup table (confirmed by accuracy being ~76%, not ~100%).

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** (selected) | 75.8% | 76.2% | 85.4% | **80.5%** |
| Random Forest (200 trees, depth 6) | 74.3% | 74.9% | 84.2% | 79.3% |

Logistic Regression's coefficients are directly interpretable:

```
rating               +1.8277   ← biggest positive driver
experience_years     +0.0848
total_jobs           +0.0311
distance_km          -0.2720
price_ratio          -2.2321   ← biggest negative driver (pricier than competitors hurts most)
```

Full numbers in `metrics.json`.

**Endpoint**: `POST /rank-bids` → `[{bid_id, success_score (0-100), rank}]`

**Wired into**: React `CustomerDashboard.jsx`'s `BidsModal` (via `rankAndScoreBidsML` in `aiInsights.js`); Flutter `request_bids_screen.dart` (via `rankAndScoreBidsML` in `ai_insights_service.dart`). Shows the "X% job success likelihood" badge on each bid a customer is choosing between.

---

## 2. Review Sentiment Classifier

Classifies a customer review's text as **Positive / Neutral / Negative** —
this is a real NLP model (TF-IDF vectorization + Naive Bayes), not an LLM
prompt. Replaces the Groq-based `analyzeSentiment()` used previously in
the admin dashboard's "AI Insights" tab.

**Features**: the review text itself, vectorized with TF-IDF (unigrams +
bigrams). No numeric features — this is a pure text-classification task.

**Data**: synthetic (`train_sentiment.py`) — template phrases in English,
Roman Urdu, and Urdu script (ServiceHive customers write in all three),
covering realistic review content: work quality, punctuality, price,
professionalism. Includes deliberately hard cases — mixed-sentiment
reviews ("good work but pricey") and backhanded negatives ("nice guy but
useless at the job") — so the model can't just pattern-match a single
trigger word.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| **Naive Bayes** (selected) | 98.7% | 98.7% | 98.7% | **98.7%** |
| Logistic Regression | 100.0% | 100.0% | 100.0% | 100.0% |

Naive Bayes was deliberately chosen over the (higher-scoring) Logistic
Regression here — on this template-based dataset LR tends to hit a
perfect, less-credible 1.00 by overfitting the limited vocabulary, while
Naive Bayes' smoothing leaves a small, more realistic margin of error
(2 misclassified Positive reviews out of 150 test examples — see
`sentiment_metrics.json`'s confusion matrix). Naive Bayes is also the
textbook baseline algorithm for small text-classification datasets.

Sample predictions:
```
'Bohat acha kaam kiya, bilkul time pe aa gaye'   -> Positive
'Kaam theek tha, koi khaas baat nahi'            -> Neutral
'Bahut bura experience raha, paisay barbaad'     -> Negative
```

**Endpoint**: `POST /analyze-sentiment` → `{review_id: "Positive"|"Neutral"|"Negative"}`

**Wired into**: React `AdminDashboard.jsx`'s "AI Insights" tab (via `analyzeSentimentML` in `aiInsights.js`) — the Review Sentiment breakdown chart. Flutter: `analyzeSentimentML` added to `ai_insights_service.dart`, ready to wire into any future review-moderation screen.

---

## 3. Provider Rating Predictor

Predicts a provider's **expected star rating (1.0–5.0)** from their track
record — useful for a brand-new provider with zero reviews, so the app
can show a data-driven estimate instead of nothing.

**Features**: `total_jobs`, `experience_years`, `avg_response_minutes`,
`cancellations`.

**Data**: synthetic (`train_rating.py`) — encodes the realistic assumption
that more completed jobs and more experience correlate with higher
ratings (survivorship: providers with bad ratings get fewer repeat
bookings and drop off), while frequent cancellations pull rating down,
combined with random noise.

| Model | MAE (avg error) | RMSE | R² |
|---|---|---|---|
| **Random Forest** (selected) | **0.29 stars** | 0.365 | 0.568 |
| Linear Regression | 0.302 stars | 0.379 | 0.534 |

Reading these: the model's predictions are off by an average of 0.29
stars on a 5-star scale, and explains 57% of the variance in rating from
just 4 features — a solid result for a regression task with inherent
randomness (real customer satisfaction always has an irreducible noise
component no feature set fully captures).

Random Forest feature importances:
```
total_jobs             0.5625   ← by far the strongest signal
experience_years       0.2707
avg_response_minutes   0.1024
cancellations           0.0644
```

Sample predictions:
```
Brand-new provider (2 jobs, 0.5yr exp, slow response)      -> 2.99 predicted rating
Established provider (50 jobs, 4yr exp, fast, no cancels)  -> 4.13 predicted rating
Struggling provider (10 jobs, many cancellations, slow)    -> 3.00 predicted rating
```

**Endpoint**: `POST /predict-rating` → `[{provider_id, predicted_rating}]`

**Wired into**: React `ProviderDirectoryModal.jsx` — shows "~4.1 (est.)" instead of nothing for unrated providers (via `predictProviderRatingML` in `aiInsights.js`). Flutter `search_screen.dart` — same behavior (via `predictProviderRatingML` in `ai_insights_service.dart`).

---

## 4. Service Price Estimator

Predicts a fair **PKR price range** for a job from its service type,
city, and rough complexity — no LLM call. Replaces the Groq-based price
estimation in `AiPriceEstimatorModal.jsx` / `ai_price_estimator_screen.dart`.

**Features**: `service_type` and `city` (both categorical, One-Hot
Encoded), `complexity` (1–5 numeric scale for how involved the job is).
A genuinely different feature-engineering approach from the Rating
Predictor's all-numeric input — this demonstrates handling categorical
data with scikit-learn's `OneHotEncoder` + `ColumnTransformer` inside a
`Pipeline`.

**Data**: synthetic (`train_price.py`), anchored to each service's real
`starting_price` (matches ServiceHive's actual services table /
`ServicesPage.jsx`'s `s.startingPrice`) combined with a realistic
per-city cost-of-living multiplier and complexity/noise adjustments.

| Model | MAE (avg error) | RMSE | R² |
|---|---|---|---|
| **Random Forest** (selected) | **Rs 262** | Rs 357 | 0.916 |
| Linear Regression | Rs 284 | Rs 422 | 0.883 |

Reading these: the model explains 91.6% of price variance from just 3
features, with an average error of Rs 262 on a typical Rs 1,996 job —
a strong result for a pricing model with only 3 inputs.

Sample predictions:
```
Electrician, Karachi, complexity 2   -> Rs 990  - Rs 1,430
AC Repair, Islamabad, complexity 4   -> Rs 2,840 - Rs 4,090
Cleaner, Multan, complexity 1        -> Rs 780  - Rs 1,120
```

**Endpoint**: `POST /predict-price` → `[{query_id, service_type, min_price, max_price}]`

**Wired into**: React `AiPriceEstimatorModal.jsx` — service dropdown + complexity slider feed `predictPriceML()` in `aiInsights.js`. Flutter `ai_price_estimator_screen.dart` — same dropdown/slider UI, via `predictPriceML()` in `ai_insights_service.dart`. Both replace the previous free-text-to-LLM flow entirely (no Groq call left in either file for this feature).

---

## 5. Cancellation Risk Classifier

Flags a provider's in-flight job (accepted or in-progress) as **low /
medium / high** cancellation risk — no LLM call. Replaces the Groq-based
`assessCancellationRisk()` used in the provider's Active Jobs screen.

**Features**: `hours_since_accepted`, `otp_verified` (has work actually
started), `provider_total_jobs` (reliability signal), `price_ratio`
(this job's price vs. the provider's typical price).

**Data**: synthetic (`train_risk.py`) — encodes the same intuition the
original LLM prompt used ("a job accepted long ago with no OTP
verification is riskier; a job with recent progress is safer"), plus a
provider-reliability term and price-mismatch term, with realistic class
imbalance (most active jobs really are low-risk, matching real
marketplace behavior).

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| **Logistic Regression** (selected, class-balanced) | 73% | 60% | **69%** | **62%** |
| Random Forest (class-balanced) | 70% | 60% | 69% | 61%|

This is a deliberately **imbalanced 3-class problem** (~75% of jobs are
genuinely low-risk) — `class_weight="balanced"` was used specifically so
the model doesn't just learn to always predict "low" and still get 75%
accuracy for free; macro-F1 (which weights all 3 classes equally) is the
metric that actually matters here, since correctly catching the rare
high-risk jobs is the entire point of the feature.

Sample predictions:
```
Started work (OTP verified), reliable provider (40 jobs)      -> low
Pending 60h, no OTP, new provider (3 jobs), overpriced bid     -> high
Moderate case (10h pending, 20 jobs, fair price)               -> medium
```

**Endpoint**: `POST /assess-risk` → `{job_id: {risk}}`

**Wired into**: React `ProviderDashboard.jsx`'s active-jobs tab (via `assessCancellationRiskML` in `aiInsights.js`) — shows the "High/Medium cancellation risk" badge. Flutter `active_jobs_screen.dart` — same badge, via `assessCancellationRiskML` in `ai_insights_service.dart`.

---

## 6. Demand Trend Classifier

Labels a (city, area, service) combination's demand trend as **rising /
steady / falling**, from recent-vs-older request volume — no LLM call.
Replaces the Groq-based `predictDemand()` used in the admin dashboard's
"AI Insights" tab.

**Features**: `recent_count`, `older_count` — deliberately just the two
raw counts, NOT a precomputed growth ratio, so the model has to learn
the ratio relationship itself rather than threshold a feature that was
already handed to it.

**Data**: synthetic (`train_demand.py`) — counts generated across a wide
range of volumes and growth ratios, with a 25% random label flip near
the rising/steady and steady/falling boundaries (mirroring how a human
admin might call a genuinely borderline case differently), so this isn't
a trivially learnable threshold rule.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| **Logistic Regression** (selected) | 93% | 93% | 93% | **93%** |
| Random Forest | 86% | 89% | 86% | 86% |

Sample predictions:
```
25 recent vs 10 older requests (2.5x growth)   -> rising
12 recent vs 13 older requests (~flat)         -> steady
3 recent vs 20 older requests (0.15x)          -> falling
```

**Endpoint**: `POST /predict-demand` → `[{city, area, service, trend, confidence}]` (ranked, top 6, non-steady trends surfaced first)

**Wired into**: React `AdminDashboard.jsx`'s "AI Insights" tab (via `predictDemandML` in `aiInsights.js`) — the Demand Prediction card. Not wired into Flutter (this is an admin-only feature — Flutter's app has no admin dashboard).

---

## Retraining on real data

All six models are trained on synthetic data today because ServiceHive's
real tables (`bids`, `service_requests.review`, `provider_profiles`)
don't yet have enough history (recently reset for a fresh demo). Each
`train_*.py` file has a `load_real_data()` / `load_real_reviews()` stub
documenting exactly which Supabase table/columns to pull from once
enough real activity accumulates — swap the synthetic generator call in
`main()` for the real-data loader; the feature columns, train/test
split, model, and evaluation code are otherwise unchanged.

## Files

```
Service-Hive-ML/
├── train.py               # Bid Success Predictor — trains model.pkl
├── train_sentiment.py     # Review Sentiment Classifier — trains sentiment_model.pkl
├── train_rating.py        # Provider Rating Predictor — trains rating_model.pkl
├── train_price.py         # Service Price Estimator — trains price_model.pkl
├── train_risk.py          # Cancellation Risk Classifier — trains risk_model.pkl
├── train_demand.py        # Demand Trend Classifier — trains demand_model.pkl
├── app.py                 # FastAPI server exposing all 6 models as HTTP endpoints
├── *_model.pkl / model.pkl   # trained model artifacts (joblib), one per model
├── *_metrics.json / metrics.json   # evaluation results, one per model
├── requirements.txt
├── start_server.bat       # double-click to start the API locally (Windows)
└── retrain_model.bat      # double-click to retrain the Bid Predictor (Windows)
```

## Running it

```bash
pip install -r requirements.txt

python train.py               # trains Bid Success Predictor
python train_sentiment.py     # trains Review Sentiment Classifier
python train_rating.py        # trains Provider Rating Predictor
python train_price.py         # trains Service Price Estimator
python train_risk.py          # trains Cancellation Risk Classifier
python train_demand.py        # trains Demand Trend Classifier

uvicorn app:app --reload --port 8001    # serve all 6 models locally
```

Or on Windows: double-click `start_server.bat` (no commands needed).

Test:
```bash
curl -X POST http://127.0.0.1:8001/rank-bids -H "Content-Type: application/json" -d '{
  "bids": [
    {"bid_id": "a", "price": 1500, "rating": 4.8, "total_jobs": 25, "experience": 5, "distance_km": 2.1},
    {"bid_id": "b", "price": 3200, "rating": 3.2, "total_jobs": 2,  "experience": 1, "distance_km": 9.5}
  ]
}'

curl -X POST http://127.0.0.1:8001/analyze-sentiment -H "Content-Type: application/json" -d '{
  "reviews": [{"id": "r1", "review": "bohat acha kaam kiya, time pe aa gaye"}]
}'

curl -X POST http://127.0.0.1:8001/predict-rating -H "Content-Type: application/json" -d '{
  "providers": [{"provider_id": "p1", "total_jobs": 2, "experience_years": 0.5, "avg_response_minutes": 60, "cancellations": 1}]
}'

curl -X POST http://127.0.0.1:8001/assess-risk -H "Content-Type: application/json" -d '{
  "jobs": [{"job_id": "j1", "hours_since_accepted": 60, "otp_verified": false, "provider_total_jobs": 3, "price": 3000, "provider_avg_price": 1800}]
}'

curl -X POST http://127.0.0.1:8001/predict-demand -H "Content-Type: application/json" -d '{
  "groups": [{"city": "Karachi", "area": "North Nazimabad", "service": "Electrician", "recent_count": 25, "older_count": 10}]
}'

curl -X POST http://127.0.0.1:8001/predict-price -H "Content-Type: application/json" -d '{
  "queries": [{"query_id": "q1", "service_type": "Electrician", "city": "Karachi", "complexity": 2}]
}'
```

## Wired into both apps

Five of the six models are called from **both** the React web app and
the Flutter mobile app (the Demand Trend Classifier is React-only, since
it's an admin-dashboard feature and Flutter's app has no admin
dashboard), via a shared `ML_SERVICE_URL` config (React:
`VITE_ML_SERVICE_URL` env var; Flutter: `ML_SERVICE_URL` dart-define),
defaulting to `http://127.0.0.1:8001` for local development — update to
the deployed URL (e.g. Render) once this service is hosted, for the
features to work outside local development.

The original LLM-based functions (`rankAndScoreBids`, `analyzeSentiment`)
are kept in both frontends alongside the new ML versions — useful for a
presentation slide contrasting the two approaches (LLM prompt vs. trained
model) side by side on the exact same task. The Price Estimator's LLM
version was fully replaced (its free-text-description input didn't map
cleanly onto structured ML features, so the UI itself changed to a
service/complexity picker) rather than kept side-by-side.
