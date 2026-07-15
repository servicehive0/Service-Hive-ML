"""
ServiceHive ML API — serves SIX trained models (train.py, train_sentiment.py,
train_rating.py, train_price.py, train_risk.py, train_demand.py), none of
which call an LLM:

1. POST /rank-bids          — bid acceptance probability (classification)
2. POST /analyze-sentiment  — review sentiment (NLP text classification)
3. POST /predict-rating     — expected provider rating (regression)
4. POST /predict-price      — fair PKR price range for a job (regression)
5. POST /assess-risk        — job cancellation risk (multi-class classification)
6. POST /predict-demand     — (area, service) demand trend (multi-class classification)

Each endpoint's request/response shape deliberately mirrors what the
existing Groq-based aiInsights.js / ai_insights_service.dart functions
already return, so swapping the LLM call for the matching ML endpoint in
either frontend is a one-line change, not a UI rewrite.

Run locally:
    uvicorn app:app --reload --port 8001
"""

from typing import List, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="ServiceHive ML API")

# The frontends call this from a browser (React, different origin) and from
# the Flutter app — CORS wide-open is fine here since this endpoint takes no
# credentials and returns no sensitive data, same trust level as calling
# Groq's public API directly from the client.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_bid_bundle = joblib.load("model.pkl")
_bid_model = _bid_bundle["model"]
_bid_features = _bid_bundle["features"]
_bid_model_name = _bid_bundle["model_name"]

_sentiment_bundle = joblib.load("sentiment_model.pkl")
_sentiment_pipeline = _sentiment_bundle["pipeline"]
_sentiment_model_name = _sentiment_bundle["model_name"]

_rating_bundle = joblib.load("rating_model.pkl")
_rating_model = _rating_bundle["model"]
_rating_features = _rating_bundle["features"]
_rating_model_name = _rating_bundle["model_name"]

_price_bundle = joblib.load("price_model.pkl")
_price_pipeline = _price_bundle["pipeline"]
_price_model_name = _price_bundle["model_name"]
_price_known_services = set(_price_bundle["services"])
_price_known_cities = set(_price_bundle["cities"])

_risk_bundle = joblib.load("risk_model.pkl")
_risk_model = _risk_bundle["model"]
_risk_features = _risk_bundle["features"]
_risk_model_name = _risk_bundle["model_name"]

_demand_bundle = joblib.load("demand_model.pkl")
_demand_model = _demand_bundle["model"]
_demand_features = _demand_bundle["features"]
_demand_model_name = _demand_bundle["model_name"]


class BidIn(BaseModel):
    bid_id: str
    price: float
    rating: Optional[float] = None
    total_jobs: Optional[int] = None
    experience: Optional[float] = None
    distance_km: Optional[float] = None


class RankRequest(BaseModel):
    bids: List[BidIn]


class ReviewIn(BaseModel):
    id: str
    review: str


class SentimentRequest(BaseModel):
    reviews: List[ReviewIn]


class ProviderStatsIn(BaseModel):
    provider_id: str
    total_jobs: Optional[int] = None
    experience_years: Optional[float] = None
    avg_response_minutes: Optional[float] = None
    cancellations: Optional[int] = None


class RatingRequest(BaseModel):
    providers: List[ProviderStatsIn]


class PriceQueryIn(BaseModel):
    query_id: str
    service_type: str
    city: Optional[str] = None
    complexity: Optional[int] = None  # 1 (simple) - 5 (complex); defaults to 3 (typical) if omitted


class PriceRequest(BaseModel):
    queries: List[PriceQueryIn]


class JobRiskIn(BaseModel):
    job_id: str
    hours_since_accepted: Optional[float] = None
    otp_verified: Optional[bool] = None
    provider_total_jobs: Optional[int] = None
    price: Optional[float] = None
    provider_avg_price: Optional[float] = None  # used to compute price_ratio; falls back to 1.0 ratio if omitted


class RiskRequest(BaseModel):
    jobs: List[JobRiskIn]


class DemandQueryIn(BaseModel):
    city: str
    area: str
    service: str
    recent_count: int
    older_count: int


class DemandRequest(BaseModel):
    groups: List[DemandQueryIn]


@app.get("/")
def health():
    return {
        "status": "ok",
        "models": {
            "bid_predictor": _bid_model_name,
            "sentiment_classifier": _sentiment_model_name,
            "rating_predictor": _rating_model_name,
            "price_estimator": _price_model_name,
            "risk_classifier": _risk_model_name,
            "demand_classifier": _demand_model_name,
        },
    }


@app.post("/rank-bids")
def rank_bids(payload: RankRequest):
    bids = payload.bids
    if not bids:
        return []

    avg_price = sum(b.price for b in bids) / len(bids)

    rows = []
    for b in bids:
        rows.append({
            "rating": b.rating if b.rating is not None else 4.0,          # neutral defaults for
            "total_jobs": b.total_jobs if b.total_jobs is not None else 0,  # brand-new providers
            "experience_years": b.experience if b.experience is not None else 0,
            "distance_km": b.distance_km if b.distance_km is not None else 5.0,
            "price_ratio": (b.price / avg_price) if avg_price > 0 else 1.0,
        })

    X = pd.DataFrame(rows)[_bid_features]
    probs = _bid_model.predict_proba(X)[:, 1]  # probability of class "accepted"

    scored = [
        {"bid_id": b.bid_id, "success_score": round(float(p) * 100)}
        for b, p in zip(bids, probs)
    ]
    scored.sort(key=lambda r: r["success_score"], reverse=True)
    for i, r in enumerate(scored, start=1):
        r["rank"] = i

    return scored


@app.post("/analyze-sentiment")
def analyze_sentiment(payload: SentimentRequest):
    """NLP text classification (TF-IDF + Naive Bayes) — no LLM call.
    Mirrors analyzeSentiment() in aiInsights.js: returns {id: sentiment}."""
    reviews = payload.reviews
    if not reviews:
        return {}

    texts = [r.review for r in reviews]
    preds = _sentiment_pipeline.predict(texts)

    return {r.id: pred for r, pred in zip(reviews, preds)}


@app.post("/predict-rating")
def predict_rating(payload: RatingRequest):
    """Regression — predicts an expected star rating (1.0-5.0) for
    providers who don't have enough real reviews yet, from their track
    record (jobs done, experience, responsiveness, cancellations)."""
    providers = payload.providers
    if not providers:
        return []

    rows = []
    for p in providers:
        rows.append({
            "total_jobs": p.total_jobs if p.total_jobs is not None else 0,
            "experience_years": p.experience_years if p.experience_years is not None else 0,
            "avg_response_minutes": p.avg_response_minutes if p.avg_response_minutes is not None else 30,
            "cancellations": p.cancellations if p.cancellations is not None else 0,
        })

    X = pd.DataFrame(rows)[_rating_features]
    preds = _rating_model.predict(X)
    preds = [max(1.0, min(5.0, float(p))) for p in preds]

    return [
        {"provider_id": p.provider_id, "predicted_rating": round(pred, 2)}
        for p, pred in zip(providers, preds)
    ]


@app.post("/predict-price")
def predict_price(payload: PriceRequest):
    """Regression (One-Hot-Encoding + Random Forest) — predicts a fair
    PKR price range for a job from its service type, city, and rough
    complexity. Mirrors the min_price/max_price shape the Groq-based
    price estimator already returns, so this is a drop-in swap for the
    numeric part of AiPriceEstimatorModal.jsx / ai_price_estimator_screen.dart."""
    queries = payload.queries
    if not queries:
        return []

    rows = []
    for q in queries:
        rows.append({
            # Unknown service/city values fall back to a neutral match —
            # the one-hot encoder was built with handle_unknown="ignore",
            # so an unrecognized category just contributes no signal
            # rather than erroring.
            "service_type": q.service_type if q.service_type in _price_known_services else q.service_type,
            "city": q.city if (q.city and q.city in _price_known_cities) else (q.city or "Karachi"),
            "complexity": q.complexity if q.complexity is not None else 3,
        })

    X = pd.DataFrame(rows)
    preds = _price_pipeline.predict(X)
    preds = [max(300.0, min(15000.0, float(p))) for p in preds]

    results = []
    for q, p in zip(queries, preds):
        margin = p * 0.18  # +/-18% band, same spirit as the LLM version's min/max range
        results.append({
            "query_id": q.query_id,
            "service_type": q.service_type,
            "min_price": round(max(300.0, p - margin), -1),
            "max_price": round(p + margin, -1),
        })
    return results


@app.post("/assess-risk")
def assess_risk(payload: RiskRequest):
    """Multi-class classification (Logistic Regression, class-balanced) —
    flags an in-flight job as low/medium/high cancellation risk. Mirrors
    assessCancellationRisk() in aiInsights.js: returns {job_id: {risk, ...}}."""
    jobs = payload.jobs
    if not jobs:
        return {}

    rows = []
    for j in jobs:
        price_ratio = 1.0
        if j.price is not None and j.provider_avg_price:
            price_ratio = j.price / j.provider_avg_price
        rows.append({
            "hours_since_accepted": j.hours_since_accepted if j.hours_since_accepted is not None else 0,
            "otp_verified": int(bool(j.otp_verified)),
            "provider_total_jobs": j.provider_total_jobs if j.provider_total_jobs is not None else 0,
            "price_ratio": price_ratio,
        })

    X = pd.DataFrame(rows)[_risk_features]
    preds = _risk_model.predict(X)

    return {j.job_id: {"risk": pred} for j, pred in zip(jobs, preds)}


@app.post("/predict-demand")
def predict_demand(payload: DemandRequest):
    """Multi-class classification (Logistic Regression) — labels a
    (city, area, service) combination's demand trend as rising/steady/
    falling from recent-vs-older request volume. Mirrors predictDemand()
    in aiInsights.js: returns a ranked list of the most notable trends."""
    groups = payload.groups
    if not groups:
        return []

    X = pd.DataFrame([{"recent_count": g.recent_count, "older_count": g.older_count} for g in groups])[_demand_features]
    preds = _demand_model.predict(X)
    probs = _demand_model.predict_proba(X)
    class_index = {c: i for i, c in enumerate(_demand_model.classes_)}

    results = []
    for g, trend, prob_row in zip(groups, preds, probs):
        confidence = float(prob_row[class_index[trend]])
        results.append({
            "city": g.city,
            "area": g.area,
            "service": g.service,
            "trend": trend,
            "confidence": round(confidence, 3),
        })

    # Surface the most confident non-steady calls first — mirrors the LLM
    # version's "ranked most-important first, at most 6 items" behavior.
    results.sort(key=lambda r: (r["trend"] != "steady", r["confidence"]), reverse=True)
    return results[:6]
