# Service-Hive-ML — Deploy Guide (Render, free)

Follow these steps once. After this, the ML server runs 24/7 in the
cloud — no laptop, no `.bat` file, works from any phone running the
Flutter app.

## Step 1 — Put this folder on GitHub

If you don't already have this project on GitHub:

1. Go to https://github.com/new
2. Name it `Service-Hive-ML` (or anything), keep it **Private** if you
   don't want it public, click **Create repository**.
3. On your PC, open a terminal in the `Service-Hive-ML` folder and run:
   ```
   git init
   git add .
   git commit -m "Initial ML service"
   git branch -M main
   git remote add origin https://github.com/<your-username>/Service-Hive-ML.git
   git push -u origin main
   ```
   (Replace `<your-username>` with your actual GitHub username. GitHub
   will show you this exact URL after creating the repo.)

## Step 2 — Create a Render account

1. Go to https://render.com and sign up (free — "Sign up with GitHub"
   is the fastest option, and lets Render see your repos automatically).

## Step 3 — Deploy

1. On the Render dashboard, click **New +** → **Web Service**.
2. Connect your GitHub account if asked, then select the
   `Service-Hive-ML` repository.
3. Render will detect `render.yaml` in this folder automatically and
   pre-fill everything (build command, start command, Python runtime).
   Just confirm and click **Create Web Service**.
   - If it does NOT auto-detect, fill in manually:
     - **Runtime**: Python 3
     - **Build Command**: `pip install -r requirements.txt`
     - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
     - **Plan**: Free
4. Wait 3-5 minutes for the first deploy (it installs scikit-learn,
   pandas, etc. — this only happens once, later deploys are faster).
5. Once it says "Live", copy the URL Render gives you — it looks like:
   ```
   https://servicehive-ml.onrender.com
   ```

## Step 4 — Confirm it works

Open that URL in a browser (just paste it, no `/rank-bids` needed) —
you should see:
```json
{"status":"ok","models":{"bid_predictor":"logistic_regression", ...}}
```
If you see that, the server is live and reachable from anywhere.

## Step 5 — Point the Flutter app at it

Every screen that calls the ML server reads a single config value —
`ML_SERVICE_URL` — which defaults to `http://127.0.0.1:8001` (your
laptop) unless you override it. To build the APK pointing at the real
deployed server instead:

```
flutter build apk --release --dart-define=ML_SERVICE_URL=https://servicehive-ml.onrender.com
```

(Replace the URL with your actual Render URL from Step 3.) Build this
APK the same way you always have — this is just one extra
`--dart-define` flag added to the same command.

**For `flutter run` during development** (testing on a connected
phone/emulator), same idea:
```
flutter run --dart-define=ML_SERVICE_URL=https://servicehive-ml.onrender.com
```

Do the equivalent for React if/when you deploy the web app: set
`VITE_ML_SERVICE_URL=https://servicehive-ml.onrender.com` in
`Service-Hive-React/.env` (or your hosting provider's environment
variables panel), then rebuild (`npm run build`).

## Note: free tier "cold start"

Render's free plan puts the server to sleep after 15 minutes of no
traffic. The next request after that takes ~30-50 seconds to wake it up
(one-time per sleep cycle, then it's fast again). This means:
- If you're demoing live, open the Render URL in a browser ~2 minutes
  before your demo to "wake it up" first.
- In the app itself, this just means the first ML-powered screen a user
  opens after a period of inactivity might take a few extra seconds —
  every screen already treats a slow/failed ML call as "no insight
  available" and stays fully usable regardless (this was built in from
  the start, not something to fix).

## Retraining after deploy

If you retrain a model locally (`python train_risk.py` etc.), the
updated `.pkl` file needs to reach Render too:
```
git add .
git commit -m "Retrain models"
git push
```
Render auto-redeploys on every push to `main` — no manual redeploy step
needed.
