# AXIO — Flight Delay Prediction & Ops Dashboard

Leak-free machine learning pipeline and local operations dashboard for predicting flight departure delays (>= 15 min) **60 minutes prior to scheduled departure**.

*Originally prototyped during the DATAbility Hackathon (Team 2) and subsequently audited, refactored, and rebuilt independently into a tested, cost-sensitive ML pipeline.*

![AXIO Flight Delay Control Dashboard](docs/assets/dashboard.png)

---

## Key Audit Findings & Engineering Fixes

An end-to-end data and leakage audit on the dataset (**9,197 flights** across two US hubs) uncovered several critical issues in the original hackathon baseline:

- **Aircraft turnaround integrity:** ~95% of naive lag-based connections linked flights across non-matching airports. Replaced with strict airport-verified direct turnarounds (`origin == prev_dest`) within realistic buffer bounds.
- **Misclassified cancellations:** 652 cancelled flights were previously imputed as on-time (`0`), distorting historical delay rates. Cancellations are now excluded (`NaN`) from delay-rate denominators and tracked separately.
- **Temporal leakage elimination:** Enforced a strict `T - 60 min` observability cutoff for inbound aircraft states, a 75-minute lag for rolling historical delay/cancellation rates, and train-only reference distributions for airport congestion percentiles.
- **Weather feature calibration:** Rescaled weather severity thresholds (`0–100`) and split light vs. moderate snowfall codes to reflect actual winter dataset distributions.

## Modeling & Business Impact

- **Validation:** Chronological (time-based) split comparing three model families with probability calibration.
- **Selected Model:** `HistGradientBoosting` achieving **0.68 ROC-AUC** under strict leak-free evaluation.
- **Cost-Sensitive Decisioning:** Applied an operational **4:1 asymmetric cost ratio** (missed delay vs. false alarm), reducing expected error costs by **52%** compared to standard accuracy-driven thresholding.

### Calibration, Cost Curve & Feature Importance

| Probability Calibration & Cost Optimization | Feature Importance |
| :---: | :---: |
| ![Calibration and Cost](docs/assets/calibration_and_cost.png) | ![Feature Importance](docs/assets/feature_importance.png) |

---

## Project Structure

```text
.
├── app.py                              # Local Python REST API & ops dashboard server
├── frontend/                           # Interactive Risk Queue UI (filters, briefs, CSV upload/export)
├── logic/
│   ├── features.py                     # Leak-safe feature engineering (T-60m cutoff, rolling lags, weather)
│   └── flight_delay_prediction_cv.py   # Training, calibration, and scoring pipeline
├── tests/
│   └── test_pipeline.py                # Automated pytest suite guarding against data leakage & regressions
├── docs/assets/                        # Dashboard preview & evaluation charts
├── data/                               # Bundled sample flight/weather dataset & scored outputs
└── requirements.txt                    # Python dependencies
```

---

## Quick Start

### 1. Install Dependencies

```bash
git clone [https://github.com/a-askarov/axio-flight-delay-prediction.git](https://github.com/a-askarov/axio-flight-delay-prediction.git)
cd axio-flight-delay-prediction
pip install -r requirements.txt
```

### 2. Run the Test Suite

Verifies `T - 60 min` observability cutoffs, 75-minute rolling lags, cancellation handling, train-only congestion percentiles, weather score bounds, and leak-free feature schemas:

```bash
pytest -v
```

### 3. Launch the Ops Dashboard

```bash
python app.py --port 8765
```

Open `http://localhost:8765` in your browser.

---

## Dashboard & API Overview

- **Risk Queue:** Filter scored flights by risk tier, origin, carrier, destination, or departure window, and click any flight to inspect its controller brief (risk drivers, weather alerts, recommended action).
- **Interactive Scoring:** Upload a custom CSV via `+ CSV` and trigger `Run` to re-score and export results.

**REST Endpoints:**

```text
GET  /api/results         # Fetch latest scored flights
POST /api/run-prediction  # Run the ML scoring pipeline
GET  /api/download        # Export scored flights as CSV
GET  /api/health          # Service health check
```