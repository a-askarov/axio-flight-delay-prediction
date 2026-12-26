cat << 'EOF' > README.md
# AXIO — Flight Delay Prediction & Ops Dashboard

Leak-free machine learning pipeline and local operations dashboard for predicting flight departure delays ($\ge 15$ min) **60 minutes prior to scheduled departure**.

*Originally prototyped during the DATAbility Hackathon (Team 2) and subsequently audited, refactored, and rebuilt independently into a tested, cost-sensitive ML pipeline.*

---

## Key Audit Findings & Engineering Fixes

An end-to-end data and leakage audit on the dataset (**9,197 flights** across two US hubs) uncovered several critical issues in the original hackathon baseline:

- **Aircraft turnaround integrity:** ~95% of naive lag-based connections linked flights across non-matching airports. Replaced with strict airport-verified direct turnarounds (`origin == prev_dest`) within realistic buffer bounds.
- **Misclassified cancellations:** 652 cancelled flights were previously imputed as on-time (`0`), distorting historical delay rates. Cancellations are now excluded (`NaN`) from delay-rate denominators and tracked separately.
- **Temporal leakage elimination:** Enforced a strict $T - 60\text{ min}$ observability cutoff for inbound aircraft states, a 75-minute lag for rolling historical delay/cancellation rates, and train-only reference distributions for airport congestion percentiles.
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
├── docs/assets/                        # Evaluation charts (calibration, cost curve, feature importance)
├── data/                               # Bundled sample flight/weather dataset & scored outputs
└── requirements.txt                    # Python dependencies
