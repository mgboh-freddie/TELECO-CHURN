# Customer Churn Prediction API

Predict whether a telecom customer will cancel their subscription using machine learning. Built with XGBoost, calibrated for honest probabilities, and deployed as a production-ready REST API.

## Business Problem

Telecom companies lose millions when customers switch to competitors. This system predicts churn risk from customer data, enabling proactive retention strategies like targeted discounts and service upgrades.

## Dataset

- **Source:** [Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 features
- **Target:** Churn (Yes/No) — 27% churn rate

## Key Features

| Feature | Type | Description |
|---------|------|-------------|
| Contract | Categorical | Month-to-month, One year, Two year |
| InternetService | Categorical | DSL, Fiber optic, No |
| tenure | Numerical | Months with company |
| MonthlyCharges | Numerical | Monthly bill amount |
| TotalCharges | Numerical | Total amount paid |
| MultipleLines | Categorical | Phone service lines |
| OnlineSecurity | Categorical | Security add-on |
| TechSupport | Categorical | Support add-on |
| PaymentMethod | Categorical | Electronic check, Mailed check, etc. |

## Exploratory Data Analysis

Key findings from visual analysis:

- **Contract type** is the strongest churn predictor
- **Month-to-month** customers churn at 3x the rate of two-year contract holders
- **New customers** (tenure < 6 months) show massive early churn spike
- **Higher monthly charges** correlate with higher churn risk
- **Fiber optic** customers churn more than DSL customers

## Model Development

### Baseline Comparison

| Model | Precision | Recall | F1 Score | ROC-AUC | Verdict |
|-------|-----------|--------|----------|---------|---------|
| Logistic Regression | 17% | 87% | 0.61 | 0.842 | Too noisy |
| Random Forest | 88% | 56% | 0.55 | 0.821 | Too cautious |
| **XGBoost** | **74%** | **78%** | **0.76** | — | **Best balance** |

### Hyperparameter Tuning

Used RandomizedSearchCV with:
- 30 iterations
- 5-fold cross-validation
- Scoring: ROC-AUC

**Best parameters:**
- learning_rate: 0.01
- max_depth: 5
- n_estimators: 300
- scale_pos_weight: 2.77 
- subsample: 1.0
- colsample_bytree: 0.8

**Tuned performance:** 84.46% ROC-AUC, 79% recall, 67% precision, 72% F1

### Feature Importance (Top 5)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | Contract_Two year | 32.2% |
| 2 | InternetService_Fiber optic | 21.6% |
| 3 | Contract_One year | 13.3% |
| 4 | InternetService_No | 6.8% |
| 5 | StreamingMovies_Yes | 4.0% |

## Model Calibration

Raw XGBoost probabilities were poorly calibrated:
- Healthy customers: 32% average probability
- Actual churners: 67% average probability

Applied Platt scaling via CalibratedClassifierCV (5-fold CV). Post-calibration:
- Healthy customers: ~18% average probability (honest, low risk)
- At-risk customers: ~52% average probability (realistic, actionable)
- Probability range: 1.3% to 84.3%

## Threshold Optimization

Default 0.5 threshold was suboptimal. Searched thresholds 0.1–0.9 in 0.02 increments.

**Optimal threshold: 0.28** (F1: 0.636)

| Threshold | F1 | Precision | Recall |
|-----------|-----|-----------|--------|
| 0.28 | **0.636** | 53% | 78% |
| 0.30 | 0.634 | 54% | 77% |
| 0.40 | 0.634 | 58% | 70% |

## API Endpoints

### POST /predict_churn

Predict churn risk for a single customer.

**Request:**
```json
{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.0,
    "TotalCharges": 190.0
}
```

**Response:**
```json
{
    "churn_probability": 0.767,
    "will_churn": true,
    "risk_level": "High risk of churn",
    "recommended_action": "Recommend immediate retention efforts",
    "model_threshold": 0.28
}
```

### GET /health

Check API status and model loading.

**Response:**
```json
{
    "status": "healthy",
    "model_loaded": true,
    "best_threshold": 0.28
}
```

## Risk Segmentation

| Probability | Risk Level | Action |
|-------------|------------|--------|
| > 55% | High Risk | Immediate retention offer (discount/upgrade) |
| 28% – 55% | Medium Risk | Proactive outreach (survey/check-in) |
| < 28% | Low Risk | Standard service |

## Tech Stack

- **Python** — core language
- **Pandas / NumPy** — data manipulation
- **Scikit-learn** — preprocessing, metrics, calibration
- **XGBoost** — gradient boosting model
- **FastAPI** — web framework
- **Pydantic** — input validation
- **Docker** — containerization
- **Joblib** — model serialization

## Project Structure

```
customer-churn-api/
├── README.md          ← HERE
├── main.py
├── test_api.py
├── telecom_churn_model.pkl
├── Dockerfile
├── requirements.txt
├── data/
│   └── telecom_churn.csv
└── notebooks/
    └── telecom.ipynb
```

## Run Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Start API
python -m uvicorn main:app --reload --port 8000

# Test
python test_api.py
```

## Run with Docker

```bash
# Build image
docker build -t churn-api .

# Run container
docker run -p 8000:8000 churn-api
```

## Test with curl

```bash
curl -X POST "http://localhost:8000/predict_churn"   -H "Content-Type: application/json"   -d '{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.0,
    "TotalCharges": 190.0
  }'
```

## Key Lessons

1. **Domain expertise wins in feature engineering.** Understanding why contract type and tenure matter led to better model performance than generic approaches.

2. **Calibration is non-negotiable.** Raw model probabilities were compressed and unreliable. CalibratedClassifierCV produced honest confidence estimates suitable for business decisions.

3. **Deployment is where data science proves value.** A model in Jupyter notebook is an experiment. A containerized API handling real requests is a product.

4. **Threshold optimization matters.** Default 0.5 threshold gave suboptimal F1. Grid search found 0.28 as the best balance for this business problem.

5. **Imbalanced data requires careful handling.** 27% churn rate meant standard accuracy was misleading. Optimizing for F1 and using scale_pos_weight prevented the model from ignoring minority class.

## Future Improvements

- [ ] Add batch prediction endpoint (`/predict_batch`)
- [ ] Implement model monitoring and drift detection
- [ ] Add confidence intervals to predictions
- [ ] A/B test retention strategies based on risk segments

## Connect

I am actively seeking Data Science and Machine Learning Engineering opportunities.

- LinkedIn: [(https://www.linkedin.com/in/frederick-mgboh-01381a334)]
- Email: [mgbohfrederick@gmail.com]
- Portfolio: [https://datafolio-gamma.vercel.app/]

---

**Built with curiosity, calibrated with care, deployed with Docker.**
