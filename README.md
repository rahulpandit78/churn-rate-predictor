# Customer Churn Prediction — Full Stack

An end-to-end churn prediction system: a scikit-learn model trained on real
customer demographic and behavioral data, served through a FastAPI backend,
with a live dashboard frontend.

**Tech stack:** Python, Pandas, NumPy, Scikit-learn, Matplotlib (ML) · FastAPI (backend) · HTML/CSS/JS (frontend)

## What it does

- Trains and compares three classifiers (Logistic Regression, Random Forest,
  Gradient Boosting) on the [IBM Telco Customer Churn dataset](data/telco_churn.csv)
  (7,043 customers, 20 features).
- Performs data cleaning, feature engineering (`AvgMonthlySpend`,
  `IsNewCustomer`, `NumServices`), and EDA (class balance, tenure/charges vs.
  churn, correlation heatmap — saved to `notebooks/figures/`).
- Evaluates every model on **Accuracy, Precision, Recall, F1-Score, and
  ROC-AUC**, picks the best by ROC-AUC, and persists it.
- Serves live predictions through a REST API.
- A dashboard lets you fill in a customer profile and see their churn
  probability as a risk-meter, in real time.

## Project structure

```
churn-project/
├── data/telco_churn.csv          # dataset
├── notebooks/
│   ├── train_model.py            # EDA + preprocessing + training pipeline
│   └── figures/                  # saved EDA/evaluation plots
├── model/
│   ├── churn_model.joblib        # trained pipeline (preprocessing + model)
│   ├── metrics.json              # evaluation results for all 3 models
│   └── feature_schema.json       # feature metadata used by the API/frontend
├── backend/
│   └── app.py                    # FastAPI service (/api/predict, /api/schema, /api/metrics)
├── frontend/
│   └── index.html                # dashboard (calls the API, no build step)
├── requirements.txt
└── README.md
```

## Setup

```bash
cd churn-project
python3 -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

## 1. Train the model

```bash
python3 notebooks/train_model.py
```

This reads `data/telco_churn.csv`, runs EDA (saves plots to
`notebooks/figures/`), engineers features, trains all three models, prints a
full classification report for each, and saves the best pipeline to
`model/churn_model.joblib`.

## 2. Run the app (backend + frontend together)

```bash
uvicorn backend.app:app --reload --port 8000
```

Open **http://localhost:8000** — the FastAPI app serves the dashboard
directly, so there's nothing else to start.

### API endpoints

| Method | Path            | Description                          |
|--------|-----------------|---------------------------------------|
| GET    | `/api/health`   | Health check                          |
| GET    | `/api/schema`   | Feature names, types, category values |
| GET    | `/api/metrics`  | Accuracy/Precision/Recall/F1/ROC-AUC for all trained models |
| POST   | `/api/predict`  | Takes a customer profile, returns churn probability + risk level |

Example request:

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":2,
    "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
    "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
    "StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month",
    "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
    "MonthlyCharges":95.5,"TotalCharges":190.0
  }'
```

## Results (this run)

Logistic Regression was selected as the best model by ROC-AUC. See
`model/metrics.json` for exact numbers and `notebooks/figures/` for the
confusion matrix and ROC curve — re-running training may shift numbers
slightly since it's not perfectly deterministic across environments.

## Notes for extending this for your resume/portfolio

- Swap in a different dataset by keeping the same `Churn` target column
  convention, or generalize `train_model.py`'s column lists.
- Add SHAP explainability (you've already done this pattern in your fake job
  listing detector) to show *why* a customer is flagged high-risk.
- Containerize with Docker, or deploy the FastAPI backend to Render/Railway
  and the frontend to Vercel/Netlify for a live demo link on your resume.
