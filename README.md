# Customer Churn Prediction

[![CI](https://github.com/AnishHarekar/Customer_Churn_Prediction_Model/actions/workflows/ci.yaml/badge.svg)](https://github.com/AnishHarekar/Customer_Churn_Prediction_Model/actions/workflows/ci.yaml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A machine learning project that predicts which telecom customers are likely to leave, served through a **FastAPI** service with a small web form, packaged in **Docker** and checked by **GitHub Actions**.

The model is trained on the public IBM Telco Customer Churn dataset (7,043 customers, about 26.5% of whom churned). The final model is a **Logistic Regression** pipeline that ranks customers by risk and flags those above a tuned threshold.

![Churn risk form](docs/app-screenshot.png)

## Results

All numbers below are on a held-out test set of 1,409 customers (374 of whom churned). The test set was used once, after the model and threshold were chosen on the training data.

| Metric | Value |
|---|---|
| ROC-AUC | **0.849** |
| PR-AUC | **0.645** (a random model scores about 0.265) |
| Threshold | 0.597 (chosen on training data) |
| Recall | 0.72 (269 of 374 churners caught) |
| Precision | 0.56 |
| F1 | 0.63 |
| Accuracy | 0.775 |
| Customers flagged | 34% |

**Confusion matrix** (rows are actual, columns are predicted):

| | Predicted stay | Predicted leave |
|---|---|---|
| **Actually stayed** | 823 | 212 |
| **Actually left** | 105 | 269 |

**Ranking quality.** If a retention team contacted only the highest-risk customers:

| Contact the top | Share of all churners reached | Lift vs random |
|---|---|---|
| 10% | 29% | 2.9x |
| 20% | 51% | 2.5x |
| 30% | 67% | 2.2x |

### Model comparison

Five-fold stratified cross-validation on the training set:

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Gradient Boosting | 0.863 | 0.686 |
| Random Forest | 0.861 | 0.672 |
| **Logistic Regression** | 0.859 | 0.679 |
| AdaBoost | 0.859 | 0.672 |
| Dummy baseline | 0.500 | 0.265 |

The four real models are within noise of each other (fold-to-fold variation is about 0.02). A tuned Random Forest reached a cross-validated PR-AUC of 0.686, also no clear gain. Because nothing was clearly better, **Logistic Regression was chosen for being simple, fast and explainable.**

### What drives churn

![Strongest drivers of churn](docs/churn-drivers.png)

Short tenure, month-to-month contracts and fiber-optic internet push risk up. Longer tenure, two-year contracts, having dependents and DSL push it down. The notebook also includes SHAP plots (`LinearExplainer`) that show these effects per customer.

## Key design decisions

- **Removed leakage and unusable columns.** `Churn Label`, `Churn Score` and `Churn Reason` are only known after a customer has churned. `CLTV` is an IBM-computed value that a real user would not have. The ID, `Count`, `Country`, `State`, `City`, `Zip Code`, `Lat Long`, `Latitude` and `Longitude` were also dropped, leaving 19 input features.
- **Judged models on ranking metrics, not accuracy.** With 26.5% churn, a model that predicts "nobody leaves" scores 73.5% accuracy, so ROC-AUC, PR-AUC and lift were used instead.
- **Chose the threshold without touching the test set.** Out-of-fold probabilities from cross-validation on the training data were used to find the threshold that maximises F1. The test set only confirmed it.
- **Kept preprocessing inside the pipeline.** Imputing, scaling and one-hot encoding are fitted inside each cross-validation fold, which prevents leakage.
- **Reported a "risk score", not a probability.** `class_weight="balanced"` shifts the scores upward, so they rank customers well but are not literal chances of leaving.

## Project structure

```
.
├── main.py                  # FastAPI app: /predict, /health, serves the form
├── churn_model.joblib       # Trained Logistic Regression pipeline
├── churn_config.joblib      # Threshold and expected input columns
├── static/index.html        # Web form that calls /predict
├── notebooks/
│   └── Customer_Churn_Model.ipynb   # Cleaning, EDA, model comparison, tuning, SHAP
├── tests/test_api.py        # API tests
├── Dockerfile
├── requirements.txt         # Runtime dependencies
├── requirements-dev.txt     # Adds pytest and ruff
├── pytest.ini
├── ruff.toml
├── docs/                    # README images
└── .github/workflows/ci.yaml
```

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open:

- `http://127.0.0.1:8000/` for the form
- `http://127.0.0.1:8000/docs` for the interactive API page
- `http://127.0.0.1:8000/health` for a health check

### With Docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## API

`POST /predict` takes 19 fields and returns a risk score. Invalid categories (for example a misspelled contract type) return a `422` error instead of a silent wrong answer.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male", "senior_citizen": "No", "partner": "No", "dependents": "No",
    "tenure_months": 2, "phone_service": "Yes", "multiple_lines": "No",
    "internet_service": "Fiber optic", "online_security": "No", "online_backup": "No",
    "device_protection": "No", "tech_support": "No", "streaming_tv": "No",
    "streaming_movies": "No", "contract": "Month-to-month", "paperless_billing": "Yes",
    "payment_method": "Electronic check", "monthly_charges": 85, "total_charges": 170
  }'
```

```json
{
  "churn_risk_score": 0.8342,
  "churn_prediction": 1,
  "threshold": 0.5967,
  "result": "High Risk"
}
```

## Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

On every push and pull request, GitHub Actions runs Ruff, runs the tests, builds the Docker image and smoke-tests `/health` on the running container.

## Reproduce the analysis

1. Download the IBM Telco Customer Churn dataset (`Telco_customer_churn.xlsx`) and place it next to the notebook in `notebooks/`. The file is not committed (see `.gitignore`).
2. Open `notebooks/Customer_Churn_Model.ipynb` and run all cells. The last cells save `churn_model.joblib` and `churn_config.joblib`.

Keep the scikit-learn version in `requirements.txt` when reloading the saved model, because pickled models can break across versions.

## Limitations

- The dataset is a single snapshot of one (California) telecom company, so the model may not transfer to other markets.
- Scores rank risk but are not calibrated probabilities.
- The threshold trades precision against recall, and the right setting depends on the cost of a retention offer versus a lost customer.
- There is no monitoring or retraining pipeline yet.

## Next steps

- Calibrate the probabilities and pick the threshold from real offer and customer-value costs.
- Add drift monitoring and a scheduled retraining job.
- Log predictions and add authentication to the API.

## Tech stack

Python, pandas, scikit-learn, SHAP, FastAPI, Pydantic, joblib, pytest, Ruff, Docker, GitHub Actions.

## Author

**Anish Harekar** · [GitHub](https://github.com/AnishHarekar)

Released under the [MIT License](LICENSE).
