# College Canteen Lunch Rush — MLOps Project

## Project Information

| Field | Details |
|---|---|
| Course | SCSE3040 — MLOps |
| Problem ID | MP033 |
| Group ID | G090 |
| Batch | 58 |
| Faculty | Dr. Gaurav Tripathi |
| Institution | Bennett University |

## Team Members

| Enrollment Number | Name | Responsibility |
|---|---|---|
| S24CSEU0499 | Shikhar Bhandari | Data Engineering and Machine Learning |
| S24CSEU0831 | Devang Bharti Kumar | FastAPI, API Validation and Testing |
| S24CSEU1712 | Aayush Sharma | Docker, CI/CD and Kubernetes |
| S24CSEU0650 | Kabir Nagdev | Monitoring, Drift Detection and Evaluation |

## 1. Problem Statement

The objective is to predict the number of food plates sold at a college canteen between 12 PM and 3 PM.

The project uses historical canteen information such as student attendance, menu price, temperature, examination schedule, special dishes, queue duration, day type and canteen block.

This is a supervised machine learning regression problem.

**Target variable:** `plates_sold`

**Evaluation metric:** Mean Absolute Error (MAE).

## 2. Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- FastAPI
- Pydantic
- MLflow
- DVC
- Joblib
- Pytest
- Docker
- GitHub Actions
- Kubernetes
- PyYAML

## 3. Project Architecture

```text
Historical Canteen Data
          |
          v
Data Validation and Cleaning
          |
          v
Feature Preprocessing
          |
          v
Regression Model Training
          |
          v
Model Evaluation using MAE
          |
          v
MLflow Experiment Tracking
          |
          v
Model Registry and Champion Selection
          |
          v
Exported Model Artifact
models/model.joblib
          |
          v
FastAPI Prediction Service
          |
          v
Docker Container
          |
          v
Kubernetes Deployment
          |
          v
Monitoring and Model Retraining
```

## 4. Dataset

The project uses three datasets:

| Dataset | Period | Purpose |
|---|---|---|
| train.csv | January–June 2026 | Model training |
| later.csv | July–August 2026 | Drift detection and retraining |
| holdout_features.csv | September 2026 | Final prediction |

Prediction features:

- students_on_campus
- menu_price_rs
- temp_c
- exam_days_left
- special_dishes
- queue_minutes_yesterday
- day_type
- block

Target: `plates_sold`.

## 5. Data Engineering

The data engineering pipeline investigates and handles data-quality issues, including:

- Exact duplicate records.
- Sentinel values in `exam_days_left`.
- Inconsistent categorical spellings.
- Suspicious target values.
- Missing numerical observations.

The preprocessing pipeline uses:

- Median imputation for numerical data.
- StandardScaler for numerical features.
- Most-frequent imputation for categorical data.
- One-Hot Encoding for categorical features.

The original raw datasets are preserved.

## 6. Machine Learning

The project compares three regression algorithms:

1. Random Forest Regressor
2. Gradient Boosting Regressor
3. Decision Tree Regressor

Models are evaluated using Mean Absolute Error.

The current recorded comparison results are:

| Algorithm | Validation MAE |
|---|---:|
| Random Forest | 55.0318 |
| Gradient Boosting | 57.5642 |
| Decision Tree | 62.9194 |

Random Forest achieved the lowest MAE in the recorded initial comparison.

## 7. Experiment Tracking and Model Registry

MLflow is used to track:

- Model parameters.
- Evaluation metrics.
- Dataset SHA-256.
- Training information.
- Model artifacts and run IDs.

Registered model:

`mp033-canteen-champion`

Champion alias:

`champion`

The current champion version must be verified against the latest monitoring promotion decision.

## 8. Model Monitoring

The monitoring pipeline evaluates:

- Population Stability Index (PSI) using 10 bins for numeric features.
- Model MAE separately for A-Block, B-Block and Hostel.
- Worst-served group.
- v1 versus v2 performance on a temporal check set.
- Model promotion based on the required 12% MAE improvement threshold.

## 9. Prediction API

The FastAPI application exposes:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Application health check |
| POST | `/predict` | Predict plates sold |

The prediction endpoint uses the trained model and validates incoming input.

The API enforces the specified business constraints:
- Menu price must not exceed ₹200.
- Students on campus must be at least 400.

Invalid requests return HTTP 422.

## 10. Deployment

The deployment components include:

- Docker image: `mp033-api:1.0`
- Kubernetes Deployment: `mp033-api`
- Kubernetes Service: `mp033-svc`
- Required replicas: 4
- Container port: 8000
- Service port: 80

Readiness and liveness checks use the `/health` endpoint.

## 11. Repository Structure

```text
mlops-project/
│
├── app/
│   └── main.py
│
├── src/
│   └── canteen_ml/
│       ├── data_validation.py
│       ├── data_cleaning.py
│       ├── preprocessing.py
│       ├── train.py
│       ├── compare_models.py
│       ├── registered_models.py
│       ├── verify.py
│       ├── export.py
│       ├── drift.py
│       ├── evaluation.py
│       ├── monitoring.py
│       ├── retraining.py
│       └── holdout.py
│
├── data/
│   ├── raw/
│   └── holdout_features.csv
│
├── models/
│   └── model.joblib
│
├── predictions/
│   └── holdout_predictions.csv
│
├── tests/
│   └── test_api.py
│
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── reports/
├── params.yaml
├── requirements.txt
├── mlflow.db
├── findings.yaml
├── Dockerfile
├── .dockerignore
└── README.md
```

## 12. Installation

Clone the repository:

```bash
git clone https://github.com/kabirnagdev/mlops-project.git
cd mlops-project
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure the source directory for Python imports:

```powershell
$env:PYTHONPATH = "src"
```

Dataset availability depends on the team's agreed DVC remote configuration.

## 13. Running the ML Pipeline

After the required datasets are available:

```bash
python -m canteen_ml.train
python -m canteen_ml.compare_models
```

Model registration and verification:

```bash
python -m canteen_ml.registered_models
python -m canteen_ml.verify
```

Export the champion model:

```bash
python -m canteen_ml.export
```

## 14. Testing

Run:

```bash
pytest -v
```

## 15. Project Repository

GitHub:

https://github.com/kabirnagdev/mlops-project

This project demonstrates an end-to-end machine learning operations workflow, covering data engineering, model development, experiment tracking, API integration, deployment and monitoring.
