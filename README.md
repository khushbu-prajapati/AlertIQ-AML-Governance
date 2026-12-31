# AlertIQ – AML Alert Governance Framework

An end-to-end experimental Anti-Money Laundering (AML) transaction monitoring and alert governance framework combining machine learning, calibrated fraud-risk scoring, batch review prioritization, and reinforcement-learning-based review strategies.

## Live Demo

| Component | Link |
|---|---|
| **Streamlit Dashboard** | [Open AlertIQ Dashboard](https://alertiq-aml-governance.streamlit.app/) |
| **FastAPI Backend** | [Open API](https://alertiq-aml-api.onrender.com/) |
| **Generator V2 API Health** | [Check API Health](https://alertiq-aml-api.onrender.com/health/generator-v2) |
| **GitHub Repository** | [AlertIQ AML Governance](https://github.com/khushbu-prajapati/AlertIQ-AML-Governance) |

*Note: The backend is hosted on Render's free tier and may take a short time to wake up after inactivity.*

---

## Project Overview

AlertIQ is an experimental AML transaction monitoring and governance framework designed to demonstrate how machine learning can support financial transaction risk assessment and investigation workflows.

The framework combines:

- Calibrated machine learning for transaction-level fraud-risk estimation.
- Primary and fallback model integration.
- Batch transaction scoring and risk-based review prioritization.
- Reinforcement learning and contextual bandit policy experiments.
- Alert investigation and status management.
- Audit history for tracking investigation changes.
- Model performance monitoring and drift analysis.

The objective is to demonstrate an integrated workflow from transaction risk assessment to alert investigation and governance.

## Key Features

### 1. Fraud Detection Engine

- Individual transaction risk assessment.
- XGBoost-based primary model with Platt probability calibration.
- Logistic Regression fallback model.
- Fraud probability and risk-band output.
- Input validation for transaction attributes.
- Primary and fallback model status information.

### 2. Risk Review Queue

- Upload and validate transaction batches.
- Batch fraud-risk scoring.
- Rank transactions by predicted risk.
- Prioritize transactions according to a configurable review-capacity reference.
- Add selected transactions to Alert Management.

### 3. Alert Management

- Centralized alert queue.
- Filter alerts by priority and status.
- Assign investigators.
- Update investigation status.
- Record investigation outcomes and notes.
- Track investigation changes through Alert Audit History.

### 4. Intelligent Review Strategies

Experimental review-policy comparisons using:

- Deep Q-Network (DQN).
- Contextual Bandit.
- Review-capacity-based policy evaluation.

These experiments explore how review resources can be allocated across transactions with different risk profiles.

### 5. Fraud Analytics

Provides analytical views of transaction and fraud-related patterns, including relevant transaction characteristics and risk distributions.

### 6. Model Performance & Governance

Includes model performance monitoring and governance-related analysis, such as:

- Probability calibration evaluation.
- Model performance assessment.
- Feature and data drift monitoring.
- Population Stability Index (PSI).
- Kullback–Leibler (KL) divergence.
- Model metadata and configuration tracking.

### 7. Live Risk Feed

Provides a transaction monitoring view for exploring transaction-level risk information and generated alerts.

---

## System Architecture

```mermaid
flowchart TD
    A[Transaction Data] --> B[Streamlit Dashboard]
    B --> C[FastAPI Backend]
    C --> D[Input Validation]
    D --> E[XGBoost + Platt Calibration]
    E --> F{Primary Model Available?}
    F -->|Yes| G[Fraud Risk Probability]
    F -->|No| H[Logistic Regression Fallback]
    H --> G
    G --> I[Risk Assessment]
    I --> J[Batch Review Prioritization]
    J --> K[Alert Management]
    K --> L[Investigation Workflow]
    L --> M[Alert Audit History]
    B --> N[Analytics and Governance]
    N --> O[Model Monitoring and Drift Analysis]
```

## Machine Learning Approach

### Primary Model

**XGBoost + Platt Scaling**

The primary model estimates transaction fraud probabilities. Platt Scaling is used for probability calibration to improve the reliability of predicted probabilities.

### Fallback Model

**Logistic Regression**

A fallback model is configured to support the prediction service when the primary model cannot be used.

### Feature Engineering

The Generator V2 pipeline uses 14 raw transaction input features and transforms them into 20 model-level features before categorical encoding.

The encoded representation contains 42 features.

### Transaction Inputs

The Generator V2 transaction assessment uses:

- Transaction amount.
- Average transaction amount over 30 days.
- Transaction hour.
- Account age.
- Distance from home.
- Failed login count.
- Transaction counts over one hour and 24 hours.
- Transaction channel.
- Transaction country.
- Home country.
- Merchant category.
- Device type.
- Primary device status.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | XGBoost, Scikit-learn |
| Probability Calibration | Platt Scaling |
| Data Processing | Pandas, NumPy |
| Backend API | FastAPI |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Model Persistence | Joblib |
| Reinforcement Learning | DQN, Contextual Bandit |
| API Server | Uvicorn |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud, Render |

---

## API Endpoints

The FastAPI backend provides the following endpoints:

| Endpoint | Purpose |
|---|---|
| `/` | API root |
| `/health` | General API health |
| `/predict` | Legacy prediction endpoint |
| `/health/generator-v2` | Generator V2 model health |
| `/predict/generator-v2` | Individual transaction prediction |
| `/predict/generator-v2/batch` | Batch transaction prediction |

Interactive API documentation:

[Open FastAPI Swagger Documentation](https://alertiq-aml-api.onrender.com/docs)

Generator V2 health check:

[Check Generator V2 Service](https://alertiq-aml-api.onrender.com/health/generator-v2)

---

## Installation and Local Setup

### Prerequisites

- Python 3.13.5 recommended for the local environment.
- Git.
- pip.

### 1. Clone the Repository

```bash
git clone https://github.com/khushbu-prajapati/AlertIQ-AML-Governance.git
cd AlertIQ-AML-Governance
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI Backend

```bash
uvicorn app.main:app --reload
```

The backend will be available at:

`http://127.0.0.1:8000`

### 5. Start the Streamlit Dashboard

Open another terminal in the project directory:

```bash
streamlit run dashboard/streamlit_app.py
```

The dashboard will be available at:

`http://localhost:8501`

For local dashboard-to-API communication, the dashboard uses the local API URL by default. For deployed use, configure the `API_URL` Streamlit secret with the deployed backend URL.

---

## Deployment

### Backend – Render

The FastAPI backend is deployed using Render.

**Build Command:**

```bash
pip install -r requirements.txt
```

**Start Command:**

```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

### Dashboard – Streamlit Community Cloud

The dashboard is deployed from:

- Repository: `khushbu-prajapati/AlertIQ-AML-Governance`
- Branch: `main`
- Main file: `dashboard/streamlit_app.py`

Configure the following secret in Streamlit Community Cloud:

```toml
API_URL = "https://alertiq-aml-api.onrender.com"
```

---

## Model Governance and Responsible Use

AlertIQ demonstrates several governance-oriented practices:

- Separate primary and fallback prediction models.
- Probability calibration.
- Model metadata and configuration management.
- Drift monitoring using PSI and KL divergence.
- Review-capacity-aware transaction prioritization.
- Alert investigation tracking.
- Audit logging of investigation changes.

**Important:** A model-generated alert represents a potential risk and does not establish confirmed fraud. Investigation outcomes should be determined through an appropriate review process.

---

## Dataset and Limitations

This project uses synthetic experimental transaction data for development, testing, and demonstration.

It is not a production banking or financial-crime detection system.

- Synthetic data does not represent the full complexity of real financial transactions.
- Experimental model results should not be interpreted as guaranteed real-world fraud detection performance.
- Review prioritization is a decision-support mechanism, not an automatic determination of criminal activity.
- Production deployment would require real-world validation, security assessment, privacy controls, regulatory review, and ongoing model monitoring.

---

## Future Enhancements

- Integration with validated real-world AML datasets.
- Advanced explainability using SHAP.
- More comprehensive model monitoring.
- Role-based investigator access.
- Enhanced audit export and reporting.
- Additional model and review-policy comparisons.
- Production-grade authentication and security controls.

---

## Project Author

**Khushbu Prajapati**

Computer Engineering | AI/ML | Data Science | Python | FastAPI | Streamlit

GitHub: [khushbu-prajapati](https://github.com/khushbu-prajapati)

---

## Disclaimer

AlertIQ is an educational and experimental portfolio project developed to demonstrate machine learning, transaction risk assessment, API integration, review prioritization, and alert governance workflows.

It is not intended to replace regulated AML compliance systems, professional investigation, or financial institution decision-making.
