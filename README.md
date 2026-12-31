# AlertIQ – AML Alert Governance Framework

An experimental, end-to-end Anti-Money Laundering (AML) transaction monitoring and alert governance framework combining machine learning, calibrated fraud-risk scoring, batch transaction prioritization, reinforcement learning-based review strategies, and investigation workflows.

<p align="center">

**Live Demo:** [Streamlit Dashboard](https://alertiq-aml-governance.streamlit.app/) · [FastAPI Backend](https://alertiq-aml-api.onrender.com) · [API Documentation](https://alertiq-aml-api.onrender.com/docs)

</p>

---

## 1. Project Overview

AlertIQ is a machine-learning-driven AML transaction monitoring framework designed to demonstrate how financial institutions can combine predictive analytics, risk prioritization, and structured alert management in a unified workflow.

Traditional transaction monitoring systems often generate large volumes of alerts, creating operational challenges for investigation teams. AlertIQ explores how calibrated machine learning models and intelligent review strategies can support more informed transaction assessment and investigation prioritization.

The framework integrates:

- Machine learning-based transaction fraud-risk prediction.
- Probability calibration for more meaningful risk scores.
- Primary and fallback model architecture.
- Individual and batch transaction scoring through FastAPI.
- Risk-based transaction prioritization.
- Reinforcement learning-based review strategy experimentation.
- Alert investigation and audit-history management.
- Model performance and feature-drift monitoring.

**Project objective:** Demonstrate an integrated AML monitoring and governance workflow, from transaction risk assessment to investigation and review prioritization.

> **Important:** AlertIQ is an experimental demonstration built using synthetic data. It is not a production-certified AML solution and should not be used to make real financial, regulatory, or customer-impacting decisions.

---

## 2. Live Application

| Component | Description | Link |
|---|---|---|
| Streamlit Dashboard | Interactive AML monitoring and governance interface | [Open Dashboard](https://alertiq-aml-governance.streamlit.app/) |
| FastAPI Backend | Transaction risk prediction service | [Open API](https://alertiq-aml-api.onrender.com) |
| Swagger Documentation | Interactive API endpoint documentation | [Open Swagger UI](https://alertiq-aml-api.onrender.com/docs) |
| Transaction Risk API Health | Primary and fallback model service health | [Check API Health](https://alertiq-aml-api.onrender.com/health/generator-v2) |
| GitHub Repository | Source code and project documentation | [View Repository](https://github.com/khushbu-prajapati/AlertIQ-AML-Governance) |

**Deployment note:** The backend uses a free hosting tier and may take additional time to respond after a period of inactivity.

---

## 3. Key Features and Dashboard Modules

AlertIQ provides nine integrated dashboard modules.

### 1. Overview

Provides a centralized view of the AML monitoring environment, including key transaction and alert indicators, monitoring summaries, and system-level insights.

### 2. Transaction Monitoring

Supports transaction-level monitoring and provides visibility into transaction activity and associated risk information.

### 3. Fraud Analytics

Presents analytical insights into transaction fraud patterns, fraud distribution, and risk-related trends.

### 4. Risk Assessment

Provides an interface for assessing transaction risk using transaction attributes and the integrated prediction service.

### 5. Model Performance

Provides visibility into machine learning model evaluation and monitoring, including model performance indicators and feature-drift analysis.

### 6. Alert Management

Supports alert investigation and governance workflows, including:

- Alert status management.
- Investigation updates.
- Investigation decisions.
- Investigator information.
- Alert audit history.

Investigation decisions include:

- Pending
- Confirmed Fraud
- False Positive
- Unable to Determine

Alert statuses include:

- New
- Under Review
- Escalated
- Closed

### 7. Intelligent Review Strategies

Demonstrates reinforcement learning-based transaction review strategies using Deep Q-Network (DQN) and Contextual Bandit approaches.

The module supports experimentation with review prioritization and resource-allocation strategies.

### 8. Fraud Detection Engine

Provides individual transaction fraud-risk assessment through the AlertIQ Transaction Risk Engine, an ML-powered prediction service integrated with FastAPI.

Key capabilities include:

- Transaction input validation.
- Machine learning-based fraud probability estimation.
- Risk-level classification.
- Primary model prediction.
- Configured fallback model support.
- API-based prediction response.

### 9. Risk Review Queue

Supports batch transaction review and risk-based prioritization.

Key capabilities include:

- Batch transaction scoring.
- Risk-ranked transaction prioritization.
- Review-capacity-based selection.
- Identification of transactions requiring further review.
- Integration with the Alert Management workflow.

---

## 4. Dashboard Screenshots

The following screenshots provide a visual overview of the AlertIQ dashboard and its nine integrated modules.

### 4.1 Overview

![AlertIQ Overview](screenshots/Overview1.png)
![AlertIQ Overview](screenshots/Overview2.png)

### 4.2 Transaction Monitoring

![Transaction Monitoring](screenshots/Transaction Monitoring1.png)

### 4.3 Fraud Analytics

![Fraud Analytics](screenshots/Fraud Analytics1.png)
![Fraud Analytics](screenshots/Fraud Analytics2.png)
![Fraud Analytics](screenshots/Fraud Analytics3.png)

### 4.4 Risk Assessment

![Risk Assessment](screenshots/Risk Assessment1.png)
![Risk Assessment](screenshots/Risk Assessment2.png)

### 4.5 Model Performance

![Model Performance](screenshots/Model Performance1.png)

### 4.6 Alert Management

![Alert Management](screenshots/Alert Management1.png)
![Alert Management](screenshots/Alert Management2.png)
![Alert Management](screenshots/Alert Management3.png)
![Alert Management](screenshots/Alert Management4.png)

### 4.7 Intelligent Review Strategies

![Intelligent Review Strategies](screenshots/Intelligent Review Strategies1.png)
![Intelligent Review Strategies](screenshots/Intelligent Review Strategies2.png)
![Intelligent Review Strategies](screenshots/Intelligent Review Strategies3.png)

### 4.8 Fraud Detection Engine

![Fraud Detection Engine](screenshots/Fraud Detection Engine1.png)
![Fraud Detection Engine](screenshots/Fraud Detection Engine2.png)

### 4.9 Risk Review Queue

![Risk Review Queue](screenshots/Risk Review Queue1.png)
![Risk Review Queue](screenshots/Risk Review Queue2.png)

---

## 5. System Architecture

AlertIQ follows a modular architecture connecting the interactive dashboard, backend prediction service, machine learning models, analytical components, and alert governance workflows.

```mermaid
flowchart TD
    A[Transaction Data] --> B[Streamlit Dashboard]

    B --> C[Transaction Monitoring]
    B --> D[Risk Assessment]
    B --> E[Fraud Analytics]
    B --> F[Model Performance]

    D --> G[FastAPI Prediction Service]
    G --> H[Input Validation and Feature Engineering]
    H --> I[Primary Model: XGBoost]
    H --> J[Fallback Model: Logistic Regression]

    I --> K[Calibrated Fraud Probability]
    J --> K

    K --> L[Risk Assessment Output]
    L --> M[Batch Review and Prioritization]
    M --> N[Risk Review Queue]
    N --> O[Alert Management]

    O --> P[Investigation and Audit History]

    A --> Q[Reinforcement Learning Evaluation]
    Q --> R[DQN and Contextual Bandit]
    R --> S[Intelligent Review Strategies]
```

### Architecture Components

| Layer | Technology / Component | Responsibility |
|---|---|---|
| Presentation | Streamlit | Interactive dashboard and user interface |
| Backend | FastAPI | Prediction service and API endpoints |
| Primary ML Model | XGBoost | Transaction fraud-risk prediction |
| Probability Calibration | Platt Scaling | Calibration of predicted probabilities |
| Fallback Model | Logistic Regression | Alternative prediction path |
| Data Processing | Pandas, NumPy | Data handling and transformation |
| Model Evaluation | Scikit-learn | Model evaluation and supporting ML utilities |
| Visualization | Plotly | Interactive analytical visualizations |
| Intelligent Review | DQN and Contextual Bandit | Experimental review prioritization |
| Deployment | Streamlit Community Cloud and Render | Application and API hosting |

---

## 6. Machine Learning Approach

### 6.1 Primary Prediction Model

The primary transaction risk prediction model uses:

**XGBoost + Platt Scaling**

XGBoost is used for classification-based fraud-risk prediction, while Platt Scaling is applied to calibrate the model's predicted probabilities.

The prediction service provides a fraud probability that can be used as an input for risk assessment and transaction prioritization.

### 6.2 Fallback Prediction Model

**Logistic Regression** is configured as the fallback prediction model.

The primary and fallback models are integrated into the backend service to support an alternative prediction path when the primary prediction path cannot be used.

### 6.3 Feature Engineering

The Transaction Risk Prediction Pipeline transforms transaction inputs before model inference.

| Feature Processing Stage | Feature Count |
|---|---:|
| Raw transaction input features | 14 |
| Model-level features after feature engineering | 20 |
| Encoded model representation | 42 |

The pipeline includes numerical transformations, engineered features, and categorical encoding.

### 6.4 Transaction Inputs

The AlertIQ Transaction Risk Engine evaluates transactions using the following input attributes:

- Transaction amount
- Average transaction amount over the previous 30 days
- Transaction hour
- Account age
- Distance from home
- Failed login activity
- Transaction count over the previous hour
- Transaction count over the previous 24 hours
- Transaction channel
- Transaction country
- Account home country
- Merchant category
- Device type
- Primary device indicator

### 6.5 Risk Assessment Output

The prediction service provides transaction-level prediction information, including:

- Fraud probability.
- Risk classification.
- Model used.
- Fallback usage information, where applicable.

The prediction probability is a model output and should not be interpreted as a confirmed fraud determination.

---

## 7. Batch Risk Assessment and Review Prioritization

AlertIQ supports batch transaction scoring through its Transaction Risk API.

The batch workflow is designed to:

1. Accept a batch of transaction records.
2. Validate the required transaction inputs.
3. Generate transaction-level risk predictions.
4. Rank transactions using their predicted risk.
5. Apply a review-capacity reference for prioritization.
6. Present selected transactions in the Risk Review Queue.
7. Support the transfer of selected transactions into Alert Management.

The configured review-capacity reference is **2%**.

This represents a prioritization reference used by the experimental workflow. It is not a universal AML investigation threshold or a regulatory requirement.

---

## 8. Intelligent Review Strategies

AlertIQ includes an experimental reinforcement learning component to explore alternative transaction review strategies.

The framework incorporates:

### Deep Q-Network (DQN)

A value-based reinforcement learning approach used to learn review actions based on the defined environment and reward structure.

### Contextual Bandit

An approach used to evaluate action selection based on contextual transaction information and feedback.

### Review Strategy Evaluation

The evaluation framework explores:

- Transaction review prioritization.
- Review workload allocation.
- Fraud detection effectiveness.
- False-alert reduction.
- Review strategy rewards.

These results are experimental evaluation outputs and should not be interpreted as independently validated production performance.

---

## 9. API Documentation

The backend is implemented using FastAPI and exposes endpoints for health monitoring and transaction prediction.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API root |
| GET | `/health` | General API health information |
| POST | `/predict` | Legacy transaction prediction endpoint |
| GET | `/health/generator-v2` | Transaction Risk Engine health information |
| POST | `/predict/generator-v2` | Individual transaction risk prediction |
| POST | `/predict/generator-v2/batch` | Batch transaction risk prediction |

### API Documentation

Interactive API documentation is available through Swagger UI:

[Open FastAPI Swagger Documentation](https://alertiq-aml-api.onrender.com/docs)

### Transaction Risk API Health

[Check Transaction Risk API Health](https://alertiq-aml-api.onrender.com/health/generator-v2)

The health endpoint provides information about:

- API service status.
- Primary model availability.
- Fallback model availability.
- Preprocessor availability.
- Active model information.
- Feature-processing configuration.
- Review-capacity reference.

### Example Health Response

```json
{
  "status": "healthy",
  "model_loaded": true,
  "primary_model_loaded": true,
  "fallback_model_loaded": true,
  "preprocessor_loaded": true,
  "fallback_configured": true,
  "active_model": "XGBoost + Platt Scaling",
  "primary_model": "XGBoost + Platt Scaling",
  "fallback_model": "Logistic Regression",
  "dataset_type": "Synthetic Experimental",
  "raw_input_features": 14,
  "model_input_features": 20,
  "encoded_features": 42,
  "review_capacity_reference": 0.02
}
```

---

## 10. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Backend Framework | FastAPI |
| Machine Learning | XGBoost, Scikit-learn |
| Probability Calibration | Platt Scaling |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly |
| Model Persistence | Joblib |
| Reinforcement Learning | DQN, Contextual Bandit |
| API Documentation | Swagger UI / OpenAPI |
| Version Control | Git, GitHub |
| Dashboard Deployment | Streamlit Community Cloud |
| Backend Deployment | Render |

---

## 11. Project Structure

The repository is organized into separate application, dashboard, model, data, and documentation components.

```text
AlertIQ-AML-Governance/
│
├── app/
│   └── FastAPI backend and prediction services
│
├── dashboard/
│   └── Streamlit dashboard and application modules
│
├── artifacts/
│   ├── Model metadata and configuration
│   └── Reference data for monitoring
│
├── models/
│   └── Trained machine learning model artifacts
│
├── data/
│   ├── Alert management data
│   ├── Audit history
│   └── Transaction-related application data
│
├── datasets/
│   └── Experimental datasets and supporting data
│
├── screenshots/
│   └── Dashboard screenshots
│
├── tests/
│   └── API and application validation tests
│
├── requirements.txt
├── .python-version
├── .gitignore
└── README.md
```

*Note: The structure above summarizes the main project components. Some experimental datasets and local development files may be excluded from the repository.*

---

## 12. Local Setup and Installation

### Prerequisites

- Python 3.12 recommended for the deployed environment.
- Git.
- pip.
- A code editor such as Visual Studio Code.

### Step 1: Clone the Repository

```bash
git clone https://github.com/khushbu-prajapati/AlertIQ-AML-Governance.git
```

### Step 2: Navigate to the Project

```bash
cd AlertIQ-AML-Governance
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Dashboard

```bash
streamlit run dashboard/streamlit_app.py
```

### Step 6: Run the FastAPI Backend

Run the backend using the FastAPI application entry point configured in the `app/` directory.

For the exact module path and startup command, refer to the backend application structure and deployment configuration in the repository.

Once running, the API documentation can be accessed at:

```text
http://127.0.0.1:8000/docs
```

---

## 13. Deployment

AlertIQ uses separate hosting services for the dashboard and backend.

| Component | Hosting Platform |
|---|---|
| Streamlit Dashboard | Streamlit Community Cloud |
| FastAPI Backend | Render |
| Source Code | GitHub |

### Deployment Links

- [Live Streamlit Application](https://alertiq-aml-governance.streamlit.app/)
- [Live FastAPI Backend](https://alertiq-aml-api.onrender.com)
- [Swagger API Documentation](https://alertiq-aml-api.onrender.com/docs)

The dashboard communicates with the deployed backend for supported prediction workflows.

---

## 14. Model Governance and Monitoring

Model governance is an important part of the AlertIQ framework.

The project incorporates supporting components for evaluating model behavior and monitoring potential changes in input data.

### Governance Components

- Model performance evaluation.
- Probability calibration.
- Primary and fallback model configuration.
- Feature-drift monitoring.
- Transaction prediction traceability.
- Alert investigation status tracking.
- Investigation decision tracking.
- Alert audit history.

### Feature Drift Monitoring

The monitoring component uses statistical comparisons to examine changes between reference data and incoming data.

The project includes Population Stability Index (PSI) and Kullback–Leibler (KL) divergence as drift-monitoring measures.

These measures provide analytical signals for investigating changes in data distributions. They do not independently establish that a model is safe or suitable for production use.

### Alert Audit History

The Alert Management module maintains an investigation history to support traceability of alert updates.

The audit workflow records investigation-related changes, including the investigator and update timestamp.

---

## 15. Data and Experimental Scope

AlertIQ uses synthetic experimental transaction data for demonstration and development.

The data is intended to support:

- Model development and evaluation.
- Transaction-risk prediction experiments.
- Batch scoring demonstrations.
- Review prioritization experiments.
- Dashboard analytics.
- Governance workflow testing.

**Data limitations:**

- Synthetic data does not fully represent real-world financial transaction behavior.
- Experimental evaluation results may not generalize to real financial institutions.
- Model predictions require independent validation before any operational use.
- The framework does not establish regulatory compliance or production readiness.

No real customer transaction records should be submitted to the public demonstration application.

---

## 16. Testing and Validation

The project includes validation of important backend and prediction workflows.

Testing areas include:

- API endpoint behavior.
- Request and input validation.
- Model loading and health checks.
- Primary and fallback model integration.
- Individual transaction prediction.
- Batch prediction.
- Feature transformation consistency.
- Risk-prioritization workflow.
- Alert management and audit workflow.

Testing results should be interpreted within the scope of the available experimental data and development environment.

---

## 17. Future Enhancements

Potential future improvements include:

- Validation using appropriately governed real-world or benchmark datasets.
- More extensive model explainability and feature attribution.
- Advanced model monitoring and performance tracking.
- Improved model versioning and reproducibility.
- Expanded automated testing and CI/CD workflows.
- More comprehensive investigation analytics.
- Enhanced role-based access control.
- Integration with enterprise AML case-management systems.
- Further evaluation of reinforcement learning-based review policies.

---

## 18. Limitations and Disclaimer

AlertIQ is an educational and experimental software project demonstrating an integrated AML transaction monitoring and alert governance workflow.

It is not:

- A certified AML compliance platform.
- A replacement for regulated financial institution monitoring systems.
- A substitute for human investigation or compliance review.
- A validated production fraud-detection solution.
- A guarantee of fraud detection or regulatory compliance.

All model outputs, review strategies, and analytical indicators should be treated as experimental results.

Production deployment would require independent validation, security assessment, data governance, regulatory review, operational monitoring, and appropriate human oversight.

---

## 19. Author

**Khushbu Prajapati**

Computer Engineering Graduate | Software Development | Machine Learning and AI

GitHub: [khushbu-prajapati](https://github.com/khushbu-prajapati)

Project Repository: [AlertIQ – AML Alert Governance Framework](https://github.com/khushbu-prajapati/AlertIQ-AML-Governance)

---

## 20. License

This repository is available for educational, demonstration, and research purposes.

Please refer to the repository's license file, if present, for applicable usage and redistribution terms.

---

<p align="center">

**AlertIQ – AML Alert Governance Framework**

*Bringing together transaction risk intelligence, review prioritization, and alert governance.*

</p>
