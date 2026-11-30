# ✈️ Airline Passenger Satisfaction Prediction – MLOps

## 📌 Project Overview

This project implements an end-to-end Machine Learning Operations (MLOps) pipeline to predict airline passenger satisfaction using machine learning techniques.

The system uses **129,880 passenger records and 22 input features** to classify passengers into two categories:

- Satisfied
- Neutral or Dissatisfied

The project demonstrates the complete machine learning lifecycle, including data ingestion, preprocessing, feature engineering, model training, hyperparameter optimization, experiment tracking, model evaluation, deployment, automated testing, and data drift monitoring.

The pipeline is designed to be reproducible, scalable, and suitable for production deployment.

## 🎯 Project Objectives

- Build a machine learning model to predict passenger satisfaction.
- Perform data cleaning and preprocessing.
- Train and compare multiple classification algorithms.
- Optimize model performance using Optuna.
- Track experiments using MLflow.
- Manage data and pipeline versions using DVC.
- Evaluate the final model using an independent test dataset.
- Deploy the model using Docker and Streamlit.
- Automate testing and deployment using GitHub Actions.
- Monitor production data drift and support continuous retraining.

## 🏗️ End-to-End MLOps Architecture

```text
                 Raw Passenger Dataset
                    (129,880 Rows)
                          |
                          v
                  Data Ingestion
                          |
                          v
                 Data Preprocessing
                (Cleaning and Splitting)
                          |
                          v
                 Feature Engineering
                          |
                          v
                  Model Building
              (Optuna + MLflow + CV)
                          |
                          v
                Model Selection
                          |
                          v
                 Model Evaluation
                 (Independent Test)
                          |
                          v
                 Trained Model
                    model.pkl
                          |
                          v
                Docker Deployment
                          |
                          v
                 Streamlit Web App
                          |
                          v
                Production Predictions
                          |
                          v
                  Inference Logging
                          |
                          v
                 Data Drift Monitoring
                    (KS Test)
                          |
                          v
                 Drift Detection
                          |
                          v
                Alert and Retraining
```

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Hyperparameter Optimization | Optuna |
| Experiment Tracking | MLflow |
| Data Version Control | DVC |
| Visualization | Matplotlib, Seaborn, Streamlit |
| Model Deployment | Docker |
| Testing | Pytest |
| CI/CD | GitHub Actions |
| Data Drift Monitoring | Kolmogorov-Smirnov Test |
| Version Control | Git, GitHub |

## 📊 Dataset Description

The project uses an Airline Passenger Satisfaction dataset containing:

- Total records: 129,880
- Input features: 22
- Target variable: 1

### Dataset Features

| Category | Features | Count |
|---|---|---:|
| Categorical Features | Gender, Customer Type, Type of Travel, Class | 4 |
| Flight and Demographic Features | Age, Flight Distance, Departure Delay, Arrival Delay | 4 |
| Service Rating Features | Departure and Arrival Time Convenience, Ease of Online Booking, Check-in Service, Online Boarding, Gate Location, On-board Service, Seat Comfort, Leg Room Service, Cleanliness, Food and Drink, In-flight Service, In-flight Wifi Service, In-flight Entertainment, Baggage Handling | 14 |
| Target | Satisfaction | 1 |

### Target Variable

The target variable is `satisfaction`.

- `0` – Neutral or Dissatisfied
- `1` – Satisfied

## ⚙️ Project Implementation

### 1. Data Ingestion

The data ingestion module imports the raw dataset and validates its structure.

Key operations:

- Load the dataset from CSV.
- Validate column names and data structure.
- Check dataset dimensions.
- Remove unnecessary ID columns.
- Generate the ingested dataset.

File: `src/data_ingestion.py`

### 2. Data Preprocessing

The preprocessing module prepares the dataset for machine learning.

Key operations:

- Handle duplicate records.
- Check missing values.
- Separate input features and target variable.
- Perform stratified train-test splitting.
- Maintain the original target distribution.

Dataset split:

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 103,904 | 80% |
| Testing | 25,976 | 20% |
| Total | 129,880 | 100% |

File: `src/data_preprocessing.py`

### 3. Feature Engineering

The feature engineering module prepares numerical and categorical features for model training.

Key operations:

- Separate numerical and categorical columns.
- Handle missing numerical values.
- Apply standard scaling to numerical features.
- Apply one-hot encoding to categorical features.
- Build a Scikit-learn preprocessing pipeline.

The preprocessing transformations are included in the trained model pipeline to ensure consistent transformations during production inference.

File: `src/feature_engineering.py`

### 4. Model Building and Hyperparameter Optimization

Multiple classification algorithms are trained and evaluated to identify the best-performing model.

Models considered:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)
- Naive Bayes

Hyperparameter optimization is performed using **Optuna with the Tree-structured Parzen Estimator (TPE) sampler**.

Additional implementation:

- Five-fold cross-validation.
- Hyperparameter optimization.
- MLflow experiment tracking.
- Training and validation performance comparison.
- Model benchmarking.

File: `src/model_building.py`

### 5. Model Selection

The best model is selected using multiple performance and deployment criteria.

Selection criteria:

1. Overfitting control: Models with a training-validation accuracy gap of 5% or more are disqualified.
2. Accuracy tolerance: Models within 1% of the highest validation accuracy qualify for final selection.
3. Deployment cost: Finalists are ranked using model size, training time, and inference latency.

Cost weights:

- Model size: 40%
- Training time: 30%
- Inference latency: 30%

The selected model is saved as:

`models/model.pkl`

### 6. Model Evaluation

The final selected model is evaluated using an independent test dataset.

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

The test dataset is kept separate from training and hyperparameter optimization to prevent data leakage.

File: `src/model_evaluation.py`

### 7. Model Deployment Using Docker

The trained model is deployed through a Streamlit web application.

Application features:

- Passenger information input form.
- Real-time satisfaction prediction.
- Prediction probability visualization.
- Model performance information.
- Model comparison results.
- Data drift monitoring dashboard.

Docker implementation:

- Python slim base image.
- Minimal serving dependencies.
- Non-root application user.
- Container health check.
- Production application running on port 8501.

Files:
- `Dockerfile`
- `app.py`
- `requirements.txt`

### 8. Data Drift Monitoring

The project implements production data drift monitoring using the **Kolmogorov-Smirnov (KS) statistical test**.

The system records passenger inputs and prediction results in an inference log.

Monitoring process:

1. Collect production inference data.
2. Store prediction records.
3. Compare production numerical features against training data.
4. Apply the two-sample KS test.
5. Identify statistically significant feature drift.
6. Generate drift reports.
7. Trigger alerts when the dataset-level drift threshold is reached.

Drift detection configuration:

- Statistical significance threshold: p-value less than 0.05.
- Numerical features monitored: 18.
- Dataset-level drift threshold: 50% of monitored features.

Generated reports:

- `reports/drift_report.json`
- `reports/drift_report.html`
- `reports/drift_alert.md`

File: `src/monitor_drift.py`

### 9. CI/CD Automation

GitHub Actions automates pipeline execution and quality checks.

The CI/CD workflow performs:

- DVC pipeline reproduction.
- Automated Pytest execution.
- Model performance validation.
- Overfitting quality checks.
- Docker image building.
- Docker container health verification.

Workflow file:

`.github/workflows/main.yaml`

### 10. Continuous Training

The project implements scheduled drift monitoring and continuous retraining.

The scheduled workflow:

- Checks production inference logs.
- Detects significant data drift.
- Generates incident reports.
- Creates GitHub Issues for drift alerts.
- Sends configured webhook notifications.
- Triggers model retraining when required.
- Updates model artifacts.

Workflow file:

`.github/workflows/scheduled_drift_retrain.yaml`

## 📁 Project Directory Structure

```text
Airline-Passenger-Satisfaction/
│
├── .dvc/
│
├── .github/
│   └── workflows/
│       ├── main.yaml
│       └── scheduled_drift_retrain.yaml
│
├── data/
│   ├── raw/
│   ├── ingested/
│   ├── processed/
│   │   ├── train.csv
│   │   └── test.csv
│   └── monitoring/
│       └── inference_logs.csv
│
├── models/
│   └── model.pkl
│
├── reports/
│   ├── drift_alert.md
│   ├── drift_report.html
│   ├── drift_report.json
│   ├── evaluation_details.json
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── model_comparison.md
│   └── model_selection.json
│
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   └── monitor_drift.py
│
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   └── test_monitoring.py
│
├── app.py
├── Dockerfile
├── .dockerignore
├── .gitignore
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── requirements.txt
└── requirements-dvc.txt
```

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/saiteja-0518/End_to_End_Mlops_project_airline_dataset.git

cd End_to_End_Mlops_project_airline_dataset
```

### Step 2: Create a Virtual Environment

```bash
python -m venv myenv
```

Activate the environment.

**Windows:**

```bash
myenv\Scripts\activate
```

**Linux/macOS:**

```bash
source myenv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements-dvc.txt
```

### Step 4: Reproduce the DVC Pipeline

```bash
dvc repro
```

View pipeline metrics:

```bash
dvc metrics show
```

### Step 5: Run Automated Tests

```bash
pytest tests/ -v
```

### Step 6: Run Data Drift Monitoring

Generate sample inference data:

```bash
python src/monitor_drift.py --generate-sample-data
```

Simulate data drift:

```bash
python src/monitor_drift.py --simulate-drift
```

### Step 7: Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the following URL in your browser:

http://localhost:8501

### Step 8: Build the Docker Image

```bash
docker build -t airline-mlops-app:latest .
```

### Step 9: Run the Docker Container

```bash
docker run -d -p 8501:8501 --name airline-app airline-mlops-app:latest
```

Check container status:

```bash
docker ps
```

Open the application:

http://localhost:8501

## 📈 Expected Project Outcomes

The project provides the following outcomes:

- An automated end-to-end machine learning pipeline.
- Reproducible data processing and model training.
- Comparison of multiple classification algorithms.
- Optimized model selection.
- Experiment tracking and model evaluation.
- Containerized model deployment.
- Automated software testing and CI/CD.
- Production inference logging.
- Statistical data drift monitoring.
- Automated retraining workflow.

## 🔮 Future Enhancements

- Deploy the application on AWS, Azure, or Google Cloud.
- Integrate a centralized model registry.
- Implement real-time monitoring dashboards.
- Add automated model performance monitoring.
- Introduce advanced drift detection techniques.
- Deploy the application using Kubernetes.
- Add REST API support using FastAPI.
- Implement automated model rollback.

## 📜 License

This project is intended for educational and demonstration purposes. Add an appropriate open-source license if you plan to distribute the project for reuse.
