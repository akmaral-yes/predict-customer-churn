# Predict Customer Churn

Project **Predict Customer Churn** of the ML DevOps Engineer Nanodegree (Udacity).

---

## Project Description

The purpose of this project is to identify bank customers who are likely to churn using machine learning.

The project transforms an exploratory Jupyter notebook into a modular, reusable Python library. The machine learning pipeline includes data import, exploratory data analysis (EDA), feature engineering, categorical feature encoding, model training, evaluation, and model serialization.

Two classification models are used:

- **Logistic Regression**
- **Random Forest Classifier**

The models are evaluated using classification reports and ROC curves. Feature importance and SHAP visualizations are generated to provide insights into model predictions.

The project also incorporates testing and logging to improve code quality, maintainability, and reliability.

---

## Files and Data Description

### Main Files

- `churn_library.py`  
  Contains functions for data import, exploratory data analysis, feature engineering, categorical encoding, model training, evaluation, and saving models and visualizations.

- `churn_script_logging_and_tests.py`  
  Contains tests for the main functions in `churn_library.py`. Test results and exceptions are recorded in a log file.

- `churn_notebook.ipynb`  
  Contains the original exploratory data analysis and machine learning implementation used as the basis for developing the Python library.

---

### Data

- `data/bank_data.csv`  
  Contains historical bank customer data, including demographic information, account characteristics, credit information, and transaction behaviour.

  Examples of features include:
  - Customer age
  - Gender
  - Education level
  - Income category
  - Credit limit
  - Total transaction count and amount
  - Account inactivity
  - Total revolving balance

  The binary target variable `Churn` is derived from the `Attrition_Flag` column:

  - `0` — Existing Customer
  - `1` — Attrited Customer

---

### Output Directories

After running the project, outputs will be saved to:

- EDA images → `images/eda/`
- Model results → `images/results/`
- Models → `models/`
- Logs → `logs/churn_library.log`

---

## Repository Platform

This project uses **GitHub** as its repository platform.

---

## Environment Setup

The project was developed and tested with Python 3.15. Run all commands from the project root directory.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

---

## Running the Files

### 1. Run the Pipeline

```bash
python churn_library.py
```

The script performs the following steps:

1. Creates the required output directories.
2. Imports the customer dataset.
3. Performs exploratory data analysis and saves visualizations.
4. Splits the dataset into training (70%) and test (30%) sets.
5. Encodes categorical features using target encoding.
6. Trains logistic regression and random forest models.
7. Evaluates model performance.
8. Generates classification reports, ROC curves, feature importance and SHAP plots.
9. Saves the trained models and fitted target encoder.

---

### 2. Run Tests and Logging

```bash
python churn_script_logging_and_tests.py
```

The test script verifies the functionality of the main library functions, including:

- Data import
- Exploratory data analysis
- Categorical feature encoding
- Feature engineering
- Model training and output generation

Successful test executions are recorded at the `INFO` logging level. Failures and exception tracebacks are recorded at the `ERROR` level.

The log file is saved to `logs/churn_library.log`.

---

## Expected Outputs

### Models

- `models/rfc_model.pkl` — Trained random forest classifier.
- `models/logistic_model.pkl` — Trained logistic regression model.
- `models/target_encoder.pkl` — Fitted target encoder for categorical features.

### EDA Images

Stored in `images/eda/`:

- Churn distribution
- Customer age distribution
- Marital status distribution
- Transaction count distribution
- Feature correlation heatmap

### Model Evaluation Images

Stored in `images/results/`:

- Logistic regression classification reports
- Random forest classification reports
- ROC curve comparison
- Random forest feature importance plot
- SHAP feature importance plot

### Logs

- `logs/churn_library.log` — Contains timestamped test results, error messages, and exception tracebacks.

---

## Notes

- A random seed is used to ensure reproducibility.
- Stratified splitting preserves the proportion of churned and non-churned customers in the training and test datasets.
- Target encoding is fitted exclusively on the training dataset to prevent test data leakage.
- The dataset is imbalanced, so model performance should not be assessed using accuracy alone. Precision, recall, F1-score, and ROC AUC provide additional insights.
- Logging is implemented using Python's built-in `logging` module.
- Models and preprocessing artifacts are serialized using `joblib`.
- Feature importance and SHAP values explain model behaviour but do not establish causal relationships between customer characteristics and churn.
- The model is trained on historical customer data. Its performance may degrade over time if customer behaviour or data distributions change.
- The implementation follows the sequence diagram provided in the project assignment.