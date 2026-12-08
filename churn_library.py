"""
This module contains the functions used to identify customers who are likely to churn.
Author: Akmaral
Date: 07.12.26
"""

import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

os.environ["QT_QPA_PLATFORM"] = "offscreen"


EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"
DATA_PATH = "./data/bank_data.csv"

RANDOM_STATE = 42
CATEGORY_COLUMNS = [
    "Gender", "Education_Level", "Marital_Status", "Income_Category",
    "Card_Category",
]
QUANTITATIVE_COLUMNS = [
    "Customer_Age", "Dependent_count", "Months_on_book",
    "Total_Relationship_Count", "Months_Inactive_12_mon",
    "Contacts_Count_12_mon", "Credit_Limit", "Total_Revolving_Bal",
    "Avg_Open_To_Buy", "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt",
    "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio",
]


def create_output_directories():
    """
    Create output directories used by the project.

    input:
            None
    output:
            None
    """
    os.makedirs(EDA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def import_data(pth):
    """
    Return a dataframe for the csv found at pth.

    input:
            pth: a path to the csv
    output:
            df: pandas dataframe
    """
    df = pd.read_csv(pth)

    df["Churn"] = df["Attrition_Flag"].map({
        "Existing Customer": 0,
        "Attrited Customer": 1,
    })

    return df


def save_figure(fig, output_dir: str | Path, image_name: str) -> None:
    """
    Save and close a Matplotlib figure.

    input:
            fig: Matplotlib figure to save
            output_dir: directory to store the image in
            image_name: file name of the image
    output:
            None
    """
    path = Path(output_dir, image_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def perform_eda(df):
    """
    Perform EDA on df and save figures.

    input:
            df: pandas dataframe
    output:
            None
    """
    sns.set_theme()

    print(f"Head of dataframe: \n {df.head()}")
    print(f"Shape of df: \n {df.shape}")
    print(f"Describe df: \n {df.describe()}")

    # Draw and store histogram for Churn
    fig = plt.figure(figsize=(20, 10))
    df['Churn'].hist()
    save_figure(fig, EDA_DIR, "churn_histogram.png")

    # Draw and store histogram for customer age
    fig = plt.figure(figsize=(20, 10))
    df['Customer_Age'].hist()
    save_figure(fig, EDA_DIR, "customer_age_histogram.png")

    # Draw and store histogram for marital status
    fig = plt.figure(figsize=(20, 10))
    df.Marital_Status.value_counts(normalize=True).plot(kind='bar')
    save_figure(fig, EDA_DIR, "marital_status_histogram.png")

    # Draw and store histogram for total trans ct
    fig = plt.figure(figsize=(20, 10))
    sns.histplot(df['Total_Trans_Ct'], stat='density', kde=True)
    save_figure(fig, EDA_DIR, "total_trans_ct_histogram.png")

    # Draw and store correlation heatmap
    fig = plt.figure(figsize=(20, 10))
    corr = df.select_dtypes(include='number').corr()
    sns.heatmap(corr, annot=False, cmap='Dark2_r', linewidths=2)
    save_figure(fig, EDA_DIR, "correlation_heatmap.png")


def encoder_helper(df, category_lst, response, encoder=None, fit=True):
    """
    Add response-mean encoded columns for categorical features.

    input:
            df: pandas dataframe
            category_lst: list of categorical columns
            response: response column name
            encoder: optional TargetEncoder instance
            fit: fit on training data or transform using a fitted encoder
    output:
            df: dataframe with one ``<category>_Churn`` column per category
    """
    df = df.copy()

    df = df.copy()
    if encoder is None:
        if not fit:
            raise ValueError("A fitted encoder is required")
        encoder = TargetEncoder(
            target_type="binary",
            random_state=RANDOM_STATE)

    if fit:
        values = encoder.fit_transform(df[category_lst], df[response])
    else:
        values = encoder.transform(df[category_lst])

    for i, category in enumerate(category_lst):
        df[f"{category}_{response}"] = values[:, i]
    return df


def perform_feature_engineering(df, response):
    """
    Split dataset into train and test sets.

    input:
              df: pandas dataframe
              response: response column name
    output:
              x_train: training features
              x_test: test features
              y_train: training response values
              y_test: test response values
    """
    category_lst = [
        "Gender", "Education_Level", "Marital_Status",
        "Income_Category", "Card_Category",
    ]
    keep_cols = [
        "Customer_Age", "Dependent_count", "Months_on_book",
        "Total_Relationship_Count", "Months_Inactive_12_mon",
        "Contacts_Count_12_mon", "Credit_Limit", "Total_Revolving_Bal",
        "Avg_Open_To_Buy", "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt",
        "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio",
    ] + [f"{category}_{response}" for category in category_lst]

    train_df, test_df = train_test_split(
        df, test_size=0.3, random_state=RANDOM_STATE, stratify=df[response]
    )
    encoder = TargetEncoder(target_type="binary", random_state=RANDOM_STATE)
    train_df = encoder_helper(train_df, category_lst, response, encoder)
    test_df = encoder_helper(
        test_df,
        category_lst,
        response,
        encoder,
        fit=False)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(encoder, f"{MODELS_DIR}/target_encoder.pkl")

    x_train = train_df[keep_cols]
    x_test = test_df[keep_cols]
    y_train = train_df[response]
    y_test = test_df[response]
    return x_train, x_test, y_train, y_test


def classification_report_image(
    y_train,
    y_test,
    y_train_preds_lr,
    y_train_preds_rf,
    y_test_preds_lr,
    y_test_preds_rf,
):
    """
    Save classification reports as images.

    input:
            y_train: training response values
            y_test: test response values
            y_train_preds_lr: training predictions from logistic regression
            y_train_preds_rf: training predictions from random forest
            y_test_preds_lr: test predictions from logistic regression
            y_test_preds_rf: test predictions from random forest
    output:
            None
    """
    create_output_directories()

    for name, filename, train_preds, test_preds in [
        ("Logistic Regression", "logistic_results.png", y_train_preds_lr, y_test_preds_lr),
        ("Random Forest", "rf_results.png", y_train_preds_rf, y_test_preds_rf),
    ]:
        fig, axes = plt.subplots(2, 1, figsize=(9, 7))
        for ax, split, actual, predicted in [
            (axes[0], "Train", y_train, train_preds),
            (axes[1], "Test", y_test, test_preds),
        ]:
            report = classification_report(actual, predicted, zero_division=0)
            print(f"{name} - {split}\n{report}")
            ax.axis("off")
            ax.set_title(f"{name} - {split}")
            ax.text(
                0.02,
                0.95,
                report,
                va="top",
                family="monospace",
                fontsize=10,
                transform=ax.transAxes)
        fig.tight_layout()
        save_figure(fig, RESULTS_DIR, filename)


def roc_curve_plot(rf_model, lr_model, x_test, y_test):
    """
    Save ROC curves comparing both models on the held-out test set.

    input:
            rf_model: fitted random forest model
            lr_model: fitted logistic regression model
            x_test: test features
            y_test: test response values
    output:
            None
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    RocCurveDisplay.from_estimator(
        rf_model,
        x_test,
        y_test,
        ax=ax,
        name="Random forest")
    RocCurveDisplay.from_estimator(
        lr_model,
        x_test,
        y_test,
        ax=ax,
        name="Logistic regression")
    save_figure(fig, RESULTS_DIR, "roc_curve_result.png")


def feature_importance_plot(model, x_data, output_dir, filename):
    """
    Save feature importance plot.

    input:
            model: model object containing feature_importances_
            x_data: pandas dataframe of feature values
            output_dir: directory to store the figure in
            filename: file name of the figure
    output:
            None
    """
    feature_names = x_data.columns.to_numpy()
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.bar(feature_names[indices], importances[indices])
    ax.set(title="Feature importance", ylabel="Importance")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save_figure(fig, output_dir, filename)


def shap_summary_plot(model, x_test):
    """
    Save SHAP bar and beeswarm plots explaining the fitted random forest.

    input:
            model: fitted random forest model
            x_test: test features
    output:
            None
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_test)

    # Select SHAP values for the churn class
    churn_shap_values = shap_values[:, :, 1]

    # Global feature importance
    shap.summary_plot(
        churn_shap_values,
        x_test,
        plot_type="bar",
        show=False,
    )

    fig = plt.gcf()
    save_figure(fig, RESULTS_DIR, "shap_summary.png")

    shap.summary_plot(
        churn_shap_values,
        x_test,
        plot_type="dot",
        show=False,
    )
    fig = plt.gcf()
    save_figure(fig, RESULTS_DIR, "shap_beeswarm.png")


def train_models(x_train, x_test, y_train, y_test):
    """
    Train models and save outputs.

    input:
            x_train: training features
            x_test: test features
            y_train: training response values
            y_test: test response values
    output:
            None
    """
    create_output_directories()
    # Train and save RandomForestClassifier
    rfc = RandomForestClassifier(random_state=RANDOM_STATE)
    rfc.fit(x_train, y_train)
    joblib.dump(rfc, f'{MODELS_DIR}/rfc_model.pkl')
    y_train_preds_rf = rfc.predict(x_train)
    y_test_preds_rf = rfc.predict(x_test)

    # Train and save LogisticRegression
    lrc = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=3000))
    ])
    lrc.fit(x_train, y_train)
    joblib.dump(lrc, f'{MODELS_DIR}/logistic_model.pkl')
    y_train_preds_lr = lrc.predict(x_train)
    y_test_preds_lr = lrc.predict(x_test)

    classification_report_image(
        y_train,
        y_test,
        y_train_preds_lr,
        y_train_preds_rf,
        y_test_preds_lr,
        y_test_preds_rf,
    )

    roc_curve_plot(rfc, lrc, x_test, y_test)
    feature_importance_plot(
        rfc,
        x_train,
        RESULTS_DIR,
        "feature_importance.png")
    shap_summary_plot(rfc, x_test)


def main() -> None:
    """
    Execute the customer churn prediction workflow.

    input:
            None
    output:
            None
    """
    create_output_directories()

    df = import_data(DATA_PATH)

    perform_eda(df)

    x_train, x_test, y_train, y_test = (
        perform_feature_engineering(df, "Churn")
    )

    train_models(x_train, x_test, y_train, y_test)


if __name__ == "__main__":
    main()
