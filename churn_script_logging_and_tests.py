"""
Test the customer churn prediction library and log test results.

Author: Akmaral
Date: 09.12.2026
"""

import logging
import os

import churn_library as cls

LOGS_DIR = "./logs"
LOG_FILE = os.path.join(LOGS_DIR, "churn_library.log")
DATA_PATH = "./data/bank_data.csv"

# Configure logging
os.makedirs(LOGS_DIR, exist_ok=True)

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    filemode="w",
    format="%(asctime)s - %(levelname)s - %(message)s",
)

CATEGORY_COLUMNS = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
]


def test_import(import_data):
    """
    Test that import_data returns a non-empty dataframe.

    input:
            import_data: function to test
    output:
            None
    """
    try:
        df = import_data(DATA_PATH)

        logging.info("Testing import_data: SUCCESS")

    except FileNotFoundError:
        logging.exception("Testing import_data: File not found")
        raise

    try:
        assert df.shape[0] > 0, "Dataframe has no rows"
        assert df.shape[1] > 0, "Dataframe has no columns"

        logging.info(
            "Testing import_data: Dataframe shape is valid"
        )

    except AssertionError:
        logging.exception("Testing import_data: Invalid dataframe")
        raise


def test_eda(perform_eda):
    """
    Test that perform_eda saves all expected figures.

    input:
            perform_eda: function to test
    output:
            None
    """
    try:
        df = cls.import_data(DATA_PATH)
        perform_eda(df)

        expected_files = [
            "churn_histogram.png",
            "customer_age_histogram.png",
            "marital_status_histogram.png",
            "total_trans_ct_histogram.png",
            "correlation_heatmap.png",
        ]

        for filename in expected_files:
            path = os.path.join(cls.EDA_DIR, filename)

            assert os.path.isfile(path), f"Missing file: {path}"
            assert os.path.getsize(path) > 0, f"Empty file: {path}"

        logging.info("Testing perform_eda: SUCCESS")

    except Exception:
        logging.exception("Testing perform_eda: FAILED")
        raise


def test_encoder_helper(encoder_helper):
    """
    Test that encoder_helper adds valid encoded columns.

    input:
            encoder_helper: function to test
    output:
            None
    """
    try:
        df = cls.import_data(DATA_PATH)

        if "Churn" not in df.columns:
            df["Churn"] = df["Attrition_Flag"].map({
                "Existing Customer": 0,
                "Attrited Customer": 1,
            })

        encoded_df = encoder_helper(
            df, CATEGORY_COLUMNS, "Churn"
        )

        for category in CATEGORY_COLUMNS:
            column = f"{category}_Churn"

            assert column in encoded_df.columns, (
                f"Missing encoded column: {column}"
            )

            assert encoded_df[column].notna().all(), (
                f"Missing values in {column}"
            )

            assert encoded_df[column].between(0, 1).all(), (
                f"Invalid encoded values in {column}"
            )

        assert len(encoded_df) == len(df), (
            "Number of rows changed during encoding"
        )

        logging.info("Testing encoder_helper: SUCCESS")

    except Exception:
        logging.exception("Testing encoder_helper: FAILED")
        raise


def test_perform_feature_engineering(perform_feature_engineering):
    """
    Test that perform_feature_engineering returns valid train/test splits.

    input:
            perform_feature_engineering: function to test
    output:
            None
    """
    try:
        df = cls.import_data(DATA_PATH)

        if "Churn" not in df.columns:
            df["Churn"] = df["Attrition_Flag"].map({
                "Existing Customer": 0,
                "Attrited Customer": 1,
            })

        x_train, x_test, y_train, y_test = (
            perform_feature_engineering(df, "Churn")
        )

        # Check that datasets are not empty
        assert not x_train.empty
        assert not x_test.empty
        assert not y_train.empty
        assert not y_test.empty

        # Check that features and labels have matching sizes
        assert len(x_train) == len(y_train)
        assert len(x_test) == len(y_test)

        # Check that no rows were lost
        assert len(x_train) + len(x_test) == len(df)

        # Check that both datasets have identical feature columns
        assert x_train.columns.equals(x_test.columns)

        # Check that the response is not included in the features
        assert "Churn" not in x_train.columns
        assert "Churn" not in x_test.columns

        # Check that the datasets do not overlap
        assert x_train.index.intersection(x_test.index).empty

        # Check that features and labels are aligned
        assert x_train.index.equals(y_train.index)
        assert x_test.index.equals(y_test.index)

        # Check for missing feature values
        assert not x_train.isna().any().any()
        assert not x_test.isna().any().any()

        logging.info(
            "Testing perform_feature_engineering: SUCCESS"
        )

    except Exception:
        logging.exception(
            "Testing perform_feature_engineering: FAILED"
        )
        raise


def test_train_models(train_models):
    """
    Test that train_models saves all expected models and figures.

    input:
            train_models: function to test
    output:
            None
    """
    try:
        df = cls.import_data(DATA_PATH)

        if "Churn" not in df.columns:
            df["Churn"] = df["Attrition_Flag"].map({
                "Existing Customer": 0,
                "Attrited Customer": 1,
            })

        x_train, x_test, y_train, y_test = (
            cls.perform_feature_engineering(df, "Churn")
        )

        train_models(x_train, x_test, y_train, y_test)

        # Check saved models
        expected_models = [
            "rfc_model.pkl",
            "logistic_model.pkl",
        ]

        for filename in expected_models:
            path = os.path.join(cls.MODELS_DIR, filename)

            assert os.path.isfile(path), f"Missing model: {path}"
            assert os.path.getsize(path) > 0, f"Empty model: {path}"

        # Check saved visualizations
        expected_images = [
            "logistic_results.png",
            "rf_results.png",
            "roc_curve_result.png",
            "feature_importance.png",
            "shap_summary.png",
        ]

        for filename in expected_images:
            path = os.path.join(cls.RESULTS_DIR, filename)

            assert os.path.isfile(path), f"Missing image: {path}"
            assert os.path.getsize(path) > 0, f"Empty image: {path}"

        logging.info("Testing train_models: SUCCESS")

    except Exception:
        logging.exception("Testing train_models: FAILED")
        raise


if __name__ == "__main__":
    logging.info("Starting churn library tests")

    test_import(cls.import_data)
    test_eda(cls.perform_eda)
    test_encoder_helper(cls.encoder_helper)
    test_perform_feature_engineering(
        cls.perform_feature_engineering
    )
    test_train_models(cls.train_models)

    logging.info("All tests completed successfully")

    print("Tests completed. Check logs for details.")
