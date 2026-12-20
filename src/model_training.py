
"""
Visit with Us - Automated Model Training Pipeline

Responsibilities:
- Load and validate processed datasets
- Build preprocessing pipelines
- Train and evaluate baseline models
- Perform hyperparameter optimization
- Track experiments using MLflow
- Select the best-performing model
- Evaluate the selected model on independent test data
- Serialize and validate deployment artifacts
"""

# ============================================================
# 1. IMPORTS
# ============================================================

import json
import platform
import warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
import sklearn
import joblib
import mlflow
import xgboost

from mlflow.tracking import MlflowClient

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate,
    RandomizedSearchCV
)

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    make_scorer
)

from sklearn.inspection import permutation_importance
from sklearn.utils.validation import check_is_fitted


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_DIR = PROJECT_ROOT / "processed_data"
MODEL_DIR = PROJECT_ROOT / "models"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_PATH = PROCESSED_DATA_DIR / "test.csv"

MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
VERSION_PATH = MODEL_DIR / "model_versions.json"

FINAL_EVALUATION_DIR = EXPERIMENT_DIR / "final_evaluation"
MODEL_COMPARISON_DIR = EXPERIMENT_DIR / "model_comparison"
FEATURE_IMPORTANCE_DIR = EXPERIMENT_DIR / "feature_importance"

MLFLOW_DB_PATH = EXPERIMENT_DIR / "mlflow.db"

MLFLOW_TRACKING_URI = (
    f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
)

EXPERIMENT_NAME = "Visit_with_Us_Model_Training"


# ============================================================
# 3. TRAINING CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_SPLITS = 5
N_ITER = 25
SELECTION_METRIC = "f1"
CLASSIFICATION_THRESHOLD = 0.5

TARGET_COLUMN = "ProdTaken"

FEATURE_COLUMNS = [
    "Age",
    "CityTier",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome"
]

CATEGORICAL_FEATURES = [
    "Occupation",
    "Gender",
    "MaritalStatus",
    "Designation"
]

NUMERICAL_FEATURES = [
    "Age",
    "CityTier",
    "NumberOfPersonVisiting",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome"
]


# ============================================================
# 4. BASELINE MODEL DEFINITIONS
# ============================================================

BASELINE_MODELS = {

    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=RANDOM_STATE
    ),

    "XGBoost": XGBClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1,
        eval_metric="logloss",
        enable_categorical=True
    )
}


# ============================================================
# 5. HYPERPARAMETER SEARCH SPACES
# ============================================================

def get_param_distributions(y_train):
    """
    Return the original hyperparameter search spaces.

    XGBoost class imbalance weighting is calculated
    dynamically from the current training dataset.
    """

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "Training dataset must contain both target classes."
        )

    scale_pos_weight = negative_count / positive_count

    return {

        "Decision Tree": {
            "classifier__ccp_alpha":
                [0.0, 0.0001, 0.001, 0.005],

            "classifier__class_weight":
                [None, "balanced"],

            "classifier__criterion":
                ["gini", "entropy"],

            "classifier__max_depth":
                [3, 5, 7, 10, 15, 20, None],

            "classifier__min_samples_leaf":
                [1, 2, 4, 8, 12],

            "classifier__min_samples_split":
                [2, 5, 10, 15, 20]
        },

        "Random Forest": {
            "classifier__bootstrap":
                [True, False],

            "classifier__class_weight":
                [None, "balanced", "balanced_subsample"],

            "classifier__max_depth":
                [5, 10, 15, 20, None],

            "classifier__max_features":
                ["sqrt", "log2", 0.5],

            "classifier__min_samples_leaf":
                [1, 2, 4, 8],

            "classifier__min_samples_split":
                [2, 5, 10, 15],

            "classifier__n_estimators":
                [100, 200, 300]
        },

        "Gradient Boosting": {
            "classifier__learning_rate":
                [0.01, 0.03, 0.05, 0.1, 0.2],

            "classifier__max_depth":
                [2, 3, 4, 5],

            "classifier__max_features":
                [None, "sqrt", "log2"],

            "classifier__min_samples_leaf":
                [1, 2, 4, 8],

            "classifier__min_samples_split":
                [2, 5, 10, 15],

            "classifier__n_estimators":
                [100, 150, 200, 300],

            "classifier__subsample":
                [0.7, 0.8, 0.9, 1.0]
        },

        "XGBoost": {
            "classifier__colsample_bytree":
                [0.7, 0.8, 0.9, 1.0],

            "classifier__gamma":
                [0, 0.1, 0.3, 0.5],

            "classifier__learning_rate":
                [0.01, 0.03, 0.05, 0.1, 0.2],

            "classifier__max_depth":
                [3, 4, 5, 6, 8],

            "classifier__min_child_weight":
                [1, 3, 5, 7],

            "classifier__n_estimators":
                [100, 150, 200, 300],

            "classifier__reg_alpha":
                [0, 0.01, 0.1, 1],

            "classifier__reg_lambda":
                [1, 2, 5, 10],

            "classifier__scale_pos_weight":
                [1, 2, 3, scale_pos_weight],

            "classifier__subsample":
                [0.7, 0.8, 0.9, 1.0]
        }
    }


# ============================================================
# 6. DATASET LOADING AND SCHEMA VALIDATION
# ============================================================

def validate_dataset(df, dataset_name):
    """
    Validate the schema and quality of a processed dataset.
    """

    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    # Validate dataset availability
    if df.empty:
        raise ValueError(
            f"{dataset_name} dataset is empty."
        )

    # Validate duplicate column names
    if df.columns.duplicated().any():
        raise ValueError(
            f"{dataset_name} contains duplicate column names."
        )

    # Validate expected columns
    missing_columns = set(expected_columns) - set(df.columns)
    unexpected_columns = set(df.columns) - set(expected_columns)

    if missing_columns or unexpected_columns:
        raise ValueError(
            f"{dataset_name} schema mismatch. "
            f"Missing columns: {sorted(missing_columns)}. "
            f"Unexpected columns: {sorted(unexpected_columns)}."
        )

    # Validate missing values
    missing_values = int(df.isnull().sum().sum())

    if missing_values > 0:
        raise ValueError(
            f"{dataset_name} contains "
            f"{missing_values} missing values."
        )

    # Validate numerical feature types
    for column in NUMERICAL_FEATURES:

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"{dataset_name}: {column} must be numerical."
            )

    # Validate numerical values
    if not np.isfinite(
        df[NUMERICAL_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{dataset_name} contains non-finite numerical values."
        )

    # Validate categorical feature types
    for column in CATEGORICAL_FEATURES:

        if not df[column].map(
            lambda value: isinstance(value, str)
            and bool(value.strip())
        ).all():

            raise TypeError(
                f"{dataset_name}: {column} must contain "
                "non-empty categorical strings."
            )

    # Validate target labels
    target_classes = set(df[TARGET_COLUMN].unique())

    if target_classes != {0, 1}:
        raise ValueError(
            f"{dataset_name} must contain both binary "
            f"target classes 0 and 1. "
            f"Found: {target_classes}"
        )

    print(f"\n{dataset_name} dataset validation: PASSED")
    print(f"Shape: {df.shape}")
    print(f"Missing values: {missing_values}")
    print(f"Target classes: {sorted(target_classes)}")

    return df[expected_columns].copy()


def generate_profile_groups(X):
    """
    Generate deterministic group identifiers based on
    identical predictor profiles.
    """

    return pd.util.hash_pandas_object(
        X[FEATURE_COLUMNS],
        index=False
    )


def load_datasets():
    """
    Load and validate processed training and testing datasets.

    Returns:
        X_train, X_test, y_train, y_test, train_groups
    """

    print("\n" + "=" * 60)
    print("DATASET LOADING AND VALIDATION")
    print("=" * 60)

    # Validate dataset paths
    for dataset_path in [TRAIN_PATH, TEST_PATH]:

        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"Required dataset not found: {dataset_path}"
            )

    # Load processed datasets
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # Validate datasets
    train_df = validate_dataset(train_df, "Training")
    test_df = validate_dataset(test_df, "Testing")

    # Separate predictors and target
    X_train = train_df[FEATURE_COLUMNS].copy()
    X_test = test_df[FEATURE_COLUMNS].copy()

    y_train = train_df[TARGET_COLUMN].astype(int).copy()
    y_test = test_df[TARGET_COLUMN].astype(int).copy()

    # Generate customer profile groups
    train_groups = generate_profile_groups(X_train)
    test_groups = generate_profile_groups(X_test)

    # Validate train-test group separation
    overlapping_groups = set(train_groups).intersection(
        set(test_groups)
    )

    if overlapping_groups:
        raise ValueError(
            f"Data leakage detected: "
            f"{len(overlapping_groups)} overlapping "
            "predictor profile groups."
        )

    # Display dataset summary
    print("\n--- Dataset Summary ---")

    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting target distribution:")
    print(y_test.value_counts().sort_index())

    print(
        "\nTraining positive class percentage:",
        round(y_train.mean() * 100, 2)
    )

    print(
        "Testing positive class percentage:",
        round(y_test.mean() * 100, 2)
    )

    print("\nUnique training groups:", train_groups.nunique())
    print("Unique testing groups:", test_groups.nunique())

    print("Overlapping predictor groups:", len(overlapping_groups))

    print("\nDataset loading and validation completed successfully.")

    return X_train, X_test, y_train, y_test, train_groups


# ============================================================
# 7. PREPROCESSING AND CROSS-VALIDATION
# ============================================================

def build_preprocessor():
    """
    Construct the original feature preprocessing transformer.

    Categorical features are one-hot encoded, while numerical
    features are passed through without transformation.
    """

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "numerical",
                "passthrough",
                NUMERICAL_FEATURES
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocessor


def build_model_pipeline(classifier):
    """
    Construct an independent machine learning pipeline
    containing preprocessing and a classifier.
    """

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", clone(classifier))
        ]
    )


def build_scoring_metrics():
    """
    Return the original model evaluation scoring configuration.
    """

    return {
        "accuracy": "accuracy",

        "precision": make_scorer(
            precision_score,
            zero_division=0
        ),

        "recall": make_scorer(
            recall_score,
            zero_division=0
        ),

        "f1": make_scorer(
            f1_score,
            zero_division=0
        ),

        "roc_auc": "roc_auc",

        "average_precision": "average_precision"
    }


def build_cv_splits(X_train, y_train, train_groups):
    """
    Generate reproducible grouped cross-validation partitions.

    Identical predictor profiles are prevented from appearing
    in both training and validation partitions within a fold.
    """

    print("\n" + "=" * 60)
    print("GROUPED CROSS-VALIDATION CONFIGURATION")
    print("=" * 60)

    cv_strategy = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    cv_splits = list(
        cv_strategy.split(
            X_train,
            y_train,
            groups=train_groups
        )
    )

    fold_records = []

    for fold_number, (train_idx, val_idx) in enumerate(
        cv_splits,
        start=1
    ):

        # Retrieve groups for each partition
        fold_train_groups = set(
            train_groups.iloc[train_idx]
        )

        fold_val_groups = set(
            train_groups.iloc[val_idx]
        )

        # Validate group separation
        overlapping_groups = len(
            fold_train_groups.intersection(
                fold_val_groups
            )
        )

        if overlapping_groups > 0:
            raise ValueError(
                f"Data leakage detected in fold "
                f"{fold_number}: "
                f"{overlapping_groups} overlapping groups."
            )

        # Validate row-level separation
        if set(train_idx).intersection(set(val_idx)):
            raise ValueError(
                f"Overlapping row indices in fold {fold_number}."
            )

        # Validate target classes
        fold_y_train = y_train.iloc[train_idx]
        fold_y_val = y_train.iloc[val_idx]

        if set(fold_y_train.unique()) != {0, 1}:
            raise ValueError(
                f"Training partition of fold {fold_number} "
                "does not contain both target classes."
            )

        if set(fold_y_val.unique()) != {0, 1}:
            raise ValueError(
                f"Validation partition of fold {fold_number} "
                "does not contain both target classes."
            )

        # Record fold statistics
        fold_records.append({
            "Fold": fold_number,
            "Training_Records": len(train_idx),
            "Validation_Records": len(val_idx),
            "Training_Positive_Rate": round(
                fold_y_train.mean() * 100, 2
            ),
            "Validation_Positive_Rate": round(
                fold_y_val.mean() * 100, 2
            ),
            "Overlapping_Groups": overlapping_groups
        })

    # Validate that every training record appears
    # exactly once in a validation partition
    all_validation_indices = np.concatenate([
        val_idx
        for _, val_idx in cv_splits
    ])

    if not np.array_equal(
        np.sort(all_validation_indices),
        np.arange(len(X_train))
    ):
        raise ValueError(
            "Cross-validation partitions do not provide "
            "complete and unique validation coverage."
        )

    fold_summary = pd.DataFrame(fold_records)

    print("\nCross-validation fold summary:")
    print(fold_summary.to_string(index=False))

    print("\nNumber of folds:", len(cv_splits))
    print("Random state:", RANDOM_STATE)

    print(
        "Total overlapping groups:",
        fold_summary["Overlapping_Groups"].sum()
    )

    print("Validation coverage: 100%")
    print("Grouped cross-validation configured successfully.")

    return cv_splits, fold_summary


# ============================================================
# 8. EXPERIMENT TRACKING INITIALIZATION
# ============================================================

def initialize_experiment():
    """
    Initialize artifact directories and MLflow tracking.
    """

    print("\n" + "=" * 60)
    print("MLFLOW EXPERIMENT INITIALIZATION")
    print("=" * 60)

    # Initialize required directories
    required_directories = [
        MODEL_DIR,
        EXPERIMENT_DIR,
        MLRUNS_DIR,
        FINAL_EVALUATION_DIR,
        MODEL_COMPARISON_DIR,
        FEATURE_IMPORTANCE_DIR
    ]

    for directory in required_directories:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # Configure MLflow tracking
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # Retrieve or create experiment
    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:

        experiment_id = mlflow.create_experiment(
            name=EXPERIMENT_NAME,
            artifact_location=(
                MLRUNS_DIR / EXPERIMENT_NAME
            ).as_uri()
        )

        experiment = mlflow.get_experiment(
            experiment_id
        )

    # Set active experiment
    mlflow.set_experiment(
        experiment_id=experiment.experiment_id
    )

    # Initialize tracking client
    client = MlflowClient(
        tracking_uri=MLFLOW_TRACKING_URI
    )

    print("Tracking URI:", MLFLOW_TRACKING_URI)
    print("Experiment name:", experiment.name)
    print("Experiment ID:", experiment.experiment_id)
    print("Artifact location:", experiment.artifact_location)

    print("\nArtifact directories initialized:")

    for directory in required_directories:
        print(f"- {directory}")

    print("\nMLflow experiment initialized successfully.")

    return experiment, client


# ============================================================
# 9. CROSS-VALIDATION METRIC AGGREGATION
# ============================================================

def aggregate_cv_metrics(cv_results, scoring):
    """
    Aggregate training and validation metrics across folds.
    """

    aggregated_metrics = {}

    for metric_name in scoring:

        train_scores = np.asarray(
            cv_results[f"train_{metric_name}"],
            dtype=float
        )

        validation_scores = np.asarray(
            cv_results[f"test_{metric_name}"],
            dtype=float
        )

        # Validate metric values
        if not np.isfinite(train_scores).all():
            raise ValueError(
                f"Invalid training scores for {metric_name}."
            )

        if not np.isfinite(validation_scores).all():
            raise ValueError(
                f"Invalid validation scores for {metric_name}."
            )

        # Aggregate training scores
        aggregated_metrics[
            f"train_{metric_name}_mean"
        ] = float(np.mean(train_scores))

        aggregated_metrics[
            f"train_{metric_name}_std"
        ] = float(np.std(train_scores))

        # Aggregate validation scores
        aggregated_metrics[
            f"cv_{metric_name}_mean"
        ] = float(np.mean(validation_scores))

        aggregated_metrics[
            f"cv_{metric_name}_std"
        ] = float(np.std(validation_scores))

    # Calculate generalization gaps
    aggregated_metrics["f1_generalization_gap"] = (
        aggregated_metrics["train_f1_mean"]
        - aggregated_metrics["cv_f1_mean"]
    )

    aggregated_metrics["accuracy_generalization_gap"] = (
        aggregated_metrics["train_accuracy_mean"]
        - aggregated_metrics["cv_accuracy_mean"]
    )

    aggregated_metrics["roc_auc_generalization_gap"] = (
        aggregated_metrics["train_roc_auc_mean"]
        - aggregated_metrics["cv_roc_auc_mean"]
    )

    # Aggregate execution times
    aggregated_metrics["mean_fit_time"] = float(
        np.mean(cv_results["fit_time"])
    )

    aggregated_metrics["std_fit_time"] = float(
        np.std(cv_results["fit_time"])
    )

    aggregated_metrics["mean_score_time"] = float(
        np.mean(cv_results["score_time"])
    )

    return aggregated_metrics


def build_fold_results(cv_results, scoring):
    """
    Construct a DataFrame containing individual fold results.
    """

    fold_results = pd.DataFrame({
        "Fold": np.arange(
            1,
            len(cv_results["fit_time"]) + 1
        ),
        "Fit_Time": cv_results["fit_time"],
        "Score_Time": cv_results["score_time"]
    })

    for metric_name in scoring:

        fold_results[f"Train_{metric_name}"] = (
            cv_results[f"train_{metric_name}"]
        )

        fold_results[f"Validation_{metric_name}"] = (
            cv_results[f"test_{metric_name}"]
        )

    return fold_results


# ============================================================
# 10. BASELINE MODEL TRAINING
# ============================================================

def train_baseline_models(
    X_train,
    y_train,
    cv_splits,
    scoring
):
    """
    Evaluate baseline classifiers using identical grouped
    cross-validation partitions and track results in MLflow.
    """

    print("\n" + "=" * 60)
    print("BASELINE MODEL TRAINING")
    print("=" * 60)

    baseline_records = []

    baseline_artifact_dir = (
        MODEL_COMPARISON_DIR / "baseline"
    )

    baseline_artifact_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for model_name, classifier in BASELINE_MODELS.items():

        print(f"\nEvaluating baseline model: {model_name}")

        # Create independent model pipeline
        pipeline = build_model_pipeline(classifier)

        # Evaluate baseline model
        cv_results = cross_validate(
            estimator=pipeline,
            X=X_train,
            y=y_train,
            cv=cv_splits,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1,
            error_score="raise"
        )

        # Aggregate cross-validation metrics
        aggregated_metrics = aggregate_cv_metrics(
            cv_results,
            scoring
        )

        # Generate individual fold results
        fold_results = build_fold_results(
            cv_results,
            scoring
        )

        # Generate artifact filename
        model_slug = (
            model_name.lower()
            .replace(" ", "_")
        )

        fold_results_path = (
            baseline_artifact_dir
            / f"{model_slug}_fold_results.csv"
        )

        # Save fold-level results
        fold_results.to_csv(
            fold_results_path,
            index=False
        )

        # Track baseline experiment
        with mlflow.start_run(
            run_name=f"Baseline_{model_slug}"
        ) as run:

            run_id = run.info.run_id

            # Record experiment metadata
            mlflow.set_tags({
                "model_name": model_name,
                "configuration": "Baseline",
                "stage": "baseline_training",
                "workflow": "automated",
                "cv_strategy": "StratifiedGroupKFold"
            })

            # Log training configuration
            mlflow.log_params({
                "model_name": model_name,
                "configuration": "Baseline",
                "random_state": RANDOM_STATE,
                "cv_folds": N_SPLITS,
                "selection_metric": SELECTION_METRIC,
                "training_records": len(X_train),
                "input_features": X_train.shape[1]
            })

            # Log classifier hyperparameters
            classifier_params = {
                f"classifier__{key}": str(value)
                for key, value
                in classifier.get_params().items()
            }

            mlflow.log_params(classifier_params)

            # Log aggregated performance metrics
            mlflow.log_metrics(aggregated_metrics)

            # Log individual fold results
            mlflow.log_artifact(
                str(fold_results_path),
                artifact_path="cross_validation"
            )

        # Record model comparison results
        baseline_records.append({
            "Model": model_name,
            "Configuration": "Baseline",
            "Run_ID": run_id,
            **aggregated_metrics
        })

        # Display model performance
        print(
            "Mean CV F1-score:",
            round(
                aggregated_metrics["cv_f1_mean"],
                4
            )
        )

        print(
            "Mean CV ROC-AUC:",
            round(
                aggregated_metrics["cv_roc_auc_mean"],
                4
            )
        )

        print(
            "Mean CV accuracy:",
            round(
                aggregated_metrics["cv_accuracy_mean"],
                4
            )
        )

        print(
            "F1 generalization gap:",
            round(
                aggregated_metrics["f1_generalization_gap"],
                4
            )
        )

        print("MLflow run ID:", run_id)

    # Generate baseline comparison table
    baseline_results = pd.DataFrame(
        baseline_records
    )

    # Rank models using validation F1-score
    baseline_results = (
        baseline_results
        .sort_values(
            "cv_f1_mean",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # Save baseline model comparison
    baseline_results_path = (
        MODEL_COMPARISON_DIR
        / "baseline_model_comparison.csv"
    )

    baseline_results.to_csv(
        baseline_results_path,
        index=False
    )

    print("\n--- Baseline Model Comparison ---")

    comparison_columns = [
        "Model",
        "Configuration",
        "cv_accuracy_mean",
        "cv_precision_mean",
        "cv_recall_mean",
        "cv_f1_mean",
        "cv_roc_auc_mean",
        "cv_average_precision_mean",
        "f1_generalization_gap"
    ]

    print(
        baseline_results[
            comparison_columns
        ].round(4).to_string(index=False)
    )

    print(
        "\nBaseline comparison saved:",
        baseline_results_path
    )

    print("\nBaseline model training completed successfully.")

    return baseline_results


# ============================================================
# 11. HYPERPARAMETER SEARCH RESULT EXTRACTION
# ============================================================

def extract_trial_cv_results(
    search_results,
    trial_index,
    scoring
):
    """
    Convert an individual RandomizedSearchCV trial
    into a cross_validate-compatible result dictionary.
    """

    trial_results = {}

    # Extract fold-level performance metrics
    for metric_name in scoring:

        trial_results[f"train_{metric_name}"] = np.array([
            search_results[
                f"split{fold}_train_{metric_name}"
            ][trial_index]

            for fold in range(N_SPLITS)
        ], dtype=float)

        trial_results[f"test_{metric_name}"] = np.array([
            search_results[
                f"split{fold}_test_{metric_name}"
            ][trial_index]

            for fold in range(N_SPLITS)
        ], dtype=float)

    return trial_results


def aggregate_search_trial_metrics(
    search_results,
    trial_index,
    scoring
):
    """
    Extract aggregated metrics for an individual
    hyperparameter configuration.
    """

    trial_metrics = {}

    for metric_name in scoring:

        for statistic in ["mean", "std"]:

            train_value = float(
                search_results[
                    f"{statistic}_train_{metric_name}"
                ][trial_index]
            )

            validation_value = float(
                search_results[
                    f"{statistic}_test_{metric_name}"
                ][trial_index]
            )

            if not np.isfinite(train_value):
                raise ValueError(
                    f"Invalid training metric: {metric_name}"
                )

            if not np.isfinite(validation_value):
                raise ValueError(
                    f"Invalid validation metric: {metric_name}"
                )

            trial_metrics[
                f"train_{metric_name}_{statistic}"
            ] = train_value

            trial_metrics[
                f"cv_{metric_name}_{statistic}"
            ] = validation_value

    # Generalization gaps
    for metric_name in ["f1", "accuracy", "roc_auc"]:

        trial_metrics[
            f"{metric_name}_generalization_gap"
        ] = (
            trial_metrics[f"train_{metric_name}_mean"]
            - trial_metrics[f"cv_{metric_name}_mean"]
        )

    # Execution-time metrics
    for timing_metric in [
        "mean_fit_time",
        "std_fit_time",
        "mean_score_time"
    ]:

        trial_metrics[timing_metric] = float(
            search_results[timing_metric][trial_index]
        )

    return trial_metrics


def build_trial_fold_results(
    search_results,
    trial_index,
    scoring
):
    """
    Construct fold-level performance results
    for an individual hyperparameter trial.
    """

    trial_results = extract_trial_cv_results(
        search_results,
        trial_index,
        scoring
    )

    fold_results = pd.DataFrame({
        "Fold": np.arange(1, N_SPLITS + 1)
    })

    for metric_name in scoring:

        fold_results[f"Train_{metric_name}"] = (
            trial_results[f"train_{metric_name}"]
        )

        fold_results[f"Validation_{metric_name}"] = (
            trial_results[f"test_{metric_name}"]
        )

    return fold_results


# ============================================================
# 12. INDIVIDUAL HYPERPARAMETER TRIAL TRACKING
# ============================================================

def log_hyperparameter_trials(
    model_name,
    search_results,
    scoring,
    tuning_artifact_dir
):
    """
    Log every evaluated hyperparameter configuration
    as an individual nested MLflow run.
    """

    trial_records = []

    model_slug = model_name.lower().replace(" ", "_")

    total_trials = len(search_results["params"])

    for trial_index in range(total_trials):

        trial_number = trial_index + 1

        # Retrieve trial hyperparameters
        trial_params = search_results["params"][
            trial_index
        ]

        # Retrieve trial performance
        trial_metrics = aggregate_search_trial_metrics(
            search_results,
            trial_index,
            scoring
        )

        trial_rank = int(
            search_results["rank_test_f1"][
                trial_index
            ]
        )

        # Construct fold-level results
        trial_fold_results = build_trial_fold_results(
            search_results,
            trial_index,
            scoring
        )

        # Save trial fold results
        trial_fold_path = (
            tuning_artifact_dir
            / f"trial_{trial_number:03d}_fold_results.csv"
        )

        trial_fold_results.to_csv(
            trial_fold_path,
            index=False
        )

        # Create individual nested MLflow run
        with mlflow.start_run(
            run_name=(
                f"{model_slug}_trial_{trial_number:03d}"
            ),
            nested=True
        ) as trial_run:

            trial_run_id = trial_run.info.run_id

            mlflow.set_tags({
                "model_name": model_name,
                "configuration": "Tuned",
                "stage": "hyperparameter_trial",
                "workflow": "automated"
            })

            mlflow.log_params({
                "model_name": model_name,
                "trial_number": trial_number,
                "cv_folds": N_SPLITS,
                "random_state": RANDOM_STATE,
                "selection_metric": SELECTION_METRIC
            })

            # Log evaluated hyperparameters
            mlflow.log_params({
                key: str(value)
                for key, value in trial_params.items()
            })

            # Log performance metrics
            mlflow.log_metrics({
                **trial_metrics,
                "trial_rank": trial_rank
            })

            # Log individual fold results
            mlflow.log_artifact(
                str(trial_fold_path),
                artifact_path="cross_validation"
            )

        # Record trial summary
        trial_records.append({
            "Model": model_name,
            "Trial": trial_number,
            "Rank": trial_rank,
            "Run_ID": trial_run_id,
            "Hyperparameters": json.dumps(
                trial_params,
                default=str
            ),
            **trial_metrics
        })

    trial_summary = pd.DataFrame(trial_records)

    trial_summary = (
        trial_summary
        .sort_values(
            ["Rank", "Trial"],
            ascending=[True, True]
        )
        .reset_index(drop=True)
    )

    trial_summary_path = (
        tuning_artifact_dir
        / "hyperparameter_trial_summary.csv"
    )

    trial_summary.to_csv(
        trial_summary_path,
        index=False
    )

    print(
        f"Logged {total_trials} hyperparameter trials "
        f"for {model_name}."
    )

    return trial_summary, trial_summary_path


# ============================================================
# 13. AUTOMATED HYPERPARAMETER OPTIMIZATION
# ============================================================

def tune_models(
    X_train,
    y_train,
    cv_splits,
    scoring
):
    """
    Perform randomized hyperparameter optimization
    for all candidate classifiers.
    """

    print("\n" + "=" * 60)
    print("HYPERPARAMETER OPTIMIZATION")
    print("=" * 60)

    param_distributions = get_param_distributions(
        y_train
    )

    tuned_records = []
    best_params_by_model = {}

    tuning_root_dir = (
        MODEL_COMPARISON_DIR / "tuning"
    )

    tuning_root_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for model_name, classifier in BASELINE_MODELS.items():

        print(f"\nOptimizing model: {model_name}")

        model_slug = (
            model_name.lower()
            .replace(" ", "_")
        )

        tuning_artifact_dir = (
            tuning_root_dir / model_slug
        )

        tuning_artifact_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Construct independent pipeline
        pipeline = build_model_pipeline(classifier)

        # Configure randomized hyperparameter search
        random_search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=(
                param_distributions[model_name]
            ),
            n_iter=N_ITER,
            scoring=scoring,
            refit=SELECTION_METRIC,
            cv=cv_splits,
            random_state=RANDOM_STATE,
            return_train_score=True,
            n_jobs=1,
            error_score="raise",
            verbose=0
        )

        # Initialize parent tuning run
        with mlflow.start_run(
            run_name=f"Tuning_{model_slug}"
        ) as tuning_run:

            tuning_run_id = tuning_run.info.run_id

            mlflow.set_tags({
                "model_name": model_name,
                "configuration": "Tuned",
                "stage": "hyperparameter_optimization",
                "workflow": "automated",
                "search_strategy": "RandomizedSearchCV"
            })

            mlflow.log_params({
                "model_name": model_name,
                "search_strategy": "RandomizedSearchCV",
                "random_state": RANDOM_STATE,
                "cv_folds": N_SPLITS,
                "search_iterations": N_ITER,
                "selection_metric": SELECTION_METRIC,
                "training_records": len(X_train),
                "input_features": X_train.shape[1]
            })

            # Perform hyperparameter optimization
            random_search.fit(
                X_train,
                y_train
            )

            search_results = random_search.cv_results_

            # Validate evaluated configurations
            total_trials = len(
                search_results["params"]
            )

            if total_trials != N_ITER:
                raise ValueError(
                    f"{model_name}: Expected {N_ITER} "
                    f"trials, found {total_trials}."
                )

            # Save complete search results
            search_results_df = pd.DataFrame(
                search_results
            )

            search_results_path = (
                tuning_artifact_dir
                / "randomized_search_results.csv"
            )

            search_results_df.to_csv(
                search_results_path,
                index=False
            )

            # Log every evaluated trial
            (
                trial_summary,
                trial_summary_path
            ) = log_hyperparameter_trials(
                model_name,
                search_results,
                scoring,
                tuning_artifact_dir
            )

            # Retrieve best configuration
            best_index = int(
                random_search.best_index_
            )

            best_params = random_search.best_params_

            best_metrics = aggregate_search_trial_metrics(
                search_results,
                best_index,
                scoring
            )

            # Validate best F1-score
            if not np.isclose(
                random_search.best_score_,
                best_metrics["cv_f1_mean"]
            ):
                raise ValueError(
                    f"Best F1-score mismatch for {model_name}."
                )

            # Store optimized hyperparameters
            best_params_by_model[model_name] = (
                best_params.copy()
            )

            # Save optimized hyperparameters
            best_params_path = (
                tuning_artifact_dir
                / "best_hyperparameters.json"
            )

            with open(
                best_params_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    best_params,
                    file,
                    indent=4,
                    default=str
                )

            # Log optimized hyperparameters
            mlflow.log_params({
                key: str(value)
                for key, value in best_params.items()
            })

            mlflow.log_params({
                "best_trial_number": best_index + 1,
                "evaluated_configurations": total_trials
            })

            # Log optimized performance metrics
            mlflow.log_metrics({
                **best_metrics,
                "best_cv_f1": float(
                    random_search.best_score_
                ),
                "refit_time": float(
                    random_search.refit_time_
                )
            })

            # Log tuning artifacts
            for artifact_path in [
                search_results_path,
                trial_summary_path,
                best_params_path
            ]:

                mlflow.log_artifact(
                    str(artifact_path),
                    artifact_path="hyperparameter_search"
                )

        # Record tuned model comparison
        tuned_records.append({
            "Model": model_name,
            "Configuration": "Tuned",
            "Run_ID": tuning_run_id,
            "Best_Trial": best_index + 1,
            "Hyperparameters": json.dumps(
                best_params,
                default=str
            ),
            **best_metrics
        })

        print("\nBest hyperparameters:")

        for parameter, value in best_params.items():
            print(f"- {parameter}: {value}")

        print(
            "Best mean CV F1-score:",
            round(best_metrics["cv_f1_mean"], 4)
        )

        print(
            "Best mean CV ROC-AUC:",
            round(best_metrics["cv_roc_auc_mean"], 4)
        )

        print(
            "F1 generalization gap:",
            round(
                best_metrics["f1_generalization_gap"],
                4
            )
        )

        print("Tuning run ID:", tuning_run_id)

    # Construct tuned model comparison
    tuned_results = pd.DataFrame(tuned_records)

    tuned_results = (
        tuned_results
        .sort_values(
            "cv_f1_mean",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # Save comparison results
    tuned_results_path = (
        MODEL_COMPARISON_DIR
        / "tuned_model_comparison.csv"
    )

    tuned_results.to_csv(
        tuned_results_path,
        index=False
    )

    # Save best parameters for all models
    all_best_params_path = (
        MODEL_COMPARISON_DIR
        / "best_model_hyperparameters.json"
    )

    with open(
        all_best_params_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            best_params_by_model,
            file,
            indent=4,
            default=str
        )

    print("\n--- Tuned Model Comparison ---")

    comparison_columns = [
        "Model",
        "Configuration",
        "cv_accuracy_mean",
        "cv_precision_mean",
        "cv_recall_mean",
        "cv_f1_mean",
        "cv_roc_auc_mean",
        "cv_average_precision_mean",
        "f1_generalization_gap"
    ]

    print(
        tuned_results[
            comparison_columns
        ].round(4).to_string(index=False)
    )

    print(
        "\nTotal evaluated configurations:",
        len(BASELINE_MODELS) * N_ITER
    )

    print(
        "Total hyperparameter CV fits:",
        len(BASELINE_MODELS) * N_ITER * N_SPLITS
    )

    print(
        "Tuned comparison saved:",
        tuned_results_path
    )

    print("\nHyperparameter optimization completed successfully.")

    return tuned_results, best_params_by_model


# ============================================================
# 14. AUTOMATED BEST MODEL SELECTION
# ============================================================

def select_best_model(
    baseline_results,
    tuned_results,
    best_params_by_model
):
    """
    Select the best-performing model configuration
    using mean cross-validation F1-score.
    """

    print("\n" + "=" * 60)
    print("AUTOMATED BEST MODEL SELECTION")
    print("=" * 60)

    # Combine baseline and tuned configurations
    combined_results = pd.concat(
        [baseline_results, tuned_results],
        ignore_index=True
    )

    expected_configurations = len(BASELINE_MODELS) * 2

    if len(combined_results) != expected_configurations:
        raise ValueError(
            "Unexpected number of model configurations."
        )

    if not np.isfinite(
        combined_results["cv_f1_mean"]
    ).all():
        raise ValueError(
            "Invalid cross-validation F1-scores."
        )

    # Rank configurations using validation F1-score
    combined_results = (
        combined_results
        .sort_values(
            "cv_f1_mean",
            ascending=False,
            kind="stable"
        )
        .reset_index(drop=True)
    )

    combined_results.insert(
        0,
        "Rank",
        np.arange(1, len(combined_results) + 1)
    )

    # Retrieve winning configuration
    best_model_summary = (
        combined_results.iloc[0].to_dict()
    )

    best_model_name = best_model_summary["Model"]

    best_configuration = (
        best_model_summary["Configuration"]
    )

    # Retrieve optimized parameters when applicable
    if best_configuration == "Tuned":

        best_params = best_params_by_model[
            best_model_name
        ].copy()

    elif best_configuration == "Baseline":

        best_params = {}

    else:

        raise ValueError(
            f"Unknown configuration: {best_configuration}"
        )

    # Save combined model comparison
    MODEL_COMPARISON_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    combined_results_path = (
        MODEL_COMPARISON_DIR
        / "combined_model_comparison.csv"
    )

    combined_results.to_csv(
        combined_results_path,
        index=False
    )

    print("\n--- Combined Model Comparison ---")

    comparison_columns = [
        "Rank",
        "Model",
        "Configuration",
        "cv_f1_mean",
        "cv_roc_auc_mean",
        "cv_accuracy_mean",
        "f1_generalization_gap"
    ]

    print(
        combined_results[
            comparison_columns
        ].round(4).to_string(index=False)
    )

    print("\n--- Selected Model ---")

    print("Model:", best_model_name)
    print("Configuration:", best_configuration)

    print(
        "Mean CV F1-score:",
        round(
            best_model_summary["cv_f1_mean"],
            6
        )
    )

    print(
        "Mean CV ROC-AUC:",
        round(
            best_model_summary["cv_roc_auc_mean"],
            6
        )
    )

    print("\nSelected hyperparameters:")

    if best_params:

        for parameter, value in best_params.items():
            print(f"- {parameter}: {value}")

    else:

        print("Default baseline configuration")

    print("\nCombined comparison saved:", combined_results_path)

    print("Best model selected successfully.")

    return (
        best_model_name,
        best_configuration,
        best_params,
        best_model_summary,
        combined_results
    )


# ============================================================
# 15. FINAL MODEL TRAINING
# ============================================================

def train_final_model(
    X_train,
    y_train,
    best_model_name,
    best_params
):
    """
    Train the selected machine learning pipeline
    using the complete training dataset.
    """

    print("\n" + "=" * 60)
    print("FINAL MODEL TRAINING")
    print("=" * 60)

    # Retrieve selected classifier
    classifier = BASELINE_MODELS[best_model_name]

    # Construct independent pipeline
    final_pipeline = build_model_pipeline(
        classifier
    )

    # Apply selected hyperparameters
    if best_params:

        final_pipeline.set_params(
            **best_params
        )

    # Train final pipeline
    final_pipeline.fit(
        X_train,
        y_train
    )

    # Validate fitted pipeline
    check_is_fitted(final_pipeline)

    final_preprocessor = (
        final_pipeline.named_steps["preprocessor"]
    )

    final_classifier = (
        final_pipeline.named_steps["classifier"]
    )

    check_is_fitted(final_preprocessor)
    check_is_fitted(final_classifier)

    # Validate input schema
    if list(final_pipeline.feature_names_in_) != FEATURE_COLUMNS:

        raise ValueError(
            "Final model input feature schema mismatch."
        )

    if set(final_pipeline.classes_) != {0, 1}:

        raise ValueError(
            "Unexpected final model target classes."
        )

    print("\n--- Final Training Summary ---")

    print("Selected model:", best_model_name)

    print(
        "Classifier:",
        type(final_classifier).__name__
    )

    print("Training records:", len(X_train))

    print(
        "Original input features:",
        final_pipeline.n_features_in_
    )

    print(
        "Transformed features:",
        len(
            final_preprocessor.get_feature_names_out()
        )
    )

    print("Target classes:", final_pipeline.classes_)

    print("Pipeline fitted: True")
    print("Preprocessor fitted: True")
    print("Classifier fitted: True")

    print("\nFinal model trained successfully.")

    return final_pipeline


# ============================================================
# 16. TECHNICAL PERFORMANCE EVALUATION
# ============================================================

def calculate_classification_metrics(
    y_true,
    y_pred,
    y_prob
):
    """
    Calculate technical classification performance metrics.
    """

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    metrics = {

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "specificity": float(specificity),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, y_prob)
        ),

        "average_precision": float(
            average_precision_score(y_true, y_prob)
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }

    return metrics


# ============================================================
# 17. BUSINESS PERFORMANCE EVALUATION
# ============================================================

def calculate_business_metrics(
    y_true,
    y_pred
):
    """
    Calculate retrospective customer targeting metrics.
    """

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    total_customers = len(y_true)

    actual_purchasers = tp + fn

    actual_non_purchasers = tn + fp

    targeted_customers = tp + fp

    non_targeted_customers = tn + fn

    # Historical purchase rate
    baseline_purchase_rate = (
        actual_purchasers / total_customers
        if total_customers > 0
        else 0.0
    )

    # Historical purchase rate among targeted customers
    targeted_purchase_rate = (
        tp / targeted_customers
        if targeted_customers > 0
        else 0.0
    )

    # Relative targeting lift
    targeting_lift = (
        targeted_purchase_rate / baseline_purchase_rate
        if baseline_purchase_rate > 0
        else 0.0
    )

    # Reduction in total outreach
    outreach_reduction = (
        non_targeted_customers / total_customers
        if total_customers > 0
        else 0.0
    )

    # Reduction in unnecessary outreach
    unnecessary_outreach_reduction = (
        tn / actual_non_purchasers
        if actual_non_purchasers > 0
        else 0.0
    )

    # Proportion of actual purchasers identified
    purchaser_capture_rate = (
        tp / actual_purchasers
        if actual_purchasers > 0
        else 0.0
    )

    business_metrics = {

        "total_customers":
            int(total_customers),

        "actual_purchasers":
            int(actual_purchasers),

        "actual_non_purchasers":
            int(actual_non_purchasers),

        "targeted_customers":
            int(targeted_customers),

        "non_targeted_customers":
            int(non_targeted_customers),

        "targeted_actual_purchasers":
            int(tp),

        "targeted_non_purchasers":
            int(fp),

        "missed_purchasers":
            int(fn),

        "correctly_excluded_non_purchasers":
            int(tn),

        "baseline_purchase_rate":
            float(baseline_purchase_rate),

        "targeted_purchase_rate":
            float(targeted_purchase_rate),

        "targeting_lift":
            float(targeting_lift),

        "outreach_reduction":
            float(outreach_reduction),

        "unnecessary_outreach_reduction":
            float(unnecessary_outreach_reduction),

        "purchaser_capture_rate":
            float(purchaser_capture_rate)
    }

    return business_metrics


# ============================================================
# 18. FINAL MODEL EVALUATION
# ============================================================

def evaluate_final_model(
    final_pipeline,
    X_test,
    y_test
):
    """
    Evaluate the selected model on independent test data.
    """

    print("\n" + "=" * 60)
    print("FINAL MODEL EVALUATION")
    print("=" * 60)

    FINAL_EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Generate purchase probabilities
    positive_class_index = list(
        final_pipeline.classes_
    ).index(1)

    y_prob = final_pipeline.predict_proba(
        X_test
    )[:, positive_class_index]

    # Validate probability values
    if not np.isfinite(y_prob).all():

        raise ValueError(
            "Non-finite prediction probabilities detected."
        )

    if not ((y_prob >= 0) & (y_prob <= 1)).all():

        raise ValueError(
            "Prediction probabilities outside valid range."
        )

    # Generate classification predictions
    y_pred = final_pipeline.predict(X_test)

    # Calculate technical performance
    test_metrics = calculate_classification_metrics(
        y_test,
        y_pred,
        y_prob
    )

    # Calculate business performance
    business_metrics = calculate_business_metrics(
        y_test,
        y_pred
    )

    # Generate classification report
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Non-Purchaser",
            "Purchaser"
        ],
        output_dict=True,
        zero_division=0
    )

    classification_report_df = (
        pd.DataFrame(report).transpose()
    )

    # Generate confusion matrix
    confusion_matrix_df = pd.DataFrame(
        confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        ),
        index=[
            "Actual_Non_Purchaser",
            "Actual_Purchaser"
        ],
        columns=[
            "Predicted_Non_Purchaser",
            "Predicted_Purchaser"
        ]
    )

    # Generate test prediction artifact
    prediction_results = pd.DataFrame({
        "Actual": np.asarray(y_test),
        "Predicted": y_pred,
        "Purchase_Probability": y_prob
    })

    # Save technical metrics
    test_metrics_path = (
        FINAL_EVALUATION_DIR / "test_metrics.json"
    )

    with open(
        test_metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            test_metrics,
            file,
            indent=4
        )

    # Save business metrics
    business_metrics_path = (
        FINAL_EVALUATION_DIR / "business_metrics.json"
    )

    with open(
        business_metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            business_metrics,
            file,
            indent=4
        )

    # Save classification report
    classification_report_df.to_csv(
        FINAL_EVALUATION_DIR
        / "classification_report.csv"
    )

    # Save confusion matrix
    confusion_matrix_df.to_csv(
        FINAL_EVALUATION_DIR
        / "confusion_matrix.csv"
    )

    # Save test predictions
    prediction_results.to_csv(
        FINAL_EVALUATION_DIR
        / "test_predictions.csv",
        index=False
    )

    # Display technical performance
    print("\n--- Technical Performance Metrics ---")

    for metric_name, metric_value in test_metrics.items():

        if isinstance(metric_value, int):
            print(f"{metric_name}: {metric_value}")

        else:
            print(f"{metric_name}: {metric_value:.6f}")

    # Display confusion matrix
    print("\n--- Confusion Matrix ---")

    print(confusion_matrix_df.to_string())

    # Display business performance
    print("\n--- Business Performance Metrics ---")

    for metric_name, metric_value in business_metrics.items():

        if isinstance(metric_value, int):
            print(f"{metric_name}: {metric_value}")

        else:
            print(f"{metric_name}: {metric_value:.6f}")

    print("\n--- Evaluation Artifacts ---")

    for artifact_name in [
        "test_metrics.json",
        "business_metrics.json",
        "classification_report.csv",
        "confusion_matrix.csv",
        "test_predictions.csv"
    ]:

        print(
            f"- {FINAL_EVALUATION_DIR / artifact_name}"
        )

    print("\nFinal model evaluation completed successfully.")

    return (
        test_metrics,
        business_metrics,
        prediction_results
    )


# ============================================================
# 19. FEATURE IMPORTANCE ANALYSIS
# ============================================================

def generate_feature_importance(
    final_pipeline,
    X_test,
    y_test
):
    """
    Generate model-based and permutation feature importance.
    """

    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)

    FEATURE_IMPORTANCE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    preprocessor = (
        final_pipeline.named_steps["preprocessor"]
    )

    classifier = (
        final_pipeline.named_steps["classifier"]
    )

    transformed_features = (
        preprocessor.get_feature_names_out()
    )

    # Model-based feature importance
    if hasattr(classifier, "feature_importances_"):

        model_importance_df = pd.DataFrame({
            "Feature": transformed_features,
            "Importance": classifier.feature_importances_
        })

        model_importance_df = (
            model_importance_df
            .sort_values(
                "Importance",
                ascending=False
            )
            .reset_index(drop=True)
        )

        model_importance_df[
            "Importance_Percentage"
        ] = model_importance_df["Importance"] * 100

        model_importance_df.to_csv(
            FEATURE_IMPORTANCE_DIR
            / "model_feature_importance.csv",
            index=False
        )

        print("\n--- Model-Based Feature Importance ---")

        print(
            model_importance_df.head(10)
            .round(6)
            .to_string(index=False)
        )

    else:

        model_importance_df = pd.DataFrame()

        print(
            "Selected classifier does not expose "
            "model-based feature importance."
        )

    # Permutation importance on original input features
    permutation_results = permutation_importance(
        estimator=final_pipeline,
        X=X_test,
        y=y_test,
        scoring=make_scorer(
            f1_score,
            zero_division=0
        ),
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    permutation_importance_df = pd.DataFrame({
        "Feature": X_test.columns,

        "Importance_Mean":
            permutation_results.importances_mean,

        "Importance_Std":
            permutation_results.importances_std
    })

    permutation_importance_df = (
        permutation_importance_df
        .sort_values(
            "Importance_Mean",
            ascending=False
        )
        .reset_index(drop=True)
    )

    permutation_importance_df.to_csv(
        FEATURE_IMPORTANCE_DIR
        / "permutation_feature_importance.csv",
        index=False
    )

    print("\n--- Permutation Feature Importance ---")

    print(
        permutation_importance_df
        .round(6)
        .to_string(index=False)
    )

    print("\nFeature importance analysis completed.")

    return (
        model_importance_df,
        permutation_importance_df
    )


# ============================================================
# 20. MODEL METADATA AND DEPENDENCY VERSIONS
# ============================================================

def make_json_serializable(value):
    """
    Convert NumPy and other values into JSON-compatible types.
    """

    if isinstance(value, dict):

        return {
            str(key): make_json_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_serializable(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):

        return make_json_serializable(
            value.tolist()
        )

    if isinstance(value, np.generic):

        return make_json_serializable(
            value.item()
        )

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    if isinstance(value, Path):

        return str(value)

    if value is None or isinstance(
        value, (str, int, bool)
    ):

        return value

    return str(value)


def save_json_artifact(data, artifact_path):
    """
    Save JSON-compatible data to an artifact file.
    """

    artifact_path = Path(artifact_path)

    artifact_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        artifact_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            make_json_serializable(data),
            file,
            indent=4,
            allow_nan=False
        )


def get_dependency_versions():
    """
    Capture the model training environment versions.
    """

    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
        "mlflow": mlflow.__version__,
        "xgboost": xgboost.__version__
    }


def generate_model_metadata(
    final_pipeline,
    best_model_name,
    best_configuration,
    best_params,
    best_model_summary,
    test_metrics,
    business_metrics,
    X_train,
    X_test,
    run_id
):
    """
    Generate model metadata for deployment and traceability.
    """

    preprocessor = (
        final_pipeline.named_steps["preprocessor"]
    )

    classifier = (
        final_pipeline.named_steps["classifier"]
    )

    # Extract supported categorical values
    categorical_encoder = (
        preprocessor.named_transformers_["categorical"]
    )

    categorical_values = {
        feature: categories.tolist()

        for feature, categories in zip(
            CATEGORICAL_FEATURES,
            categorical_encoder.categories_
        )
    }

    metadata = {

        "project_name": "Visit with Us",

        "model_name": best_model_name,

        "configuration": best_configuration,

        "classifier_type": type(classifier).__name__,

        "target_column": TARGET_COLUMN,

        "feature_columns": FEATURE_COLUMNS,

        "categorical_features": CATEGORICAL_FEATURES,

        "numerical_features": NUMERICAL_FEATURES,

        "categorical_values": categorical_values,

        "transformed_feature_names": (
            preprocessor.get_feature_names_out().tolist()
        ),

        "number_of_input_features": (
            len(FEATURE_COLUMNS)
        ),

        "number_of_transformed_features": (
            len(preprocessor.get_feature_names_out())
        ),

        "target_classes": (
            final_pipeline.classes_.tolist()
        ),

        "classification_threshold": (
            CLASSIFICATION_THRESHOLD
        ),

        "prediction_rule": "pipeline.predict",

        "training_records": len(X_train),

        "testing_records": len(X_test),

        "random_state": RANDOM_STATE,

        "cross_validation_folds": N_SPLITS,

        "selection_metric": SELECTION_METRIC,

        "best_cv_f1": (
            best_model_summary["cv_f1_mean"]
        ),

        "best_cv_roc_auc": (
            best_model_summary["cv_roc_auc_mean"]
        ),

        "selected_hyperparameters": best_params,

        "classifier_parameters": (
            classifier.get_params()
        ),

        "test_metrics": test_metrics,

        "business_metrics": business_metrics,

        "mlflow_run_id": run_id,

        "selected_cv_run_id": (
            best_model_summary.get("Run_ID")
        ),

        "model_filename": MODEL_PATH.name,

        "training_timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        )
    }

    metadata = make_json_serializable(metadata)

    versions = get_dependency_versions()

    # Save deployment metadata
    save_json_artifact(
        metadata,
        METADATA_PATH
    )

    # Save dependency versions
    save_json_artifact(
        versions,
        VERSION_PATH
    )

    # Save metadata alongside evaluation artifacts
    save_json_artifact(
        metadata,
        FINAL_EVALUATION_DIR / "model_metadata.json"
    )

    print("\n--- Model Metadata ---")

    print("Model:", metadata["model_name"])
    print("Configuration:", metadata["configuration"])
    print("Input features:", metadata["number_of_input_features"])

    print(
        "Transformed features:",
        metadata["number_of_transformed_features"]
    )

    print("MLflow run ID:", run_id)

    print("\n--- Dependency Versions ---")

    for dependency, version in versions.items():
        print(f"{dependency}: {version}")

    print("\nMetadata saved:", METADATA_PATH)
    print("Dependency versions saved:", VERSION_PATH)

    return metadata, versions


# ============================================================
# 21. MODEL SERIALIZATION AND INFERENCE VALIDATION
# ============================================================

def serialize_and_validate_model(
    final_pipeline,
    X_test
):
    """
    Serialize the fitted pipeline and validate inference
    consistency after reloading.
    """

    print("\n" + "=" * 60)
    print("MODEL SERIALIZATION AND VALIDATION")
    print("=" * 60)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Generate original predictions
    original_predictions = final_pipeline.predict(
        X_test
    )

    original_probabilities = (
        final_pipeline.predict_proba(X_test)
    )

    # Serialize complete fitted pipeline
    joblib.dump(
        final_pipeline,
        MODEL_PATH,
        compress=3
    )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Serialized model artifact was not created."
        )

    # Reload serialized model
    reloaded_pipeline = joblib.load(
        MODEL_PATH
    )

    check_is_fitted(reloaded_pipeline)

    check_is_fitted(
        reloaded_pipeline.named_steps["preprocessor"]
    )

    check_is_fitted(
        reloaded_pipeline.named_steps["classifier"]
    )

    # Validate input schema
    if list(
        reloaded_pipeline.feature_names_in_
    ) != FEATURE_COLUMNS:

        raise ValueError(
            "Reloaded model feature schema mismatch."
        )

    # Generate predictions from reloaded model
    reloaded_predictions = (
        reloaded_pipeline.predict(X_test)
    )

    reloaded_probabilities = (
        reloaded_pipeline.predict_proba(X_test)
    )

    # Compare classification predictions
    predictions_identical = bool(
        np.array_equal(
            original_predictions,
            reloaded_predictions
        )
    )

    # Compare probability predictions
    probabilities_identical = bool(
        np.array_equal(
            original_probabilities,
            reloaded_probabilities
        )
    )

    max_probability_difference = float(
        np.max(
            np.abs(
                original_probabilities
                - reloaded_probabilities
            )
        )
    )

    if not predictions_identical:

        raise ValueError(
            "Prediction mismatch after serialization."
        )

    if not probabilities_identical:

        raise ValueError(
            "Probability mismatch after serialization."
        )

    model_size_mb = float(
        MODEL_PATH.stat().st_size / (1024 ** 2)
    )

    serialization_metrics = {

        "serialized_model_size_mb":
            model_size_mb,

        "serialization_validation_records":
            int(len(X_test)),

        "serialization_predictions_identical":
            int(predictions_identical),

        "serialization_probabilities_identical":
            int(probabilities_identical),

        "serialization_max_probability_difference":
            max_probability_difference
    }

    save_json_artifact(
        serialization_metrics,
        FINAL_EVALUATION_DIR
        / "serialization_validation.json"
    )

    print("\n--- Serialization Validation ---")

    print("Model artifact:", MODEL_PATH)

    print(
        "Model size:",
        round(model_size_mb, 2),
        "MB"
    )

    print("Reloaded pipeline fitted: True")

    print(
        "Validation records:",
        len(X_test)
    )

    print(
        "Predictions identical:",
        predictions_identical
    )

    print(
        "Probabilities identical:",
        probabilities_identical
    )

    print(
        "Maximum probability difference:",
        max_probability_difference
    )

    print("\nModel serialization validated successfully.")

    return (
        reloaded_pipeline,
        serialization_metrics
    )


# ============================================================
# 22. FINAL MODEL EXPERIMENT TRACKING
# ============================================================

def run_final_model_evaluation(
    X_train,
    X_test,
    y_train,
    y_test,
    best_model_name,
    best_configuration,
    best_params,
    best_model_summary
):
    """
    Train, evaluate, serialize and track the selected model.
    """

    print("\n" + "=" * 60)
    print("FINAL MODEL EXPERIMENT TRACKING")
    print("=" * 60)

    with mlflow.start_run(
        run_name="Final_Model_Evaluation"
    ) as final_run:

        final_run_id = final_run.info.run_id

        # Record experiment metadata
        mlflow.set_tags({
            "model_name": best_model_name,
            "configuration": best_configuration,
            "stage": "final_evaluation",
            "workflow": "automated",
            "model_status": "selected"
        })

        mlflow.log_params({
            "model_name": best_model_name,
            "configuration": best_configuration,
            "random_state": RANDOM_STATE,
            "selection_metric": SELECTION_METRIC,
            "cv_folds": N_SPLITS,
            "training_records": len(X_train),
            "testing_records": len(X_test),
            "input_features": len(FEATURE_COLUMNS),
            "classification_threshold":
                CLASSIFICATION_THRESHOLD
        })

        # Train selected model
        final_pipeline = train_final_model(
            X_train,
            y_train,
            best_model_name,
            best_params
        )

        # Log complete classifier parameters
        classifier = (
            final_pipeline.named_steps["classifier"]
        )

        mlflow.log_params({
            f"classifier__{key}": str(value)

            for key, value
            in classifier.get_params().items()
        })

        # Log selected cross-validation performance
        selected_cv_metrics = {

            key: float(value)

            for key, value
            in best_model_summary.items()

            if (
                key.startswith("cv_")
                or key.startswith("train_")
                or key.endswith("_generalization_gap")
            )
            and isinstance(
                value,
                (int, float, np.number)
            )
            and np.isfinite(value)
        }

        mlflow.log_metrics(selected_cv_metrics)

        # Evaluate independent test dataset
        (
            test_metrics,
            business_metrics,
            prediction_results
        ) = evaluate_final_model(
            final_pipeline,
            X_test,
            y_test
        )

        # Generate feature importance artifacts
        generate_feature_importance(
            final_pipeline,
            X_test,
            y_test
        )

        # Serialize and validate fitted pipeline
        (
            reloaded_pipeline,
            serialization_metrics
        ) = serialize_and_validate_model(
            final_pipeline,
            X_test
        )

        # Generate deployment metadata
        metadata, versions = generate_model_metadata(
            final_pipeline,
            best_model_name,
            best_configuration,
            best_params,
            best_model_summary,
            test_metrics,
            business_metrics,
            X_train,
            X_test,
            final_run_id
        )

        # Log technical metrics
        mlflow.log_metrics({
            f"test_{key}": float(value)

            for key, value
            in test_metrics.items()
        })

        # Log business metrics
        mlflow.log_metrics({
            f"business_{key}": float(value)

            for key, value
            in business_metrics.items()
        })

        # Log serialization validation
        mlflow.log_metrics(
            serialization_metrics
        )

        # Log evaluation artifacts
        mlflow.log_artifacts(
            str(FINAL_EVALUATION_DIR),
            artifact_path="final_evaluation"
        )

        # Log feature importance artifacts
        mlflow.log_artifacts(
            str(FEATURE_IMPORTANCE_DIR),
            artifact_path="feature_importance"
        )

        # Log model comparison artifacts
        mlflow.log_artifact(
            str(
                MODEL_COMPARISON_DIR
                / "combined_model_comparison.csv"
            ),
            artifact_path="model_comparison"
        )

        # Log deployment artifacts
        for artifact_path in [
            MODEL_PATH,
            METADATA_PATH,
            VERSION_PATH
        ]:

            mlflow.log_artifact(
                str(artifact_path),
                artifact_path="serialized_model"
            )

        mlflow.set_tag(
            "serialization_validated",
            "true"
        )

    print("\n--- Final MLflow Run ---")

    print("Run ID:", final_run_id)

    print(
        "Selected model:",
        best_model_name
    )

    print(
        "Test F1-score:",
        round(test_metrics["f1"], 6)
    )

    print(
        "Test ROC-AUC:",
        round(test_metrics["roc_auc"], 6)
    )

    print("\nFinal model experiment completed successfully.")

    return (
        final_run_id,
        test_metrics,
        business_metrics,
        serialization_metrics
    )


# ============================================================
# 23. MAIN TRAINING WORKFLOW
# ============================================================

def main():
    """
    Execute the complete automated model training workflow.
    """

    print("\n" + "=" * 70)
    print("VISIT WITH US - AUTOMATED MODEL TRAINING")
    print("=" * 70)

    start_time = datetime.now(timezone.utc)

    print("Workflow started:", start_time.isoformat())

    # --------------------------------------------------------
    # Stage 1: Initialize experiment tracking
    # --------------------------------------------------------

    experiment, client = initialize_experiment()

    existing_run_ids = {
        run.info.run_id

        for run in client.search_runs(
            experiment_ids=[
                experiment.experiment_id
            ],
            max_results=50000
        )
    }

    # --------------------------------------------------------
    # Stage 2: Load and validate datasets
    # --------------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_groups
    ) = load_datasets()

    # --------------------------------------------------------
    # Stage 3: Configure grouped cross-validation
    # --------------------------------------------------------

    cv_splits, fold_summary = build_cv_splits(
        X_train,
        y_train,
        train_groups
    )

    fold_summary.to_csv(
        MODEL_COMPARISON_DIR
        / "cross_validation_fold_summary.csv",
        index=False
    )

    scoring = build_scoring_metrics()

    # --------------------------------------------------------
    # Stage 4: Baseline model training
    # --------------------------------------------------------

    baseline_results = train_baseline_models(
        X_train,
        y_train,
        cv_splits,
        scoring
    )

    # --------------------------------------------------------
    # Stage 5: Hyperparameter optimization
    # --------------------------------------------------------

    (
        tuned_results,
        best_params_by_model
    ) = tune_models(
        X_train,
        y_train,
        cv_splits,
        scoring
    )

    # --------------------------------------------------------
    # Stage 6: Automated model selection
    # --------------------------------------------------------

    (
        best_model_name,
        best_configuration,
        best_params,
        best_model_summary,
        combined_results
    ) = select_best_model(
        baseline_results,
        tuned_results,
        best_params_by_model
    )

    # --------------------------------------------------------
    # Stage 7: Final training, evaluation and serialization
    # --------------------------------------------------------

    (
        final_run_id,
        test_metrics,
        business_metrics,
        serialization_metrics
    ) = run_final_model_evaluation(
        X_train,
        X_test,
        y_train,
        y_test,
        best_model_name,
        best_configuration,
        best_params,
        best_model_summary
    )

    # --------------------------------------------------------
    # Stage 8: Validate experiment tracking
    # --------------------------------------------------------

    all_runs = client.search_runs(
        experiment_ids=[
            experiment.experiment_id
        ],
        max_results=50000
    )

    current_workflow_runs = [

        run for run in all_runs

        if run.info.run_id not in existing_run_ids
    ]

    run_distribution = {
        "baseline_training": 0,
        "hyperparameter_trial": 0,
        "hyperparameter_optimization": 0,
        "final_evaluation": 0
    }

    for run in current_workflow_runs:

        stage = run.data.tags.get("stage")

        if stage in run_distribution:

            run_distribution[stage] += 1

        if run.info.status != "FINISHED":

            raise RuntimeError(
                f"MLflow run {run.info.run_id} "
                f"has status {run.info.status}."
            )

    expected_distribution = {

        "baseline_training":
            len(BASELINE_MODELS),

        "hyperparameter_trial":
            len(BASELINE_MODELS) * N_ITER,

        "hyperparameter_optimization":
            len(BASELINE_MODELS),

        "final_evaluation": 1
    }

    if run_distribution != expected_distribution:

        raise RuntimeError(
            f"Unexpected MLflow run distribution: "
            f"{run_distribution}"
        )

    expected_total_runs = sum(
        expected_distribution.values()
    )

    if len(current_workflow_runs) != expected_total_runs:

        raise RuntimeError(
            "Unexpected total MLflow run count."
        )

    # --------------------------------------------------------
    # Stage 9: Validate deployment artifacts
    # --------------------------------------------------------

    required_artifacts = [
        MODEL_PATH,
        METADATA_PATH,
        VERSION_PATH
    ]

    for artifact_path in required_artifacts:

        if (
            not artifact_path.exists()
            or artifact_path.stat().st_size == 0
        ):

            raise RuntimeError(
                f"Invalid deployment artifact: "
                f"{artifact_path}"
            )

    # --------------------------------------------------------
    # Stage 10: Generate workflow execution summary
    # --------------------------------------------------------

    end_time = datetime.now(timezone.utc)

    execution_seconds = (
        end_time - start_time
    ).total_seconds()

    workflow_summary = {

        "status": "SUCCESS",

        "start_time_utc":
            start_time.isoformat(),

        "end_time_utc":
            end_time.isoformat(),

        "execution_time_seconds":
            execution_seconds,

        "training_records": len(X_train),

        "testing_records": len(X_test),

        "candidate_models": len(BASELINE_MODELS),

        "compared_configurations":
            len(combined_results),

        "selected_model": best_model_name,

        "selected_configuration":
            best_configuration,

        "selected_hyperparameters":
            best_params,

        "best_cv_f1":
            best_model_summary["cv_f1_mean"],

        "test_metrics":
            test_metrics,

        "business_metrics":
            business_metrics,

        "serialization_metrics":
            serialization_metrics,

        "mlflow_experiment_id":
            experiment.experiment_id,

        "final_mlflow_run_id":
            final_run_id,

        "mlflow_run_distribution":
            run_distribution,

        "total_workflow_runs":
            len(current_workflow_runs),

        "deployment_artifacts": [

            str(path.relative_to(PROJECT_ROOT))

            for path in required_artifacts
        ]
    }

    summary_path = (
        EXPERIMENT_DIR
        / "training_workflow_summary.json"
    )

    save_json_artifact(
        workflow_summary,
        summary_path
    )

    # Attach workflow summary to final MLflow run
    client.log_artifact(
        final_run_id,
        str(summary_path),
        artifact_path="workflow_summary"
    )

    print("\n" + "=" * 70)
    print("AUTOMATED TRAINING WORKFLOW SUMMARY")
    print("=" * 70)

    print("Workflow status: SUCCESS")
    print("Selected model:", best_model_name)
    print("Configuration:", best_configuration)

    print(
        "Best CV F1-score:",
        round(
            best_model_summary["cv_f1_mean"],
            6
        )
    )

    print(
        "Test accuracy:",
        round(test_metrics["accuracy"], 6)
    )

    print(
        "Test F1-score:",
        round(test_metrics["f1"], 6)
    )

    print(
        "Test ROC-AUC:",
        round(test_metrics["roc_auc"], 6)
    )

    print("\n--- MLflow Run Distribution ---")

    for stage, count in run_distribution.items():
        print(f"{stage}: {count}")

    print(
        "Total workflow runs:",
        len(current_workflow_runs)
    )

    print("\n--- Deployment Artifacts ---")

    for artifact_path in required_artifacts:
        print(f"- {artifact_path}")

    print(
        "\nExecution time:",
        round(execution_seconds / 60, 2),
        "minutes"
    )

    print("Workflow summary:", summary_path)

    print("\nAutomated model training completed successfully.")

    return workflow_summary


# ============================================================
# 24. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
