"""
Visit with Us - Customer Purchase Propensity Predictor

Responsibilities:
- Load and validate the serialized machine learning pipeline.
- Accept and validate customer information.
- Generate purchase propensity predictions.
- Display predicted purchase probabilities.
- Provide customer targeting recommendations.
- Display model performance and deployment information.
"""


# ============================================================
# 1. IMPORTS
# ============================================================

import json
import platform

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import sklearn
import streamlit as st

from sklearn.utils.validation import check_is_fitted


# ============================================================
# 2. APPLICATION CONFIGURATION
# ============================================================

APP_TITLE = "Visit with Us"

APP_SUBTITLE = (
    "Customer Purchase Propensity Predictor"
)

APP_ICON = "✈️"

APP_LAYOUT = "wide"

DEFAULT_CLASSIFICATION_THRESHOLD = 0.5


# ============================================================
# 3. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "best_model.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"

VERSION_PATH = MODEL_DIR / "model_versions.json"


# ============================================================
# 4. MODEL INPUT FEATURE SCHEMA
# ============================================================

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

BINARY_FEATURES = [
    "Passport",
    "OwnCar"
]

NUMERICAL_FEATURES = [
    "Age",
    "CityTier",
    "NumberOfPersonVisiting",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "NumberOfChildrenVisiting",
    "MonthlyIncome"
]


# ============================================================
# 5. CATEGORICAL INPUT OPTIONS
# ============================================================

CATEGORICAL_OPTIONS = {

    "Occupation": [
        "Freelancer",
        "Large Business",
        "Salaried",
        "Small Business"
    ],

    "Gender": [
        "Female",
        "Male"
    ],

    "MaritalStatus": [
        "Divorced",
        "Married",
        "Single"
    ],

    "Designation": [
        "AVP",
        "Executive",
        "Manager",
        "Senior Manager",
        "VP"
    ]
}


# ============================================================
# 6. NUMERICAL INPUT CONSTRAINTS
# ============================================================

NUMERICAL_CONSTRAINTS = {

    "Age": {
        "minimum": 18,
        "maximum": 61,
        "step": 1
    },

    "CityTier": {
        "minimum": 1,
        "maximum": 3,
        "options": [1, 2, 3]
    },

    "NumberOfPersonVisiting": {
        "minimum": 1,
        "maximum": 5,
        "step": 1
    },

    "PreferredPropertyStar": {
        "minimum": 3,
        "maximum": 5,
        "options": [3, 4, 5]
    },

    "NumberOfTrips": {
        "minimum": 1,
        "maximum": 22,
        "step": 1
    },

    "NumberOfChildrenVisiting": {
        "minimum": 0,
        "maximum": 3,
        "step": 1
    },

    "MonthlyIncome": {
        "minimum": 1000.0,
        "maximum": 98678.0,
        "step": 0.5
    }
}


# ============================================================
# 7. BINARY INPUT OPTIONS
# ============================================================

BINARY_OPTIONS = {
    "No": 0,
    "Yes": 1
}


# ============================================================
# 8. REPRESENTATIVE DEFAULT CUSTOMER PROFILE
# ============================================================

DEFAULT_CUSTOMER_PROFILE = {

    "Age": 36,

    "CityTier": 1,

    "Occupation": "Salaried",

    "Gender": "Male",

    "NumberOfPersonVisiting": 3,

    "PreferredPropertyStar": 3,

    "MaritalStatus": "Married",

    "NumberOfTrips": 3,

    "Passport": 0,

    "OwnCar": 1,

    "NumberOfChildrenVisiting": 1,

    "Designation": "Executive",

    "MonthlyIncome": 22394.5
}


# ============================================================
# 9. HUMAN-READABLE FEATURE LABELS
# ============================================================

FEATURE_LABELS = {

    "Age": "Age",

    "CityTier": "City Tier",

    "Occupation": "Occupation",

    "Gender": "Gender",

    "NumberOfPersonVisiting": "Number of Persons Visiting",

    "PreferredPropertyStar": "Preferred Property Rating",

    "MaritalStatus": "Marital Status",

    "NumberOfTrips": "Number of Trips",

    "Passport": "Has Passport",

    "OwnCar": "Owns a Car",

    "NumberOfChildrenVisiting": "Number of Children Visiting",

    "Designation": "Designation",

    "MonthlyIncome": "Monthly Income"
}


# ============================================================
# 10. APPLICATION DISCLAIMER
# ============================================================

MODEL_DISCLAIMER = (
    "Predictions are based on historical tourism purchase "
    "patterns and represent model-estimated purchase "
    "propensity, not guaranteed future conversions. "
    "The model has not been prospectively validated for "
    "the new Wellness Tourism Package."
)

INPUT_RANGE_DISCLAIMER = (
    "Input options and numerical ranges are based on "
    "the training dataset. Customers outside these ranges "
    "require additional assessment."
)


# ============================================================
# 11. METADATA NORMALIZATION
# ============================================================

def normalize_metadata(metadata):
    """
    Normalize metadata generated by the notebook and
    automated model training workflow.
    """

    normalized = {

        "model_name": metadata.get("model_name"),

        "configuration": metadata.get("configuration"),

        "classifier_type": metadata.get(
            "classifier_type",
            metadata.get("classifier")
        ),

        "target_column": metadata.get(
            "target_column",
            metadata.get("target_variable")
        ),

        "feature_columns": metadata.get(
            "feature_columns",
            metadata.get("input_features")
        ),

        "number_of_input_features": metadata.get(
            "number_of_input_features",
            metadata.get("original_features")
        ),

        "number_of_transformed_features": metadata.get(
            "number_of_transformed_features",
            metadata.get("transformed_features")
        ),

        "target_classes": metadata.get("target_classes"),

        "classification_threshold": metadata.get(
            "classification_threshold",
            DEFAULT_CLASSIFICATION_THRESHOLD
        ),

        "training_records": metadata.get("training_records"),

        "testing_records": metadata.get("testing_records"),

        "selection_metric": metadata.get("selection_metric"),

        "best_cv_f1": metadata.get(
            "best_cv_f1",
            metadata.get("validation_f1")
        ),

        "best_cv_roc_auc": metadata.get(
            "best_cv_roc_auc",
            metadata.get("validation_roc_auc")
        ),

        "hyperparameters": metadata.get(
            "classifier_parameters",
            metadata.get("hyperparameters", {})
        ),

        "test_metrics": metadata.get("test_metrics", {}),

        "business_metrics": metadata.get(
            "business_metrics", {}
        ),

        "categorical_values": metadata.get(
            "categorical_values", {}
        ),

        "mlflow_run_id": metadata.get("mlflow_run_id"),

        "training_timestamp": metadata.get(
            "training_timestamp_utc",
            metadata.get("evaluation_timestamp")
        ),

        "random_state": metadata.get("random_state")
    }

    required_fields = [

        "model_name",
        "configuration",
        "classifier_type",
        "target_column",
        "feature_columns",
        "number_of_input_features",
        "number_of_transformed_features",
        "target_classes",
        "classification_threshold",
        "training_records",
        "testing_records",
        "best_cv_f1",
        "best_cv_roc_auc"
    ]

    missing_fields = [

        field

        for field in required_fields

        if normalized[field] is None
    ]

    if missing_fields:

        raise ValueError(
            "Missing required metadata fields: "
            f"{missing_fields}"
        )

    required_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision"
    ]

    for metric in required_metrics:

        if metric not in normalized["test_metrics"]:

            raise ValueError(
                f"Missing evaluation metric: {metric}"
            )

        value = float(
            normalized["test_metrics"][metric]
        )

        if not np.isfinite(value) or not 0 <= value <= 1:

            raise ValueError(
                f"Invalid evaluation metric: {metric}"
            )

    return normalized


# ============================================================
# 12. DEPENDENCY COMPATIBILITY
# ============================================================

def get_runtime_versions():
    """
    Retrieve dependency versions from the
    current application environment.
    """

    import scipy

    return {

        "python": platform.python_version(),

        "scikit-learn": sklearn.__version__,

        "pandas": pd.__version__,

        "numpy": np.__version__,

        "scipy": scipy.__version__,

        "joblib": joblib.__version__,

        "streamlit": st.__version__
    }


def validate_dependency_versions(saved_versions):
    """
    Validate compatibility between the model training
    environment and application runtime environment.
    """

    runtime_versions = get_runtime_versions()

    compatibility_warnings = []

    required_dependencies = [

        "python",
        "scikit-learn",
        "pandas",
        "numpy",
        "scipy",
        "joblib"
    ]

    for dependency in required_dependencies:

        if dependency not in saved_versions:

            raise ValueError(
                "Missing recorded dependency version: "
                f"{dependency}"
            )

        saved_version = str(
            saved_versions[dependency]
        )

        runtime_version = str(
            runtime_versions[dependency]
        )

        if saved_version == runtime_version:

            continue

        if dependency == "scikit-learn":

            raise RuntimeError(
                "Incompatible scikit-learn version. "
                f"Model trained with {saved_version}, "
                f"but runtime uses {runtime_version}."
            )

        if dependency == "python":

            saved_major_minor = (
                saved_version.split(".")[:2]
            )

            runtime_major_minor = (
                runtime_version.split(".")[:2]
            )

            if saved_major_minor == runtime_major_minor:

                continue

        compatibility_warnings.append(

            f"{dependency}: model trained with "
            f"{saved_version}, runtime uses "
            f"{runtime_version}."
        )

    return runtime_versions, compatibility_warnings


# ============================================================
# 14. DEPLOYMENT ARTIFACT LOADING
# ============================================================

def load_json_file(file_path):
    """
    Load and validate a JSON deployment artifact.
    """

    file_path = Path(file_path)

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Missing deployment artifact: {file_path.name}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    if not isinstance(data, dict):

        raise ValueError(
            f"Invalid JSON artifact: {file_path.name}"
        )

    return data


def load_model_artifacts(
    model_path,
    metadata_path,
    version_path
):
    """
    Load and validate all deployment artifacts.

    Only trusted model artifacts generated by the
    project training workflow should be loaded.
    """

    model_path = Path(model_path)

    metadata_path = Path(metadata_path)

    version_path = Path(version_path)

    for artifact_path in [

        model_path,
        metadata_path,
        version_path
    ]:

        if not artifact_path.is_file():

            raise FileNotFoundError(
                "Missing deployment artifact: "
                f"{artifact_path.name}"
            )

        if artifact_path.stat().st_size == 0:

            raise ValueError(
                "Empty deployment artifact: "
                f"{artifact_path.name}"
            )

    # Load metadata and dependency information
    raw_metadata = load_json_file(metadata_path)

    saved_versions = load_json_file(version_path)

    # Normalize metadata
    metadata = normalize_metadata(raw_metadata)

    # Validate versions before model deserialization
    runtime_versions, compatibility_warnings = (
        validate_dependency_versions(saved_versions)
    )

    # Load trusted serialized pipeline
    model = joblib.load(model_path)

    # Validate fitted model
    validate_model_compatibility(
        model,
        metadata
    )

    return {

        "model": model,

        "metadata": metadata,

        "saved_versions": saved_versions,

        "runtime_versions": runtime_versions,

        "compatibility_warnings": compatibility_warnings,

        "model_size_mb": (
            model_path.stat().st_size / (1024 ** 2)
        )
    }


# ============================================================
# 15. STREAMLIT RESOURCE CACHING
# ============================================================

def get_artifact_signature(artifact_path):
    """
    Generate a file signature used for cache invalidation.
    """

    artifact_path = Path(artifact_path)

    if not artifact_path.is_file():

        raise FileNotFoundError(
            f"Missing artifact: {artifact_path.name}"
        )

    file_stats = artifact_path.stat()

    return (

        str(artifact_path.resolve()),

        file_stats.st_size,

        file_stats.st_mtime_ns
    )


@st.cache_resource(
    show_spinner="Loading prediction model..."
)
def load_cached_model_artifacts(
    model_signature,
    metadata_signature,
    version_signature
):
    """
    Cache the fitted model and validated metadata.

    File signatures allow updated deployment artifacts
    to invalidate the existing resource cache.
    """

    return load_model_artifacts(

        model_path=model_signature[0],

        metadata_path=metadata_signature[0],

        version_path=version_signature[0]
    )


def get_application_resources():
    """
    Retrieve validated and cached application resources.
    """

    return load_cached_model_artifacts(

        get_artifact_signature(MODEL_PATH),

        get_artifact_signature(METADATA_PATH),

        get_artifact_signature(VERSION_PATH)
    )


# ============================================================
# 13. MODEL COMPATIBILITY VALIDATION
# ============================================================

def validate_model_compatibility(model, metadata):
    """
    Validate the fitted model against the application's
    expected input schema and normalized metadata.
    """

    # Validate fitted pipeline
    check_is_fitted(model)

    required_pipeline_steps = {
        "preprocessor",
        "classifier"
    }

    if not hasattr(model, "named_steps"):

        raise ValueError(
            "The loaded model is not a compatible pipeline."
        )

    if not required_pipeline_steps.issubset(
        model.named_steps
    ):

        raise ValueError(
            "Required pipeline components are missing."
        )

    preprocessor = model.named_steps["preprocessor"]

    classifier = model.named_steps["classifier"]

    check_is_fitted(preprocessor)

    check_is_fitted(classifier)

    # Validate feature names and order
    model_features = list(model.feature_names_in_)

    if model_features != FEATURE_COLUMNS:

        raise ValueError(
            "Model input feature schema does not match "
            "the application configuration."
        )

    if metadata["feature_columns"] != FEATURE_COLUMNS:

        raise ValueError(
            "Metadata input feature schema does not match "
            "the application configuration."
        )

    # Validate feature counts
    if metadata["number_of_input_features"] != len(
        FEATURE_COLUMNS
    ):

        raise ValueError(
            "Incorrect input feature count in metadata."
        )

    transformed_features = list(
        preprocessor.get_feature_names_out()
    )

    if len(transformed_features) != metadata[
        "number_of_transformed_features"
    ]:

        raise ValueError(
            "Transformed feature count mismatch."
        )

    # Validate classifier type
    actual_classifier_type = type(classifier).__name__

    if actual_classifier_type != metadata["classifier_type"]:

        raise ValueError(
            "Classifier type does not match metadata."
        )

    # Validate target classes
    model_classes = model.classes_.tolist()

    if model_classes != [0, 1]:

        raise ValueError(
            f"Unexpected model classes: {model_classes}"
        )

    if metadata["target_classes"] != model_classes:

        raise ValueError(
            "Model and metadata target classes differ."
        )

    if metadata["target_column"] != "ProdTaken":

        raise ValueError(
            "Unexpected target variable."
        )

    # Validate prediction threshold
    threshold = float(
        metadata["classification_threshold"]
    )

    if not np.isclose(
        threshold,
        DEFAULT_CLASSIFICATION_THRESHOLD,
        rtol=0,
        atol=1e-12
    ):

        raise ValueError(
            "Unsupported classification threshold."
        )

    # Validate prediction capabilities
    if not callable(getattr(model, "predict", None)):

        raise ValueError(
            "Model does not support classification."
        )

    if not callable(getattr(model, "predict_proba", None)):

        raise ValueError(
            "Model does not support probability estimation."
        )

    # Validate fitted categorical encoder
    categorical_encoder = (
        preprocessor.named_transformers_["categorical"]
    )

    check_is_fitted(categorical_encoder)

    if len(categorical_encoder.categories_) != len(
        CATEGORICAL_FEATURES
    ):

        raise ValueError(
            "Categorical feature count mismatch."
        )

    for feature, categories in zip(

        CATEGORICAL_FEATURES,

        categorical_encoder.categories_
    ):

        fitted_categories = set(
            categories.tolist()
        )

        configured_categories = set(
            CATEGORICAL_OPTIONS[feature]
        )

        if fitted_categories != configured_categories:

            raise ValueError(
                f"Categorical options mismatch for {feature}."
            )

        # Validate automated metadata categories, if present
        if metadata["categorical_values"]:

            recorded_categories = set(

                metadata["categorical_values"].get(
                    feature, []
                )
            )

            if recorded_categories != fitted_categories:

                raise ValueError(
                    "Metadata categorical options mismatch "
                    f"for {feature}."
                )

    return True


# ============================================================
# 16. CUSTOMER INPUT VALIDATION
# ============================================================

def validate_customer_input(customer_input):
    """
    Validate customer information against the
    application input schema and training constraints.

    Returns a normalized customer dictionary containing
    validated values in the original feature order.
    """

    if not isinstance(customer_input, dict):

        raise TypeError(
            "Customer input must be a dictionary."
        )

    # --------------------------------------------------------
    # Validate required and unexpected features
    # --------------------------------------------------------

    missing_features = [

        feature

        for feature in FEATURE_COLUMNS

        if feature not in customer_input
    ]

    unexpected_features = [

        feature

        for feature in customer_input

        if feature not in FEATURE_COLUMNS
    ]

    if missing_features:

        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    if unexpected_features:

        raise ValueError(
            f"Unexpected features: {unexpected_features}"
        )

    validated_input = {}

    # --------------------------------------------------------
    # Validate individual feature values
    # --------------------------------------------------------

    for feature in FEATURE_COLUMNS:

        value = customer_input[feature]

        feature_label = FEATURE_LABELS[feature]

        # Reject missing values
        if value is None:

            raise ValueError(
                f"{feature_label} cannot be missing."
            )

        # ----------------------------------------------------
        # Categorical feature validation
        # ----------------------------------------------------

        if feature in CATEGORICAL_FEATURES:

            if not isinstance(value, str):

                raise TypeError(
                    f"{feature_label} must be a string."
                )

            value = value.strip()

            if value not in CATEGORICAL_OPTIONS[feature]:

                raise ValueError(
                    f"Invalid value for {feature_label}. "
                    f"Allowed values: "
                    f"{CATEGORICAL_OPTIONS[feature]}"
                )

            validated_input[feature] = value

        # ----------------------------------------------------
        # Binary feature validation
        # ----------------------------------------------------

        elif feature in BINARY_FEATURES:

            if isinstance(value, (bool, np.bool_)):

                raise TypeError(
                    f"{feature_label} must be encoded as 0 or 1."
                )

            if not isinstance(
                value,
                (int, float, np.integer, np.floating)
            ):

                raise TypeError(
                    f"{feature_label} must be numerical."
                )

            if value not in (0, 1):

                raise ValueError(
                    f"{feature_label} must be 0 or 1."
                )

            validated_input[feature] = int(value)

        # ----------------------------------------------------
        # Numerical feature validation
        # ----------------------------------------------------

        elif feature in NUMERICAL_FEATURES:

            if isinstance(value, (bool, np.bool_)):

                raise TypeError(
                    f"{feature_label} must be numerical."
                )

            if not isinstance(
                value,
                (int, float, np.integer, np.floating)
            ):

                raise TypeError(
                    f"{feature_label} must be numerical."
                )

            value = float(value)

            if not np.isfinite(value):

                raise ValueError(
                    f"{feature_label} must be finite."
                )

            constraints = NUMERICAL_CONSTRAINTS[feature]

            minimum = constraints["minimum"]

            maximum = constraints["maximum"]

            if not minimum <= value <= maximum:

                raise ValueError(
                    f"{feature_label} must be between "
                    f"{minimum} and {maximum}."
                )

            if "options" in constraints:

                if value not in constraints["options"]:

                    raise ValueError(
                        f"Invalid value for {feature_label}. "
                        f"Allowed values: "
                        f"{constraints['options']}"
                    )

            # All numerical features except income
            # represent whole-number values.
            if feature != "MonthlyIncome":

                if not value.is_integer():

                    raise ValueError(
                        f"{feature_label} must be a whole number."
                    )

                value = int(value)

            validated_input[feature] = value

    # --------------------------------------------------------
    # Logical consistency validation
    # --------------------------------------------------------

    if (
        validated_input["NumberOfChildrenVisiting"]
        >
        validated_input["NumberOfPersonVisiting"]
    ):

        raise ValueError(
            "Number of children visiting cannot exceed "
            "the total number of persons visiting."
        )

    return validated_input


# ============================================================
# 17. CUSTOMER DATAFRAME CONSTRUCTION
# ============================================================

def build_customer_dataframe(customer_input):
    """
    Convert validated customer information into a
    single-row DataFrame compatible with the model.
    """

    validated_input = validate_customer_input(
        customer_input
    )

    customer_df = pd.DataFrame(

        [validated_input],

        columns=FEATURE_COLUMNS
    )

    # Ensure categorical data types
    for feature in CATEGORICAL_FEATURES:

        customer_df[feature] = (
            customer_df[feature].astype(object)
        )

    # Ensure numerical data types
    for feature in NUMERICAL_FEATURES:

        if feature == "MonthlyIncome":

            customer_df[feature] = (
                customer_df[feature].astype("float64")
            )

        else:

            customer_df[feature] = (
                customer_df[feature].astype("int64")
            )

    # Ensure binary data types
    for feature in BINARY_FEATURES:

        customer_df[feature] = (
            customer_df[feature].astype("int64")
        )

    if customer_df.shape != (
        1,
        len(FEATURE_COLUMNS)
    ):

        raise ValueError(
            "Invalid customer DataFrame dimensions."
        )

    if list(customer_df.columns) != FEATURE_COLUMNS:

        raise ValueError(
            "Customer DataFrame feature order mismatch."
        )

    if customer_df.isna().any().any():

        raise ValueError(
            "Customer DataFrame contains missing values."
        )

    return customer_df


# ============================================================
# 18. PREDICTION AND PROBABILITY GENERATION
# ============================================================

def predict_customer_purchase(
    customer_input,
    model,
    metadata
):
    """
    Generate a purchase propensity prediction for
    an individual customer using the fitted pipeline.
    """

    customer_df = build_customer_dataframe(
        customer_input
    )

    # --------------------------------------------------------
    # Generate prediction
    # --------------------------------------------------------

    predictions = model.predict(
        customer_df
    )

    probabilities = model.predict_proba(
        customer_df
    )

    # --------------------------------------------------------
    # Validate prediction dimensions
    # --------------------------------------------------------

    if predictions.shape != (1,):

        raise ValueError(
            "Unexpected prediction dimensions."
        )

    if probabilities.shape != (1, 2):

        raise ValueError(
            "Unexpected probability dimensions."
        )

    # --------------------------------------------------------
    # Validate predicted class
    # --------------------------------------------------------

    predicted_class = int(
        predictions[0]
    )

    if predicted_class not in (0, 1):

        raise ValueError(
            "Unexpected predicted class."
        )

    # --------------------------------------------------------
    # Identify class probability indices
    # --------------------------------------------------------

    model_classes = list(
        model.classes_
    )

    positive_class_index = model_classes.index(1)

    negative_class_index = model_classes.index(0)

    purchase_probability = float(

        probabilities[0, positive_class_index]
    )

    non_purchase_probability = float(

        probabilities[0, negative_class_index]
    )

    # --------------------------------------------------------
    # Validate probability values
    # --------------------------------------------------------

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Prediction contains non-finite probabilities."
        )

    if not np.all(

        (probabilities >= 0)
        &
        (probabilities <= 1)
    ):

        raise ValueError(
            "Prediction probabilities are outside "
            "the valid range."
        )

    if not np.isclose(

        purchase_probability
        +
        non_purchase_probability,

        1.0,

        rtol=0,

        atol=1e-8
    ):

        raise ValueError(
            "Prediction probabilities do not sum to one."
        )

    # --------------------------------------------------------
    # Generate classification label
    # --------------------------------------------------------

    classification_label = (

        "Likely Purchaser"

        if predicted_class == 1

        else "Likely Non-Purchaser"
    )

    # --------------------------------------------------------
    # Construct prediction result
    # --------------------------------------------------------

    prediction_result = {

        "predicted_class": predicted_class,

        "classification_label": classification_label,

        "purchase_probability": purchase_probability,

        "non_purchase_probability": (
            non_purchase_probability
        ),

        "purchase_probability_percentage": (
            purchase_probability * 100
        ),

        "non_purchase_probability_percentage": (
            non_purchase_probability * 100
        ),

        "classification_threshold": float(
            metadata["classification_threshold"]
        ),

        "model_name": metadata["model_name"],

        "configuration": metadata["configuration"],

        "prediction_rule": "pipeline.predict",

        "mlflow_run_id": metadata.get(
            "mlflow_run_id"
        )
    }

    return prediction_result


# ============================================================
# 19. BUSINESS RECOMMENDATION GENERATION
# ============================================================

def generate_business_recommendation(
    prediction_result
):
    """
    Translate model predictions into customer
    targeting recommendations.
    """

    predicted_class = prediction_result[
        "predicted_class"
    ]

    if predicted_class == 1:

        recommendation = {

            "priority": "High Priority",

            "status": "positive",

            "recommended_action": (
                "Prioritize this customer for personalized "
                "Wellness Tourism Package outreach."
            ),

            "suggested_actions": [

                "Share relevant package benefits and details.",

                "Personalize communication based on "
                "customer preferences.",

                "Consider direct outreach through "
                "appropriate marketing channels.",

                "Confirm customer interest before "
                "allocating additional sales resources."
            ],

            "business_rationale": (
                "The model classified this customer as a "
                "likely purchaser based on historical "
                "customer purchase patterns."
            )
        }

    elif predicted_class == 0:

        recommendation = {

            "priority": "Lower Priority",

            "status": "neutral",

            "recommended_action": (
                "Consider lower-cost marketing engagement "
                "before allocating intensive sales resources."
            ),

            "suggested_actions": [

                "Consider general promotional campaigns.",

                "Use lower-cost communication channels.",

                "Reassess customer interest when "
                "additional information becomes available.",

                "Avoid permanently excluding the customer "
                "based solely on the model prediction."
            ],

            "business_rationale": (
                "The model classified this customer as a "
                "likely non-purchaser. However, the customer "
                "may still demonstrate purchase interest."
            )
        }

    else:

        raise ValueError(
            "Unsupported predicted customer class."
        )

    recommendation["disclaimer"] = MODEL_DISCLAIMER

    return recommendation


# ============================================================
# 20. END-TO-END CUSTOMER INFERENCE
# ============================================================

def run_customer_inference(
    customer_input,
    resources
):
    """
    Execute the complete customer inference workflow.
    """

    prediction_result = predict_customer_purchase(

        customer_input=customer_input,

        model=resources["model"],

        metadata=resources["metadata"]
    )

    recommendation = generate_business_recommendation(
        prediction_result
    )

    return {

        "prediction": prediction_result,

        "recommendation": recommendation
    }


# ============================================================
# 21. STREAMLIT PAGE CONFIGURATION
# ============================================================

def configure_page():
    """
    Configure the Streamlit application page.
    """

    st.set_page_config(

        page_title=f"{APP_TITLE} | Purchase Propensity",

        page_icon=APP_ICON,

        layout=APP_LAYOUT,

        initial_sidebar_state="collapsed"
    )


# ============================================================
# 22. APPLICATION VISUAL STYLING
# ============================================================

def apply_application_styles():
    """
    Apply consistent application styling.
    """

    st.markdown(

        """
        <style>

        .block-container {
            max-width: 1200px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .app-header {
            background: linear-gradient(
                120deg,
                #123B52,
                #087F8C
            );
            color: white;
            padding: 32px;
            border-radius: 16px;
            margin-bottom: 24px;
        }

        .app-header h1 {
            color: white;
            font-size: 2.4rem;
            margin: 0;
            padding: 0;
        }

        .app-header h3 {
            color: #E0F2FE;
            font-size: 1.15rem;
            font-weight: 500;
            margin-top: 10px;
        }

        .app-header p {
            color: #E2E8F0;
            font-size: 0.95rem;
            margin-bottom: 0;
        }

        .section-heading {
            font-size: 1.15rem;
            font-weight: 600;
            margin-top: 12px;
            margin-bottom: 12px;
        }

        div[data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 12px;
            padding: 16px;
        }

        div[data-testid="stForm"] {
            border-radius: 12px;
            padding: 20px;
        }

        div[data-testid="stFormSubmitButton"] button {
            border-radius: 8px;
            font-weight: 600;
            min-height: 44px;
        }

        @media (max-width: 768px) {

            .app-header {
                padding: 20px;
            }

            .app-header h1 {
                font-size: 1.8rem;
            }

        }

        </style>
        """,

        unsafe_allow_html=True
    )


# ============================================================
# 23. APPLICATION HEADER
# ============================================================

def render_application_header():
    """
    Render the application title and business context.
    """

    st.markdown(

        f"""
        <div class="app-header">

            <h1>{APP_ICON} {APP_TITLE}</h1>

            <h3>{APP_SUBTITLE}</h3>

            <p>
                Wellness Tourism Package |
                Intelligent Customer Targeting |
                Machine Learning Powered
            </p>

        </div>
        """,

        unsafe_allow_html=True
    )

    st.caption(
        "Estimate customer purchase propensity and "
        "support efficient, data-driven marketing outreach."
    )


# ============================================================
# 24. CUSTOMER INPUT FIELD HELP TEXT
# ============================================================

FEATURE_HELP_TEXT = {

    "Age": (
        "Customer age in years."
    ),

    "CityTier": (
        "City tier classification recorded for the customer."
    ),

    "Occupation": (
        "Customer's current occupation category."
    ),

    "Gender": (
        "Gender category as represented in the training data."
    ),

    "NumberOfPersonVisiting": (
        "Total number of persons expected to travel."
    ),

    "PreferredPropertyStar": (
        "Preferred accommodation star rating."
    ),

    "MaritalStatus": (
        "Customer's marital status category."
    ),

    "NumberOfTrips": (
        "Number of trips recorded for the customer."
    ),

    "Passport": (
        "Whether the customer holds a passport."
    ),

    "OwnCar": (
        "Whether the customer owns a car."
    ),

    "NumberOfChildrenVisiting": (
        "Number of children included in the travel group."
    ),

    "Designation": (
        "Customer's professional designation."
    ),

    "MonthlyIncome": (
        "Customer's monthly income in the same units "
        "as the historical training dataset."
    )
}


# ============================================================
# 25. REUSABLE CUSTOMER INPUT WIDGET
# ============================================================

def render_customer_input_widget(feature):
    """
    Render an appropriate Streamlit input widget
    for the specified customer feature.
    """

    if feature not in FEATURE_COLUMNS:

        raise ValueError(
            f"Unsupported customer feature: {feature}"
        )

    label = FEATURE_LABELS[feature]

    default_value = DEFAULT_CUSTOMER_PROFILE[feature]

    help_text = FEATURE_HELP_TEXT.get(feature)

    widget_key = f"customer_input_{feature}"

    # --------------------------------------------------------
    # Categorical features
    # --------------------------------------------------------

    if feature in CATEGORICAL_FEATURES:

        options = CATEGORICAL_OPTIONS[feature]

        return st.selectbox(

            label=label,

            options=options,

            index=options.index(default_value),

            help=help_text,

            key=widget_key
        )

    # --------------------------------------------------------
    # Binary features
    # --------------------------------------------------------

    if feature in BINARY_FEATURES:

        options = list(BINARY_OPTIONS.keys())

        default_label = next(

            option_label

            for option_label, option_value
            in BINARY_OPTIONS.items()

            if option_value == default_value
        )

        selected_option = st.selectbox(

            label=label,

            options=options,

            index=options.index(default_label),

            help=help_text,

            key=widget_key
        )

        return BINARY_OPTIONS[selected_option]

    # --------------------------------------------------------
    # Numerical features
    # --------------------------------------------------------

    if feature in NUMERICAL_FEATURES:

        constraints = NUMERICAL_CONSTRAINTS[feature]

        # Discrete numerical options

        if "options" in constraints:

            options = constraints["options"]

            return st.selectbox(

                label=label,

                options=options,

                index=options.index(default_value),

                help=help_text,

                key=widget_key
            )

        # Continuous numerical input

        if feature == "MonthlyIncome":

            return st.number_input(

                label=label,

                min_value=float(
                    constraints["minimum"]
                ),

                max_value=float(
                    constraints["maximum"]
                ),

                value=float(default_value),

                step=float(constraints["step"]),

                format="%.2f",

                help=help_text,

                key=widget_key
            )

        # Integer numerical input

        return st.number_input(

            label=label,

            min_value=int(
                constraints["minimum"]
            ),

            max_value=int(
                constraints["maximum"]
            ),

            value=int(default_value),

            step=int(constraints["step"]),

            help=help_text,

            key=widget_key
        )

    raise ValueError(
        f"No widget configuration available for {feature}"
    )


# ============================================================
# 26. CUSTOMER FORM FEATURE GROUPS
# ============================================================

CUSTOMER_FORM_GROUPS = {

    "Personal and Professional Details": [

        "Age",

        "Gender",

        "MaritalStatus",

        "Occupation",

        "Designation",

        "MonthlyIncome"
    ],

    "Travel Preferences": [

        "NumberOfTrips",

        "PreferredPropertyStar",

        "NumberOfPersonVisiting",

        "NumberOfChildrenVisiting"
    ],

    "Additional Customer Information": [

        "CityTier",

        "Passport",

        "OwnCar"
    ]
}


# ============================================================
# 27. CUSTOMER FORM SECTION RENDERING
# ============================================================

def render_customer_form_section(
    section_title,
    features
):
    """
    Render a logical group of customer input fields.
    """

    st.markdown(f"#### {section_title}")

    section_values = {}

    columns = st.columns(2)

    for index, feature in enumerate(features):

        with columns[index % 2]:

            section_values[feature] = (
                render_customer_input_widget(feature)
            )

    return section_values


# ============================================================
# 28. CUSTOMER INFORMATION FORM
# ============================================================

def render_customer_form():
    """
    Render the complete customer information form.

    Returns the ordered customer input dictionary
    and the form submission status.
    """

    st.subheader("Customer Information")

    st.write(
        "Enter the customer details below to estimate "
        "purchase propensity and determine outreach priority."
    )

    st.caption(INPUT_RANGE_DISCLAIMER)

    customer_input = {}

    with st.form(
        key="customer_prediction_form",
        clear_on_submit=False
    ):

        for index, (
            section_title,
            features
        ) in enumerate(CUSTOMER_FORM_GROUPS.items()):

            if index > 0:

                st.divider()

            section_values = (
                render_customer_form_section(

                    section_title=section_title,

                    features=features
                )
            )

            customer_input.update(section_values)

        st.divider()

        st.caption(
            "Ensure the number of children visiting does "
            "not exceed the total number of persons visiting."
        )

        submitted = st.form_submit_button(

            label="Predict Purchase Propensity",

            type="primary",

            width="stretch"
        )

    ordered_customer_input = {

        feature: customer_input[feature]

        for feature in FEATURE_COLUMNS
    }

    return ordered_customer_input, submitted


# ============================================================
# 29. PREDICTION SUMMARY METRICS
# ============================================================

def render_prediction_metrics(prediction_result):
    """
    Display the customer prediction summary metrics.
    """

    st.subheader("Customer Prediction Results")

    st.caption(
        "Model-estimated purchase propensity based "
        "on the submitted customer information."
    )

    purchase_column, non_purchase_column, class_column = (
        st.columns(3)
    )

    with purchase_column:

        st.metric(

            label="Purchase Propensity",

            value=(
                f"{prediction_result['purchase_probability_percentage']:.2f}%"
            ),

            help=(
                "Estimated positive-class probability "
                "generated by the trained model."
            )
        )

    with non_purchase_column:

        st.metric(

            label="Non-Purchase Probability",

            value=(
                f"{prediction_result['non_purchase_probability_percentage']:.2f}%"
            ),

            help=(
                "Estimated negative-class probability "
                "generated by the trained model."
            )
        )

    with class_column:

        st.metric(

            label="Predicted Class",

            value=str(
                prediction_result["predicted_class"]
            ),

            help=(
                "1 represents a likely purchaser and "
                "0 represents a likely non-purchaser."
            )
        )


# ============================================================
# 30. PURCHASE PROPENSITY VISUALIZATION
# ============================================================

def render_purchase_propensity(prediction_result):
    """
    Visualize the model-estimated purchase propensity.
    """

    st.markdown("#### Purchase Propensity Score")

    purchase_probability = float(
        prediction_result["purchase_probability"]
    )

    classification_threshold = float(
        prediction_result["classification_threshold"]
    )

    st.progress(

        purchase_probability,

        text=(
            f"Estimated purchase propensity: "
            f"{purchase_probability:.2%}"
        )
    )

    minimum_column, threshold_column, maximum_column = (
        st.columns(3)
    )

    with minimum_column:

        st.caption("Minimum score: 0%")

    with threshold_column:

        st.caption(
            f"Classification threshold: "
            f"{classification_threshold:.0%}"
        )

    with maximum_column:

        st.caption("Maximum score: 100%")

    st.caption(
        "The final customer classification is generated "
        "using the trained pipeline's native prediction method."
    )

    st.caption(
        "The propensity score is not a calibrated guarantee "
        "of future customer purchase behavior."
    )


# ============================================================
# 31. BUSINESS RECOMMENDATION DISPLAY
# ============================================================

def render_business_recommendation(
    prediction_result,
    recommendation
):
    """
    Display customer classification and recommended
    business targeting actions.
    """

    st.markdown("#### Business Targeting Recommendation")

    classification_label = (
        prediction_result["classification_label"]
    )

    priority = recommendation["priority"]

    status_message = (
        f"**{classification_label} — {priority}**"
    )

    # --------------------------------------------------------
    # Display classification status
    # --------------------------------------------------------

    if recommendation["status"] == "positive":

        st.success(status_message)

    else:

        st.info(status_message)

    # --------------------------------------------------------
    # Display recommended action
    # --------------------------------------------------------

    st.markdown("**Recommended Action**")

    st.write(
        recommendation["recommended_action"]
    )

    # --------------------------------------------------------
    # Display suggested marketing activities
    # --------------------------------------------------------

    st.markdown("**Suggested Marketing Activities**")

    for action in recommendation["suggested_actions"]:

        st.markdown(f"- {action}")

    # --------------------------------------------------------
    # Display business rationale
    # --------------------------------------------------------

    st.markdown("**Business Rationale**")

    st.write(
        recommendation["business_rationale"]
    )

    st.caption(
        "Use the recommendation as decision support. "
        "Consider customer preferences, consent and "
        "business context before initiating outreach."
    )


# ============================================================
# 32. PREDICTION DETAILS AND MODEL TRACEABILITY
# ============================================================

def render_prediction_details(
    prediction_result,
    customer_input
):
    """
    Display prediction metadata and the submitted
    customer feature values.
    """

    with st.expander(
        "Prediction Details and Model Traceability",
        expanded=False
    ):

        prediction_details = {

            "Model": (
                prediction_result["model_name"]
            ),

            "Configuration": (
                prediction_result["configuration"]
            ),

            "Predicted Class": (
                prediction_result["predicted_class"]
            ),

            "Classification Threshold": (
                prediction_result["classification_threshold"]
            ),

            "Prediction Rule": (
                prediction_result["prediction_rule"]
            ),

            "MLflow Run ID": (

                prediction_result.get("mlflow_run_id")

                or "Not recorded in model metadata"
            )
        }

        for label, value in prediction_details.items():

            st.markdown(f"**{label}:**")

            if label == "MLflow Run ID":

                st.code(str(value), language=None)

            else:

                st.write(str(value))

    # --------------------------------------------------------
    # Display submitted customer feature summary
    # --------------------------------------------------------

    with st.expander(
        "Submitted Customer Information",
        expanded=False
    ):

        customer_records = []

        for feature in FEATURE_COLUMNS:

            value = customer_input[feature]

            if feature in BINARY_FEATURES:

                value = next(

                    label

                    for label, encoded_value
                    in BINARY_OPTIONS.items()

                    if encoded_value == value
                )

            customer_records.append({

                "Customer Feature": FEATURE_LABELS[feature],

                "Submitted Value": str(value)
            })

        customer_summary_df = pd.DataFrame(
            customer_records
        )

        st.dataframe(

            customer_summary_df,

            hide_index=True,

            width="stretch"
        )


# ============================================================
# 33. COMPLETE PREDICTION DASHBOARD
# ============================================================

def render_prediction_dashboard(
    inference_result,
    customer_input
):
    """
    Render the complete customer prediction dashboard.
    """

    prediction_result = inference_result[
        "prediction"
    ]

    recommendation = inference_result[
        "recommendation"
    ]

    # --------------------------------------------------------
    # Prediction summary
    # --------------------------------------------------------

    render_prediction_metrics(
        prediction_result
    )

    # --------------------------------------------------------
    # Purchase propensity visualization
    # --------------------------------------------------------

    render_purchase_propensity(
        prediction_result
    )

    st.divider()

    # --------------------------------------------------------
    # Business targeting recommendation
    # --------------------------------------------------------

    render_business_recommendation(

        prediction_result,

        recommendation
    )

    st.divider()

    # --------------------------------------------------------
    # Prediction details and traceability
    # --------------------------------------------------------

    render_prediction_details(

        prediction_result,

        customer_input
    )

    # --------------------------------------------------------
    # Responsible model usage
    # --------------------------------------------------------

    st.markdown("#### Important Considerations")

    st.warning(
        recommendation["disclaimer"]
    )

    st.caption(
        "The model uses historical customer attributes, "
        "including demographic and socioeconomic information. "
        "Monitor targeting outcomes for potential bias and "
        "avoid excluding customers solely on the basis "
        "of model predictions."
    )


# ============================================================
# 34. MODEL OVERVIEW AND IDENTIFICATION
# ============================================================

def render_model_overview(metadata):
    """
    Display an overview of the deployed model.
    """

    st.subheader("Model Information and Performance")

    st.write(
        "Explore the deployed model's predictive performance, "
        "historical business targeting effectiveness and "
        "training experiment information."
    )

    model_name = metadata["model_name"]

    configuration = metadata["configuration"]

    classifier_type = metadata["classifier_type"]

    st.markdown("#### Deployed Model Overview")

    st.info(
        f"**Selected Model:** {model_name} | "
        f"**Configuration:** {configuration}"
    )

    st.caption(
        f"Classifier implementation: {classifier_type}"
    )

    training_column, testing_column, feature_column = (
        st.columns(3)
    )

    with training_column:

        st.metric(
            label="Training Records",
            value=f"{metadata['training_records']:,}"
        )

    with testing_column:

        st.metric(
            label="Testing Records",
            value=f"{metadata['testing_records']:,}"
        )

    with feature_column:

        st.metric(
            label="Input Features",
            value=str(
                metadata["number_of_input_features"]
            )
        )

    st.caption(
        f"Target variable: {metadata['target_column']} | "
        f"Transformed features: "
        f"{metadata['number_of_transformed_features']}"
    )


# ============================================================
# 35. TECHNICAL PERFORMANCE METRICS
# ============================================================

def render_technical_performance(metadata):
    """
    Display cross-validation and held-out test metrics.
    """

    st.markdown("#### Cross-Validation Performance")

    st.caption(
        "Training-stage evaluation used for model selection."
    )

    f1_column, auc_column = st.columns(2)

    with f1_column:

        st.metric(
            label="Cross-Validation F1",
            value=f"{metadata['best_cv_f1']:.4f}",
            help=(
                "Mean F1 score across the grouped "
                "cross-validation folds."
            )
        )

    with auc_column:

        st.metric(
            label="Cross-Validation ROC AUC",
            value=f"{metadata['best_cv_roc_auc']:.4f}",
            help=(
                "Mean ROC AUC across the grouped "
                "cross-validation folds."
            )
        )

    st.caption(
        f"Model selection metric: "
        f"{metadata['selection_metric'].upper()}"
    )

    st.divider()

    st.markdown("#### Held-Out Test Performance")

    st.caption(
        f"Final evaluation on "
        f"{metadata['testing_records']:,} held-out records."
    )

    test_metrics = metadata["test_metrics"]

    metric_definitions = [

        (
            "accuracy",
            "Accuracy",
            "percentage",
            "Proportion of correctly classified customers."
        ),

        (
            "balanced_accuracy",
            "Balanced Accuracy",
            "percentage",
            "Average recall across both target classes."
        ),

        (
            "precision",
            "Precision",
            "percentage",
            "Proportion of predicted purchasers who "
            "actually purchased."
        ),

        (
            "recall",
            "Recall",
            "percentage",
            "Proportion of actual purchasers "
            "correctly identified."
        ),

        (
            "specificity",
            "Specificity",
            "percentage",
            "Proportion of actual non-purchasers "
            "correctly identified."
        ),

        (
            "f1",
            "F1 Score",
            "decimal",
            "Harmonic mean of precision and recall."
        ),

        (
            "roc_auc",
            "ROC AUC",
            "decimal",
            "Ability to distinguish purchasers from "
            "non-purchasers across classification thresholds."
        ),

        (
            "average_precision",
            "Average Precision",
            "decimal",
            "Summary of precision-recall performance "
            "across decision thresholds."
        )
    ]

    available_metrics = [

        metric_definition

        for metric_definition in metric_definitions

        if metric_definition[0] in test_metrics
    ]

    # Display metrics in rows of four

    for start_index in range(
        0,
        len(available_metrics),
        4
    ):

        metric_group = available_metrics[
            start_index:start_index + 4
        ]

        columns = st.columns(4)

        for column, metric_definition in zip(
            columns,
            metric_group
        ):

            metric_key, label, format_type, help_text = (
                metric_definition
            )

            metric_value = float(
                test_metrics[metric_key]
            )

            if format_type == "percentage":

                formatted_value = f"{metric_value:.2%}"

            else:

                formatted_value = f"{metric_value:.4f}"

            with column:

                st.metric(
                    label=label,
                    value=formatted_value,
                    help=help_text
                )

    with st.expander(
        "Understanding Model Performance",
        expanded=False
    ):

        st.write(
            f"The model achieved a test precision of "
            f"{test_metrics['precision']:.2%}, representing "
            f"the proportion of predicted purchasers who "
            f"historically purchased a package."
        )

        st.write(
            f"The test recall of "
            f"{test_metrics['recall']:.2%} represents "
            f"the proportion of historical purchasers "
            f"successfully identified by the model."
        )

        st.write(
            "Precision and recall should be interpreted "
            "together because identifying fewer customers "
            "can reduce unnecessary outreach while also "
            "missing potential purchasers."
        )

        st.caption(
            "Historical test performance does not guarantee "
            "equivalent performance on future customers."
        )


# ============================================================
# 36. CONFUSION MATRIX VISUALIZATION
# ============================================================

def render_confusion_matrix(metadata):
    """
    Display the held-out test confusion matrix when
    evaluation counts are available.
    """

    st.markdown("#### Confusion Matrix")

    test_metrics = metadata["test_metrics"]

    required_counts = [

        "true_negatives",

        "false_positives",

        "false_negatives",

        "true_positives"
    ]

    if not all(
        metric in test_metrics
        for metric in required_counts
    ):

        st.info(
            "Confusion matrix counts are not available "
            "in this model's metadata."
        )

        return

    raw_counts = [

        float(test_metrics[metric])

        for metric in required_counts
    ]

    if not all(

        np.isfinite(value)

        and value >= 0

        and value.is_integer()

        for value in raw_counts
    ):

        st.warning(
            "Confusion matrix counts are invalid."
        )

        return

    tn, fp, fn, tp = map(int, raw_counts)

    total_records = tn + fp + fn + tp

    if total_records != metadata["testing_records"]:

        st.warning(
            "Confusion matrix counts do not match "
            "the recorded test dataset size."
        )

        return

    confusion_matrix_df = pd.DataFrame(

        [
            [tn, fp],
            [fn, tp]
        ],

        index=[
            "Actual Non-Purchaser",
            "Actual Purchaser"
        ],

        columns=[
            "Predicted Non-Purchaser",
            "Predicted Purchaser"
        ]
    )

    st.caption(
        "Rows represent actual customer classifications. "
        "Columns represent predicted classifications."
    )

    st.dataframe(

        confusion_matrix_df,

        width="stretch"
    )

    # Display individual confusion matrix counts

    tn_column, fp_column, fn_column, tp_column = (
        st.columns(4)
    )

    with tn_column:

        st.metric(
            label="True Negatives",
            value=f"{tn:,}"
        )

    with fp_column:

        st.metric(
            label="False Positives",
            value=f"{fp:,}"
        )

    with fn_column:

        st.metric(
            label="False Negatives",
            value=f"{fn:,}"
        )

    with tp_column:

        st.metric(
            label="True Positives",
            value=f"{tp:,}"
        )

    st.write(
        f"The model correctly identified {tp:,} historical "
        f"purchasers and {tn:,} historical non-purchasers."
    )

    st.write(
        f"However, {fn:,} historical purchasers were missed, "
        f"while {fp:,} non-purchasers were incorrectly "
        f"identified as purchasers."
    )

    st.caption(
        f"Total evaluated customers: {total_records:,}"
    )


# ============================================================
# 37. HISTORICAL BUSINESS IMPACT DASHBOARD
# ============================================================

def render_business_impact(metadata):
    """
    Display retrospective business targeting metrics.
    """

    st.markdown("#### Historical Business Targeting Impact")

    business_metrics = metadata.get(
        "business_metrics",
        {}
    )

    required_business_metrics = [

        "baseline_purchase_rate",

        "targeted_purchase_rate",

        "targeting_lift",

        "outreach_reduction",

        "unnecessary_outreach_reduction",

        "purchaser_capture_rate",

        "total_customers",

        "targeted_customers",

        "non_targeted_customers",

        "targeted_actual_purchasers",

        "targeted_non_purchasers",

        "missed_purchasers"
    ]

    if not all(

        metric in business_metrics

        for metric in required_business_metrics
    ):

        st.info(
            "Detailed business targeting metrics are not "
            "available in this model's metadata."
        )

        return

    st.caption(
        "Retrospective evaluation using historical "
        "customer purchase outcomes."
    )

    # --------------------------------------------------------
    # Primary business metrics
    # --------------------------------------------------------

    baseline_column, targeted_column, lift_column = (
        st.columns(3)
    )

    with baseline_column:

        st.metric(
            label="Baseline Purchase Rate",
            value=(
                f"{business_metrics['baseline_purchase_rate']:.2%}"
            )
        )

    with targeted_column:

        st.metric(
            label="Targeted Purchase Rate",
            value=(
                f"{business_metrics['targeted_purchase_rate']:.2%}"
            )
        )

    with lift_column:

        st.metric(
            label="Targeting Lift",
            value=(
                f"{business_metrics['targeting_lift']:.2f}x"
            )
        )

    # --------------------------------------------------------
    # Operational targeting metrics
    # --------------------------------------------------------

    outreach_column, unnecessary_column, capture_column = (
        st.columns(3)
    )

    with outreach_column:

        st.metric(
            label="Potential Outreach Reduction",
            value=(
                f"{business_metrics['outreach_reduction']:.2%}"
            )
        )

    with unnecessary_column:

        st.metric(
            label="Unnecessary Outreach Reduction",
            value=(
                f"{business_metrics['unnecessary_outreach_reduction']:.2%}"
            )
        )

    with capture_column:

        st.metric(
            label="Purchaser Capture Rate",
            value=(
                f"{business_metrics['purchaser_capture_rate']:.2%}"
            )
        )

    # --------------------------------------------------------
    # Historical purchase rate comparison
    # --------------------------------------------------------

    st.markdown("##### Historical Purchase Rate Comparison")

    baseline_rate = float(
        business_metrics["baseline_purchase_rate"]
    )

    targeted_rate = float(
        business_metrics["targeted_purchase_rate"]
    )

    st.progress(

        baseline_rate,

        text=f"All historical customers: {baseline_rate:.2%}"
    )

    st.progress(

        targeted_rate,

        text=(
            f"Model-targeted historical customers: "
            f"{targeted_rate:.2%}"
        )
    )

    # --------------------------------------------------------
    # Customer targeting distribution
    # --------------------------------------------------------

    st.markdown("##### Customer Targeting Distribution")

    total_column, target_column, excluded_column = (
        st.columns(3)
    )

    with total_column:

        st.metric(
            label="Total Evaluated Customers",
            value=(
                f"{business_metrics['total_customers']:,}"
            )
        )

    with target_column:

        st.metric(
            label="High-Priority Customers",
            value=(
                f"{business_metrics['targeted_customers']:,}"
            )
        )

    with excluded_column:

        st.metric(
            label="Lower-Priority Customers",
            value=(
                f"{business_metrics['non_targeted_customers']:,}"
            )
        )

    # --------------------------------------------------------
    # Targeting outcome interpretation
    # --------------------------------------------------------

    st.markdown("##### Historical Targeting Outcomes")

    targeting_summary_df = pd.DataFrame([

        {
            "Targeting Outcome":
                "Targeted Historical Purchasers",

            "Customers":
                business_metrics[
                    "targeted_actual_purchasers"
                ]
        },

        {
            "Targeting Outcome":
                "Targeted Historical Non-Purchasers",

            "Customers":
                business_metrics[
                    "targeted_non_purchasers"
                ]
        },

        {
            "Targeting Outcome":
                "Missed Historical Purchasers",

            "Customers":
                business_metrics[
                    "missed_purchasers"
                ]
        }
    ])

    st.dataframe(

        targeting_summary_df,

        hide_index=True,

        width="stretch"
    )

    st.info(

        f"The model-targeted historical customer group "
        f"had a purchase rate of {targeted_rate:.2%}, "
        f"compared with {baseline_rate:.2%} across "
        f"the complete test dataset."
    )

    st.warning(

        "These results represent retrospective targeting "
        "effectiveness, not measured conversion improvements "
        "or realized marketing cost savings. A prospective "
        "Wellness Tourism Package campaign is required "
        "to validate actual business impact."
    )


# ============================================================
# 38. MODEL CONFIGURATION AND EXPERIMENT TRACEABILITY
# ============================================================

def render_model_traceability(resources):
    """
    Display model configuration, training provenance
    and dependency information.
    """

    metadata = resources["metadata"]

    st.markdown("#### Model Configuration and Traceability")

    with st.expander(
        "Model Training Configuration",
        expanded=False
    ):

        configuration_details = {

            "Model Name":
                metadata["model_name"],

            "Configuration":
                metadata["configuration"],

            "Classifier Type":
                metadata["classifier_type"],

            "Target Variable":
                metadata["target_column"],

            "Selection Metric":
                metadata["selection_metric"],

            "Classification Threshold":
                metadata["classification_threshold"],

            "Random State":
                metadata.get("random_state"),

            "Training Timestamp":
                metadata.get("training_timestamp")
        }

        configuration_df = pd.DataFrame([

            {
                "Configuration": key,

                "Value": (
                    str(value)
                    if value is not None
                    else "Not recorded"
                )
            }

            for key, value
            in configuration_details.items()
        ])

        st.dataframe(

            configuration_df,

            hide_index=True,

            width="stretch"
        )

    # --------------------------------------------------------
    # Model hyperparameters
    # --------------------------------------------------------

    with st.expander(
        "Model Hyperparameters",
        expanded=False
    ):

        hyperparameters = metadata.get(
            "hyperparameters",
            {}
        )

        if hyperparameters:

            hyperparameter_df = pd.DataFrame([

                {
                    "Parameter": str(parameter),

                    "Value": str(value)
                }

                for parameter, value
                in sorted(hyperparameters.items())
            ])

            st.dataframe(

                hyperparameter_df,

                hide_index=True,

                width="stretch"
            )

        else:

            st.info(
                "Model hyperparameters are not recorded."
            )

    # --------------------------------------------------------
    # MLflow experiment provenance
    # --------------------------------------------------------

    with st.expander(
        "MLflow Experiment Traceability",
        expanded=False
    ):

        mlflow_run_id = metadata.get(
            "mlflow_run_id"
        )

        if mlflow_run_id:

            st.markdown("**Final Model MLflow Run ID**")

            st.code(
                str(mlflow_run_id),
                language=None
            )

            st.caption(
                "This identifier links the deployed model "
                "to its recorded training experiment."
            )

        else:

            st.info(
                "An MLflow run identifier is not available "
                "in this model's metadata."
            )

        st.metric(

            label="Serialized Model Size (MB)",

            value=f"{resources['model_size_mb']:.2f}"
        )

    # --------------------------------------------------------
    # Dependency versions
    # --------------------------------------------------------

    with st.expander(
        "Model and Runtime Dependency Versions",
        expanded=False
    ):

        saved_versions = resources["saved_versions"]

        runtime_versions = resources["runtime_versions"]

        dependencies = sorted(

            set(saved_versions)

            | set(runtime_versions)
        )

        dependency_records = []

        for dependency in dependencies:

            saved_version = saved_versions.get(
                dependency
            )

            runtime_version = runtime_versions.get(
                dependency
            )

            if saved_version is None:

                status = "Runtime only"

            elif runtime_version is None:

                status = "Not checked at runtime"

            elif saved_version == runtime_version:

                status = "Matched"

            else:

                status = "Version difference"

            dependency_records.append({

                "Dependency": dependency,

                "Training Version": (
                    saved_version or "Not recorded"
                ),

                "Runtime Version": (
                    runtime_version or "Not checked"
                ),

                "Status": status
            })

        dependency_df = pd.DataFrame(
            dependency_records
        )

        st.dataframe(

            dependency_df,

            hide_index=True,

            width="stretch"
        )

        compatibility_warnings = resources.get(
            "compatibility_warnings",
            []
        )

        if compatibility_warnings:

            for warning in compatibility_warnings:

                st.warning(str(warning))

        else:

            st.success(
                "No dependency compatibility warnings "
                "were reported by the model loader."
            )


# ============================================================
# 39. MODEL LIMITATIONS AND RESPONSIBLE USAGE
# ============================================================

def render_model_limitations():
    """
    Communicate model limitations and responsible
    deployment considerations.
    """

    st.markdown("#### Model Limitations and Responsible Usage")

    with st.expander(
        "Important Model Limitations",
        expanded=False
    ):

        limitations = [

            (
                "Historical Data",

                "The model was trained using historical "
                "tourism package purchase outcomes rather "
                "than prospective Wellness Tourism Package "
                "campaign outcomes."
            ),

            (
                "Classification Errors",

                "Some potential purchasers may receive "
                "lower-priority classifications, while "
                "some non-purchasers may receive "
                "high-priority classifications."
            ),

            (
                "Probability Interpretation",

                "Predicted probabilities represent "
                "model-generated propensity estimates "
                "and have not been established as "
                "calibrated future conversion probabilities."
            ),

            (
                "Data Representativeness",

                "Model performance may decline for customer "
                "populations or market conditions that differ "
                "from the historical training dataset."
            ),

            (
                "Potential Bias",

                "The model uses demographic and socioeconomic "
                "customer attributes. Subgroup performance "
                "and fairness should be evaluated before "
                "operational use."
            ),

            (
                "Data and Model Drift",

                "Changes in customer preferences, package "
                "pricing and market conditions may affect "
                "future model performance."
            )
        ]

        for title, description in limitations:

            st.markdown(f"**{title}**")

            st.write(description)

    with st.expander(
        "Recommended Operational Practices",
        expanded=False
    ):

        recommendations = [

            "Conduct a prospective marketing pilot before "
            "large-scale deployment.",

            "Monitor actual purchase rates, precision, "
            "recall and customer targeting outcomes.",

            "Evaluate model performance across relevant "
            "customer demographic groups.",

            "Monitor customer data distributions and "
            "potential model drift.",

            "Retrain and reevaluate the model when "
            "sufficient new labeled data becomes available.",

            "Maintain human oversight of marketing "
            "targeting decisions.",

            "Use synthetic or authorized customer data "
            "when interacting with the application."
        ]

        for recommendation in recommendations:

            st.markdown(f"- {recommendation}")

    st.warning(
        MODEL_DISCLAIMER
    )


# ============================================================
# 40. COMPLETE MODEL PERFORMANCE DASHBOARD
# ============================================================

def render_model_performance_dashboard(resources):
    """
    Render the complete model information and
    performance dashboard.
    """

    metadata = resources["metadata"]

    # Model overview

    render_model_overview(
        metadata
    )

    st.divider()

    # Technical evaluation metrics

    render_technical_performance(
        metadata
    )

    st.divider()

    # Confusion matrix

    render_confusion_matrix(
        metadata
    )

    st.divider()

    # Historical business impact

    render_business_impact(
        metadata
    )

    st.divider()

    # Model configuration and provenance

    render_model_traceability(
        resources
    )

    st.divider()

    # Model limitations and responsible usage

    render_model_limitations()


# ============================================================
# 41. APPLICATION SESSION STATE MANAGEMENT
# ============================================================

def clear_prediction_state():
    """
    Clear previously stored customer prediction information.
    """

    st.session_state["latest_customer_input"] = None

    st.session_state["latest_inference_result"] = None


def get_current_model_signature():
    """
    Generate a signature representing the currently
    deployed model artifacts.
    """

    return (

        get_artifact_signature(MODEL_PATH),

        get_artifact_signature(METADATA_PATH),

        get_artifact_signature(VERSION_PATH)
    )


def initialize_session_state(model_signature):
    """
    Initialize prediction session state and invalidate
    previous predictions when model artifacts change.
    """

    default_session_values = {

        "latest_customer_input": None,

        "latest_inference_result": None,

        "active_model_signature": None
    }

    for key, default_value in (
        default_session_values.items()
    ):

        if key not in st.session_state:

            st.session_state[key] = default_value

    previous_model_signature = (
        st.session_state["active_model_signature"]
    )

    model_changed = (

        previous_model_signature is not None

        and previous_model_signature != model_signature
    )

    if model_changed:

        clear_prediction_state()

    st.session_state["active_model_signature"] = (
        model_signature
    )

    return model_changed


# ============================================================
# 42. CUSTOMER PREDICTION WORKFLOW
# ============================================================

def render_customer_prediction_tab(resources):
    """
    Render the customer prediction workflow and manage
    prediction execution within the current session.
    """

    customer_input, submitted = render_customer_form()

    # --------------------------------------------------------
    # Execute inference only after form submission
    # --------------------------------------------------------

    if submitted:

        clear_prediction_state()

        try:

            validated_customer = (
                validate_customer_input(
                    customer_input
                )
            )

            with st.spinner(
                "Analyzing customer purchase propensity..."
            ):

                inference_result = (
                    run_customer_inference(

                        customer_input=validated_customer,

                        resources=resources
                    )
                )

            # Store only successful prediction results

            st.session_state[
                "latest_customer_input"
            ] = validated_customer.copy()

            st.session_state[
                "latest_inference_result"
            ] = inference_result

        except ValueError as error:

            clear_prediction_state()

            st.error(
                f"Customer input validation failed: {error}"
            )

            return

        except Exception:

            clear_prediction_state()

            st.error(
                "The prediction could not be generated. "
                "Please try again or contact the "
                "application administrator."
            )

            return

    # --------------------------------------------------------
    # Retrieve latest successful prediction
    # --------------------------------------------------------

    latest_customer = st.session_state.get(
        "latest_customer_input"
    )

    latest_inference = st.session_state.get(
        "latest_inference_result"
    )

    st.divider()

    # --------------------------------------------------------
    # Render initial application state
    # --------------------------------------------------------

    if (
        latest_customer is None
        or latest_inference is None
    ):

        st.info(
            "Complete the customer information form "
            "and select Predict Purchase Propensity "
            "to generate a customer prediction."
        )

        return

    # --------------------------------------------------------
    # Render latest successful prediction
    # --------------------------------------------------------

    st.caption(
        "The results below correspond to the most "
        "recently submitted customer information. "
        "Submit the form again after changing customer "
        "details to generate an updated prediction."
    )

    render_prediction_dashboard(

        inference_result=latest_inference,

        customer_input=latest_customer
    )

    # --------------------------------------------------------
    # Allow users to clear stored prediction results
    # --------------------------------------------------------

    st.button(

        label="Clear Prediction Results",

        key="clear_prediction_results",

        on_click=clear_prediction_state,

        width="stretch"
    )


# ============================================================
# 43. ABOUT THE APPLICATION
# ============================================================

def render_about_application():
    """
    Display business context, application usage,
    MLOps architecture and responsible usage guidance.
    """

    st.subheader("About the Application")

    st.markdown("#### Business Context")

    st.write(

        "Visit with Us is a tourism company seeking to "
        "improve the effectiveness of its marketing "
        "activities for a new Wellness Tourism Package."
    )

    st.write(

        "Traditional customer outreach may involve "
        "contacting a large number of customers without "
        "prior knowledge of their purchase propensity."
    )

    st.write(

        "This application uses machine learning to support "
        "customer prioritization before marketing outreach, "
        "using customer information available before "
        "the sales interaction."
    )

    st.divider()

    # --------------------------------------------------------
    # Project objectives
    # --------------------------------------------------------

    st.markdown("#### Project Objectives")

    objectives = [

        "Estimate customer tourism package purchase propensity.",

        "Identify customers who may benefit from "
        "personalized marketing outreach.",

        "Support more efficient allocation of marketing resources.",

        "Provide transparent model evaluation and "
        "business targeting information.",

        "Automate the machine learning workflow "
        "using MLOps practices."
    ]

    for objective in objectives:

        st.markdown(f"- {objective}")

    st.divider()

    # --------------------------------------------------------
    # Application usage
    # --------------------------------------------------------

    st.markdown("#### How to Use the Application")

    usage_steps = [

        "Open the Customer Prediction tab.",

        "Enter the required customer information.",

        "Select Predict Purchase Propensity.",

        "Review the predicted customer classification "
        "and purchase propensity score.",

        "Review the recommended outreach priority "
        "and suggested marketing actions.",

        "Use the Model Performance tab to understand "
        "the model's evaluation results and limitations."
    ]

    for index, instruction in enumerate(
        usage_steps,
        start=1
    ):

        st.markdown(f"{index}. {instruction}")

    st.divider()

    # --------------------------------------------------------
    # Machine learning workflow
    # --------------------------------------------------------

    st.markdown("#### End-to-End MLOps Workflow")

    workflow_stages = [

        (
            "Data Registration",
            "Register and validate the historical "
            "customer purchase dataset."
        ),

        (
            "Data Preparation",
            "Clean the dataset, remove unavailable "
            "pre-contact features and create grouped "
            "training and testing datasets."
        ),

        (
            "Model Training",
            "Train candidate classification models "
            "using reproducible preprocessing pipelines."
        ),

        (
            "Hyperparameter Optimization",
            "Evaluate model configurations using "
            "grouped cross-validation."
        ),

        (
            "Experiment Tracking",
            "Record model parameters, evaluation "
            "metrics and artifacts using MLflow."
        ),

        (
            "Model Evaluation",
            "Select the model using cross-validation "
            "and evaluate it on held-out test data."
        ),

        (
            "Model Serialization",
            "Save and validate the trained pipeline, "
            "model metadata and dependency versions."
        ),

        (
            "Application Deployment",
            "Serve customer predictions through "
            "a Streamlit application."
        ),

        (
            "Workflow Automation",
            "Orchestrate the machine learning stages "
            "through a GitHub Actions workflow."
        )
    ]

    workflow_df = pd.DataFrame(

        workflow_stages,

        columns=[
            "Workflow Stage",
            "Description"
        ]
    )

    st.dataframe(

        workflow_df,

        hide_index=True,

        width="stretch"
    )

    st.caption(
        "The workflow describes the project's intended "
        "end-to-end architecture. Deployment and "
        "automation status are validated separately."
    )

    st.divider()

    # --------------------------------------------------------
    # Technologies
    # --------------------------------------------------------

    st.markdown("#### Technologies and Tools")

    technology_df = pd.DataFrame([

        {
            "Technology": "Python",
            "Purpose": "Application and ML development"
        },

        {
            "Technology": "Pandas and NumPy",
            "Purpose": "Data processing and numerical operations"
        },

        {
            "Technology": "Scikit-learn",
            "Purpose": "Preprocessing, training and evaluation"
        },

        {
            "Technology": "XGBoost",
            "Purpose": "Candidate classification model"
        },

        {
            "Technology": "MLflow",
            "Purpose": "Experiment tracking"
        },

        {
            "Technology": "Joblib",
            "Purpose": "Model serialization"
        },

        {
            "Technology": "Streamlit",
            "Purpose": "Interactive prediction application"
        },

        {
            "Technology": "GitHub and GitHub Actions",
            "Purpose": "Version control and workflow automation"
        }
    ])

    st.dataframe(

        technology_df,

        hide_index=True,

        width="stretch"
    )

    st.divider()

    # --------------------------------------------------------
    # Data privacy and responsible usage
    # --------------------------------------------------------

    st.markdown("#### Data Privacy and Responsible Usage")

    st.write(

        "The application is intended for educational "
        "demonstration and decision-support purposes."
    )

    st.write(

        "Use synthetic customer profiles or appropriately "
        "authorized customer information. Do not enter "
        "customer names, contact details or other "
        "unnecessary personal identifiers."
    )

    st.write(

        "The application retains the most recent prediction "
        "within the current Streamlit session. It does not "
        "intentionally write submitted customer profiles "
        "to persistent application storage."
    )

    st.warning(
        MODEL_DISCLAIMER
    )

    st.caption(

        "Marketing decisions should incorporate human "
        "review, customer consent, fairness considerations "
        "and prospective campaign validation."
    )


# ============================================================
# 44. APPLICATION MODEL LOADING AND ERROR HANDLING
# ============================================================

import logging


APP_LOGGER = logging.getLogger(
    "visit_with_us_application"
)


def initialize_application_resources():
    """
    Load validated model resources and initialize
    application session state.
    """

    try:

        model_signature = (
            get_current_model_signature()
        )

        resources = (
            get_application_resources()
        )

        # Confirm that artifacts did not change
        # during the initialization process.

        if model_signature != (
            get_current_model_signature()
        ):

            raise RuntimeError(
                "Model artifacts changed during loading."
            )

        model_changed = initialize_session_state(
            model_signature
        )

        if model_changed:

            st.info(

                "The deployed model has been updated. "
                "Previous prediction results have been "
                "cleared."
            )

        return resources

    except FileNotFoundError:

        clear_prediction_state()

        APP_LOGGER.exception(
            "Required model artifacts were not found."
        )

        st.error(

            "Required model artifacts are unavailable. "
            "Please contact the application administrator."
        )

    except Exception:

        clear_prediction_state()

        APP_LOGGER.exception(
            "Application model initialization failed."
        )

        st.error(

            "The deployed model could not be loaded "
            "or validated. Please contact the "
            "application administrator."
        )

    return None


# ============================================================
# 45. MAIN APPLICATION ORCHESTRATION
# ============================================================

def render_application_footer():
    """
    Display application footer information.
    """

    st.divider()

    st.caption(

        "Visit with Us | Customer Purchase Propensity "
        "Predictor | Machine Learning Decision Support"
    )

    st.caption(

        "Educational MLOps Project | "
        "Historical Model Evaluation | "
        "Responsible AI Usage"
    )


def main():
    """
    Main Streamlit application orchestration function.
    """

    # --------------------------------------------------------
    # Configure and initialize the application
    # --------------------------------------------------------

    configure_page()

    apply_application_styles()

    render_application_header()

    # --------------------------------------------------------
    # Load validated model resources
    # --------------------------------------------------------

    resources = initialize_application_resources()

    # --------------------------------------------------------
    # Create application navigation tabs
    # --------------------------------------------------------

    prediction_tab, performance_tab, about_tab = (
        st.tabs([

            "Customer Prediction",

            "Model Performance",

            "About the Application"
        ])
    )

    # --------------------------------------------------------
    # Customer prediction tab
    # --------------------------------------------------------

    with prediction_tab:

        if resources is not None:

            render_customer_prediction_tab(
                resources
            )

        else:

            st.warning(

                "Customer prediction is temporarily "
                "unavailable because the deployed model "
                "could not be initialized."
            )

    # --------------------------------------------------------
    # Model performance tab
    # --------------------------------------------------------

    with performance_tab:

        if resources is not None:

            render_model_performance_dashboard(
                resources
            )

        else:

            st.warning(

                "Model performance information is "
                "temporarily unavailable."
            )

    # --------------------------------------------------------
    # About the application tab
    # --------------------------------------------------------

    with about_tab:

        render_about_application()

    # --------------------------------------------------------
    # Application footer
    # --------------------------------------------------------

    render_application_footer()


# ============================================================
# 46. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
