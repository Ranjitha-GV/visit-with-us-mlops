
"""Visit with Us - Automated Data Preparation."""

import hashlib
import json
import pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "registered_data" / "tourism.csv"

REGISTRATION_METADATA_PATH = (
    PROJECT_ROOT / "registered_data" /
    "registration_metadata.json"
)

OUTPUT_DIR = PROJECT_ROOT / "processed_data"

RANDOM_STATE = 42
TARGET_COLUMN = "ProdTaken"

COLUMNS_TO_DROP = [
    "Unnamed: 0",
    "CustomerID",
    "DurationOfPitch",
    "NumberOfFollowups",
    "PitchSatisfactionScore",
    "ProductPitched",
    "TypeofContact"
]


def load_data():

    metadata = json.loads(
        REGISTRATION_METADATA_PATH.read_text()
    )

    current_hash = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    assert metadata["status"] == "SUCCESS"
    assert current_hash == metadata["sha256"]

    df = pd.read_csv(DATA_PATH)

    assert len(df) == metadata["rows"]
    assert len(df.columns) == metadata["columns"]

    print("Registered dataset loaded:", df.shape)

    return df


def clean_data(df):

    df_cleaned = df.copy()

    categorical_columns = df_cleaned.select_dtypes(
        include=["object"]
    ).columns

    for column in categorical_columns:

        df_cleaned[column] = (
            df_cleaned[column].str.strip()
        )

    df_cleaned["Gender"] = (
        df_cleaned["Gender"].replace({
            "Fe Male": "Female"
        })
    )

    df_cleaned["MaritalStatus"] = (
        df_cleaned["MaritalStatus"].replace({
            "Unmarried": "Single"
        })
    )

    df_cleaned["Occupation"] = (
        df_cleaned["Occupation"].replace({
            "Free Lancer": "Freelancer"
        })
    )

    df_cleaned = df_cleaned.drop(
        columns=COLUMNS_TO_DROP
    )

    assert df_cleaned.isnull().sum().sum() == 0

    assert df_cleaned[TARGET_COLUMN].isin(
        [0, 1]
    ).all()

    assert df_cleaned[TARGET_COLUMN].nunique() == 2

    print("Cleaned dataset:", df_cleaned.shape)
    print("Columns removed:", len(COLUMNS_TO_DROP))

    return df_cleaned


def split_data(df):

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    groups = pd.util.hash_pandas_object(
        X, index=False
    )

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    train_groups = set(groups.iloc[train_indices])
    test_groups = set(groups.iloc[test_indices])

    overlapping_groups = train_groups.intersection(
        test_groups
    )

    assert len(overlapping_groups) == 0

    assert len(train_indices) + len(test_indices) == len(df)

    train_df = pd.concat([
        X.iloc[train_indices].copy(),
        y.iloc[train_indices].copy()
    ], axis=1)

    test_df = pd.concat([
        X.iloc[test_indices].copy(),
        y.iloc[test_indices].copy()
    ], axis=1)

    assert train_df[TARGET_COLUMN].nunique() == 2
    assert test_df[TARGET_COLUMN].nunique() == 2

    print("Training dataset:", train_df.shape)
    print("Testing dataset:", test_df.shape)

    print(
        "Overlapping predictor groups:",
        len(overlapping_groups)
    )

    print("\nTraining target distribution:")
    print(train_df[TARGET_COLUMN].value_counts())

    print("\nTesting target distribution:")
    print(test_df[TARGET_COLUMN].value_counts())

    return train_df, test_df


def save_data(train_df, test_df):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = OUTPUT_DIR / "train.csv"
    test_path = OUTPUT_DIR / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    saved_train = pd.read_csv(train_path)
    saved_test = pd.read_csv(test_path)

    assert saved_train.shape == train_df.shape
    assert saved_test.shape == test_df.shape

    assert (
        saved_train.columns.tolist()
        == saved_test.columns.tolist()
    )

    assert saved_train.isnull().sum().sum() == 0
    assert saved_test.isnull().sum().sum() == 0

    print("\nTraining dataset saved:", train_path)
    print("Testing dataset saved:", test_path)

    print("Saved dataset validation: PASSED")


def main():

    print("Starting automated data preparation")

    df = load_data()

    df_cleaned = clean_data(df)

    train_df, test_df = split_data(df_cleaned)

    save_data(train_df, test_df)

    print("\nData preparation: SUCCESS")


if __name__ == "__main__":
    main()
