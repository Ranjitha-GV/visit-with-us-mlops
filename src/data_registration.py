
"""Visit with Us - Automated Data Registration."""

import hashlib
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = PROJECT_ROOT / "data" / "tourism.csv"
REGISTERED_DIR = PROJECT_ROOT / "registered_data"
REGISTERED_PATH = REGISTERED_DIR / "tourism.csv"


def main():

    if not SOURCE_PATH.is_file():
        raise FileNotFoundError(SOURCE_PATH)

    df = pd.read_csv(SOURCE_PATH)

    assert not df.empty, "Dataset is empty."
    assert "ProdTaken" in df.columns
    assert df["ProdTaken"].isin([0, 1]).all()
    assert df["ProdTaken"].nunique() == 2

    REGISTERED_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(SOURCE_PATH, REGISTERED_PATH)

    source_hash = hashlib.sha256(
        SOURCE_PATH.read_bytes()
    ).hexdigest()

    registered_hash = hashlib.sha256(
        REGISTERED_PATH.read_bytes()
    ).hexdigest()

    assert source_hash == registered_hash

    metadata = {
        "dataset_name": "Visit with Us Tourism Dataset",
        "source": "data/tourism.csv",
        "registered_path": "registered_data/tourism.csv",
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "sha256": registered_hash,
        "registered_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "SUCCESS"
    }

    with open(
        REGISTERED_DIR / "registration_metadata.json", "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("Dataset shape:", df.shape)
    print("Dataset checksum:", registered_hash)
    print("Data registration: SUCCESS")


if __name__ == "__main__":
    main()
