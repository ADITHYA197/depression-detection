import pandas as pd
from pathlib import Path


def load_train_labels(labels_path: Path) -> pd.DataFrame:
    """Load train labels from CSV and validate required columns."""
    if not labels_path.exists():
        raise FileNotFoundError(f"Train labels file not found: {labels_path}")

    df = pd.read_csv(labels_path)
    if "filename" in df.columns and "file_name" not in df.columns:
        df = df.rename(columns={"filename": "file_name"})

    expected_cols = {"file_name", "label"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(
            f"Expected columns {sorted(expected_cols)} in {labels_path}, got {sorted(df.columns)}"
        )

    return df


def verify_audio_files(train_dir: Path, labels_df: pd.DataFrame) -> pd.DataFrame:
    """Verify that all labeled train audio files exist in the train directory."""
    missing = []
    file_paths = []
    for filename in labels_df["file_name"]:
        audio_path = train_dir / filename
        if not audio_path.exists():
            missing.append(filename)
        file_paths.append(str(audio_path))

    if missing:
        raise FileNotFoundError(
            "The following train audio files are missing in "
            f"{train_dir}: {missing[:10]}{'...' if len(missing) > 10 else ''}"
        )

    labels_df = labels_df.copy()
    labels_df["audio_path"] = file_paths
    return labels_df


def list_test_files(test_dir: Path) -> list[Path]:
    """List all WAV files in the test directory."""
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    files = sorted(test_dir.rglob("*.wav"))
    if not files:
        raise FileNotFoundError(f"No WAV files found in test directory: {test_dir}")

    return files


def main() -> None:
    root_dir = Path(__file__).resolve().parent
    train_dir = root_dir / "dataset" / "train"
    test_dir = root_dir / "dataset" / "test"
    labels_path = root_dir / "dataset" / "train_labels.csv"

    print("Loading train labels...")
    train_labels = load_train_labels(labels_path)
    print(f"Loaded {len(train_labels)} labeled examples.")

    print("Verifying train audio files...")
    train_labels = verify_audio_files(train_dir, train_labels)
    print("All train audio files are present.")

    print("Listing test files...")
    test_files = list_test_files(test_dir)
    print(f"Found {len(test_files)} test WAV files.")

    print("Sample training rows:")
    print(train_labels.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
