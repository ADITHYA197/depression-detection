import shutil
from pathlib import Path
import pandas as pd


DATASET_ROOT = Path("dataset")
TRAIN_ROOT = DATASET_ROOT / "train"
TEST_ROOT = DATASET_ROOT / "test"
LABELS_PATH = DATASET_ROOT / "train_labels.csv"
BACKUP_LABELS_PATH = DATASET_ROOT / "train_labels.backup.csv"


def find_label(path: Path) -> str | None:
    depressed_values = {"depressed"}
    not_depressed_values = {"non-depressed", "non_depressed", "nondepressed", "not_depressed", "not-depressed"}

    for parent in path.parents:
        lower_name = parent.name.lower()
        if lower_name in depressed_values:
            return "Depressed"
        if lower_name in not_depressed_values:
            return "Not Depressed"
    return None


def find_language(path: Path) -> str:
    for parent in path.parents:
        lower = parent.name.lower()
        if "tamil" in lower:
            return "tamil"
        if "malayalam" in lower:
            return "malayalam"
    return "unknown"


def normalize_filename(src: Path, used_names: set[str]) -> str:
    candidate = src.name
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate

    prefix = find_language(src)
    candidate = f"{prefix}_{src.name}" if prefix != "unknown" else src.name
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate

    stem = src.stem
    suffix = src.suffix
    index = 1
    while True:
        candidate = f"{prefix}_{stem}_{index}{suffix}" if prefix != "unknown" else f"{stem}_{index}{suffix}"
        if candidate not in used_names:
            used_names.add(candidate)
            return candidate
        index += 1


def collect_audio_files() -> tuple[list[tuple[Path, str, str]], list[tuple[Path, str]]]:
    train_files = []
    test_files = []
    used_train_names: set[str] = set()
    used_test_names: set[str] = set()

    for path in sorted(DATASET_ROOT.rglob("*.wav")):
        if TRAIN_ROOT in path.parents or TEST_ROOT in path.parents:
            continue

        if any(parent.name == "Train_set" for parent in path.parents):
            label = find_label(path)
            if label is None:
                continue
            filename = normalize_filename(path, used_train_names)
            train_files.append((path, label, filename))
        elif any(parent.name in {"Test_set", "Test-set-tamil", "Test_set_mal"} for parent in path.parents):
            filename = normalize_filename(path, used_test_names)
            test_files.append((path, filename))

    return train_files, test_files


def copy_files(train_files, test_files) -> None:
    TRAIN_ROOT.mkdir(parents=True, exist_ok=True)
    TEST_ROOT.mkdir(parents=True, exist_ok=True)

    for source_path, _, filename in train_files:
        target_path = TRAIN_ROOT / filename
        shutil.copy2(source_path, target_path)

    for source_path, filename in test_files:
        target_path = TEST_ROOT / filename
        shutil.copy2(source_path, target_path)


def write_labels(train_files) -> None:
    if LABELS_PATH.exists() and not BACKUP_LABELS_PATH.exists():
        LABELS_PATH.rename(BACKUP_LABELS_PATH)
        print(f"Backed up existing labels to: {BACKUP_LABELS_PATH}")

    rows = [{"file_name": filename, "label": label} for _, label, filename in train_files]
    pd.DataFrame(rows).to_csv(LABELS_PATH, index=False)
    print(f"Wrote {len(rows)} rows to {LABELS_PATH}")


def main() -> None:
    train_files, test_files = collect_audio_files()

    if not train_files:
        raise SystemExit("No train WAV files found in nested dataset directories.")

    if not test_files:
        print("Warning: no test WAV files were detected. Continuing with train-only preparation.")

    copy_files(train_files, test_files)
    write_labels(train_files)

    print(f"Prepared {len(train_files)} train files in {TRAIN_ROOT}")
    print(f"Prepared {len(test_files)} test files in {TEST_ROOT}")


if __name__ == "__main__":
    main()
