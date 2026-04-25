import pandas as pd
from pathlib import Path
import shutil

# Load original label files
tamil_df = pd.read_csv('dataset/Tamil_GT.xlsx - tam.csv')
malayalam_df = pd.read_csv('dataset/Malayalam_GT.xlsx - mal.csv')
malayalam_df = malayalam_df.rename(columns={'Label': 'label'})

# Create mapping from original filename to label
label_map = {}

# Tamil files
for _, row in tamil_df.iterrows():
    original_name = row['filename']
    label = 'Depressed' if row['label'] == 'D' else 'Not Depressed'
    label_map[original_name] = label

# Malayalam files
for _, row in malayalam_df.iterrows():
    original_name = row['filename']
    label = 'Depressed' if row['label'] == 'D' else 'Not Depressed'
    label_map[original_name] = label

print(f'Created label mapping for {len(label_map)} files')

# Now I need to find the original file paths and map them to organized names
# Let's recreate the logic from prepare_dataset.py

DATASET_ROOT = Path("dataset")
TRAIN_ROOT = DATASET_ROOT / "train"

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

# Collect original file paths and their organized names
original_to_organized = {}
used_train_names = set()

for path in sorted(DATASET_ROOT.rglob("*.wav")):
    if TRAIN_ROOT in path.parents:
        continue

    if any(parent.name == "Train_set" for parent in path.parents):
        filename = normalize_filename(path, used_train_names)
        original_to_organized[path.name] = filename

print(f'Mapped {len(original_to_organized)} original files to organized names')

# Now create labels using the mapping
labels_data = []
for original_name, organized_name in original_to_organized.items():
    if original_name in label_map:
        labels_data.append({
            'file_name': organized_name,
            'label': label_map[original_name]
        })
    else:
        print(f'Warning: {original_name} not found in label map')

# Save new labels
df = pd.DataFrame(labels_data)
df.to_csv('dataset/train_labels_corrected.csv', index=False)
print(f'\nSaved {len(df)} corrected labels to dataset/train_labels_corrected.csv')

# Check distribution
print('\nCorrected label distribution:')
print(df['label'].value_counts())