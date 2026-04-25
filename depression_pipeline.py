import math
from pathlib import Path
from typing import Dict, List
import os
import logging

import librosa
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
import transformers
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
from tqdm import tqdm



# Suppress all transformers verbose output including model load reports
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
transformers.logging.set_verbosity_error()
logging.getLogger("transformers").setLevel(logging.ERROR)


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "dataset"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
LABELS_PATH = DATA_DIR / "train_labels.csv"
OUTPUT_DIR = ROOT_DIR / "output"
MODEL_NAME = "facebook/wav2vec2-base"
SAMPLE_RATE = 16000
MAX_DURATION_SECONDS = 10
MAX_LENGTH = SAMPLE_RATE * MAX_DURATION_SECONDS
BATCH_SIZE = 1
NUM_EPOCHS = 1
LEARNING_RATE = 2e-5
RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_train_labels(labels_path: Path) -> pd.DataFrame:
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing train labels: {labels_path}")

    df = pd.read_csv(labels_path)
    if "filename" in df.columns and "file_name" not in df.columns:
        df = df.rename(columns={"filename": "file_name"})

    if "file_name" not in df.columns or "label" not in df.columns:
        raise ValueError(
            f"Expected columns file_name,label in {labels_path}; got {list(df.columns)}"
        )

    df = df.copy()
    df["file_name"] = df["file_name"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df["label_id"] = df["label"].map({"D": 1, "DEPRESSED": 1, "ND": 0, "NOT DEPRESSED": 0, "NOT_DEPRESSED": 0})
    if df["label_id"].isna().any():
        missing = df[df["label_id"].isna()]["label"].unique().tolist()
        raise ValueError(f"Unknown label values found: {missing}")

    df["audio_path"] = df["file_name"].apply(lambda name: TRAIN_DIR / name)
    missing_files = df[~df["audio_path"].apply(lambda p: p.exists())]
    if not missing_files.empty:
        raise FileNotFoundError(
            f"Missing train audio files: {missing_files['file_name'].tolist()[:20]}"
        )

    return df


def load_audio(path: Path) -> np.ndarray:
    speech, sr = librosa.load(path, sr=SAMPLE_RATE)
    if len(speech) > MAX_LENGTH:
        speech = speech[:MAX_LENGTH]
    elif len(speech) < MAX_LENGTH:
        speech = np.pad(speech, (0, MAX_LENGTH - len(speech)), mode="constant")
    return speech


class SpeechDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, feature_extractor: Wav2Vec2FeatureExtractor, is_train: bool = True):
        self.rows = rows.reset_index(drop=True)
        self.feature_extractor = feature_extractor
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows.iloc[idx]
        speech = load_audio(row["audio_path"])
        inputs = self.feature_extractor(speech, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        item = {
            "input_values": inputs.input_values.squeeze(0),
        }
        # Create attention mask (all 1s for wav2vec2)
        seq_length = inputs.input_values.shape[-1]
        item["attention_mask"] = torch.ones(seq_length, dtype=torch.long)
        if self.is_train:
            item["labels"] = torch.tensor(int(row["label_id"]), dtype=torch.long)
        return item


def get_dataloader(dataset: Dataset, batch_size: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_epoch(model, dataloader, optimizer):
    model.train()
    losses = []

    for batch in tqdm(dataloader, desc="Training"):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())

    return float(np.mean(losses))


def evaluate(model, dataloader):
    model.eval()
    preds: List[int] = []
    labels: List[int] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            labels.extend(batch["labels"].tolist())
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(**batch)
            logits = outputs.logits.detach().cpu().numpy()
            preds.extend(np.argmax(logits, axis=-1).tolist())

    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "preds": preds,
        "labels": labels,
    }


def build_test_dataset(feature_extractor: Wav2Vec2FeatureExtractor) -> list[Path]:
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Missing test directory: {TEST_DIR}")
    return sorted(TEST_DIR.glob("*.wav"))


def plot_confusion_matrix(labels: List[int], preds: List[int], output_path: Path) -> None:
    """Generate and save confusion matrix visualization."""
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix - Validation Set', fontsize=14, fontweight='bold')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Not Depressed', 'Depressed'])
    plt.yticks(tick_marks, ['Not Depressed', 'Depressed'])
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12, fontweight='bold')
    
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to: {output_path}")


def plot_metrics_bar_chart(metrics: Dict, output_path: Path) -> None:
    """Generate and save bar chart for validation metrics."""
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metric_values = [
        metrics['accuracy'],
        metrics['precision'],
        metrics['recall'],
        metrics['f1']
    ]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(metric_names, metric_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'], alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.ylim(0, 1.0)
    plt.ylabel('Score', fontsize=12, fontweight='bold')
    plt.title('Validation Metrics - Depression Classification', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved metrics bar chart to: {output_path}")


def predict_test(model, feature_extractor: Wav2Vec2FeatureExtractor, test_files: List[Path]) -> pd.DataFrame:
    model.eval()
    rows = []

    with torch.no_grad():
        for test_path in tqdm(test_files, desc="Predicting Test Set"):
            speech = load_audio(test_path)
            inputs = feature_extractor(speech, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            outputs = model(**inputs)
            logits = outputs.logits.detach().cpu().numpy()[0]
            prediction_id = int(np.argmax(logits))
            prediction = model.config.id2label[prediction_id]
            rows.append({"file_name": test_path.name, "prediction": prediction, "score": float(np.max(torch.softmax(torch.tensor(logits), dim=-1).numpy()))})

    return pd.DataFrame(rows)


def main() -> None:
    set_seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {DEVICE}")
    print("Loading labels...")
    labels_df = load_train_labels(LABELS_PATH)

    train_df, val_df = train_test_split(
        labels_df,
        test_size=0.1,
        random_state=RANDOM_SEED,
        stratify=labels_df["label_id"],
    )

    print(f"Train rows: {len(train_df)}, Validation rows: {len(val_df)}")

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        problem_type="single_label_classification",
        label2id={"Not Depressed": 0, "Depressed": 1},
        id2label={0: "Not Depressed", 1: "Depressed"},
        ignore_mismatched_sizes=True,
    )
    model.to(DEVICE)

    train_dataset = SpeechDataset(train_df, feature_extractor, is_train=True)
    val_dataset = SpeechDataset(val_df, feature_extractor, is_train=True)
    train_loader = get_dataloader(train_dataset, BATCH_SIZE, shuffle=True)
    val_loader = get_dataloader(val_dataset, BATCH_SIZE, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        train_loss = train_epoch(model, train_loader, optimizer)
        print(f"  train_loss: {train_loss:.4f}")

        metrics = evaluate(model, val_loader)
        print(
            f"  val_accuracy: {metrics['accuracy']:.4f}"
            f" val_precision: {metrics['precision']:.4f}"
            f" val_recall: {metrics['recall']:.4f}"
            f" val_f1: {metrics['f1']:.4f}"
        )
    
    # Generate confusion matrix and metrics visualization
    print("\nGenerating visualizations...")
    plot_confusion_matrix(metrics['labels'], metrics['preds'], OUTPUT_DIR / "confusion_matrix.png")
    plot_metrics_bar_chart(metrics, OUTPUT_DIR / "metrics_bar_chart.png")

    model_save_path = OUTPUT_DIR / "wav2vec2_depression"
    model.save_pretrained(model_save_path)
    feature_extractor.save_pretrained(model_save_path)
    print(f"Saved trained model to: {model_save_path}")

    test_files = build_test_dataset(feature_extractor)
    predictions = predict_test(model, feature_extractor, test_files)
    predictions_path = OUTPUT_DIR / "test_predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    print(f"Saved test predictions to: {predictions_path}")

if __name__ == "__main__":
    main()
