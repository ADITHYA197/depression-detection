import os
import numpy as np
import pandas as pd
import librosa
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

# Configuration
DATA_DIR = Path("dataset")
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
LABELS_PATH = DATA_DIR / "train_labels.csv"
OUTPUT_DIR = Path("output")
MODEL_PATH = OUTPUT_DIR / "depression_model.pkl"
SCALER_PATH = OUTPUT_DIR / "scaler.pkl"
PREDICTIONS_PATH = OUTPUT_DIR / "test_predictions.csv"

def extract_features(file_path, max_length=10):
    """Extract MFCC features from audio file"""
    try:
        # Load audio
        y, sr = librosa.load(file_path, sr=16000, duration=max_length)

        # Extract MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

        # Pad or truncate to fixed length
        target_length = int(13 * max_length * sr / 512)  # MFCC frames
        if mfccs.shape[1] < target_length:
            mfccs = np.pad(mfccs, ((0, 0), (0, target_length - mfccs.shape[1])), mode='constant')
        else:
            mfccs = mfccs[:, :target_length]

        # Flatten for classifier
        return mfccs.flatten()
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def load_data():
    """Load training data and extract features"""
    print("Loading training data...")

    df = pd.read_csv(LABELS_PATH)
    features = []
    labels = []

    for _, row in df.iterrows():
        file_path = TRAIN_DIR / row['file_name']
        if not file_path.exists():
            print(f"Warning: missing file {file_path}")
            continue
        feature = extract_features(file_path)
        if feature is not None:
            features.append(feature)
            label_value = str(row['label']).strip().upper()
            labels.append(1 if label_value in ['D', 'DEPRESSED'] else 0)

    return np.array(features), np.array(labels)

def train_model(X_train, y_train, X_val, y_val):
    """Train Random Forest model"""
    print("Training model...")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_val_scaled)
    accuracy = accuracy_score(y_val, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_val, y_pred, average='binary', zero_division=0)

    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 score: {f1:.4f}")

    return model, scaler

def predict_test_files(model, scaler):
    """Generate predictions for test files"""
    print("Generating test predictions...")

    predictions = []
    test_files = list(TEST_DIR.glob("*.wav"))

    for file_path in test_files:
        feature = extract_features(file_path)
        if feature is not None:
            feature_scaled = scaler.transform([feature])
            prediction = model.predict(feature_scaled)[0]
            confidence = max(model.predict_proba(feature_scaled)[0])

            predictions.append({
                'file_name': file_path.name,
                'prediction': 'Depressed' if prediction == 1 else 'Not Depressed',
                'score': float(confidence)
            })

    return pd.DataFrame(predictions)

def main():
    # Create output directory
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load and split data
    X, y = load_data()
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    # Train model
    model, scaler = train_model(X_train, y_train, X_val, y_val)

    # Save model and scaler
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Model saved to {MODEL_PATH}")
    print(f"Scaler saved to {SCALER_PATH}")

    # Generate test predictions
    predictions_df = predict_test_files(model, scaler)
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Test predictions saved to {PREDICTIONS_PATH}")
    print(f"Generated predictions for {len(predictions_df)} test files")

if __name__ == "__main__":
    main()