import os
import numpy as np
import librosa
import joblib
from pathlib import Path

# Load the trained model and scaler
MODEL_PATH = "output/depression_model.pkl"
SCALER_PATH = "output/scaler.pkl"

def load_model():
    """Load the trained model and scaler"""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("❌ Model files not found! Run training first.")
        return None, None

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("✅ Model loaded successfully!")
    return model, scaler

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
        print(f"❌ Error processing {file_path}: {e}")
        return None

def predict_audio_file(file_path, model, scaler):
    """Predict depression from audio file"""
    # Extract features
    features = extract_features(file_path)
    if features is None:
        return None

    # Scale features
    features_scaled = scaler.transform([features])

    # Make prediction
    prediction = model.predict(features_scaled)[0]
    confidence = max(model.predict_proba(features_scaled)[0])

    result = "Depressed" if prediction == 1 else "Not Depressed"
    return result, confidence

def main():
    # Load model
    model, scaler = load_model()
    if model is None:
        return

    # Example usage
    print("\n🎤 Depression Detection System")
    print("=" * 40)

    # Test on existing test files
    test_dir = Path("dataset/test")
    if test_dir.exists():
        test_files = list(test_dir.glob("*.wav"))[:5]  # Show first 5 examples

        print(f"\n📊 Testing on {len(test_files)} sample files:\n")

        for file_path in test_files:
            result, confidence = predict_audio_file(str(file_path), model, scaler)
            if result:
                print(f"{file_path.name}: {result} ({confidence:.2f})")

    # Interactive prediction
    print("\nEnter path to audio file for prediction (or 'quit' to exit):")
    while True:
        file_path = input("\nAudio file path: ").strip()

        if file_path.lower() == 'quit':
            break

        if not os.path.exists(file_path):
            print("File not found!")
            continue

        if not file_path.lower().endswith('.wav'):
            print("Please provide a WAV file!")
            continue

        result, confidence = predict_audio_file(file_path, model, scaler)
        if result:
            print(f"{Path(file_path).name}: {result} ({confidence:.2f})")
        else:
            print("Could not process audio file!")

if __name__ == "__main__":
    main()