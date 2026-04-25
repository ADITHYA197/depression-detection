# Audio-based Depression Detection System

This project provides tools to train and predict depression from audio (WAV) files. It includes two different approaches:
1. A **Fast Machine Learning Classifier** using Random Forest and MFCC features.
2. A **Deep Learning Pipeline** fine-tuning a pre-trained `Wav2Vec2` model.

## Setup

1. **Activate the Virtual Environment:**
   ```powershell
   .\.venv\Scripts\activate
   ```

2. **Install Dependencies:**
   ```powershell
   pip install librosa pandas numpy scikit-learn torch transformers matplotlib joblib soundfile tqdm
   ```

3. **Prepare Dataset:**
   Ensure your raw data is placed inside the `dataset/` directory, then run:
   ```powershell
   python prepare_dataset.py
   ```
   This script will organize your files into `train` and `test` directories and generate the necessary label CSV files.

---

## 🚀 1. Fast Classifier (Recommended for CPUs)
This approach uses a Random Forest classifier trained on MFCC audio features. It is significantly faster to train and does not require a GPU.

**To train the model:**
```powershell
python fast_depression_classifier.py
```

**To make predictions on new audio files:**
```powershell
python predict_depression.py
```
*(You will be prompted to type the path to any WAV file to get a prediction).*

---

## 🧠 2. Deep Learning Pipeline (Wav2Vec2)
This approach uses a massive, pre-trained transformer model from Hugging Face (`facebook/wav2vec2-base`). While highly accurate, it is very slow on a CPU. It is highly recommended to run this on a machine with a dedicated GPU.

**To train the deep learning model:**
```powershell
python depression_pipeline.py
```

---

## 📁 Project Structure
- `prepare_dataset.py`: Organizes the dataset and creates `train_labels.csv`.
- `fast_depression_classifier.py`: Trains the fast Random Forest model.
- `predict_depression.py`: Interactive script to predict depression on new audio files using the fast model.
- `depression_pipeline.py`: Trains the Wav2Vec2 deep learning model.
- `output/`: Directory where trained models, scalers, predictions, and charts are saved automatically.
