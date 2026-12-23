# Speech Emotion Recognition

A deep-learning project for recognizing emotions from speech audio and written text. This repository is based on the uploaded `DL_PBL_FINAL.ipynb` notebook.

## Project modules

### Audio emotion recognition
- Downloads the Kaggle Speech Emotion Recognition English dataset with KaggleHub.
- Loads WAV audio, using up to 3 seconds starting at 0.5 seconds.
- Extracts Mel spectrograms and converts them to decibel scale.
- Uses each WAV file's parent folder name as its emotion label.
- Encodes labels and creates an 80/20 train/test split.
- Trains a CNN with two convolution/max-pooling blocks, a 128-unit dense layer, dropout, and softmax output.
- Evaluates and saves the trained model and emotion labels.

### Text emotion recognition
- Uses Hugging Face model `j-hartmann/emotion-english-distilroberta-base`.
- Accepts a sentence and prints its predicted emotion and confidence.
- Type `exit` to stop.

## Repository structure

```text
Speech-Emotion-Recognition/
├── notebooks/
│   └── DL_PBL_FINAL.ipynb
├── src/
│   ├── audio_emotion.py
│   └── text_emotion.py
├── models/
│   └── .gitkeep
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

## Requirements

Python 3.10 or 3.11 recommended. An internet connection is needed for the Kaggle dataset and pretrained Hugging Face model.

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/Speech-Emotion-Recognition.git
cd Speech-Emotion-Recognition
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Run audio emotion recognition

```bash
python src/audio_emotion.py
```

Dataset identifier: `dmitrybabko/speech-emotion-recognition-en`

KaggleHub may require Kaggle authentication depending on your environment. Configure Kaggle access if the download is denied. The model is saved to `models/audio_emotion_cnn.keras`, with class names in `models/emotion_classes.npy`.

## Run text emotion recognition

```bash
python src/text_emotion.py
```

The pretrained model may download automatically on the first run.

## Run the original notebook

Open `notebooks/DL_PBL_FINAL.ipynb` in Google Colab, Jupyter Notebook, or JupyterLab and execute the cells in order. The original uploaded notebook is preserved in this repository.

## Notes and limitations

- The label is inferred from the parent directory name of each WAV file. Verify that this matches the dataset's folder structure.
- The original notebook uses a random 80/20 split without a fixed seed, so results can vary.
- The original training configuration is 3 epochs and batch size 32; it is not claimed to be optimal.
- No accuracy result is hard-coded here. Run training to measure performance in your environment.
- For stronger evaluation, consider stratified and speaker-independent splits (if speaker IDs are available), plus a confusion matrix and precision/recall/F1.
- Dataset and pretrained model use are subject to their owners' licenses and terms.

## Technologies

Python, TensorFlow/Keras, Librosa, NumPy, Scikit-learn, KaggleHub, Hugging Face Transformers, PyTorch.

## Future improvements

- Add a web interface for audio upload and text input.
- Report confusion matrix and class-wise metrics.
- Compare CNN with other audio architectures.
- Add speaker-independent evaluation.
