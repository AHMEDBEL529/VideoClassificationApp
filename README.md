# VideoClassificationApp

A Streamlit web application for human action recognition in videos using a **ConvLSTM (CNN + LSTM)** deep learning model trained on UCF50 action classes.

**Demo video:** https://youtu.be/j1tdHsOmCng

## Supported Action Classes

- `WalkingWithDog`
- `TaiChi`
- `Swing`
- `HorseRace`

## Project Structure

```text
.
├── app.py                                                                                    # Streamlit web application
├── Video_classification_using_CNN_+_LSTM.ipynb                                               # Training & evaluation notebook
├── convlstm_model___Date_Time_2022_06_04__01_11_42___Loss_0.8462830781936646___Accuracy_0.76.h5  # Pretrained ConvLSTM model
├── VideoSample/
│   └── videoplayback.mp4                                                                     # Sample video for testing
└── requirements.txt                                                                          # Python dependencies
```

## Prerequisites

- Python 3.9+
- **`ffmpeg`** installed and available on your `PATH` (used to transcode OpenCV's `mp4v` output into H.264 for HTML5 playback in Streamlit):
  - **Ubuntu/Debian:** `sudo apt install -y ffmpeg`
  - **macOS:** `brew install ffmpeg`
  - **Windows:** `winget install Gyan.FFmpeg`

## Quick Start

```bash
git clone https://github.com/AHMEDBEL529/VideoClassificationApp.git
cd VideoClassificationApp

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

Upload a video (for example, `VideoSample/videoplayback.mp4`) and click **Classify The Video**.

> To use a custom trained model instead of the bundled `.h5` file, set the `MODEL_PATH` environment variable before running Streamlit.
