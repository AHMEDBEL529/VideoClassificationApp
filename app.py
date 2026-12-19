from collections import deque
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model

# Default model bundled in the repository (override with MODEL_PATH env var if needed)
REPO_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = (
    REPO_DIR
    / "convlstm_model___Date_Time_2022_06_04__01_11_42___Loss_0.8462830781936646___Accuracy_0.76.h5"
)
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

# Frame dimensions and sequence length expected by the trained ConvLSTM model
IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64
CLASSES_LIST = ["WalkingWithDog", "TaiChi", "Swing", "HorseRace"]
SEQUENCE_LENGTH = 20


@st.cache_resource
def get_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at '{model_path}'. "
            "Set the MODEL_PATH environment variable or keep the default .h5 file in the repository root."
        )
    return load_model(str(model_path))


def predict_on_video(video_file_path: str, output_file_path: str, sequence_length: int) -> None:
    """Perform action recognition on a video and overlay predicted class labels onto each frame."""
    loaded_model = get_model(MODEL_PATH)
    video_reader = cv2.VideoCapture(video_file_path)

    original_video_width = int(video_reader.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_video_height = int(video_reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video_reader.get(cv2.CAP_PROP_FPS) or 25.0

    video_writer = cv2.VideoWriter(
        output_file_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (original_video_width, original_video_height),
    )

    frames_queue = deque(maxlen=sequence_length)
    predicted_class_name = ""

    try:
        while video_reader.isOpened():
            ok, frame = video_reader.read()
            if not ok:
                break

            resized_frame = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
            normalized_frame = resized_frame / 255.0
            frames_queue.append(normalized_frame)

            if len(frames_queue) == sequence_length:
                predicted_labels_probabilities = loaded_model.predict(
                    np.expand_dims(frames_queue, axis=0), verbose=0
                )[0]
                predicted_label = int(np.argmax(predicted_labels_probabilities))
                predicted_class_name = CLASSES_LIST[predicted_label]

            cv2.putText(
                frame,
                predicted_class_name,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            video_writer.write(frame)
    finally:
        video_reader.release()
        video_writer.release()


def transcode_to_h264(input_path: Path, output_path: Path) -> None:
    """Re-encode OpenCV's mp4v output to H.264 so HTML5 browsers can play it in Streamlit."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-vcodec",
            "libx264",
            "-f",
            "mp4",
            str(output_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def main() -> None:
    st.title("Video Classification Web App")
    st.caption(f"Supported action classes: {', '.join(CLASSES_LIST)}")

    uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "mpeg"])
    if uploaded_file is None:
        st.info("Upload a short video file (or try `VideoSample/videoplayback.mp4`) to run classification.")
        return

    st.success(f"Uploaded `{uploaded_file.name}`")

    if st.button("Classify The Video"):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_video_path = tmp_path / Path(uploaded_file.name).name
            raw_output_path = tmp_path / f"{input_video_path.stem}_raw.mp4"
            h264_output_path = tmp_path / f"{input_video_path.stem}_h264.mp4"

            input_video_path.write_bytes(uploaded_file.getbuffer())

            with st.spinner("Running ConvLSTM inference on video frames..."):
                predict_on_video(str(input_video_path), str(raw_output_path), SEQUENCE_LENGTH)
                transcode_to_h264(raw_output_path, h264_output_path)

            st.success("Classification complete!")
            st.video(h264_output_path.read_bytes())


if __name__ == "__main__":
    main()
