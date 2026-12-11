import cv2
import numpy as np
from pathlib import Path


def load_video(video_path):
    """Load video frames as normalized RGB arrays."""

    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Convert OpenCV BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Normalize pixel values to [0, 1]
            frame = frame.astype(np.float32) / 255.0

            frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise ValueError("No video frames extracted.")

    return np.stack(frames), fps


def sample_tuning_frames(frames, num_frames=6):
    """Select the initial frames for optimization."""

    if num_frames <= 0:
        raise ValueError("Number of frames must be positive.")

    if len(frames) < num_frames:
        raise ValueError("Insufficient tuning frames.")

    return frames[:num_frames].copy()
