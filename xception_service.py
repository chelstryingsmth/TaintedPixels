import sys
from functools import lru_cache

import cv2
import numpy as np
import torch

from local_paths import WORK_ROOT
from eval.detect import extract_video_frames


ARCH_ROOT = WORK_ROOT / "FaceForensics-official/classification"

WEIGHTS = (
    WORK_ROOT
    / "restored/taintedpixels/models/xception_c40"
    / "xception_c40_weights.npz"
)


@lru_cache(maxsize=1)
def load_xception(device):
    sys.path.insert(0, str(ARCH_ROOT))

    from network.xception import Xception

    model = Xception(num_classes=2)

    if not hasattr(model, "last_linear"):
        model.last_linear = model.fc
        del model.fc

    state = {}

    with np.load(WEIGHTS, allow_pickle=False) as weights:
        assert len(weights.files) == 276

        for key in weights.files:
            value = weights[key]

            if not np.isfinite(value).all():
                raise ValueError("Invalid model weights")

            state[key.removeprefix("model.")] = (
                torch.from_numpy(value.copy())
            )

    model.load_state_dict(state, strict=True)

    return model.to(device).eval()


def run_xception(video_path, device, num_frames=20, batch_size=8):

    frames = extract_video_frames(video_path, num_frames)

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    if cascade.empty():
        raise RuntimeError("Face detector failed to load")

    crops = []

    for frame in frames:
        rgb = np.asarray(frame.convert("RGB"))

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40),
        )

        if len(faces) == 0:
            continue

        x, y, w, h = max(
            faces,
            key=lambda box: box[2] * box[3]
        )

        margin = int(max(w, h) * 0.2)

        x1 = max(0, x - margin)
        y1 = max(0, y - margin)

        x2 = min(rgb.shape[1], x + w + margin)
        y2 = min(rgb.shape[0], y + h + margin)

        crop = rgb[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        crop = cv2.resize(
            crop,
            (299, 299),
            interpolation=cv2.INTER_LINEAR
        )

        crops.append(crop)

    if not crops:
        raise ValueError(
            "Xception could not detect a face in any sampled frame."
        )

    model = load_xception(device)

    scores = []

    with torch.inference_mode():
        for start in range(0, len(crops), batch_size):

            images = np.stack(
                crops[start:start + batch_size]
            )

            batch = torch.from_numpy(images).permute(
                0, 3, 1, 2
            ).to(device).float()

            batch = batch / 127.5 - 1.0

            logits = model(batch)

            if not torch.isfinite(logits).all():
                raise RuntimeError("Invalid Xception output")

            probabilities = torch.softmax(
                logits, dim=1
            )[:, 1]

            scores.extend(probabilities.cpu().tolist())

    mean_score = float(np.mean(scores))

    return {
        "detector": "xception-c40",
        "device": str(device),
        "frames_tested": len(scores),
        "frames_available": len(frames),
        "faces_detected": len(crops),
        "face_coverage": len(crops) / len(frames),
        "mean_fake_score": mean_score,
        "fake_rate": float(
            np.mean(np.asarray(scores) >= 0.5)
        ),
        "frame_scores": scores,
        "threshold": 0.5,
        "prediction": (
            "Fake detected"
            if mean_score >= 0.5
            else "Below detection threshold"
        ),
        "warning": (
            "Experimental detector with limited validation accuracy. "
            "Scores do not establish authenticity."
        ),
    }
