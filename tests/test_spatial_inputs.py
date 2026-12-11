import numpy as np

from protect.video import load_video
from protect.face_mask import generate_face_mask
from protect.perturbation import build_prior


def main():
    frames, fps = load_video(
        "data/processed/clip_001.mp4"
    )

    frame = frames[0]

    mask = generate_face_mask(frame)
    prior = build_prior(frame)

    assert mask.shape == frame.shape[:2]
    assert prior.shape == mask.shape

    assert np.isfinite(mask).all()
    assert np.isfinite(prior).all()

    assert mask.min() >= 0
    assert mask.max() <= 1
    assert mask.max() > 0

    print("Frame shape:", frame.shape)
    print("Face mask shape:", mask.shape)
    print("Prior shape:", prior.shape)
    print("Face mask range:", mask.min(), mask.max())
    print("Prior range:", prior.min(), prior.max())
    print("Spatial input checks passed.")


if __name__ == "__main__":
    main()
