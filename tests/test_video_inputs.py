import numpy as np
import torch

from protect.video import (
    load_video,
    sample_tuning_frames
)

from protect.face_mask import (
    generate_face_mask,
    allocate_perturbation
)

from protect.perturbation import build_prior


def main():

    frames, fps = load_video(
        "data/processed/clip_001.mp4"
    )

    tuning = sample_tuning_frames(frames, 6)

    targets = []
    masks = []

    for frame in tuning:

        mask = generate_face_mask(frame)
        prior = build_prior(frame)

        target = allocate_perturbation(
            prior, mask
        )

        targets.append(target)
        masks.append(mask)

    frames_tensor = torch.from_numpy(
        tuning
    ).permute(0, 3, 1, 2).contiguous().float()

    targets_tensor = torch.from_numpy(
        np.stack(targets)
    ).unsqueeze(1).float()

    masks_tensor = torch.from_numpy(
        np.stack(masks)
    ).unsqueeze(1).float()

    assert torch.isfinite(frames_tensor).all()
    assert torch.isfinite(targets_tensor).all()
    assert torch.isfinite(masks_tensor).all()

    print("FPS:", fps)
    print("Tuning frames:", frames_tensor.shape)
    print("Structured targets:", targets_tensor.shape)
    print("Face masks:", masks_tensor.shape)

    print("Target minimum:", targets_tensor.min().item())
    print("Target maximum:", targets_tensor.max().item())

    print("Video input integration: PASS")


if __name__ == "__main__":
    main()
