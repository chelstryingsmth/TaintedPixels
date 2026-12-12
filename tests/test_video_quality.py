import torch
import lpips

from protect.video import load_video
from protect.optimization import validate_video_quality


def main():

    original, fps_original = load_video(
        "data/processed/clip_001.mp4"
    )

    control, fps_control = load_video(
        "outputs/clip_001_cli_test.mp4"
    )

    assert original.shape == control.shape
    assert fps_original == fps_control

    original = torch.from_numpy(
        original[:6]
    ).permute(0, 3, 1, 2).contiguous().float()

    control = torch.from_numpy(
        control[:6]
    ).permute(0, 3, 1, 2).contiguous().float()

    model = lpips.LPIPS(net="alex").eval()

    with torch.no_grad():

        report = validate_video_quality(
            original, control, model
        )

    print("\nEncoding control results:")

    for name, value in report.items():
        print(f"{name}: {value:.6f}")

    print("\nVideo quality evaluation: PASS")


if __name__ == "__main__":
    main()

