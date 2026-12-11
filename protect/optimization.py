import torch
import numpy as np


def project_perturbation(delta, epsilon=0.25):
    """Project values into the permitted range."""

    if epsilon <= 0:
        raise ValueError("Epsilon must be positive.")

    return torch.clamp(delta, -epsilon, epsilon)


def apply_blue_perturbation(frames, delta):
    """Apply a blue-channel perturbation to RGB tensors."""

    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError("Expected NCHW RGB frames.")

    if delta.shape[-2:] != frames.shape[-2:]:
        raise ValueError("Spatial dimensions must match.")

    blue = torch.clamp(
        frames[:, 2:3] + delta, 0.0, 1.0
    )

    return torch.cat(
        [frames[:, 0:2], blue], dim=1
    )
def validate_video_quality(original, modified, lpips_model=None):
    """Evaluate source-video quality and pixel constraints."""

    from protect.losses import quality_report

    if original.shape != modified.shape:
        raise ValueError("Video shapes must match.")

    if not torch.isfinite(modified).all():
        raise ValueError("Non-finite pixel values detected.")

    if modified.min() < 0 or modified.max() > 1:
        raise ValueError("Pixels outside valid range.")

    report = quality_report(
        original, modified, lpips_model
    )

    return {
        name: value.detach().cpu().item()
        for name, value in report.items()
    }
