import cv2
import numpy as np


def high_frequency_mask(frame, sigma=1.0, xi=1e-8):
    """Extract normalized high-frequency information
    from the blue channel of an RGB frame.
    """

    # Extract blue channel
    blue = frame[:, :, 2].astype(np.float32)

    # Apply Gaussian smoothing
    blurred = cv2.GaussianBlur(
        blue, (0, 0), sigmaX=sigma
    )

    # Calculate high-frequency residual
    residual = np.abs(blue - blurred)

    # Normalize to [0, 1]
    mask = residual / (residual.max() + xi)

    return mask.astype(np.float32)
def extract_patches(mask, patch_size=96, stride=32):
    """Extract overlapping patches and calculate their scores."""

    height, width = mask.shape
    patches = []

    for y in range(0, height - patch_size + 1, stride):
        for x in range(0, width - patch_size + 1, stride):

            patch = mask[
                y:y + patch_size,
                x:x + patch_size
            ]

            score = float(np.mean(patch))

            patches.append((y, x, score))

    return patches


def select_patches(patches, ratio=0.8):
    """Select patches with the highest frequency scores."""

    if not 0 < ratio <= 1:
        raise ValueError("Ratio must be in (0, 1].")

    ranked = sorted(
        patches,
        key=lambda p: p[2],
        reverse=True
    )

    count = int(len(ranked) * ratio)

    return ranked[:count]
def periodic_pattern(patch_size=96, period=2.0,
                     phase=0.0):
    """Generate a local sinusoidal stripe pattern."""

    if patch_size <= 0 or period <= 0:
        raise ValueError("Invalid patch size or period.")

    u = np.arange(patch_size, dtype=np.float32)

    stripe = np.sin(
        (2 * np.pi / period) * u + phase
    )

    pattern = np.tile(stripe, (patch_size, 1))

    return pattern.astype(np.float32)
def build_prior(frame, sigma=1.0,
                patch_size=96, stride=32,
                period=2.0, ratio=0.8,
                seed=42):
    """Construct the initial structured spatial prior."""

    mask = high_frequency_mask(frame, sigma=sigma)

    patches = extract_patches(
        mask, patch_size, stride
    )

    selected = select_patches(patches, ratio)

    height, width = mask.shape

    prior = np.zeros(
        (height, width), dtype=np.float32
    )

    weights = np.zeros_like(prior)

    rng = np.random.default_rng(seed)

    # Smooth overlapping patch boundaries
    window = np.outer(
        np.hanning(patch_size),
        np.hanning(patch_size)
    ).astype(np.float32)

    for y, x, score in selected:

        phase = rng.uniform(0, 2 * np.pi)

        pattern = periodic_pattern(
            patch_size, period, phase
        )

        region = np.s_[
            y:y + patch_size,
            x:x + patch_size
        ]

        prior[region] += pattern * window
        weights[region] += window

    # Normalize overlapping regions
    prior = np.divide(
        prior,
        weights,
        out=np.zeros_like(prior),
        where=weights > 1e-8
    )

    # Apply texture weighting
    prior *= mask

    return prior.astype(np.float32)
