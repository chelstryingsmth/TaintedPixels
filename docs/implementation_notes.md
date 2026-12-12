# TaintedPixels Implementation Notes

## 1. Paper Reference

Can Tainted Pixels Expose Deepfake Videos?
Hu et al., 2026
https://arxiv.org/abs/2608.27492

## 2. Confirmed Hyperparameters

| Parameter | Value |
|---|---:|
| Prior amplitude (alpha) | 3.5 |
| Patch selection ratio | 0.8 |
| Gaussian sigma | 1.0 |
| Patch size | 96 x 96 |
| Initial stride | 32 |
| Initial stripe period | 2.0 |
| Perturbation bound (epsilon) | 0.25 |
| Disruption loss weight | 3.0 |
| Structural loss weight | 1.0 |
| Visibility loss weight | 1.0 |
| Initial face-region scale | 12 |
| Outside-face scale | 0.8 |
| Face mask smoothing sigma | 6.0 |
| Adam maximum steps | 120 |
| Adam learning rate | 0.009 |
| Tuning frames | First 6 frames |

Source: Section 4.1 and Appendix A, Table 4.

## 3. Unspecified Implementation Details

| Component | Missing Detail | Proposed Decision |
|---|---|---|
| Patch blending | Exact window function | Hann window |
| Random phase | Random seed | Fixed seed of 42 |
| Face landmarks | Specific model | MediaPipe Face Mesh |
| Face detector fallback | Specific detector | OpenCV detector |
| Optical flow | Specific algorithm | Farneback optical flow |
| Motion scaling | Exact gamma value | Configurable; pending tuning |
| LPIPS | Backbone and threshold | AlexNet; threshold pending |
| Stripe visibility | Exact auxiliary calculations | Implement and document approximations |
| Visibility budgets | Exact estimation procedure | Estimate from clean-frame statistics |
| Skin/white mask | Exact thresholds | Configurable soft mask |
| Coordinate descent | Search ranges and step sizes | Pending initial experiments |
| Numerical stability | Exact xi value | 1e-8 |
| Video encoding | Exact encoder settings | FFmpeg; settings agreed with Person B |
| Dataset preprocessing | Resolution, FPS and duration | Agree with Person B |

## 4. Implementation Principles

- Preserve the blue-channel-only restriction.
- Maintain pixel values within [0,1].
- Enforce the perturbation magnitude bound.
- Use source-video information for optimization.
- Keep all hyperparameters configurable.
- Record deviations from the original paper.
- Use reproducible random seeds.
- Test individual modules before integration.

## 5. Development Environment

Language: Python
Image processing: OpenCV and NumPy
Optimization: PyTorch
Perceptual evaluation: LPIPS
Video processing: FFmpeg
Configuration: YAML
Testing: Pytest

## 6. Current Limitations

The paper does not fully specify every auxiliary
visibility calculation or hyperparameter search range.

Our implementation may therefore require documented
approximations and experimental validation.

The proposed implementation decisions are preliminary
and may change during development.

No experimental results are available yet.
## Initial Module Validation

Date: 2026-12-11
Test video: RAVDESS clip_001.mp4

- Video loading: Passed
- RGB normalization: Passed
- Six-frame sampling: Passed
- Haar Cascade face detection: Passed
- Soft face mask generation: Passed
- High-frequency mask: Passed
- Patch extraction: 196 patches
- Patch selection: 156 patches
- Periodic pattern generation: Passed
- Structured prior generation: Passed
- Spatial input compatibility: Passed

## Remaining Validation

- Face detection across the full dataset
- Padding boundary effects
- Fidelity to the paper's mathematical formulation
- Visual quality evaluation
- Protection effectiveness

## Optimization Constraint Validation

- Adam optimizer: Passed
- Perturbation projection: Passed
- Video tensor shape preservation: Passed
- Red channel preservation: Passed
- Green channel preservation: Passed
- Blue channel modification: Passed
- Valid pixel range preservation: Passed

Remaining:
- Combined optimization objective
- Perturbation scaling verification
- Full optimization loop
- Protected video generation
## Real Video Input Integration

- Video loading: Passed
- Six tuning frames: Passed
- Tensor format conversion: Passed
- Structured target generation: Passed
- Face mask generation: Passed
- Loss module imports: Passed

Target range:
- Minimum: -16.6232
- Maximum: 14.4080

Remaining limitations:
- Perturbation scaling requires validation.
- Exact visibility objective requires verification.
- Full optimization and video export are pending.

## Reproduction Limitations

- Face masks use Haar Cascade detection.
- Stripe visibility currently uses a simplified diagnostic.
- Color-cast measurement uses global RGB statistics.
- Optical flow uses the Farneback method.
- Content-adaptive visibility budgets require validation.
- Perturbation scaling requires validation.
- Full protection optimization remains incomplete.
- Protection effectiveness has not yet been evaluated.

## LPIPS Validation

- Model: AlexNet
- LPIPS version: 0.1
- Pretrained weights: Successfully loaded
- Test score: 0.034465
- Validation: Passed