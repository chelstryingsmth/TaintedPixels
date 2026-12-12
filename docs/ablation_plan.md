# TaintedPixels Ablation Study

## Objective

Evaluate the contribution of individual protection
components to visual quality and protection effectiveness.

## Experimental Groups

- E0: Original video
- E1: Re-encoded control video
- E2: Full protection method
- E3: Without face-aware allocation
- E4: Without structured prior
- E5: Without motion-aware processing
- E6: Without visibility constraints

## Evaluation Metrics

Visual quality:
- PSNR
- SSIM
- V-LPIPS

Detection performance:
- Fake detection rate
- Mean fake confidence
- ROC-AUC
- Average precision

Computational performance:
- Processing time

## Controlled Variables

- Same original videos
- Same driving audio
- Same MuseTalk configuration
- Same detector models
- Same video resolution and frame rate

## Status

E0 and E1 are available for baseline evaluation.

E2-E6 are pending implementation and experimental
validation.

No experimental results should be reported before
the corresponding experiments are completed.
