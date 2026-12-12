# TaintedPixels Reproduction

## Project Overview

This project investigates proactive video protection
against deepfake manipulation based on TaintedPixels.

## Development Status

- Video loading: Implemented
- Face-aware masking: Implemented
- Structured prior: Implemented
- Individual loss functions: Implemented
- Optimization constraints: Implemented
- Optical flow: Implemented
- Video export: Implemented
- CLI: Implemented
- Full protection optimizer: In development
- Protection effectiveness: Not yet evaluated

## Environment

- Python 3.10 or later
- PyTorch
- torchvision
- OpenCV
- FFmpeg

## Installation

Install PyTorch and torchvision appropriate for
your CPU or CUDA environment.

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python -m protect.run --input input.mp4 --output outputs/result.mp4 --config configs/default.yaml
```

## Input Format

- MP4 video
- RGB frames
- Recommended resolution: 512 x 512
- Recommended frame rate: 25 FPS
- Separate driving audio for MuseTalk

## Output Format

- MP4 video
- JSON processing report

## Current Limitations

The CLI currently performs passthrough processing.

The full optimization objective and motion-aware
protection deployment remain under development.

Current outputs must not be treated as protected
videos for the main experiments.

## Development Branch

chel/protection
