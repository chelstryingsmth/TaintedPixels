# TaintedPixels — Facial Video Protection and Deepfake Detection

An academic engineering reproduction of **Can Tainted Pixels Expose Deepfake Videos?**, integrating a visibility-budgeted facial-video protection pipeline, controlled MuseTalk generation, forensic model evaluation, and a web research platform.

**Project team:** 王清香-1084 and 薛学刚-1085  
**Course:** Speech Recognition and Synthesis  
**Last updated:** 22 December 2026

> Research prototype, not a production deepfake detector. The implementation and source-quality experiments are complete at the reported scale, but the experiments do not establish that the protection consistently improves downstream deepfake detection.

## Contents

- [Research question and method](#research-question-and-method)
- [System architecture](#system-architecture)
- [Experimental results](#experimental-results)
- [Installation and model assets](#installation-and-model-assets)
- [Running the platform](#running-the-platform)
- [Huawei Cloud deployment](#huawei-cloud-deployment)
- [Reproducing experiments](#reproducing-experiments)
- [Troubleshooting](#troubleshooting)
- [Limitations and contributions](#limitations-and-contributions)

## Research question and method

The project asks whether small, structured modifications to a legitimate facial video can survive a manipulation pipeline and make the subsequently generated deepfake easier to detect, while preserving the appearance of the legitimate source.

Our implementation constructs a periodic blue-channel perturbation in high-frequency regions, allocates perturbation strength using a soft facial mask, optimizes a disruption/structure/visibility objective with projected Adam, and uses motion-dependent scaling for temporal processing. Pixel values and the perturbation budget are constrained during optimization. The implementation is an engineering-scale partial reproduction; exact equivalence to every mechanism and metric in the paper is not claimed.

The paired experiment uses corresponding source clips and the same driving audio:

```mermaid
flowchart TD
    A[Clean source video] --> B[MuseTalk generation]
    A --> C[TaintedPixels protection]
    C --> D[Protected source video]
    D --> E[MuseTalk generation]
    F[Same driving audio] --> B
    F --> E
    B --> G[Original-source forgery]
    E --> H[Protected-source forgery]
    G --> I[Detector and paired analysis]
    H --> I
    A --> J[Direct source-quality analysis]
    D --> J
```

Both generated outputs are manipulated videos. The protected source itself is not automatically a deepfake. An increased fake score or frame-level fake rate for the **protected-source forgery** would be consistent with the intended exposure mechanism, but does not by itself demonstrate effectiveness. A paired experiment, adequate controls and reliable detection are required.

## System architecture

| Component | Purpose |
|---|---|
| TaintedPixels | Generates a protected source MP4 with constrained perturbations |
| MuseTalk 1.5 | Generates talking-face outputs conditioned on audio; used for the offline experiments |
| NPR | Visual forensic detector |
| DeepFake Detector V2 | Visual forensic detector |
| LipFD | Experimental audio-visual forensic detector |
| Xception-c40 | Adapted FaceForensics++ visual detector using recovered pretrained weights and Haar face crops |
| FastAPI / Uvicorn | Upload, protection, detector and research endpoints |
| HTML/CSS/JavaScript | Overview, Protection, Detection and Research interface |
| systemd / Nginx | Persistent Linux web service and authenticated HTTPS reverse proxy |

### Repository layout

The application uses a flat source layout. Some runtime assets and experimental outputs are intentionally outside Git.

```text
TaintedPixels/
├── main.py
├── local_paths.py
├── detection_service.py
├── protection_service.py
├── lipfd_service.py
├── xception_service.py       # ECS integration branch
├── configs/
│   └── default.yaml
├── protect/                  # masks, losses, optimization, I/O, CLI
├── eval/                     # detectors and evaluation scripts
├── static/                   # web frontend
├── tests/
├── third_party/              # external code and weights, provision separately
├── docs/experimental_results/
├── windows_validation/
├── lipfd/
├── lipfd_independent/
├── deployment/              # ECS integration branch
├── requirements-windows-final.txt
├── requirements-musetalk-final.txt
└── start_windows.cmd
```

The experimental baseline was committed at `4125aa3` on `main`. The Linux deployment and Xception web integration were synchronized into an `ecs-deployment` worktree. Confirm that the branch was pushed or merged before attempting to clone it; this README describes the latest observed deployment rather than implying all changes are already on GitHub.

## Experimental results

### Datasets and protocols

| Study | Data | Purpose |
|---|---|---|
| RAVDESS paired generation | 25 source clips, 50 MuseTalk outputs; target 512×512, 25 FPS, 5 s | Compare original-source and protected-source forgeries |
| FaceForensics++ baseline | 20 authentic + 20 pre-existing Deepfakes c40 videos | Check detector discrimination; not a protection experiment |
| FF++ MuseTalk pilot | 5 pairs | Exploratory downstream protection validation |
| FF++ source-quality ablation | 4 clips × 4 configurations = 16 runs | Test individual protection modules and visual quality |
| FF++ official-test subset | 20 authentic + 20 manipulated videos, 20 sampled frames/video | Compare detector configurations at threshold 0.5 |

### Paired MuseTalk study (25 pairs)

| Detector | Original-source forgery | Protected-source forgery |
|---|---:|---:|
| NPR | 0.0% | 0.0% |
| DeepFake V2 | 99.8% | 99.8% |
| LipFD | Very low mean scores | Very low mean scores |

NPR and V2 values are **mean frame-level fake rates**, not accuracy on genuine/fake videos. NPR missed the forgeries at the threshold; V2 was nearly saturated. LipFD's mean paired score increase was about 2.01 × 10⁻⁶, too small to establish practical improvement. The NPR paired statistical analysis has been reconciled using the corresponding results CSV and analysis script. LipFD's label semantics and preprocessing still require further verification. The separate five-pair pilot did not establish improved threshold detection for any of the three detectors.

### Source-quality ablation

The clean source and corresponding protected source were compared using PSNR (higher is better), SSIM (higher is better), and sampled-frame LPIPS (lower is better).

| Configuration | PSNR (dB) | SSIM | LPIPS | Mean runtime (s) |
|---|---:|---:|---:|---:|
| Full protection | 37.9545 | 0.96063 | 0.002316 | 66.50 |
| No face-aware allocation | 37.9857 | 0.96065 | 0.002326 | 66.62 |
| No motion scaling | 37.9568 | 0.96062 | 0.002358 | 27.99 |
| No visibility loss | 27.2599 | 0.70709 | 0.106941 | 66.63 |

All 16 runs completed on the RTX 4060 Laptop GPU, using four eight-second clips, 120 optimization steps and the recorded epsilon of 0.25. Removing visibility loss lowered PSNR by 10.69 dB and increased LPIPS approximately 46.2 times. Removing motion scaling reduced runtime by about 57.9%. These findings concern source visual fidelity, not downstream detection efficacy or verified human imperceptibility.

### Final official-test detector comparison

| Detector | Accuracy | Recall | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| NPR | 50.00% | 0.00% | 100.00% | 0.00% | 43.25% |
| DeepFake V2 full-frame | 50.00% | 100.00% | 0.00% | 66.67% | 57.75% |
| DeepFake V2 face crop | 52.50% | 5.00% | 100.00% | 9.52% | 48.00% |
| **Xception-c40 Haar** | **57.50%** | **100.00%** | **15.00%** | **70.18%** | **64.00%** |

Xception recovered 276 numerical tensors and passed strict state-dictionary loading. Haar filtering obtained 772/800 crops (96.50% coverage). The model correctly detected 20/20 fake videos but correctly classified only 3/20 genuine videos (17 false positives). Average precision was 66.68%. It performed best among the tested configurations, but is not reliable as a standalone detector. This benchmark uses pre-existing manipulated videos rather than forgeries generated from TaintedPixels-protected sources.

Evidence: [experimental results](docs/experimental_results/) and [detector improvement](docs/experimental_results/detector_improvement/).

## Installation and model assets

### 1. Get the code

```bash
git clone https://github.com/chelstryingsmth/TaintedPixels.git
cd TaintedPixels
git branch -a
# If the deployment changes have been published:
git switch ecs-deployment
```

If the deployment branch has been merged, use the corresponding main revision instead. Do not assume Git includes the third-party checkpoints, large datasets or ignored experimental CSVs.

### 2. Requirements

| Environment | Tested configuration |
|---|---|
| Local Windows | Python 3.10.22 virtual environment, RTX 4060 Laptop GPU, PyTorch 2.0.1+cu118 |
| Huawei ECS | Ubuntu 22.04, 8 vCPU, 62 GiB RAM visible, V100 32 GB, Python 3.10, driver 470.223.02, PyTorch 2.0.1+cu118 |
| LipFD (isolated) | Python 3.10, torch 2.1.0+cu118, torchvision 0.16.0+cu118, NumPy 1.25.2 |

FFmpeg and ffprobe must be installed. The NVIDIA driver must support the chosen PyTorch CUDA runtime. On the tested ECS, actual CUDA computation passed even though NVIDIA-SMI reported CUDA 11.4 and the PyTorch wheels used CUDA 11.8.

On Windows, use a Python 3.10 venv and the project's Windows requirements. On Linux, use a separate venv; Windows-specific paths and package pins may need adaptation. If the deployment directory contains a Linux requirements file, prefer that file. Otherwise the following is a starting setup for the observed main app, **not a verified clean-environment lockfile**.

```bash
# Ubuntu 22.04
sudo apt update
sudo apt install -y python3-venv ffmpeg libgl1 libglib2.0-0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.23.5 opencv-python==4.9.0.80 \
  transformers==4.39.2 fastapi uvicorn python-multipart pyyaml lpips \
  scipy scikit-learn scikit-image pandas matplotlib pillow safetensors
python -c "import torch, cv2, fastapi; print(torch.__version__); print(torch.ones(3, device='cuda'))"
```

Record the exact successful package set with `python -m pip freeze`. The Windows file `requirements-windows-final.txt` documents the Windows runtime, and `requirements-musetalk-final.txt` documents the separate MuseTalk environment. MuseTalk is an offline experimental dependency and is not required for basic web startup.

### 3. Runtime layout

Set `TP_WORK_ROOT` to a folder containing the external model assets. On Linux, the observed paths were:

```text
/srv/taintedpixels/                      # repository
├── .venv/
├── third_party/NPR-DeepfakeDetection/
│   ├── networks/
│   └── NPR.pth
└── results/
    ├── visual_check/paired_quality_metrics_full.csv
    ├── syncnet/syncnet_results_full.csv
    └── temporal_check/optical_flow_results.csv

/srv/tp-work/                           # TP_WORK_ROOT
├── restored/taintedpixels/models/
│   ├── deepfake_detector_v2/
│   │   ├── config.json
│   │   ├── preprocessor_config.json
│   │   └── model.safetensors
│   └── xception_c40/xception_c40_weights.npz
├── LipFD/
│   ├── detect_video.py
│   └── checkpoints/ckpt.pth
├── .venv-lipfd/
├── cache/
└── temp/

/srv/results/
├── paired_experiment/detector_results_full.csv
├── roc_auc_summary.csv
└── api_protected/                     # generated files
```

Xception also requires the compatible official FaceForensics++ network source; check the exact path expected by `xception_service.py` in the deployment revision. LipFD needs compatible CLIP weights and preprocessing code in addition to its checkpoint. Follow the paths read by the actual service code; do not substitute arbitrary checkpoints.

### 4. Model weights

The following archive contains the model weights used by the project. Download and extract it before running the corresponding detection services.

- **Archive:** `taintedpixels_model_weights.zip`
- **Baidu Netdisk:** https://pan.baidu.com/s/1yE68DiwAQuOq0k8w4J0LVQ
- **Extraction code:** `zmxs`

| Asset | Expected file / source | Approximate size |
|---|---|---:|
| NPR | `NPR.pth` from the NPR project | 17 MiB |
| DeepFake V2 | Model directory with config, processor and safetensors | 328 MiB |
| Xception-c40 | Recovered numeric weights `xception_c40_weights.npz` | 79.67 MiB |
| LipFD | `checkpoints/ckpt.pth` plus CLIP dependency | 1.7 GiB + CLIP |
| MuseTalk | MuseTalk 1.5 official model assets | Follow upstream |

Xception weights were recovered from the FaceForensics++ archive's `full/xception/full_c40.p` without directly executing its legacy serialized model. The extracted original checkpoint SHA-256 was `185795e62c41e4bffd6d5e8418ded39663363d34fd6220d99093cfb4b78f029e`. This hash is for the original checkpoint, not the converted NPZ. The NPZ contains 276 tensors. Use authorized upstream assets or a share permitted by the model and dataset licenses. Never commit passwords, private samples or access tokens.

### 5. LipFD environment

Create a separate Linux venv at `$TP_WORK_ROOT/.venv-lipfd`. Install the validated LipFD source dependencies, including torch 2.1.0+cu118, torchvision 0.16.0+cu118, numpy 1.25.2, opencv-contrib-python 4.8.1.78, librosa 0.10.1, ftfy and regex. The tested environment also used scipy, scikit-learn, matplotlib and soundfile. Start from LipFD's requirements and save the final successful lockfile. The Windows `Scripts/python.exe` path must not be used on Linux; the service should use `bin/python`.

LipFD requires a five-second video with exactly 125 frames at 25 FPS and an audio stream. Confirm with `ffprobe`. A successful service-user test processed ten windows in 36.86 seconds on the V100.

## Running the platform

### Windows

```powershell
$env:TP_WORK_ROOT = "C:\path\to\tp-work"
.\start_windows.cmd
```

### Linux

```bash
cd /srv/taintedpixels
source .venv/bin/activate
export TP_WORK_ROOT=/srv/tp-work
python -m uvicorn main:app --host 127.0.0.1 --port 8001
```

Use the ECS-compatible revision with flat imports. The original Windows launcher constructs an `app` package alias; use the launcher matching the checked-out revision.

Open `http://127.0.0.1:8001`. For remote private testing, from your own computer:

```bash
ssh -NT -o ExitOnForwardFailure=yes -L 18001:127.0.0.1:8001 <user>@<EIP>
```

Then open `http://127.0.0.1:18001` locally.

| Route | Purpose |
|---|---|
| GET / | Dashboard |
| GET /health | Basic app health; not a model readiness probe |
| GET /api/experiment-summary | Saved paired experimental evidence |
| GET /docs | FastAPI-generated endpoint and form schema |
| POST /protect | Upload video and execute protection |
| POST /detect | Upload video and select detector |
 
Use the web frontend or the generated API documentation for the precise multipart fields in the installed revision. The app limits uploads to 500 MB per file.

### Demonstration workflow

1. Protection: upload an authentic short facial video, run protection and download the protected video.
2. Detection baseline: upload a known authentic video and a known manipulated video from an appropriate test set; select a detector and inspect its actual scores.
3. Paired protection experiment: upload `clip_001_original_musetalk.mp4` and `clip_001_protected_musetalk.mp4` (or another matched pair). Both are known forgeries. Compare scores and rates; do not treat two fake labels as proof of protection.
4. Research: inspect the saved evidence and limitations.
   
## Huawei Cloud deployment

### Public Web Application

The TaintedPixels web application is deployed on Huawei Cloud ECS and can be accessed through the following public IP address:

**Website:** [https://1.94.193.166](https://1.94.193.166)

**Availability notice:** The ECS instance is not kept running continuously. The project team must start the server before the website can be accessed.

**Demo access:** The website is protected by Basic Authentication and requires a demonstration username and password. The login credentials will be provided privately by the project team upon request. Please contact **薛学刚 via DingTalk (钉钉)** to obtain the demo credentials.

**Security notice:** The demonstration website uses HTTPS and Basic Authentication with a self-signed TLS certificate. Before entering credentials, verify the certificate's SHA-256 fingerprint with the project administrator through a trusted communication channel. Do not proceed if the fingerprint does not match.

### Deployment Architecture and Configuration

The ECS deployment demonstrated persistent FastAPI startup, protected-video export, authenticated HTTPS and retrieval of research evidence. In the observed setup, Uvicorn bound to loopback port 8001 and Nginx listened on port 443. Keep backend port 8001 private.

Use a dedicated non-root service account and give it read access to models and write access only to required output/cache/temp folders. Use trusted TLS in production; the demonstration used a self-signed certificate and Basic Authentication. Restrict the security group to intended users and keep credentials outside Git.

Install Nginx, configure TLS and authentication through the deployment files or your administrator, then enable the systemd unit. A typical service unit uses `User=taintedpixels`, `WorkingDirectory=/srv/taintedpixels`, `Environment=TP_WORK_ROOT=/srv/tp-work` and the following start command:

```text
ExecStart=/srv/taintedpixels/.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8001
```

The observed Nginx configuration allowed request bodies up to 1100M and used 600-second proxy read/send timeouts. Do not expose an unauthenticated upload API. Do not publish actual credentials or sensitive infrastructure configuration.

### Start and Verify an Existing Installation After ECS Power-on

After starting the ECS instance, run:

```bash
sudo systemctl start taintedpixels.service nginx
sudo systemctl is-active taintedpixels.service nginx
sudo systemctl is-enabled taintedpixels.service nginx
curl -f http://127.0.0.1:8001/health
curl -f http://127.0.0.1:8001/api/experiment-summary
nvidia-smi
sudo journalctl -u taintedpixels.service -n 50 --no-pager
```

is-active checks whether the services are currently running, while is-enabled checks whether they are configured to start automatically at boot. These commands serve different purposes: a service can be running without being enabled for automatic startup.

Open the assigned HTTPS EIP in your browser using the issued demonstration credentials, after verifying the server certificate. Public access is only available while the ECS is powered on and permitted by network rules.

## Reproducing experiments

### Protection CLI and tests

```bash
python -m unittest discover -s tests -v
python -m protect.run --input input.mp4 --output protected.mp4 --config configs/default.yaml
```

Six selected tests passed on 18 December. Preserve configuration, source clip, seed, output and logs for each run. Test video readability, frame count, FPS and audio with ffprobe.

### Research evaluation

1. Prepare the RAVDESS or FF++ subsets with documented IDs, manipulation types and splits.
2. Create a protected version of each authentic source using the same recorded configuration.
3. Generate matched original-source and protected-source outputs with MuseTalk and identical driving audio.
4. Evaluate both conditions using the appropriate detector and identical frame sampling/threshold settings.
5. Report per-video scores, paired differences, fake rates and visual fidelity. Evaluate accuracy/ROC-AUC/AP separately on genuine/fake labeled benchmarks.
6. Run the ablation with one module changed at a time; do not mix source-quality results with downstream exposure results.

Use the saved scripts and evidence under `eval/`, `docs/experimental_results/`, `windows_validation/` and `lipfd/`. For the Xception evaluator see `eval/evaluate_xception_c40.py` and run its `--help` to identify inputs. Model code, source media, cache and ignored experimental outputs may need to be provisioned separately. Historical results, expanded ablation and the final official-test benchmark are distinct runs.

## Troubleshooting

| Problem | Check |
|---|---|
| `ModuleNotFoundError: app` | Use ECS-compatible flat imports or the original Windows launcher; don't mix layouts |
| `ModuleNotFoundError: networks` | Ensure NPR third-party code exists and the service user can read/traverse it |
| V2 missing `preprocessor_config.json` | Verify all files AND directory traversal/read permissions as the service account |
| Research HTTP 404 or 500 | Restore the exact CSVs referenced by `main.py`; distinguish `/srv/results` from repository `results/` |
| Port 8001 already in use | Inspect `ss -lntp`; stop the old manually started app before starting systemd |
| LipFD missing regex | Install regex into the dedicated LipFD environment, not the main venv |
| LipFD CUDA initialization failure | Test real CUDA allocation as the service user; inspect UVM devices and service logs |
| SSH proxy connection refused | A local Windows proxy is not automatically an ECS proxy; keep the authorized SSH tunnel active if used |

LipFD post-restart diagnostic:

```bash
sudo runuser -u taintedpixels -- /srv/tp-work/.venv-lipfd/bin/python -c \
  "import torch; print(torch.cuda.is_available()); print(torch.ones(3, device='cuda'))"
ls -l /dev/nvidia*
lsmod | grep nvidia
sudo journalctl -u taintedpixels.service -n 80 --no-pager
```

Availability alone is not proof that GPU initialization works. A missing NVIDIA UVM module/device may require administrator intervention; retest allocation and the actual web request after correcting it. After the ECS restart, CUDA initialization and LipFD web inference were successfully retested. The diagnostic commands above can still be used to investigate similar GPU initialization issues in the future.

## Limitations and contributions

- Small and related test subsets, different audio provenance and limited manipulation coverage constrain generalization.
- Detector floor/ceiling effects and false positives make fake rates an unreliable sole measure of protection.
- Xception uses Haar rather than the official Dlib face crop; missed frames may affect scores.
- Direct quality metrics do not establish human imperceptibility, and the component ablation does not evaluate downstream forgery detectability.
- LipFD requires restricted input format and a separate CUDA environment. Its label semantics and wider validity need additional checking.
- The public demo is an experimental service, not a production security assessment.

**王清香:** protection method, algorithm implementation and integration support; Windows detector audits, FF++ validation, ablation experiments and result analysis.

**薛学刚:** MuseTalk generation, cloud GPU setup, website and backend integration, Huawei Cloud migration and deployment. Paired evaluation, integration and interpretation were collaborative.

## References and acknowledgements

- Hu et al., *Can Tainted Pixels Expose Deepfake Videos?* (paper under reproduction).
- Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019.
- Livingstone and Russo, *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)*, PLOS ONE 2018.
- Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*, CVPR 2018.
- MuseTalk, NPR, DeepFake V2, LipFD and FaceForensics++ Xception upstream projects and model authors.

Respect the upstream licenses and participant/privacy restrictions. Only evaluate media for which you have authorization.
