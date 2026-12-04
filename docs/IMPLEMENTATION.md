# Implementation

The public training and application commands call the implementation directly:

- `models_training/train_flow_matching.py`: real-image flow training.
- `sampling/run.py`: joint, spectral-only, MMD-only, and soft/hard boundary
  sampling, with optional terminal correction.
- `sampling/integrator.py`: shared flow integration and unconditional sampling.
- `sampling/resume.py`: completed-batch validation and history restoration.
- `sf_flow/core/`: U-Net, EMA, data loading, spectral/MMD constraints, and the
  primal–dual solver shared by training and sampling.
- `evaluation/`: original Inception-v3 feature extraction.
- `sf_flow/`: configuration, calibration, sampling launchers, and evaluation CLI.

Application folders hold their configurations and small sampling entry points.
All modalities reuse the shared implementation. The numerical algorithms and
checkpoint formats are unchanged by this relocation. No `code/` directory or
external source checkout is required.

Use `python -m sf_flow.sample` or an application sampling command to select a
configuration and mode. The former terminal, ablation, and boundary sampling
scripts now share `sampling/run.py`; the public commands remain unchanged.

Optional trajectory diagnostics live in `sampling/diagnostics/`:

- `blur_metrics.py` measures raw and denoised sharpness, noise, and interior
  texture. These diagnostics help distinguish fine detail from image noise.
- `paired_state_rms.py` compares constrained and unconditional trajectories
  started from the same noise. It records pixel RMS/absolute differences at
  matching flow steps, before clamping.

These helpers support optional integrator diagnostics; they do not compute the
paper's FID, MS-SSIM, joint score, or phase-hallucination metrics. The configured
SF-Flow runs do not enable paired-state RMS recording.

Local regression tests remain in `tests/` and are excluded from publication by
`.gitignore`. Run `python -m pytest -q` for development checks and
`python tools/smoke_test.py` for a small CPU training-to-evaluation check.
