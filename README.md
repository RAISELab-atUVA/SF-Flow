# SF-Flow

[![arXiv](https://img.shields.io/badge/arXiv-2611.30073-b31b1b.svg)](https://arxiv.org/abs/2611.30073)

**SF-Flow** addresses the challenge of generating scientific images that follow prescribed material layouts while retaining experimental texture and noise, without paired training data. It combines a frozen flow-matching prior with a spectral constraint for structural alignment and a shared maximum mean discrepancy (MMD) constraint for cohort-level appearance. We demonstrate this approach on synchrotron concrete, XCT metal, and microCT powder.

![Phase alignment on three prescribed synchrotron concrete layouts](docs/assets/figure1.png)
Phase alignment on three prescribed synchrotron concrete layouts. Colored overlays mark extra pore (red), paste (blue), and main-structure (purple) regions relative to the prescribed layout.

## Overview

This repository includes examples for three X-ray imaging regimes:

1. **Synchrotron concrete:** Microstructures containing pore, paste, and main-structure regions.
2. **XCT metal:** Additively manufactured metal imaged with industrial X-ray tomography.
3. **MicroCT powder:** Powder particles imaged with laboratory microCT.

<p align="left">
  <img src="docs/assets/examples.png" alt="Material layouts, SF-Flow samples, and unpaired real references" width="650">
</p>
SF-Flow generation across three X-ray imaging regimes. Each row shows a prescribed material layout, the generated image, and an unpaired real reference.

## Installation

Use Python 3.12 with a compatible PyTorch and torchvision build. CUDA is recommended for sampling. Install the dependencies from the repository root:

```bash
pip install -r requirements.txt
```

The implementation was checked with PyTorch 2.10.0 and torchvision 0.25.0. Inception-v3 weights are downloaded on first use if they are not cached.

## Training

Set the real-image training path and output directory in the configuration for your application:

- Concrete: `xct_microstructure/config.json`
- Metal: `xct_metal/config.json`
- Powder: `microct_powder/config.json`

Train the unconditional flow prior using only real images:

```bash
python models_training/train.py --config xct_microstructure/config.json --device cuda
```

To train on metal or powder, use `--config xct_metal/config.json` or `--config microct_powder/config.json`. Once training finishes, set `paths.checkpoint` in that configuration to the checkpoint you want to use for sampling. See [Data Setup](docs/DATA.md) for the required paths and image formats.

## Inference

Set the checkpoint, material-map directory, and compatible MMD cache in the application configuration, then run the chosen example:

```bash
python xct_microstructure/sample.py --device cuda
python xct_metal/sample.py --device cuda
python microct_powder/sample.py --device cuda
```

Outputs are saved under `outputs/<application>/`. Use `--output` to choose a new directory. Joint guidance is the default; `--mode spectral-only`, `--mode mmd-only`, and `--mode unconditional` run the ablations.

See [data setup](docs/DATA.md) for input formats, MMD calibration, and evaluation, and [sampling options](docs/ABLATIONS.md) for additional ablations. Datasets and checkpoints are not bundled.

## Reference

For the method and experimental results, see [our paper](https://arxiv.org/abs/2611.30073).

```bibtex
@misc{wang2026sfflow,
  title={SF-Flow: Spectral Flow Matching with High Structural Fidelity for Hallucination-Suppressed Scientific Image Generation},
  author={Zehua Wang and Patxi Fernandez-Zelaia and Mohamed Wahib and Xiao Wang and Isaac Lyngaas and Amir Koushyar Ziabari and Ferdinando Fioretto},
  year={2026},
  eprint={2611.30073},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.30073}
}
```
