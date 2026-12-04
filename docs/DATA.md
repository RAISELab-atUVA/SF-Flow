# Data Setup

Edit the application configuration before training or sampling. Paths are relative to the repository root unless absolute paths or `--root` are supplied.

## Required Paths

| Configuration field | Contents |
|---|---|
| `paths.training_images` | Real images for training the flow prior |
| `paths.labels` | Prescribed material maps |
| `paths.checkpoint` | Selected flow checkpoint |
| `paths.mmd_cache` | Compatible MMD calibration cache |
| `paths.real_reference` | Real images for MMD calibration |
| `paths.real_evaluation` | Separate real images for FID evaluation |
| `paths.output` | Output directory |

Datasets and checkpoints are not bundled. MMD and FID references should be separate; checking file overlap does not establish specimen independence.

## Image and Label Formats

- Use grayscale images at the configured resolution. Concrete supports 256, 512, and 1024 pixels; the metal and powder examples use 256 pixels.
- Intensities use the fixed uint8 or uint16 range, without per-image contrast normalization. Evaluation converts uint16 images to uint8.
- Maps contain integer phase IDs: concrete uses `1, 2, 3` for pore, paste, and main structure; metal and powder use `0, 1` for background and material. Supply at least `num_samples` maps.
- Set `phases.means` and `phases.stds` in `[0,1]` intensity units, in the same order as `phases.values`. Recalibrate these statistics for a new material or intensity scale.

## MMD Calibration

For a new checkpoint, generate unconditional samples and calibrate before joint sampling:

```bash
python xct_microstructure/sample.py --mode unconditional --device cuda
python -m sf_flow.calibrate --config xct_microstructure/config.json --device cuda
```

Use the corresponding application configuration for metal or powder. Calibration uses 2,048 real references by default. Keep the checkpoint, EMA choice, batch size, seed, and integration settings consistent with sampling. An existing compatible paper cache can be used directly.

## Outputs and Evaluation

Sampling saves images and run settings under `outputs/<application>/<mode>/`. Existing runs are not overwritten. With real evaluation references configured, run:

```bash
python -m sf_flow.evaluate --config xct_microstructure/config.json --device cuda
```

Use `--run` for a different output directory. Evaluation writes `metrics.json` and reads the original maps listed in `selected_labels.json`; keep those maps available rather than substituting the exported display masks.

The default `sampling.history="paired"` retains pre-terminal outputs in the cohort history. Setting it to `"final"` caches corrected final outputs and changes the sampling protocol. See [ablation options](ABLATIONS.md) for boundary variants and other settings.
