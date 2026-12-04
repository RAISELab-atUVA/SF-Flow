# SF-Flow ablations

Run commands from the repository root. Change `--config` to use metal, powder,
or higher-resolution concrete. The default is the selected 256-pixel concrete
configuration. Each command writes its effective settings to `run.json`.

## Constraint contributions

Keep the checkpoint, seed, batch size and remaining constraint settings fixed:

```bash
python xct_microstructure/sample.py --mode unconditional
python xct_microstructure/sample.py --mode spectral-only
python xct_microstructure/sample.py --mode mmd-only
python xct_microstructure/sample.py --mode joint
```

Spectral-only still loads the feature cache for diagnostics. It does not use MMD
in gradients, dual updates or candidate selection. MMD-only does not use the
spectral constraint to choose candidates. Neither case is a separately trained
model.

## Projection timing, budgets and template smoothing

Examples below change one factor at a time; they are commands for running a
controlled study, not claims about already measured results.

```bash
python xct_microstructure/sample.py --no-terminal --output outputs/ablations/no_terminal
python xct_microstructure/sample.py --end-t 0.8 --output outputs/ablations/end_08
python xct_microstructure/sample.py --epsilon-final 0.02 --output outputs/ablations/epsilon_002
python xct_microstructure/sample.py --gamma 0.25 --output outputs/ablations/gamma_025
python xct_microstructure/sample.py --target-sigma 0 --output outputs/ablations/unsmoothed
python xct_microstructure/sample.py --iterations 100 --output outputs/ablations/iterations_100
```

The paper uses 50 optimization iterations by default. A larger limit is an
additional experiment, not the original setting. `--no-terminal` requires
`sampling.history="paired"`; `history="final"` specifically means corrected
terminal outputs are cached. The paired protocol holds the uncorrected output
history fixed for before/after terminal comparisons.

## Batch size

A different sampling batch size needs its own compatible MMD cache. Copy the
example configuration, change `sampling.batch_size`, `paths.mmd_cache` and
`paths.output`, then run unconditional sampling and calibration with that same
configuration before guided sampling. Do not reuse the batch-8 cache for another
batch size. `--batch-size` checks this compatibility before launching.

## Boundary variants

```bash
python xct_microstructure/sample.py --boundary soft --boundary-weight 1
python xct_microstructure/sample.py --boundary hard --boundary-width 1 --sim-dir /path/to/paired_simulated_images
```

Soft guidance adds the differentiable segmentation-edge objective using the
phase means and standard deviations. Hard guidance copies the paired simulated
pixels in the protected boundary band. Both retain joint spectral/MMD guidance
and terminal correction. The same interface works with the binary metal and
powder labels. Source image names must match their labels and have the same
native resolution. These variants are part of SF-Flow, not external baselines.

## Evaluation

```bash
python -m sf_flow.evaluate --config xct_microstructure/config.json --run outputs/ablations/end_08
```

Provide the corresponding real reference set in the configuration. Evaluation
uses the sampling settings recorded by the run. Compare the same image count,
reference set, feature extractor and encoding across ablations.
