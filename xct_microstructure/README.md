# XCT microstructure

Pore (1), paste (2), main structure (3). This example uses the shared SF-Flow implementation with the
selected paper sampling settings: 140k EMA checkpoint, 256×256 images,
500 maps, batch size 8, 80 Heun steps, final spectral budget 0.01,
and MMD multiplier 1.25.

From the repository root:

```bash
python xct_microstructure/sample.py --dry-run
python xct_microstructure/sample.py --device cuda
python xct_microstructure/sample.py --mode unconditional
python -m sf_flow.evaluate --config xct_microstructure/config.json --device cuda
```

Edit `config.json` to supply your local paths. The original project filesystem
can use `python tools/link_example_resources.py --example xct_microstructure --apply`
to link the saved checkpoint, labels and MMD cache. Separate training and real
FID reference images must still be supplied when those operations are needed.

For a new prior, see [training](../models_training/README.md) and the main README's
MMD calibration workflow. The provided phase means are dataset-specific.
The default terminal protocol keeps pre-terminal histories to match the paper
comparison; `sampling.history = "final"` is an explicitly different experiment.

See [data conventions](../docs/DATA.md), [shared implementation](../sf_flow/), and
[paper provenance](../docs/example_sources.json).
