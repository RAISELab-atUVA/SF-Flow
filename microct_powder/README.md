# MicroCT Powder

Background (0), powder (1). This example uses the shared SF-Flow implementation with the
selected paper sampling settings: 55k EMA checkpoint, 256×256 images,
500 maps, batch size 8, 80 Heun steps, final spectral budget 0.02,
and MMD multiplier 0.1.

From the repository root:

```bash
python microct_powder/sample.py --dry-run
python microct_powder/sample.py --device cuda
python microct_powder/sample.py --mode unconditional
python -m sf_flow.evaluate --config microct_powder/config.json --device cuda
```

Edit `config.json` to supply your local paths. The original project filesystem
can use `python tools/link_example_resources.py --example microct_powder --apply`
to link the saved checkpoint, labels and MMD cache. Separate training and real
FID reference images must still be supplied when those operations are needed.

For a new prior, see [training](../models_training/README.md) and the main README's
MMD calibration workflow. The provided phase means are dataset-specific.
The default terminal protocol keeps pre-terminal histories to match the paper
comparison; `sampling.history = "final"` is an explicitly different experiment.

See [data conventions](../docs/DATA.md), [shared implementation](../sf_flow/), and
[paper provenance](../docs/example_sources.json).
