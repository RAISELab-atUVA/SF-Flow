# Training the appearance prior

Run from the SF-Flow repository root:

```bash
python models_training/train.py --config xct_microstructure/config.json --device cuda
python models_training/train.py --config xct_metal/config.json --device cuda
python models_training/train.py --config microct_powder/config.json --device cuda
```

Each configuration points to its real-image training directory. The shared
trainer learns the linear-path flow-matching velocity using Gaussian source
noise and real images; it does not use maps or synthetic images in this loss.

The defaults use a time-conditioned U-Net, AdamW, an EMA of model weights and
a held-out validation split. `training.max_steps` controls the training budget.
`--max-steps` overrides it for a short implementation check; `--dry-run` only
prints the command.

The shared implementation is
`models_training/train_flow_matching.py`. Select a numbered
`step_XXXXXXXX.pt` checkpoint, update the example's `paths.checkpoint`, then
generate an unconditional cohort and calibrate MMD before constrained sampling.
Archived paper checkpoints can be used directly with their corresponding caches.
