#!/usr/bin/env python3
"""Train the unconditional real-image flow prior for any example modality."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sf_flow.config import load_config, write_json


def build_command(config, output, device, max_steps=None):
    t = config['training']
    allowed = {'batch_size', 'max_steps', 'base_channels', 'channel_mults', 'num_res_blocks',
               'lr', 'min_lr', 'warmup_steps', 'val_split', 'num_workers', 'save_every', 'sample_every',
               'validate_every', 'preview_samples', 'preview_steps', 'seed', 'amp'}
    if set(t) - allowed:
        raise ValueError('Unknown training option(s): ' + str(set(t)-allowed))
    values = dict(data_dir=config['paths']['training_images'], output_dir=output,
                  image_size=config['sampling']['image_size'], channels=1, device=device,
                  **{k: v for k, v in t.items() if k != 'amp'})
    if max_steps is not None:
        values['max_steps'] = max_steps
    cmd = [sys.executable, str(ROOT/'models_training/train_flow_matching.py')]
    for key, value in values.items():
        cmd.extend(['--'+key, str(value)])
    if t.get('amp'):
        cmd.append('--amp')
    return cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    config = load_config(args.config, args.root)
    output = (args.output or Path(config['paths']['output'])/'training').resolve()
    cmd = build_command(config, output, args.device, args.max_steps)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if output.exists():
        ap.error('Output exists; choose a new training directory')
    if not Path(config['paths']['training_images']).is_dir():
        ap.error('training_images is missing; set it in the example configuration')
    output.mkdir(parents=True)
    write_json(output/'example_config.json', config)
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
