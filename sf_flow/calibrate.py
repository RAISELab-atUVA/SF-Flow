"""Calibrate MMD prefix limits from a matching unconditional run and real images."""
import argparse
import json
from pathlib import Path

from .config import ROOT, load_config, sha256, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--unconditional', type=Path, help='Run directory produced by sample --mode unconditional')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--reference-count', type=int, default=2048)
    ap.add_argument('--feature-batch-size', type=int, default=16)
    args = ap.parse_args()
    config = load_config(args.config, args.root)
    s, p = config['sampling'], config['paths']
    run = args.unconditional or Path(p['output'])/'unconditional'
    output = Path(p['mmd_cache'])
    if output.exists():
        ap.error('MMD cache exists; choose a new cache path in the config')
    if args.reference_count < 2 or args.feature_batch_size < 1:
        ap.error('Require reference-count >= 2 and feature-batch-size >= 1')
    metadata = json.loads((run/'run.json').read_text())
    if not (run/'complete.json').is_file() or metadata['mode'] != 'unconditional':
        ap.error('Use a completed unconditional run from the public sampler')
    keys = ['image_size', 'num_samples', 'batch_size', 'steps', 'seed', 'use_ema', 'cpu_noise']
    if any(metadata['config']['sampling'][k] != s[k] for k in keys):
        ap.error('Unconditional sampling settings differ from the requested configuration')
    digest = sha256(p['checkpoint'])
    if metadata['checkpoint_sha256'] != digest:
        ap.error('Unconditional checkpoint differs')
    import torch
    from .features import image_files, extractor, extract
    reference = image_files(p['real_reference'])
    reference = reference[:args.reference_count]
    if len(reference) < args.reference_count:
        ap.error('Not enough real reference images; set --reference-count explicitly')
    if Path(p['real_evaluation']).exists():
        evaluation = image_files(p['real_evaluation'])
        if {f.resolve() for f in reference} & {f.resolve() for f in evaluation}:
            ap.error('MMD and FID reference files overlap')
    generated = [run/'images'/f'sample_{i:06d}.png' for i in range(s['num_samples'])]
    model = extractor(args.device)
    ref = extract(reference, model, args.device, s['image_size'], args.feature_batch_size)
    control = extract(generated, model, args.device, s['image_size'], args.feature_batch_size)
    from sf_flow.core.mmd_projection import calibrate_prefix_limits
    limits, scores = calibrate_prefix_limits(control, ref, permutations=25, seed=1234)
    try:
        step = int(Path(p['checkpoint']).stem.split('_')[-1])
    except ValueError as exc:
        raise ValueError('Use a checkpoint named step_XXXXXXXX.pt; the backend validates its training step') from exc
    cache = dict(metric='poly3_mmd_vstat_full_inception_memory', reference_features=ref,
        baseline_limits=limits, calibration_scores=scores, batch_size=s['batch_size'],
        checkpoint=f'{step:08d}', checkpoint_sha256=digest, use_ema=s['use_ema'], seed=s['seed'],
        sf_flow_sampling=s, reference_files=list(map(str, reference)),
        feature_protocol='ImageNet Inception-v3; uint16 rounded /257 to uint8; native grayscale repeated to RGB')
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output)
    torch.save(control, output.with_name('unconditional_features.pt'))
    write_json(output.with_suffix('.json'), dict(checkpoint_sha256=digest, batch_size=s['batch_size'],
        num_samples=s['num_samples'], reference_files=list(map(str, reference)),
        unconditional_run=str(run), permutations=25, quantile=.75, seed=1234,
        note='Fresh calibration, not a replacement for archived paper caches.'))
    print(output)


if __name__ == '__main__':
    main()
