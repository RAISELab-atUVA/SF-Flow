"""Evaluate saved samples: FID, template MS-SSIM, H_R and phase misclassification."""
import argparse
import json
from pathlib import Path

from .config import ROOT, load_config, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--run', type=Path, help='Default: paths.output/joint')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--feature-batch-size', type=int, default=16)
    ap.add_argument('--reference-count', type=int, default=10000)
    ap.add_argument('--hr-reference', type=float, default=172.862133709305)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    config = load_config(args.config, args.root)
    run = args.run or Path(config['paths']['output'])/'joint'
    output = args.output or run/'metrics.json'
    if output.exists():
        ap.error('Metrics file already exists; use a new --output')
    if args.feature_batch_size < 1 or args.reference_count < 2 or not 0 < args.hr_reference < float('inf'):
        ap.error('Invalid batch size, reference count or H_R reference')
    # The run's recorded settings determine label order and dimensions; do not
    # silently evaluate it using a subsequently edited configuration.
    record = json.loads((run/'run.json').read_text())
    if not (run/'complete.json').exists():
        ap.error('Incomplete run')
    saved = record['config']
    for key in ['name', 'phases']:
        if saved[key] != config[key]:
            ap.error(f'{key} differs from the recorded run; use its configuration')
    import numpy as np
    import torch
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from torchmetrics.functional.image import multiscale_structural_similarity_index_measure
    from .features import image_files, read_u8, extractor, extract, fid_parts
    s, p, phases = saved['sampling'], saved['paths'], saved['phases']
    files = [run/'images'/f'sample_{i:06d}.png' for i in range(s['num_samples'])]
    refs = image_files(config['paths']['real_evaluation'])[:args.reference_count]
    if len(refs) < 2:
        ap.error('FID needs at least two real reference images')
    if Path(config['paths']['real_reference']).exists():
        guidance = image_files(config['paths']['real_reference'])
        if {x.resolve() for x in guidance} & {x.resolve() for x in refs}:
            ap.error('FID and MMD reference files overlap')
    model = extractor(args.device)
    generated = extract(files, model, args.device, s['image_size'], args.feature_batch_size)
    real = extract(refs, model, args.device, s['image_size'], args.feature_batch_size)
    result = fid_parts(generated.numpy(), real.numpy())
    selection = json.loads((run/'selected_labels.json').read_text())
    if selection['class_values'] != phases['values'] or len(selection['files']) != len(files):
        ap.error('Unexpected label selection')
    means = np.asarray(phases['means'])
    matrix = np.zeros((len(means), len(means)), dtype=np.int64)
    scores = []
    for path, name in zip(files, selection['files']):
        a = read_u8(path, s['image_size'])
        with Image.open(Path(selection['label_dir'])/name) as im:
            raw = np.asarray(im)
        if raw.shape != a.shape or not np.isin(raw, phases['values']).all():
            ap.error(f'Label IDs or dimensions differ: {name}')
        label = np.zeros_like(raw, dtype=np.int64)
        for i, value in enumerate(phases['values']):
            label[raw == value] = i
        smooth = gaussian_filter(a.astype(np.float64)/255, sigma=2, mode='reflect')
        pred = np.abs(smooth[..., None]-means).argmin(-1)
        matrix += np.bincount((len(means)*label+pred).ravel(), minlength=len(means)**2).reshape(matrix.shape)
        if s['image_size'] >= 161:
            target = np.rint(means[label]*255).astype(np.uint8)
            x = torch.from_numpy(a.copy()).float()[None, None]/255
            y = torch.from_numpy(target).float()[None, None]/255
            scores.append(float(multiscale_structural_similarity_index_measure(x, y, data_range=1., normalize='relu')))
    ms = float(np.mean(scores)) if scores else None
    count = matrix.sum(1)
    rates = [float(100*(n-matrix[i,i])/n) if n else None for i,n in enumerate(count)]
    result.update(ms_ssim=ms, H_R=max(0., 1-result['fid']/args.hr_reference)*ms if ms is not None else None,
        H_R_reference=args.hr_reference, generated_count=len(files), real_count=len(refs),
        phase_hallucination_pct=dict(zip(phases['names'], rates)), confusion_matrix=matrix.tolist(),
        real_reference_files=list(map(str, refs)), feature_protocol='original ImageNet Inception-v3',
        fid_calculation='float64_lowrank', segmentation='Gaussian sigma=2 px, nearest phase mean, pooled full-region counts',
        ms_ssim_note='Five scales against unsmoothed quantized class-mean template; null below 161 pixels.',
        interpretation='Template MS-SSIM is not boundary accuracy. H_R depends on the chosen reference R.')
    write_json(output, result)
    print(json.dumps({k:v for k,v in result.items() if k != 'real_reference_files'}, indent=2))


if __name__ == '__main__':
    main()
