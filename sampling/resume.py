"""Resume a deterministic MMD trajectory stream at a completed batch boundary."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def record_feature_chunk_change(run, previous, args, completed_count):
    """Record compute-chunk changes without changing the logical batch or cache."""
    from datetime import datetime, timezone
    before = previous.get('mmd_feature_chunk_size', 1)
    after = args.mmd_feature_chunk_size
    if before != after:
        event = dict(timestamp=datetime.now(timezone.utc).isoformat(),
                     previous_feature_chunk_size=before, feature_chunk_size=after,
                     sampling_batch_size=args.batch_size, completed_images=completed_count,
                     note='Feature batching changed; floating-point results need not be bitwise identical')
        with (Path(run)/'feature_chunk_changes.jsonl').open('a') as f:
            f.write(json.dumps(event)+'\n')


def completed_prefix(run, batch_size, total):
    """Fail closed on partial batches, missing files, or incomplete diagnostics."""
    run = Path(run)
    images = sorted((run / 'images').glob('sample_*.png'))
    count = len(images)
    expected = [f'sample_{i:06d}.png' for i in range(count)]
    if not 0 < count < total or count % batch_size:
        raise ValueError('Resume requires an incomplete run ending at a full batch boundary')
    for folder in ('images', 'labels'):
        files = sorted((run / folder).glob('sample_*.png'))
        if [p.name for p in files] != expected:
            raise ValueError(f'Noncontiguous or mismatched resume prefix: {folder}')
        for path in files:
            with Image.open(path) as image:
                image.verify()
    memory = [json.loads(line) for line in (run / 'mmd_completed_memory.jsonl').read_text().splitlines()]
    if [r['completed_images'] for r in memory] != list(range(batch_size, count + 1, batch_size)):
        raise ValueError('MMD memory trace does not match saved image prefix')
    events = {}
    for line in (run / 'adaptive_projection_trace.jsonl').open():
        row = json.loads(line)
        b, i, step = row['batch_index'], row['sample_index'], row['step']
        if not 0 <= b < count // batch_size or not 0 <= i < batch_size:
            raise ValueError('Structure trace extends beyond saved prefix')
        if row['sample_name'] != f'sample_{b * batch_size + i:06d}.png':
            raise ValueError('Structure trace sample identity mismatch')
        key = (b, step)
        if i in events.setdefault(key, set()):
            raise ValueError('Duplicate structure trace row')
        events[key].add(i)
    steps = {step for b, step in events if b == 0}
    if not steps or set(events) != {(b, step) for b in range(count // batch_size) for step in steps}:
        raise ValueError('Incomplete structure trace prefix')
    if any(indices != set(range(batch_size)) for indices in events.values()):
        raise ValueError('Incomplete structure batch')
    dual = [json.loads(line) for line in (run / 'primal_dual_batch_trace.jsonl').open()]
    keys = [(r['batch_index'], r['step']) for r in dual]
    if len(keys) != len(set(keys)) or set(keys) != set(events):
        raise ValueError('Incomplete or duplicate fidelity trace prefix')
    return count


@torch.no_grad()
def restore_history(fidelity, run, count, batch_size, device, allow_rebuild=False, image_dir=None):
    """Re-extract features from the exact quantized PNGs, in original batch order."""
    run = Path(run)
    image_dir=Path(image_dir) if image_dir is not None else run/'images'
    for start in range(0, count, batch_size):
        arrays = []
        for i in range(start, min(start + batch_size, count)):
            with Image.open(image_dir / f'sample_{i:06d}.png') as image:
                raw = np.array(image)
                if raw.dtype == np.uint16:
                    # Hard-boundary SF-Flow retains native simulated pixels in
                    # uint16 PNGs; MMD still uses the established uint8 protocol.
                    arrays.append(np.rint(raw.astype(np.float64) / 257).astype(np.float32))
                else:
                    arrays.append(np.array(image.convert('L'), dtype=np.float32))
        images = torch.from_numpy(np.stack(arrays)).unsqueeze(1).to(device) / 127.5 - 1
        fidelity.remember(images)
    n = len(fidelity.history)
    score = float((fidelity.history_within_sum / n**2 + fidelity.reference_term
                   - 2 * fidelity.history_reference_sum / (n * len(fidelity.reference))).clamp_min(0))
    recorded = json.loads((run / 'mmd_completed_memory.jsonl').read_text().splitlines()[-1])['mmd_squared']
    matches = bool(np.isclose(score, recorded, rtol=1e-4, atol=1e-7))
    relative_difference = abs(score - recorded) / max(abs(recorded), 1e-12)
    if not matches:
        # Old runs did not persist features. Continue from actual saved pixels only
        # with an explicit opt-in, and expose the discrepancy instead of pretending
        # the historical in-memory features have been recovered bit for bit.
        if not allow_rebuild or not np.isfinite(score) or relative_difference > .02:
            raise ValueError(f'Restored MMD differs from recorded prefix: {score} vs {recorded}')
        (run / 'resume_history_reconstruction.json').write_text(json.dumps(dict(
            completed_images=count, recorded_mmd_squared=recorded, reconstructed_mmd_squared=score,
            relative_difference=relative_difference, exact_feature_state_restored=False,
            source='Re-extracted from saved PNGs; original feature tensors were not checkpointed',
            note='Continue using reconstructed history; preserve original projection diagnostics'), indent=2))
        print(f'PNG history reconstruction differs by {relative_difference:.3%}; audit recorded', flush=True)
    (run / 'resume_history_audit.json').write_text(json.dumps(dict(
        completed_images=count,image_dir=str(image_dir),recorded_mmd_squared=recorded,
        reconstructed_mmd_squared=score,relative_difference=relative_difference,
        exact_feature_state_restored=False,maximum_allowed_relative_difference=.02 if allow_rebuild else None,
        source='Features re-extracted from saved PNGs in original batch order'),indent=2))
    print(f'Restored MMD history: {n} images, MMD²={score:.10g} (recorded {recorded:.10g})', flush=True)


def skip_completed_batch(args, saved, size, config, device, generator, draw_noise):
    """Replay only the original noise draws; do not resample or rewrite old images."""
    count = getattr(args, 'mmd_resume_count', 0)
    if saved >= count:
        return False
    if saved + size > count:
        raise ValueError('Resume offset splits an active batch')
    shape = (size, config['channels'], config['image_size'], config['image_size'])
    draw_noise(shape, device=device, generator=generator)
    return True


def paired_prefix(run,pair_images,batch_size,total):
    run=Path(run);pair_images=Path(pair_images)
    count=completed_prefix(run,batch_size,total)
    expected=[f'sample_{i:06d}.png' for i in range(count)]
    paths=sorted(pair_images.glob('sample_*.png'))
    if [p.name for p in paths]!=expected:
        raise ValueError('Uncorrected images do not match the corrected prefix')
    for path in paths:
        with Image.open(path) as image:image.verify()
    diagnostics=sorted((run/'terminal_diagnostics').glob('batch_*.pt'))
    if [p.name for p in diagnostics]!=[f'batch_{i:06d}.pt' for i in range(count//batch_size)]:
        raise ValueError('Terminal diagnostics do not match the saved prefix')
    for index,path in enumerate(diagnostics):
        record=torch.load(path,map_location='cpu',weights_only=True)
        meta=record['metadata']
        if (meta['batch_index']!=index or meta['batch_size']!=batch_size or
                meta['completed_before']!=index*batch_size or not meta['terminal_enabled']):
            raise ValueError('Terminal diagnostic metadata mismatch')
        if meta['sample_names']!=expected[index*batch_size:(index+1)*batch_size]:
            raise ValueError('Terminal sample identities differ from saved prefix')
        if set(record['features'])!={'before_terminal','final_float','final_uint8'}:
            raise ValueError('Missing terminal feature stage')
        if any(t.shape!=(batch_size,2048) for t in record['features'].values()):
            raise ValueError('Unexpected terminal feature dimensions')
        if not all(torch.isfinite(t).all() for t in record['features'].values()):
            raise ValueError('Nonfinite saved feature diagnostics')
    return count


def prefix_hashes(run,pair_images):
    paths=[]
    for folder in (Path(run)/'images',Path(run)/'labels',Path(pair_images)):
        paths.extend(folder.glob('sample_*.png'))
    paths.extend((Path(run)/'terminal_diagnostics').glob('batch_*.pt'))
    paths.extend((Path(run)/'terminal_diagnostics').glob('batch_*.json'))
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def verify_preserved(hashes):
    for name,digest in hashes.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Existing paired output changed: {name}')


def configure_resume(args,base):
    run=Path(args.output_dir).parent
    previous=json.loads((run/'sample_constrained_spectral_guidance_args.json').read_text())
    base.configure_quadratic_projection(args)
    ignored={'resume_mmd','resume_mmd_rebuild_history','mmd_resume_count','mmd_feature_chunk_size'}
    changed=[k for k,v in vars(args).items() if k not in ignored and previous.get(k)!=v]
    if changed:raise ValueError('Resume settings differ: '+', '.join(changed))
    forbidden=('use_highpass_stochastic_corrector','use_paired_texture_anchor',
        'record_blur_trajectory','projection_adaptive_stop','use_texture_matching',
        'use_inception_feature_matching','save_grid','save_summary_grid')
    if any(getattr(args,k,False) for k in forbidden):
        raise ValueError('Resume requires the standard deterministic trajectory')
    args.mmd_resume_count=paired_prefix(run,args.terminal_pair_output,args.batch_size,args.num_samples)
    record_feature_chunk_change(run,previous,args,args.mmd_resume_count)
    print(f'Resuming paired outputs at {args.mmd_resume_count}/{args.num_samples}',flush=True)
