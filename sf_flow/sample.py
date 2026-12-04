"""Four sampling modes sharing the tested SF-Flow solver."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .config import ROOT, load_config, sha256, validate, write_json

MODES = ('joint', 'spectral-only', 'mmd-only', 'unconditional')


def command(config, mode, output, device='cuda'):
    s, p, phases = config['sampling'], config['paths'], config['phases']
    validate(config)
    if mode not in MODES:
        raise ValueError(f'Unknown mode: {mode}')
    output = Path(output)
    entry = ('integrator.py' if mode == 'unconditional'
             else 'run.py')
    boundary = config.get('boundary', {})
    boundary_mode = boundary.get('mode', 'none')
    if boundary_mode != 'none':
        if mode != 'joint':
            raise ValueError('Boundary variants retain both constraints; use --mode joint')
    values = dict(checkpoint=p['checkpoint'], label_dir=p['labels'], output_dir=output/'images',
        label_output_dir=output/'labels', image_size=s['image_size'], num_samples=s['num_samples'],
        batch_size=s['batch_size'], num_workers=0, steps=s['steps'], sampler='heun', seed=s['seed'],
        device=device, num_classes=len(phases['values']),
        **{'class_'+key: ','.join(map(str, phases[key])) for key in ('values', 'means', 'stds')})
    if s['label_seed'] is not None:
        values['label_seed'] = s['label_seed']
    flags = ['use_ema' if s['use_ema'] else 'no_ema',
             'random_labels' if s['random_labels'] else 'sequential_labels',
             'no_save_simulated', 'auto_inference_microbatch']
    if s['cpu_noise']:
        flags.append('cpu_noise')
    if mode != 'unconditional':
        values.update(projection_method='spectral', spectral_update_mode='projected_state',
            projection_spectral_target='label', projection_spectral_filter='cosine',
            projection_spectral_cutoff=s['cutoff'], projection_spectral_transition=s['transition'],
            project_start_t=s['start_t'], project_end_t=s['end_t'], project_every=s['project_every'],
            projection_spectral_solver='quadratic', projection_residual_epsilon=s['epsilon_final'],
            projection_residual_epsilon_start=s['epsilon_start'], projection_residual_schedule='linear',
            projection_residual_log=output/'projection_trace.jsonl', mmd_cache=p['mmd_cache'],
            mmd_limit_factor=s['gamma'], mmd_feature_chunk_size=s['feature_batch_size'],
            pd_iterations=s['iterations'], pd_primal_lr=s['primal_lr'], pd_dual_lr=s['dual_lr'],
            pd_distance_scale=s['distance_scale'], mmd_target_sigma=s['target_sigma'],
            constraint_mode={'joint': 'both', 'spectral-only': 'spectral_only', 'mmd-only': 'mmd_only'}[mode],
            constraint_log_every=0)
        flags += ['use_projection', 'no_projection_clamp_endpoint']
        if s['terminal']:
            flags.append('terminal_mmd')
            if s['history'] == 'paired':
                values['terminal_pair_output'] = output/'before_terminal/images'
    if boundary_mode != 'none':
        values.pop('constraint_mode')
        values.update(boundary_mode=boundary_mode, lambda_boundary=boundary['weight'],
                      boundary_width=boundary['width'], boundary_blend_width=boundary['blend_width'],
                      boundary_temperature=boundary['temperature'])
        if boundary_mode == 'hard':
            values['sim_dir'] = boundary['simulated_images']
    cmd = [sys.executable, '-u', str(ROOT/'sampling'/entry)]
    for key, value in values.items():
        cmd.extend(['--'+key, str(value)])
    cmd.extend('--'+flag for flag in flags)
    return cmd


def check_inputs(config, mode):
    p, s = config['paths'], config['sampling']
    b = config.get('boundary', {})
    if b.get('mode') == 'hard' and not Path(b['simulated_images']).is_dir():
        raise FileNotFoundError(f"Paired simulated images: {b['simulated_images']}")
    for key in ['checkpoint', 'labels'] + ([] if mode == 'unconditional' else ['mmd_cache']):
        if not Path(p[key]).exists():
            raise FileNotFoundError(f'{key}: {p[key]} (edit paths in the configuration or prepare the local resources)')
    labels = [x for x in Path(p['labels']).iterdir() if x.is_file() and x.suffix.lower() in
              {'.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp'}]
    if len(labels) < s['num_samples']:
        raise ValueError('Fewer label maps than num_samples; reduce num_samples or supply more maps rather than repeating them')
    if mode != 'unconditional':
        import torch
        cache = torch.load(p['mmd_cache'], map_location='cpu', weights_only=True)
        if cache.get('metric') != 'poly3_mmd_vstat_full_inception_memory':
            raise ValueError('Unsupported MMD cache format')
        if int(cache.get('batch_size', 1)) != s['batch_size'] or len(cache['baseline_limits']) < s['num_samples']:
            raise ValueError('Recalibrate MMD for this batch size and cohort size')
        if bool(cache.get('use_ema', False)) != s['use_ema']:
            raise ValueError('Calibration weights differ from requested EMA/raw setting')
        if cache.get('checkpoint_sha256') and cache['checkpoint_sha256'] != sha256(p['checkpoint']):
            raise ValueError('Calibration checkpoint checksum differs')
        if cache.get('sf_flow_sampling'):
            keys = ['batch_size', 'steps', 'seed', 'use_ema', 'cpu_noise', 'image_size']
            if any(cache['sf_flow_sampling'][k] != s[k] for k in keys):
                raise ValueError('Calibration sampling protocol differs; recalibrate')


def main(default_config=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=default_config, required=default_config is None)
    ap.add_argument('--root', type=Path, default=ROOT, help='Base directory for relative paths in config')
    ap.add_argument('--mode', choices=MODES, default='joint')
    ap.add_argument('--output', type=Path, help='New output directory; default paths.output/MODE')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--num-samples', type=int)
    ap.add_argument('--batch-size', type=int)
    for option in ['epsilon-start', 'epsilon-final', 'gamma', 'target-sigma', 'start-t', 'end-t', 'cutoff', 'transition']:
        ap.add_argument('--'+option, type=float)
    ap.add_argument('--iterations', type=int)
    ap.add_argument('--no-terminal', action='store_true')
    ap.add_argument('--boundary', choices=['none', 'soft', 'hard'])
    ap.add_argument('--sim-dir', type=Path, help='Paired simulated images for hard boundary mode')
    ap.add_argument('--boundary-weight', type=float)
    ap.add_argument('--boundary-width', type=int)
    ap.add_argument('--dry-run', action='store_true', help='Print command without reading weights or starting a job')
    args = ap.parse_args()
    config = load_config(args.config, args.root)
    for key in ['num_samples', 'batch_size', 'epsilon_start', 'epsilon_final', 'gamma',
                'target_sigma', 'start_t', 'end_t', 'cutoff', 'transition', 'iterations']:
        if getattr(args, key) is not None:
            config['sampling'][key] = getattr(args, key)
    if args.no_terminal:
        config['sampling']['terminal'] = False
    if args.boundary is not None:
        config['boundary']['mode'] = args.boundary
    if args.sim_dir is not None:
        config['boundary']['simulated_images'] = str(args.sim_dir.resolve())
    for key in ['weight', 'width']:
        if getattr(args, 'boundary_'+key) is not None:
            config['boundary'][key] = getattr(args, 'boundary_'+key)
    run_name = args.mode if config['boundary']['mode'] == 'none' else 'boundary_'+config['boundary']['mode']
    output = (args.output or Path(config['paths']['output'])/run_name).resolve()
    cmd = command(config, args.mode, output, args.device)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if output.exists():
        ap.error(f'Output already exists: {output}; choose a new --output')
    check_inputs(config, args.mode)
    output.mkdir(parents=True)
    record = dict(config=config, mode=args.mode, command=cmd,
                  checkpoint_sha256=sha256(config['paths']['checkpoint']))
    write_json(output/'run.json', record)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    subprocess.run(cmd, env=env, cwd=ROOT, check=True)
    write_json(output/'complete.json', dict(mode=args.mode, count=config['sampling']['num_samples']))


if __name__ == '__main__':
    main()
