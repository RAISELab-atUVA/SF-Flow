"""Small, explicit example configurations; paths resolve against --root."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(image_size=256, num_samples=500, batch_size=8, steps=80, seed=123,
    use_ema=True, cpu_noise=False, random_labels=False, label_seed=None,
    epsilon_start=.08, epsilon_final=.01, gamma=1.25, cutoff=.06, transition=.01,
    start_t=.3, end_t=1., project_every=2, target_sigma=1., iterations=50,
    primal_lr=.01, dual_lr=.2, distance_scale=.1, feature_batch_size=1,
    terminal=True, history='paired')
PATHS = {'checkpoint', 'labels', 'mmd_cache', 'real_reference', 'real_evaluation',
         'training_images', 'output'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_config(path, root=ROOT):
    path, root = Path(path).resolve(), Path(root).resolve()
    config = json.loads(path.read_text())
    extra = set(config) - {'name', 'description', 'paths', 'phases', 'sampling', 'training', 'boundary'}
    if extra:
        raise ValueError(f'Unknown configuration fields: {sorted(extra)}')
    if set(config['sampling']) - DEFAULTS.keys():
        raise ValueError('Unknown sampling option(s): ' + str(set(config['sampling']) - DEFAULTS.keys()))
    if set(config['paths']) != PATHS:
        raise ValueError(f'paths must contain exactly {sorted(PATHS)}')
    config['paths'] = {k: str((root / Path(v).expanduser()).resolve()) for k, v in config['paths'].items()}
    config['sampling'] = DEFAULTS | config['sampling']
    boundary = dict(mode='none', weight=1., width=1, blend_width=0, temperature=1., simulated_images=None)
    if set(config.get('boundary', {})) - boundary.keys():
        raise ValueError('Unknown boundary option')
    config['boundary'] = boundary | config.get('boundary', {})
    if config['boundary']['simulated_images']:
        config['boundary']['simulated_images'] = str((root / Path(config['boundary']['simulated_images']).expanduser()).resolve())
    config['_source'] = str(path)
    config['_root'] = str(root)
    validate(config)
    return config


def validate(config):
    s = config['sampling']
    b = config.get('boundary', {})
    if b.get('mode', 'none') not in ('none', 'soft', 'hard'):
        raise ValueError('boundary.mode must be none, soft or hard')
    if b.get('mode', 'none') != 'none':
        if not s['terminal']:
            raise ValueError('Boundary variants require terminal projection')
        for key in ('width', 'blend_width'):
            if type(b[key]) is not int or b[key] < 0:
                raise ValueError('Boundary widths must be nonnegative integers')
        if not math.isfinite(b['weight']) or b['weight'] < 0 or not math.isfinite(b['temperature']) or b['temperature'] <= 0:
            raise ValueError('Invalid boundary weight or temperature')
        if b['mode'] == 'soft' and b['blend_width']:
            raise ValueError('Boundary blending applies only to hard mode')
        if b['mode'] == 'hard' and not b.get('simulated_images'):
            raise ValueError('Hard boundary requires boundary.simulated_images or --sim-dir')
    for key in ['image_size', 'num_samples', 'batch_size', 'steps', 'project_every', 'iterations', 'feature_batch_size']:
        if isinstance(s[key], bool) or not isinstance(s[key], int) or s[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ['epsilon_start', 'epsilon_final', 'gamma', 'cutoff', 'transition',
                'primal_lr', 'dual_lr', 'distance_scale']:
        if not math.isfinite(s[key]) or s[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if not 0 <= s['start_t'] < s['end_t'] <= 1:
        raise ValueError('Require 0 <= start_t < end_t <= 1')
    if s['epsilon_final'] > s['epsilon_start']:
        raise ValueError('epsilon_final cannot exceed epsilon_start')
    if not 0 <= s['target_sigma'] <= 5 or not 0 < s['cutoff'] + s['transition'] <= .5:
        raise ValueError('Invalid smoothing width or frequency band')
    if s['history'] not in ('paired', 'final'):
        raise ValueError('history must be paired or final')
    if s['history'] == 'final' and not s['terminal']:
        raise ValueError('final history requires terminal projection')
    for key in ['terminal', 'use_ema', 'cpu_noise', 'random_labels']:
        if not isinstance(s[key], bool):
            raise ValueError(f'{key} must be boolean')
    phases = config['phases']
    if set(phases) != {'names', 'values', 'means', 'stds'}:
        raise ValueError('phases must contain names, values, means, stds')
    n = len(phases['values'])
    if n < 2 or any(len(phases[k]) != n for k in phases):
        raise ValueError('Phase names, values, means and stds must have the same length >= 2')
    if len(set(phases['values'])) != n or any(type(v) is not int or v < 0 or v > 255 for v in phases['values']):
        raise ValueError('Phase IDs must be distinct uint8 integers')
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in phases['means']):
        raise ValueError('Phase means must be in [0,1]')
    if len(set(phases['means'])) != n or any(not math.isfinite(v) or v <= 0 for v in phases['stds']):
        raise ValueError('Phase means must be distinct; stds must be positive')


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
