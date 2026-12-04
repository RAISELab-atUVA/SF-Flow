#!/usr/bin/env python3
"""Joint, single-constraint, and boundary-guided SF-Flow sampling."""
import math
import argparse
import hashlib
import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sampling import integrator as base
from evaluation.fid_evaluate import InceptionFeatureExtractor
from evaluation.fid_evaluate import build_mmd_extractor
from sf_flow.core.mmd_projection import FeatureMMD
from sf_flow.core.mmd_terminal_projection import TerminalMMDController, PairedTerminalMMDController


def build_argparser():
    parser = base.build_argparser()
    parser.description = __doc__
    parser.add_argument('--mmd_cache', type=Path, required=True)
    parser.set_defaults(mmd_feature_checkpoint=None)
    parser.add_argument('--mmd_feature_chunk_size', type=int, default=1,
                        help='Images per differentiable Inception forward; independent of sampling batch size')
    parser.add_argument('--resume_mmd', action='store_true', help='Continue a verified complete-batch PNG/trace prefix')
    parser.add_argument('--resume_mmd_rebuild_history', action='store_true', help='Explicitly allow audited PNG-rebuilt history with at most 2%% MMD discrepancy')
    parser.add_argument('--mmd_limit_factor', type=float, default=1.25)
    parser.add_argument('--pd_iterations', type=int, default=12)
    parser.add_argument('--pd_primal_lr', type=float, default=.01)
    parser.add_argument('--pd_dual_lr', type=float, default=.2)
    parser.add_argument('--pd_distance_scale', type=float, default=.1)
    parser.add_argument('--mmd_target_sigma',type=float,default=0.,help='Target-only Gaussian boundary smoothing, in pixels')
    parser.add_argument('--mmd_shared_shift_8bit',type=float,default=0.,help='Bound for a shared fitted offset across all classes, in uint8 levels')
    parser.add_argument('--terminal_mmd',action='store_true',help='Apply Spectral+MMD once after integration reaches t=1')
    parser.add_argument('--terminal_pair_output',help='Save uncorrected PNGs here and retain uncorrected history for exact pre/post pairs')
    parser.add_argument('--mmd_history_mode', choices=['growing', 'rolling'], default=argparse.SUPPRESS,
                        help='Default growing; rolling starts from cached unconditional features and stores corrected outputs')
    parser.add_argument('--mmd_cohort_size', type=int, default=argparse.SUPPRESS,
                        help='Fixed rolling cohort size, including the active batch (default 500)')
    parser.add_argument('--mmd_unconditional_features', type=Path, default=argparse.SUPPRESS,
                        help='Calibrated unconditional feature tensor; defaults to unconditional_features.pt beside mmd_cache')
    parser.add_argument('--constraint_mode', choices=['both', 'spectral_only', 'mmd_only'],
                        default=argparse.SUPPRESS,
                        help='Enable both constraints (default) or a matched single-constraint ablation')
    from sf_flow.core.boundary_projection import add_boundary_arguments
    add_boundary_arguments(parser)
    return parser


def main(parser=None):
    parser=parser or build_argparser();args=parser.parse_args()
    # Keep inactive boundary defaults out of saved arguments so existing runs
    # remain resumable with the same parameter namespace.
    if args.boundary_mode == 'none':
        for name in ('boundary_mode', 'lambda_boundary', 'boundary_width',
                     'boundary_blend_width', 'boundary_segmenter',
                     'boundary_segmenter_checkpoint', 'boundary_temperature',
                     'boundary_segmenter_channels', 'boundary_segmenter_input'):
            delattr(args, name)
    rolling = getattr(args, 'mmd_history_mode', 'growing') == 'rolling'
    if not rolling and (hasattr(args, 'mmd_cohort_size') or hasattr(args, 'mmd_unconditional_features')):
        parser.error('Rolling cache options require --mmd_history_mode rolling')
    if rolling:
        if args.resume_mmd or args.resume_mmd_rebuild_history:
            parser.error('Rolling-cache resume is not implemented; use a fresh output directory')
        if getattr(args, 'boundary_mode', 'none') != 'none':
            parser.error('Rolling cache currently supports the standard spectral/MMD sampler without boundary variants')
        if not args.terminal_mmd:
            parser.error('Rolling cache requires --terminal_mmd to cache final corrected outputs')
        args.mmd_cohort_size = getattr(args, 'mmd_cohort_size', 500)
        args.mmd_unconditional_features = str(getattr(args, 'mmd_unconditional_features',
                                                      args.mmd_cache.parent/'unconditional_features.pt'))
    if args.mmd_feature_chunk_size < 1:
        parser.error('mmd_feature_chunk_size must be positive')
    if args.terminal_pair_output is not None and not args.terminal_mmd:
        parser.error('--terminal_pair_output requires --terminal_mmd')
    if args.resume_mmd_rebuild_history and not args.resume_mmd:
        parser.error('--resume_mmd_rebuild_history requires --resume_mmd')
    if args.resume_mmd and args.terminal_pair_output is None:
        parser.error('Resume currently requires paired terminal outputs')
    if args.final_projection or args.mmd_shared_shift_8bit:
        parser.error('This comparison uses only a fixed target and the terminal MMD hook')
    if not math.isfinite(args.mmd_target_sigma) or not 0<=args.mmd_target_sigma<=5:
        parser.error('Invalid target smoothing')
    if args.projection_residual_epsilon is None or args.projection_residual_ratio is not None:
        parser.error('Use absolute epsilon')
    if not args.use_projection or not args.projection_residual_log:
        parser.error('Projection and diagnostics required')
    if args.record_paired_state_rms or args.use_blur_time_shift_projection or args.use_flow_manifold_projection:
        parser.error('Only the standard single trajectory is supported')
    if not math.isfinite(args.mmd_limit_factor) or args.mmd_limit_factor<=0:
        parser.error('Invalid MMD factor')
    boundary_segmenter=None
    if getattr(args, 'boundary_mode', 'none') != 'none':
        from sf_flow.core.boundary_projection import prepare_boundary
        boundary_segmenter=prepare_boundary(args, parser, base)
    cache=torch.load(args.mmd_cache,map_location='cpu',weights_only=True)
    unconditional = None
    if rolling:
        if not args.batch_size <= args.mmd_cohort_size <= len(cache['baseline_limits']):
            parser.error('Require batch_size <= mmd_cohort_size <= calibrated sample count')
        path = Path(args.mmd_unconditional_features)
        unconditional = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(unconditional, torch.Tensor):
            parser.error('Unconditional features must be a tensor saved by calibration')
        args.mmd_unconditional_features_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        args.mmd_threshold_protocol = 'fixed_gamma_times_cached_cohort_size_bound'
        args.mmd_history_source = 'encoded_final_corrected_outputs'
    if int(cache.get('batch_size',1))!=args.batch_size or args.num_samples>len(cache['baseline_limits']):
        parser.error('MMD calibration batch or sample count mismatch')
    if int(cache['checkpoint'])!=int(Path(args.checkpoint).stem.split('_')[-1]):
        parser.error('MMD calibration checkpoint mismatch')
    if bool(cache.get('use_ema',False))!=args.use_ema:
        parser.error('MMD calibration EMA setting differs from sampling weights')
    args.mmd_cache=str(args.mmd_cache)
    args.fidelity_proxy=cache['metric']
    args.projection_optimizer='two_constraint_primal_dual_mmd_with_terminal_audit'
    if args.resume_mmd:
        from sampling.resume import configure_resume
        configure_resume(args,base)
    original=base.ResidualBudgetController
    fidelity=None

    def controller(response,ratio,**kwargs):
        nonlocal fidelity
        if fidelity is None:
            with torch.random.fork_rng(devices=[response.device.index or 0] if response.is_cuda else []):
                metric_class = FeatureMMD
                metric_options = {}
                if rolling:
                    from sf_flow.core.mmd_rolling_projection import RollingFeatureMMD
                    metric_class = RollingFeatureMMD
                    metric_options = dict(unconditional_features=unconditional, cohort_size=args.mmd_cohort_size)
                fidelity=metric_class(build_mmd_extractor(cache,args.mmd_feature_checkpoint,InceptionFeatureExtractor),
                                    cache,response.device,chunk_size=args.mmd_feature_chunk_size, **metric_options)
                if args.resume_mmd:
                    from sampling.resume import restore_history
                    restore_history(fidelity,Path(args.output_dir).parent,args.mmd_resume_count,
                        args.batch_size,response.device,allow_rebuild=args.resume_mmd_rebuild_history,
                        image_dir=args.terminal_pair_output)
        kind=PairedTerminalMMDController if args.terminal_pair_output is not None else TerminalMMDController
        pair_options=dict(pair_output_dir=args.terminal_pair_output) if args.terminal_pair_output is not None else {}
        if rolling:
            from sf_flow.core.mmd_rolling_projection import RollingTerminalMMDController, RollingPairedTerminalMMDController
            kind = RollingPairedTerminalMMDController if args.terminal_pair_output is not None else RollingTerminalMMDController
        if getattr(args, 'boundary_mode', 'none') != 'none':
            from sf_flow.core.mmd_terminal_projection import BoundaryTerminalMMDController, PairedBoundaryTerminalMMDController
            kind=PairedBoundaryTerminalMMDController if args.terminal_pair_output is not None else BoundaryTerminalMMDController
            pair_options.update(boundary_args=args, boundary_segmenter=boundary_segmenter)
        options=dict(iterations=args.pd_iterations,primal_lr=args.pd_primal_lr,
                     dual_lr=args.pd_dual_lr,distance_scale=args.pd_distance_scale)
        mode=getattr(args,'constraint_mode','both')
        if mode!='both':
            options.update(structure_enabled=mode!='mmd_only',fidelity_enabled=mode!='spectral_only')
        return kind(response,ratio,fidelity,args.mmd_limit_factor,
            options,
            target_sigma=args.mmd_target_sigma,shared_shift_8bit=0.,
            terminal_enabled=args.terminal_mmd,
            diagnostic_dir=Path(args.output_dir).parent/'terminal_diagnostics',**pair_options,**kwargs)

    base.ResidualBudgetController=controller
    try:base.main(args)
    finally:base.ResidualBudgetController=original


if __name__=='__main__':main()
