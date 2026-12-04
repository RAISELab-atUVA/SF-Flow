#!/usr/bin/env python
"""Shared flow integration, spectral controls, and optional trajectory diagnostics.

The public sampling launcher uses this module for unconditional generation;
guided modes configure the shared engine through sampling.run.
"""

import argparse
import copy
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sf_flow.core import EMA, FlowUNet
from sf_flow.core.adaptive_spectral import ResidualBudgetController
from sf_flow.core.time_travel_quality import FIDSSIMTimeTravelScorer
from sampling.diagnostics.blur_metrics import (
    INTERIOR_TEXTURE_METRICS,
    BlurTrajectoryRecorder,
    build_label_interior_mask,
    compute_blur_metrics_batch,
)
from sampling.diagnostics.paired_state_rms import (
    CompositeTrajectoryRecorder,
    PairedStateRMSRecorder,
    ReferenceStateCollector,
    summarize_paired_state_rms,
)
from sf_flow.core.data import IMAGE_EXTENSIONS
from sf_flow.core.inference_batching import AutoMicrobatchModel
from sf_flow.core.texture_statistics import (
    eroded_class_masks,
    highpass_residual,
    load_texture_stats,
    texture_guidance_losses,
)
from sf_flow.core.utils import (
    parse_int_tuple,
    resolve_device,
    save_image_grids,
    save_json,
    seed_everything,
    torch_load_checkpoint,
)
from sampling.distribution import build_target_distributions, kernel_functions


DEFAULT_CHECKPOINT = (
    "/p/genai4sci/XCT/experiments/XCT_microstructure/Crop256/"
    "XCT_microstructure_256_FlowMatching_trainB_retrain_200k/checkpoints/"
    "best_model_lt_100000_ema.pt"
)
DEFAULT_LABEL_DIR = (
    "/bigtemp/wjq8vw/Material/XCT_Diffusion/Datasets/XCT_microstructure/"
    "Crop256/trainC"
)
DEFAULT_OUTPUT_DIR = (
    "/bigtemp/wjq8vw/Material/XCT_Diffusion/experiments/XCT_microstructure/"
    "Crop256/XCT_microstructure_256_FlowMatching_100k/"
    "constrained_spectral_guidance_samples/images"
)
DEFAULT_CLASS_MEANS = "0.127158,0.238917,0.261644,0.332972"
DEFAULT_CLASS_STDS = "0.012882,0.011489,0.010199,0.013330"
FIVE_CLASS_MEANS = "0.0980,0.2857,0.3086,0.3486,0.1873"
FIVE_CLASS_STDS = "0.0229,0.0252,0.0244,0.0479,0.0431"
FIVE_CLASS_VALUES = "0,1,2,3,4"
FIVE_CLASS_NAMES = (
    "exterior_background",
    "paste",
    "quartz_main_microstructure",
    "anomalous_material",
    "pore",
)


def build_argparser():
    parser = argparse.ArgumentParser(
        description=(
            "Sample an XCT flow-matching model from the training p0=N(0,I) noise "
            "distribution to p1=data while injecting label-based constraints during "
            "ODE integration."
        )
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--label_dir", default=DEFAULT_LABEL_DIR)
    parser.add_argument(
        "--sim_dir",
        default="",
        help="Directory containing paired simulated images. Defaults to sibling 'trainA' of --label_dir.",
    )
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--label_output_dir",
        default="",
        help="Directory for saved label masks. Defaults to a sibling 'labels' folder.",
    )
    parser.add_argument(
        "--sim_output_dir",
        default="",
        help="Directory for saved simulated-image copies. Defaults to a sibling 'simulated' folder.",
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--num_samples", type=int, default=0, help="0 means one sample per label.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--auto_inference_microbatch", action="store_true",
        help="Retry CUDA out-of-memory model forwards in smaller chunks without changing the sampling batch.",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument(
        "--time_grid_boundaries",
        default="",
        help=(
            "Optional comma-separated ODE interval boundaries, including 0 and 1. "
            "Use with --time_grid_steps, for example '0,0.3,0.65,1'."
        ),
    )
    parser.add_argument(
        "--time_grid_steps",
        default="",
        help=(
            "Optional comma-separated step counts for the intervals in "
            "--time_grid_boundaries, for example '24,28,50'. When set, "
            "--steps is retained only as the reference/default uniform step count."
        ),
    )
    parser.add_argument("--sampler", choices=["euler", "heun"], default="heun")
    parser.add_argument("--use_ema", action="store_true", default=True)
    parser.add_argument("--no_ema", dest="use_ema", action="store_false")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Generation seed used for the initial p0 Gaussian noise and other sampling randomness.",
    )
    parser.add_argument(
        "--label_seed",
        type=int,
        default=None,
        help=(
            "Seed used only to choose the random label subset/order. Defaults to --seed "
            "for backward compatibility; set it explicitly to keep labels fixed while "
            "varying --seed."
        ),
    )
    parser.add_argument(
        "--cpu_noise",
        action="store_true",
        help=(
            "Generate p0 Gaussian tensors with a seeded CPU generator before transfer. "
            "This makes matched runs independent of the assigned GPU model."
        ),
    )
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--base_channels", type=int, default=None)
    parser.add_argument("--channel_mults", default=None)
    parser.add_argument("--num_res_blocks", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--num_classes", type=int, default=0, help="0 means infer from --class_means.")
    parser.add_argument(
        "--five_class_labels",
        "--use_5class_labels",
        dest="five_class_labels",
        action="store_true",
        help=(
            "Use the direct-ID five-class label schema 0=exterior background, "
            "1=paste, 2=quartz main microstructure, 3=anomalous material, "
            "4=pore. Unless explicitly overridden, this also selects the "
            "calibrated five-class means/stds and class values 0,1,2,3,4."
        ),
    )
    parser.add_argument(
        "--class_values",
        default="",
        help="Optional raw label values for classes, e.g. '0,85,170,255'.",
    )
    parser.add_argument(
        "--class_means",
        default=DEFAULT_CLASS_MEANS,
        help="Comma-separated class intensity means in [0,1].",
    )
    parser.add_argument(
        "--class_stds",
        default=DEFAULT_CLASS_STDS,
        help="Comma-separated class intensity stds in [0,1].",
    )
    parser.add_argument(
        "--random_labels",
        action="store_true",
        default=True,
        help="Use a seeded random label order/subset.",
    )
    parser.add_argument("--sequential_labels", dest="random_labels", action="store_false")

    parser.add_argument("--use_projection", action="store_true")
    parser.add_argument(
        "--projection_method",
        choices=["moment", "quantile", "kl", "spectral"],
        default="kl",
        help=(
            "moment matches mean/std; quantile remaps class pixels to Gaussian quantiles; "
            "kl takes gradient steps to reduce class-wise KDE histogram KL; spectral uses "
            "global low-frequency and optional boundary-localized medium-frequency target "
            "corrections while preserving generated high frequencies."
        ),
    )
    parser.add_argument(
        "--projection_strength",
        type=float,
        default=0.35,
        help="Peak low-frequency projection strength inside the projection time window.",
    )
    parser.add_argument(
        "--projection_cumulative_weight",
        type=float,
        default=-1.0,
        help=(
            "Optional total low-band blend in [0,1]. At 1, fully blend at every "
            "positive-mass event. When non-negative, distribute this "
            "budget over the actual spectral projection events so that "
            "1-prod_k(1-alpha_k) equals this value. A negative value keeps the legacy "
            "per-event --projection_strength behavior."
        ),
    )
    parser.add_argument(
        "--projection_spectral_mid_cumulative_weight",
        type=float,
        default=0.0,
        help=(
            "Total medium-band blend in [0,1) when cumulative projection is enabled. "
            "The same normalized time schedule is used for the low and medium bands."
        ),
    )
    parser.add_argument(
        "--projection_schedule",
        choices=[
            "constant",
            "increasing",
            "decreasing",
            "bump",
            "beta",
            "warmup_cosine",
            "plateau_cosine",
        ],
        default="constant",
        help="Time schedule applied to projection strengths inside the projection window.",
    )
    parser.add_argument(
        "--projection_schedule_curve",
        choices=["linear", "power", "exp", "log", "cosine"],
        default="cosine",
        help="Curve used by the projection strength schedule.",
    )
    parser.add_argument(
        "--projection_peak_t",
        type=float,
        default=-1.0,
        help="Peak time for a bump schedule; negative selects the window midpoint.",
    )
    parser.add_argument(
        "--projection_power",
        type=float,
        default=1.0,
        help="Power or sharpness used by power, exponential, and logarithmic curves.",
    )
    parser.add_argument(
        "--projection_schedule_floor_ratio",
        type=float,
        default=0.0,
        help=(
            "Minimum raw schedule weight as a fraction of its peak. For example, 0.05 "
            "keeps at least five percent of the normalized schedule mass near endpoints."
        ),
    )
    parser.add_argument(
        "--projection_schedule_beta_concentration",
        type=float,
        default=4.0,
        help=(
            "Shape concentration for --projection_schedule beta. The peak is selected "
            "by --projection_peak_t and larger values concentrate more mass near it."
        ),
    )
    parser.add_argument(
        "--projection_schedule_decay_start_t",
        type=float,
        default=-1.0,
        help=(
            "Start of cosine decay for --projection_schedule plateau_cosine. A negative "
            "value selects the midpoint of the projection window."
        ),
    )
    parser.add_argument(
        "--projection_kl_steps",
        type=int,
        default=5,
        help="Number of inner gradient steps for --projection_method kl.",
    )
    parser.add_argument(
        "--projection_kl_lr",
        type=float,
        default=0.05,
        help="RMS-normalized step size for --projection_method kl.",
    )
    parser.add_argument(
        "--projection_kl_eps",
        type=float,
        default=1e-6,
        help="Numerical epsilon for --projection_method kl.",
    )
    parser.add_argument(
        "--projection_kl_num_bins",
        type=int,
        default=256,
        help="Number of intensity bins for KDE KL projection.",
    )
    parser.add_argument(
        "--projection_kl_kernel",
        choices=["gaussian", "laplace", "cauchy", "epanechnikov", "tophat"],
        default="gaussian",
        help="Kernel used for target Q(v|c) and generated KDE P_y(v|c).",
    )
    parser.add_argument(
        "--projection_kl_sigma",
        type=float,
        default=0.01,
        help="Bandwidth for generated-image KDE P_y(v|c) in KL projection.",
    )
    parser.add_argument(
        "--projection_spectral_target",
        choices=["label", "simulated"],
        default="simulated",
        help="Low- and medium-frequency structure target for --projection_method spectral.",
    )
    parser.add_argument(
        "--projection_spectral_filter",
        choices=["cosine", "gaussian", "butterworth"],
        default="cosine",
        help="Radial FFT low-pass filter used by spectral projection.",
    )
    parser.add_argument(
        "--projection_spectral_cutoff",
        type=float,
        default=0.05,
        help=(
            "Low-pass cutoff in cycles/pixel, in (0,0.5]. A cutoff of 0.05 primarily "
            "guides structures with wavelengths of about 20 pixels or larger."
        ),
    )
    parser.add_argument(
        "--projection_spectral_transition",
        type=float,
        default=0.02,
        help="Cosine-filter transition width in cycles/pixel. Zero gives a hard cutoff.",
    )
    parser.add_argument(
        "--projection_spectral_order",
        type=int,
        default=4,
        help="Positive order for the Butterworth spectral filter.",
    )
    parser.add_argument(
        "--projection_spectral_mid_strength",
        type=float,
        default=0.0,
        help=(
            "Peak strength of the boundary-localized medium-frequency correction. "
            "Zero disables the medium band."
        ),
    )
    parser.add_argument(
        "--projection_spectral_mid_cutoff",
        type=float,
        default=0.10,
        help=(
            "Upper cutoff of the medium-frequency band in cycles/pixel. It must be "
            "larger than --projection_spectral_cutoff when the medium band is enabled."
        ),
    )
    parser.add_argument(
        "--projection_spectral_mid_transition",
        type=float,
        default=0.015,
        help="Transition width for the upper edge of the medium-frequency band.",
    )
    parser.add_argument(
        "--projection_spectral_boundary_width",
        type=int,
        default=8,
        help="Half-width in pixels of the label-boundary band receiving medium-frequency correction.",
    )
    parser.add_argument(
        "--projection_spectral_solver",
        choices=["blend", "proximal", "quadratic"],
        default="blend",
        help=(
            "blend applies the legacy explicit FFT correction. proximal minimizes a "
            "spectral constraint plus an explicit squared distance to the unprojected "
            "clean endpoint. quadratic solves ||z-x1hat||^2 + lambda*||L(z-target)||^2 "
            "exactly with --projection_spectral_lambda, no blend weight/schedule, and no endpoint clipping."
        ),
    )
    parser.add_argument(
        "--projection_spectral_lambda", type=float, default=1.0,
        help="Non-negative penalty lambda for the exact quadratic solver; constant at each event (default 1).",
    )
    parser.add_argument(
        "--projection_residual_ratio", type=float, default=None,
        help="Quadratic mode: final epsilon is this fraction of each image's first residual.",
    )
    parser.add_argument(
        "--projection_residual_epsilon", type=float, default=None,
        help="Absolute final spectral RMS tolerance in model [-1,1] units; excludes ratio.",
    )
    parser.add_argument(
        "--projection_residual_epsilon_start", type=float, default=None,
        help="Shared absolute starting tolerance for a linear epsilon schedule.",
    )
    parser.add_argument(
        "--projection_residual_schedule", choices=("constant", "linear"), default="constant",
        help="Keep epsilon fixed, or tighten linearly from the initial residual (relative mode) or epsilon_start (absolute mode) to final epsilon across eligible projection events.",
    )
    parser.add_argument(
        "--projection_residual_log", default=None,
        help="Append per-image adaptive lambda and residual diagnostics as JSONL.",
    )
    parser.add_argument(
        "--projection_spectral_prox_lambda_scale",
        type=float,
        default=1.0,
        help=(
            "Multiplier for proximal spectral penalties. Each scheduled blend alpha is "
            "converted to lambda=lambda_scale*alpha/(1-alpha)."
        ),
    )
    parser.add_argument(
        "--projection_spectral_prox_steps",
        type=int,
        default=20,
        help="Maximum gradient iterations used by the proximal spectral solver.",
    )
    parser.add_argument(
        "--projection_spectral_prox_step_size",
        type=float,
        default=1.0,
        help=(
            "Normalized proximal gradient step size in (0,2). The implementation divides "
            "this value by a conservative Lipschitz bound."
        ),
    )
    parser.add_argument(
        "--projection_spectral_prox_tol",
        type=float,
        default=1e-5,
        help="Stop proximal iterations when the update RMS is at most this value; zero disables stopping.",
    )
    parser.add_argument(
        "--projection_preserve_dc",
        action="store_true",
        help=(
            "For spectral projection, remove the spatial mean of the combined correction "
            "so label/simulated targets cannot change the clean estimate's DC intensity."
        ),
    )
    parser.add_argument(
        "--projection_preserve_moments",
        action="store_true",
        help=(
            "For spectral projection, restore each clean estimate's per-sample/channel "
            "spatial mean and standard deviation after applying the correction."
        ),
    )
    parser.add_argument(
        "--projection_clamp_endpoint",
        action="store_true",
        default=True,
        help=(
            "Clamp every spectrally projected clean endpoint to [-1,1]. This is the "
            "legacy behavior; use --no_projection_clamp_endpoint to keep intermediate "
            "clean estimates in model space and clamp only the final exported sample."
        ),
    )
    parser.add_argument(
        "--no_projection_clamp_endpoint",
        dest="projection_clamp_endpoint",
        action="store_false",
        help="Do not clamp intermediate spectrally projected clean endpoints.",
    )
    parser.add_argument(
        "--projection_step_invariant_strength",
        action="store_true",
        help=(
            "In projected_state mode, interpret each configured strength at "
            "--projection_strength_reference_steps and convert it with "
            "alpha_N=1-(1-alpha_ref)^(N_ref/N). This keeps cumulative projection "
            "approximately unchanged when --steps changes. velocity_rms mode is "
            "already integrated through dt and therefore needs no conversion."
        ),
    )
    parser.add_argument(
        "--projection_strength_reference_steps",
        type=int,
        default=80,
        help="Reference ODE step count for --projection_step_invariant_strength.",
    )
    parser.add_argument(
        "--spectral_update_mode",
        choices=["projected_state", "velocity_rms"],
        default="projected_state",
        help=(
            "projected_state keeps the original clean-endpoint projection and x_t rebuild. "
            "velocity_rms converts the projected clean-endpoint displacement into a velocity "
            "correction, caps its RMS relative to the model velocity, and retains full Heun steps."
        ),
    )
    parser.add_argument(
        "--spectral_guidance_max_rms_ratio",
        type=float,
        default=0.25,
        help=(
            "Maximum RMS of spectral velocity guidance divided by the current velocity RMS, "
            "applied independently to each sample."
        ),
    )
    parser.add_argument(
        "--spectral_guidance_eps",
        type=float,
        default=1e-6,
        help="Numerical epsilon for endpoint-to-velocity conversion and RMS limiting.",
    )
    parser.add_argument(
        "--use_paired_texture_anchor",
        action="store_true",
        help=(
            "Run a seed-matched unconditioned ODE and transfer only its interior "
            "high-frequency state residual after accepted constrained ODE steps."
        ),
    )
    parser.add_argument(
        "--texture_anchor_strength",
        type=float,
        default=0.5,
        help="Peak blend strength for paired high-frequency texture transfer.",
    )
    parser.add_argument(
        "--texture_anchor_start_t",
        type=float,
        default=0.5,
        help="First accepted ODE time eligible for paired texture transfer.",
    )
    parser.add_argument(
        "--texture_anchor_end_t",
        type=float,
        default=0.95,
        help="Last accepted ODE time eligible for paired texture transfer.",
    )
    parser.add_argument(
        "--texture_anchor_every",
        type=int,
        default=1,
        help="Apply paired texture transfer every N accepted ODE steps.",
    )
    parser.add_argument(
        "--texture_anchor_schedule",
        choices=["constant", "increasing", "decreasing", "bump"],
        default="increasing",
        help="Time schedule for the paired texture-transfer strength.",
    )
    parser.add_argument(
        "--texture_anchor_schedule_curve",
        choices=["linear", "power", "exp", "log", "cosine"],
        default="cosine",
        help="Curve used by the paired texture-transfer schedule.",
    )
    parser.add_argument(
        "--texture_anchor_peak_t",
        type=float,
        default=-1.0,
        help="Peak time for a bump texture schedule; negative selects the midpoint.",
    )
    parser.add_argument(
        "--texture_anchor_power",
        type=float,
        default=1.0,
        help="Power or sharpness used by the paired texture-transfer schedule.",
    )
    parser.add_argument(
        "--texture_anchor_filter",
        choices=["cosine", "gaussian", "butterworth"],
        default="cosine",
        help="Low-pass response whose complement defines transferred high frequencies.",
    )
    parser.add_argument(
        "--texture_anchor_cutoff",
        type=float,
        default=0.10,
        help="High-pass cutoff in cycles/pixel for paired texture transfer.",
    )
    parser.add_argument(
        "--texture_anchor_transition",
        type=float,
        default=0.02,
        help="Transition width for the paired texture high-pass filter.",
    )
    parser.add_argument(
        "--texture_anchor_order",
        type=int,
        default=4,
        help="Butterworth order for the paired texture filter.",
    )
    parser.add_argument(
        "--texture_anchor_interior_erosion",
        type=int,
        default=5,
        help="Per-class erosion radius in pixels used to protect label boundaries.",
    )
    parser.add_argument(
        "--use_highpass_stochastic_corrector",
        action="store_true",
        help=(
            "Inject interior band-pass stochastic detail only when its RMS energy "
            "is below the seed-matched unconditioned trajectory."
        ),
    )
    parser.add_argument(
        "--stochastic_corrector_strength",
        type=float,
        default=0.5,
        help="Peak fraction of the measured missing band energy injected per event.",
    )
    parser.add_argument("--stochastic_corrector_start_t", type=float, default=0.70)
    parser.add_argument("--stochastic_corrector_end_t", type=float, default=0.98)
    parser.add_argument(
        "--stochastic_corrector_every",
        type=int,
        default=1,
        help="Apply the stochastic corrector every N accepted ODE steps.",
    )
    parser.add_argument(
        "--stochastic_corrector_schedule",
        choices=["constant", "increasing", "decreasing", "bump"],
        default="increasing",
    )
    parser.add_argument(
        "--stochastic_corrector_schedule_curve",
        choices=["linear", "power", "exp", "log", "cosine"],
        default="cosine",
    )
    parser.add_argument("--stochastic_corrector_peak_t", type=float, default=-1.0)
    parser.add_argument("--stochastic_corrector_power", type=float, default=1.0)
    parser.add_argument(
        "--stochastic_corrector_filter",
        choices=["cosine", "gaussian", "butterworth"],
        default="cosine",
    )
    parser.add_argument(
        "--stochastic_corrector_spectrum",
        choices=["reference", "flat"],
        default="reference",
        help=(
            "reference randomizes phase while matching the paired unconditional "
            "band spectrum; flat uses ordinary filtered white noise."
        ),
    )
    parser.add_argument(
        "--stochastic_corrector_cutoff",
        type=float,
        default=0.06,
        help="Lower edge of the injected texture band in cycles/pixel.",
    )
    parser.add_argument(
        "--stochastic_corrector_upper_cutoff",
        type=float,
        default=0.15,
        help="Upper edge of the injected texture band in cycles/pixel.",
    )
    parser.add_argument("--stochastic_corrector_transition", type=float, default=0.02)
    parser.add_argument("--stochastic_corrector_order", type=int, default=4)
    parser.add_argument(
        "--stochastic_corrector_interior_erosion",
        type=int,
        default=7,
        help="Per-class erosion radius that keeps stochastic detail away from boundaries.",
    )
    parser.add_argument(
        "--stochastic_corrector_target_ratio",
        type=float,
        default=1.0,
        help="Target band RMS as a fraction of the paired unconditioned band RMS.",
    )
    parser.add_argument(
        "--stochastic_corrector_max_rms_ratio",
        type=float,
        default=0.35,
        help="Maximum injected RMS per event as a fraction of reference band RMS.",
    )
    parser.add_argument(
        "--stochastic_corrector_gap_tolerance",
        type=float,
        default=0.05,
        help="Do not inject unless state RMS is this fraction below its target.",
    )
    parser.add_argument(
        "--stochastic_corrector_seed_offset",
        type=int,
        default=1000003,
        help="Offset from --seed for deterministic corrector noise independent of p0.",
    )
    parser.add_argument(
        "--stochastic_corrector_file",
        default="",
        help="Diagnostics CSV; defaults to <run_dir>/highpass_stochastic_corrector.csv.",
    )
    parser.add_argument(
        "--texture_stats_file",
        default="",
        help=(
            "Statistics produced by evaluation/build_real_texture_guidance_stats.py. "
            "Required by class-variance, PSD, and Inception texture matching."
        ),
    )
    parser.add_argument(
        "--use_class_highpass_variance",
        action="store_true",
        help="Match real class-wise high-pass log-RMS statistics.",
    )
    parser.add_argument(
        "--use_psd_mean_matching",
        action="store_true",
        help="Match the real mean class-conditional radial PSD vector.",
    )
    parser.add_argument(
        "--use_psd_covariance_matching",
        action="store_true",
        help="Match covariance of standardized class-conditional radial PSD vectors.",
    )
    parser.add_argument(
        "--use_inception_feature_matching",
        action="store_true",
        help="Match PCA-whitened Inception feature mean and covariance.",
    )
    parser.add_argument("--texture_match_strength", type=float, default=0.06)
    parser.add_argument("--texture_match_start_t", type=float, default=0.65)
    parser.add_argument("--texture_match_end_t", type=float, default=0.92)
    parser.add_argument("--texture_match_every", type=int, default=2)
    parser.add_argument(
        "--texture_match_schedule",
        choices=["constant", "increasing", "decreasing", "bump"],
        default="bump",
    )
    parser.add_argument(
        "--texture_match_schedule_curve",
        choices=["linear", "power", "exp", "log", "cosine"],
        default="cosine",
    )
    parser.add_argument("--texture_match_peak_t", type=float, default=0.80)
    parser.add_argument("--texture_match_power", type=float, default=1.0)
    parser.add_argument(
        "--texture_match_max_rms_ratio",
        type=float,
        default=0.10,
        help="Maximum texture-guidance velocity RMS divided by model velocity RMS.",
    )
    parser.add_argument("--texture_match_interior_erosion", type=int, default=7)
    parser.add_argument(
        "--texture_match_gradient_cutoff",
        type=float,
        default=0.0,
        help="High-pass cutoff for the guidance gradient; 0 reuses the statistics cutoff.",
    )
    parser.add_argument("--class_highpass_variance_weight", type=float, default=1.0)
    parser.add_argument("--psd_mean_weight", type=float, default=1.0)
    parser.add_argument("--psd_covariance_weight", type=float, default=0.10)
    parser.add_argument("--inception_mean_weight", type=float, default=0.25)
    parser.add_argument("--inception_covariance_weight", type=float, default=0.10)
    parser.add_argument(
        "--inception_guidance_domain",
        choices=["highpass", "full", "both"],
        default="highpass",
    )
    parser.add_argument(
        "--inception_guidance_pca_dimensions",
        type=int,
        default=0,
        help="0 uses as many stored components as batch rank permits.",
    )
    parser.add_argument(
        "--texture_guidance_file",
        default="",
        help="Diagnostics CSV; defaults to <run_dir>/texture_statistics_guidance.csv.",
    )
    parser.add_argument(
        "--projection_x0_source",
        choices=["pred", "origin"],
        default="pred",
        help=(
            "x0 endpoint used when rebuilding projected x_t. pred uses "
            "x_t - t*v(x_t,t); origin uses the original Gaussian x0 sampled at t=0."
        ),
    )
    parser.add_argument(
        "--projection_boundary_mode",
        choices=["hard", "soft", "interior"],
        default="hard",
        help=(
            "hard projects every label pixel; soft weakens projection near label boundaries; "
            "interior only projects class interiors."
        ),
    )
    parser.add_argument(
        "--projection_boundary_kernel",
        type=int,
        default=7,
        help="Odd local-purity kernel for soft/interior projection boundary handling.",
    )
    parser.add_argument("--project_every", type=int, default=5)
    parser.add_argument("--project_start_t", type=float, default=0.45)
    parser.add_argument("--project_end_t", type=float, default=1.0)
    parser.add_argument(
        "--projection_adaptive_stop",
        action="store_true",
        help=(
            "Stop spectral projection independently per sample once its low-frequency "
            "clean-endpoint residual reaches the configured fraction of the residual at "
            "that sample's first projection event."
        ),
    )
    parser.add_argument(
        "--projection_adaptive_residual_ratio",
        type=float,
        default=0.5,
        help=(
            "Adaptive stopping threshold for current low-band residual RMS divided by "
            "the first-event residual RMS."
        ),
    )
    parser.add_argument(
        "--projection_adaptive_min_events",
        type=int,
        default=3,
        help="Minimum eligible projection events before adaptive stopping is allowed.",
    )
    parser.add_argument(
        "--projection_adaptive_patience",
        type=int,
        default=1,
        help="Consecutive below-threshold events required before stopping projection.",
    )
    parser.add_argument(
        "--projection_adaptive_boundary_guard",
        action="store_true",
        help=(
            "Allow adaptive stopping only when a boundary-localized spectral residual "
            "also reaches its configured fraction of the first-event residual."
        ),
    )
    parser.add_argument(
        "--projection_adaptive_boundary_residual_ratio",
        type=float,
        default=0.8,
        help="Boundary-residual ratio required by the adaptive stopping guard.",
    )
    parser.add_argument(
        "--projection_adaptive_boundary_width",
        type=int,
        default=8,
        help="Half-width in pixels of the smooth label-boundary guard band.",
    )
    parser.add_argument(
        "--projection_adaptive_boundary_cutoff",
        type=float,
        default=0.12,
        help="Low-pass cutoff used to assess boundary convergence.",
    )
    parser.add_argument(
        "--projection_adaptive_stop_file",
        default="",
        help=(
            "CSV path for per-sample adaptive residual and stop events. Defaults to "
            "adaptive_projection_stops.csv beside the output images."
        ),
    )
    parser.add_argument(
        "--use_blur_time_shift_projection",
        "--use_time_travel_projection",
        dest="use_blur_time_shift_projection",
        action="store_true",
        help=(
            "Use bounded per-sample Time-Travel projection. A seed-matched "
            "unconditional trajectory defines the predicted-clean interior-blur clock. "
            "A projected endpoint is accepted when its matching unconditional timestamp "
            "is within epsilon; otherwise the projected endpoint pair is reconstructed "
            "at that earlier timestamp and ODE integration resumes, up to K travels."
        ),
    )
    parser.add_argument(
        "--time_travel_control_metric",
        choices=["interior_blur", "fid", "fid_ssim"],
        default="interior_blur",
        help=(
            "Score inverted against the seed-matched unconditional trajectory. "
            "fid uses only a decomposable calibrated Inception FID proxy. "
            "fid_ssim subtracts --time_travel_ssim_weight times paired SSIM."
        ),
    )
    parser.add_argument(
        "--time_travel_fid_calibration",
        default="",
        help=(
            "NPZ calibration produced by "
            "evaluation/build_time_travel_fid_calibration.py. Required when "
            "--time_travel_control_metric fid or fid_ssim."
        ),
    )
    parser.add_argument(
        "--time_travel_ssim_weight",
        type=float,
        default=10.0,
        help="Lambda in the online control score FID_proxy - lambda * SSIM.",
    )
    parser.add_argument(
        "--time_travel_ssim_window_size",
        type=int,
        default=7,
        help="Odd local window size for skimage-compatible online SSIM.",
    )
    parser.add_argument(
        "--blur_time_shift_epsilon",
        "--time_travel_epsilon",
        dest="blur_time_shift_epsilon",
        type=float,
        default=0.10,
        help=(
            "Maximum timestamp gap t-t_match for accepting the projected state at its "
            "current time. Larger gaps trigger Time-Travel when budget remains."
        ),
    )
    parser.add_argument(
        "--blur_time_shift_max_projections",
        type=int,
        default=50,
        help=(
            "Legacy safety ceiling on Time-Travel events. The effective K is the "
            "smaller of this value and --time_travel_max_travels."
        ),
    )
    parser.add_argument(
        "--blur_time_shift_max_rewinds",
        "--time_travel_max_travels",
        dest="blur_time_shift_max_rewinds",
        type=int,
        default=50,
        help="Maximum number K of state-changing Time-Travel events per sample.",
    )
    parser.add_argument(
        "--blur_time_shift_max_shift",
        "--time_travel_max_shift",
        dest="blur_time_shift_max_shift",
        type=float,
        default=0.05,
        help="Maximum flow-time decrease applied by one Time-Travel event.",
    )
    parser.add_argument(
        "--blur_time_shift_min_t",
        "--time_travel_start_t",
        dest="blur_time_shift_min_t",
        type=float,
        default=0.30,
        help="Start of the flow-time window in which projection may be attempted.",
    )
    parser.add_argument(
        "--blur_time_shift_max_t",
        "--time_travel_end_t",
        dest="blur_time_shift_max_t",
        type=float,
        default=0.60,
        help="End of the flow-time window in which projection may be attempted.",
    )
    parser.add_argument(
        "--blur_time_shift_boundary_margin",
        type=int,
        default=5,
        help="Pixels excluded around label boundaries when measuring interior blur.",
    )
    parser.add_argument(
        "--blur_time_shift_recovery_steps",
        "--time_travel_recovery_steps",
        dest="blur_time_shift_recovery_steps",
        type=int,
        default=1,
        help=(
            "Base ODE steps beyond the pre-travel timestamp before projection is tested "
            "again. The solver lands exactly on this next event time."
        ),
    )
    parser.add_argument(
        "--blur_time_shift_max_iterations",
        type=int,
        default=0,
        help=(
            "Safety cap on Time-Travel solver iterations; 0 derives a cap from --steps, "
            "--time_travel_max_travels, and --time_travel_max_shift."
        ),
    )
    parser.add_argument(
        "--blur_time_shift_file",
        default="",
        help=(
            "CSV path for projection/Time-Travel decisions. Defaults to "
            "blur_time_shift_projection.csv beside the output images."
        ),
    )
    parser.add_argument(
        "--blur_time_shift_reference_file",
        default="",
        help=(
            "CSV path for the seed-matched unconditional blur clock. Defaults to "
            "blur_time_shift_reference.csv beside the output images."
        ),
    )
    parser.add_argument("--final_projection", action="store_true")
    parser.add_argument(
        "--final_projection_repeats",
        type=int,
        default=1,
        help="Number of post-sampling projection passes when --final_projection is enabled.",
    )

    parser.add_argument(
        "--use_flow_manifold_projection",
        action="store_true",
        help=(
            "Use alternating clean-endpoint projection and reverse/forward ODE solves. "
            "Only a bounded low-frequency latent correction is retained, and the saved "
            "image is always produced by a final unconditional p0-to-p1 ODE solve."
        ),
    )
    parser.add_argument(
        "--manifold_projection_cycles",
        type=int,
        default=2,
        help="Number of endpoint -> reverse ODE -> latent proximal -> forward ODE cycles.",
    )
    parser.add_argument(
        "--manifold_candidate_count",
        type=int,
        default=1,
        help=(
            "Number of unconditional p0 candidates generated per target before projection. "
            "The candidate with the smallest low-frequency target residual is retained."
        ),
    )
    parser.add_argument(
        "--manifold_candidate_steps",
        type=int,
        default=20,
        help="ODE steps used to score each unconditional p0 candidate.",
    )
    parser.add_argument(
        "--manifold_candidate_target",
        choices=["projection", "simulated"],
        default="projection",
        help=(
            "Low-frequency target used only for best-of-K latent selection. "
            "projection reuses --projection_spectral_target; simulated uses the "
            "paired trainA image while endpoint projection may still target the label."
        ),
    )
    parser.add_argument(
        "--manifold_endpoint_strength",
        type=float,
        default=1.0,
        help="Spectral projection strength applied to each temporary clean endpoint.",
    )
    parser.add_argument(
        "--manifold_reverse_steps",
        type=int,
        default=0,
        help="Reverse ODE steps per cycle; 0 uses --steps.",
    )
    parser.add_argument(
        "--manifold_latent_strength",
        type=float,
        default=0.20,
        help="Fraction of the reverse-ODE latent correction accepted per cycle.",
    )
    parser.add_argument(
        "--manifold_latent_cutoff",
        type=float,
        default=0.04,
        help=(
            "Cosine low-pass cutoff in cycles/pixel for accepted latent corrections. "
            "The original latent high-frequency component remains unchanged unless "
            "optional whole-latent moment restoration is enabled."
        ),
    )
    parser.add_argument(
        "--manifold_latent_transition",
        type=float,
        default=0.01,
        help="Cosine transition width for the latent low-pass trust region.",
    )
    parser.add_argument(
        "--manifold_max_step_rms_ratio",
        type=float,
        default=0.10,
        help="Maximum accepted latent-step RMS divided by the original p0 RMS.",
    )
    parser.add_argument(
        "--manifold_max_total_rms_ratio",
        type=float,
        default=0.20,
        help="Maximum total latent drift RMS divided by the original p0 RMS.",
    )
    parser.add_argument(
        "--manifold_restandardize_latent",
        action="store_true",
        help=(
            "Restore each updated latent's global mean/std to its original p0 draw. "
            "Disabled by default so the untouched high-frequency latent is exact."
        ),
    )
    parser.add_argument(
        "--no_manifold_restandardize_latent",
        dest="manifold_restandardize_latent",
        action="store_false",
        help="Keep the accepted latent moments instead of restoring the p0 moments.",
    )
    parser.add_argument(
        "--manifold_stop_residual_ratio",
        type=float,
        default=0.0,
        help=(
            "Stop updating a sample once its low-frequency residual is this fraction "
            "of the selected trajectory's initial projection-target residual; "
            "0 disables stopping."
        ),
    )
    parser.add_argument(
        "--manifold_projection_file",
        default="",
        help=(
            "CSV path for candidate and manifold-projection diagnostics. Defaults to "
            "flow_manifold_projection.csv beside the output images."
        ),
    )

    parser.add_argument(
        "--use_topology_guided_weight",
        action="store_true",
        help=(
            "Downweight projection and structure losses near exact label boundaries while "
            "retaining stronger guidance in stable class interiors."
        ),
    )
    parser.add_argument(
        "--topology_boundary_width",
        type=int,
        default=8,
        help="Boundary-band width in pixels for topology-guided confidence weighting.",
    )
    parser.add_argument(
        "--topology_weight_power",
        type=float,
        default=1.0,
        help="Power applied to the boundary-to-interior confidence ramp.",
    )
    parser.add_argument(
        "--topology_min_weight",
        type=float,
        default=0.05,
        help="Minimum guidance weight at label boundaries, in [0,1].",
    )

    parser.add_argument("--use_structure_constraint", action="store_true")
    parser.add_argument(
        "--structure_strength",
        type=float,
        default=0.20,
        help="Relative strength for u_constraint = -eta(t) grad phi_structure.",
    )
    parser.add_argument("--structure_start_t", type=float, default=0.35)
    parser.add_argument(
        "--structure_peak_t",
        type=float,
        default=-1.0,
        help=(
            "Peak time for --structure_schedule bump. Negative means midpoint "
            "between structure_start_t and structure_end_t."
        ),
    )
    parser.add_argument("--structure_end_t", type=float, default=1.0)
    parser.add_argument(
        "--structure_schedule",
        choices=["increasing", "decreasing", "constant", "bump"],
        default="increasing",
        help=(
            "Time schedule for structure strength inside [structure_start_t, structure_end_t]. "
            "bump rises to structure_peak_t and then fades before late texture synthesis."
        ),
    )
    parser.add_argument(
        "--structure_schedule_curve",
        choices=["linear", "power", "exp", "log", "cosine"],
        default="power",
        help=(
            "Curve used by the structure schedule. power preserves the old behavior; "
            "exp changes slowly then sharply; log changes sharply then slowly; cosine is smooth."
        ),
    )
    parser.add_argument(
        "--structure_power",
        type=float,
        default=2.0,
        help="Power or sharpness used by the power/exp/log structure schedule curves.",
    )
    parser.add_argument(
        "--structure_blur_kernel",
        type=int,
        default=17,
        help="Odd kernel size for low-frequency structure matching. 1 disables blur.",
    )
    parser.add_argument(
        "--structure_target",
        choices=["label", "simulated"],
        default="label",
        help="Target image y for phi_structure: label uses class means; simulated uses paired trainA images.",
    )
    parser.add_argument(
        "--structure_loss",
        choices=["mse", "kl"],
        default="mse",
        help="Phi loss for structure correction: mse between blurred images or pixelwise Bernoulli KL.",
    )
    parser.add_argument(
        "--structure_kl_eps",
        type=float,
        default=1e-6,
        help="Numerical clamp epsilon for --structure_loss kl.",
    )
    parser.add_argument(
        "--structure_grad_mode",
        choices=["velocity_rms", "raw"],
        default="velocity_rms",
        help="velocity_rms scales the constraint gradient relative to the model velocity.",
    )
    parser.add_argument(
        "--constraint_log_every",
        type=int,
        default=10,
        help="Print structure loss and velocity perturbation every N ODE steps. Set 0 to disable.",
    )
    parser.add_argument(
        "--constraint_log_first_batch_only",
        action="store_true",
        help="Only print constraint diagnostics for the first sampling batch.",
    )

    parser.add_argument("--save_labels", action="store_true", default=True)
    parser.add_argument("--no_save_labels", dest="save_labels", action="store_false")
    parser.add_argument("--save_simulated", action="store_true", default=True)
    parser.add_argument("--no_save_simulated", dest="save_simulated", action="store_false")
    parser.add_argument("--save_grid", action="store_true")
    parser.add_argument("--grid_samples", type=int, default=64)
    parser.add_argument("--grid_dir", default="", help="Directory for sample grids. Defaults to output_dir.")
    parser.add_argument("--grid_filename", default="sample_grid.png")
    parser.add_argument("--grid_nrow", type=int, default=4)
    parser.add_argument("--grid_images_per_file", type=int, default=16)
    parser.add_argument("--drop_incomplete_grid", action="store_true")
    parser.add_argument("--save_summary_grid", action="store_true")
    parser.add_argument("--summary_grid_samples", type=int, default=64)
    parser.add_argument(
        "--summary_grid_dir",
        default="",
        help="Directory for the 8x8 summary grid. Defaults to grid_dir/output_dir.",
    )
    parser.add_argument("--summary_grid_filename", default="summary_grid_8x8.png")
    parser.add_argument("--summary_grid_nrow", type=int, default=8)
    parser.add_argument(
        "--record_blur_trajectory",
        action="store_true",
        help=(
            "Record per-image blur/noise metrics over accepted ODE states and, in "
            "projected_state mode, immediately before/after each projection."
        ),
    )
    parser.add_argument(
        "--blur_trajectory_file",
        default="",
        help="Trajectory CSV path. Defaults to <run_dir>/blur_trajectory.csv.",
    )
    parser.add_argument("--trajectory_every", type=int, default=1)
    parser.add_argument(
        "--trajectory_max_images",
        type=int,
        default=64,
        help="Maximum traced samples; 0 traces every generated sample.",
    )
    parser.add_argument("--trajectory_denoise_sigma", type=float, default=1.0)
    parser.add_argument("--trajectory_reblur_sigma", type=float, default=1.5)
    parser.add_argument("--trajectory_boundary_margin", type=int, default=5)
    parser.add_argument(
        "--trajectory_class_ids",
        default="",
        help=(
            "Optional comma-separated semantic class IDs whose interior texture "
            "metrics are recorded separately in the trajectory CSV."
        ),
    )
    parser.add_argument(
        "--trajectory_label_dir",
        default="",
        help=(
            "Optional directory of direct-ID masks named like generated samples "
            "(sample_000000.png, ...). These masks are used only by the blur "
            "trajectory recorder. This lets an unconditional trajectory use "
            "semantic masks predicted from its final images without conditioning "
            "the ODE on those masks."
        ),
    )
    parser.add_argument(
        "--trajectory_class_min_pixels",
        type=int,
        default=16,
        help="Minimum eroded interior pixels required for a class-wise measurement.",
    )
    parser.add_argument(
        "--save_trajectory_images",
        action="store_true",
        help="Save selected intermediate ODE states while recording a blur trajectory.",
    )
    parser.add_argument(
        "--trajectory_image_dir",
        default="",
        help="Snapshot directory. Defaults to <run_dir>/trajectory_images.",
    )
    parser.add_argument(
        "--trajectory_image_max_samples",
        type=int,
        default=4,
        help="Maximum samples whose states are saved; 0 saves every traced sample.",
    )
    parser.add_argument(
        "--trajectory_image_steps",
        default="0,24,32,40,51,56,64,72,76,80",
        help="Comma-separated zero-based ODE step indices to save.",
    )
    parser.add_argument(
        "--trajectory_image_phases",
        default="initial_state,accepted_state,predicted_clean_endpoint",
        help="Comma-separated recorder phases to save.",
    )
    parser.add_argument(
        "--record_paired_state_rms",
        action="store_true",
        help=(
            "Rerun an unconditioned trajectory from the identical x0 and record "
            "exact constrained-vs-unconditioned pre-clamp RMS distances."
        ),
    )
    parser.add_argument(
        "--paired_state_rms_file",
        default="",
        help="Per-image paired RMS CSV. Defaults to <run_dir>/preclamp_paired_state_rms.csv.",
    )
    parser.add_argument("--paired_state_rms_every", type=int, default=1)
    parser.add_argument(
        "--paired_state_rms_max_images",
        type=int,
        default=64,
        help="Maximum paired samples; 0 records every generated sample.",
    )
    return parser


def parse_float_list(value):
    return [float(v.strip()) for v in str(value).split(",") if v.strip()]


def parse_optional_int_list(value):
    if not value:
        return None
    return [int(float(v.strip())) for v in str(value).split(",") if v.strip()]


def resolve_class_configuration(args):
    """Resolve and validate the semantic-label schema used by all constraints."""

    if args.five_class_labels:
        if args.num_classes not in (0, len(FIVE_CLASS_NAMES)):
            raise ValueError("--five_class_labels requires --num_classes 5 (or 0).")
        args.num_classes = len(FIVE_CLASS_NAMES)
        if args.class_means == DEFAULT_CLASS_MEANS:
            args.class_means = FIVE_CLASS_MEANS
        if args.class_stds == DEFAULT_CLASS_STDS:
            args.class_stds = FIVE_CLASS_STDS
        if not args.class_values:
            args.class_values = FIVE_CLASS_VALUES

    class_means = parse_float_list(args.class_means)
    class_stds = parse_float_list(args.class_stds)
    if len(class_means) != len(class_stds):
        raise ValueError("--class_means and --class_stds must have the same length.")
    if not class_means:
        raise ValueError("--class_means must contain at least one value.")
    num_classes = int(args.num_classes) if args.num_classes > 0 else len(class_means)
    if num_classes != len(class_means):
        raise ValueError("--num_classes must match the number of --class_means entries.")
    if any(std <= 0.0 for std in class_stds):
        raise ValueError("All --class_stds entries must be positive.")

    class_values = parse_optional_int_list(args.class_values)
    if class_values is not None and len(class_values) != num_classes:
        raise ValueError("--class_values must have one entry per class.")

    args.num_classes = num_classes
    if args.five_class_labels:
        class_names = list(FIVE_CLASS_NAMES)
        if class_values is not None and sorted(class_values) == list(range(num_classes)):
            class_names = [FIVE_CLASS_NAMES[value] for value in class_values]
    else:
        class_names = [f"class_{index}" for index in range(num_classes)]
    return class_means, class_stds, class_values, class_names


def validate_probability_window(start_t, end_t, name):
    if not 0.0 <= start_t <= 1.0:
        raise ValueError(f"--{name}_start_t must be in [0, 1].")
    if not 0.0 <= end_t <= 1.0:
        raise ValueError(f"--{name}_end_t must be in [0, 1].")
    if end_t < start_t:
        raise ValueError(f"--{name}_end_t must be >= --{name}_start_t.")


def get_model_config(args, checkpoint_args):
    def from_cli_or_ckpt(name, default):
        value = getattr(args, name)
        if value is not None:
            return value
        return checkpoint_args.get(name, default)

    channel_mults = from_cli_or_ckpt("channel_mults", "1,2,4,4")
    return {
        "image_size": int(from_cli_or_ckpt("image_size", 256)),
        "channels": int(from_cli_or_ckpt("channels", 1)),
        "base_channels": int(from_cli_or_ckpt("base_channels", 64)),
        "channel_mults": parse_int_tuple(channel_mults),
        "num_res_blocks": int(from_cli_or_ckpt("num_res_blocks", 2)),
        "dropout": float(from_cli_or_ckpt("dropout", 0.0)),
    }


def load_model(args, config, device):
    checkpoint = torch_load_checkpoint(args.checkpoint, map_location=device)
    model = FlowUNet(
        in_channels=config["channels"],
        base_channels=config["base_channels"],
        channel_mults=config["channel_mults"],
        num_res_blocks=config["num_res_blocks"],
        dropout=config["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)

    if args.use_ema and checkpoint.get("ema") is not None:
        ema = EMA(model, decay=checkpoint["ema"].get("decay", 0.9999))
        ema.load_state_dict(checkpoint["ema"])
        ema.copy_to(model)
        print("Loaded EMA weights.")
    else:
        print("Loaded raw model weights.")

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if getattr(args, "auto_inference_microbatch", False):
        model = AutoMicrobatchModel(model, args.batch_size).eval()
    return model


def list_label_files(label_dir, recursive=False):
    label_dir = Path(label_dir)
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory does not exist: {label_dir}")
    iterator = label_dir.rglob("*") if recursive else label_dir.glob("*")
    files = sorted(p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise ValueError(f"No label files found in {label_dir}")
    return files


def choose_label_files(label_files, num_samples, seed, random_labels):
    label_files = list(label_files)
    if num_samples <= 0:
        num_samples = len(label_files)

    if not random_labels:
        if num_samples <= len(label_files):
            return label_files[:num_samples]
        repeats = int(math.ceil(num_samples / len(label_files)))
        return (label_files * repeats)[:num_samples]

    generator = torch.Generator().manual_seed(int(seed))
    ordered = []
    while len(ordered) < num_samples:
        perm = torch.randperm(len(label_files), generator=generator).tolist()
        ordered.extend(label_files[index] for index in perm)
    return ordered[:num_samples]


def decode_label(mask, num_classes, class_values=None):
    mask = torch.as_tensor(mask, dtype=torch.float32)
    if class_values is not None:
        values = torch.as_tensor(class_values, dtype=torch.float32).view(-1, 1, 1)
        distances = (mask.unsqueeze(0) - values).abs()
        return torch.argmin(distances, dim=0).long()

    max_value = float(mask.max().item()) if mask.numel() else 0.0
    if max_value <= max(num_classes - 1, 1):
        decoded = torch.round(mask).long()
    else:
        decoded = torch.round(mask / 255.0 * float(num_classes - 1)).long()
    return decoded.clamp_(0, num_classes - 1)


class LabelFolderDataset(Dataset):
    def __init__(self, label_files, image_size, num_classes, class_values=None, label_root=None):
        self.label_files = list(label_files)
        self.image_size = int(image_size)
        self.num_classes = int(num_classes)
        self.class_values = class_values
        self.label_root = Path(label_root) if label_root is not None else None

    def __len__(self):
        return len(self.label_files)

    def __getitem__(self, index):
        path = self.label_files[index]
        with Image.open(path) as image:
            image = image.convert("L").resize((self.image_size, self.image_size), Image.NEAREST)
            if hasattr(image, "get_flattened_data"):
                flat_pixels = image.get_flattened_data()
            else:
                flat_pixels = image.getdata()
            mask = torch.tensor(list(flat_pixels), dtype=torch.float32)
            mask = mask.view(self.image_size, self.image_size)
        mask = decode_label(mask, self.num_classes, self.class_values)
        if self.label_root is not None:
            source_name = str(path.relative_to(self.label_root))
        else:
            source_name = path.name
        return mask, source_name


def class_mean_image(masks, class_means, channels):
    means = class_means.to(device=masks.device, dtype=torch.float32)
    target_01 = means[masks].unsqueeze(1)
    if channels > 1:
        target_01 = target_01.repeat(1, channels, 1, 1)
    return target_01 * 2.0 - 1.0


def resolve_spectral_projection_target(
    masks,
    class_means,
    channels,
    target_type,
    simulated_target=None,
):
    target_type = str(target_type).lower()
    if target_type == "label":
        return class_mean_image(masks, class_means, channels=channels)
    if target_type == "simulated":
        if simulated_target is None:
            raise ValueError(
                "--projection_spectral_target simulated requires paired simulated images."
            )
        return simulated_target.detach().to(device=masks.device, dtype=class_means.dtype)
    raise ValueError(f"Unknown spectral projection target: {target_type}")


def box_blur(x, kernel_size):
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return x
    if kernel_size % 2 == 0:
        raise ValueError("Blur kernel size must be odd.")
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)


def apply_schedule_curve(ratio, power=1.0, curve="power"):
    ratio = min(max(float(ratio), 0.0), 1.0)
    power = float(power)
    curve = str(curve).lower()

    if curve == "linear":
        return ratio
    if curve == "power":
        return ratio ** power
    if curve == "exp":
        sharpness = max(power, 1e-6)
        if sharpness > 60.0:
            sharpness = 60.0
        return math.expm1(sharpness * ratio) / math.expm1(sharpness)
    if curve == "log":
        sharpness = max(power, 1e-6)
        return math.log1p(sharpness * ratio) / math.log1p(sharpness)
    if curve == "cosine":
        return 0.5 - 0.5 * math.cos(math.pi * ratio)
    raise ValueError(f"Unknown schedule curve: {curve}")


def scheduled_strength(
    t_value,
    start_t,
    end_t,
    max_strength,
    power=1.0,
    schedule="increasing",
    curve="power",
    peak_t=-1.0,
    floor_ratio=0.0,
    beta_concentration=4.0,
    decay_start_t=-1.0,
):
    if max_strength <= 0.0 or t_value < start_t or t_value > end_t:
        return 0.0
    if end_t <= start_t:
        return float(max_strength)
    ratio = (t_value - start_t) / (end_t - start_t)
    ratio = min(max(ratio, 0.0), 1.0)
    schedule = str(schedule).lower()
    if schedule == "increasing":
        weight = apply_schedule_curve(ratio, power=power, curve=curve)
    elif schedule == "decreasing":
        weight = apply_schedule_curve(1.0 - ratio, power=power, curve=curve)
    elif schedule == "constant":
        weight = 1.0
    elif schedule == "bump":
        peak_t = 0.5 * (start_t + end_t) if float(peak_t) < 0.0 else float(peak_t)
        peak_ratio = (peak_t - start_t) / (end_t - start_t)
        peak_ratio = min(max(peak_ratio, 0.0), 1.0)
        if peak_ratio <= 0.0:
            local_ratio = 1.0 - ratio
        elif peak_ratio >= 1.0:
            local_ratio = ratio
        elif ratio <= peak_ratio:
            local_ratio = ratio / peak_ratio
        else:
            local_ratio = (1.0 - ratio) / (1.0 - peak_ratio)
        weight = apply_schedule_curve(local_ratio, power=power, curve=curve)
    elif schedule == "beta":
        peak_t = 0.5 * (start_t + end_t) if float(peak_t) < 0.0 else float(peak_t)
        peak_ratio = (peak_t - start_t) / (end_t - start_t)
        peak_ratio = min(max(peak_ratio, 1e-6), 1.0 - 1e-6)
        concentration = max(float(beta_concentration), 1e-6)
        left_power = peak_ratio * concentration
        right_power = (1.0 - peak_ratio) * concentration
        if ratio <= 0.0 or ratio >= 1.0:
            weight = 0.0
        else:
            log_weight = (
                left_power * math.log(ratio / peak_ratio)
                + right_power * math.log((1.0 - ratio) / (1.0 - peak_ratio))
            )
            weight = math.exp(log_weight)
    elif schedule == "warmup_cosine":
        peak_t = 0.5 * (start_t + end_t) if float(peak_t) < 0.0 else float(peak_t)
        peak_ratio = (peak_t - start_t) / (end_t - start_t)
        peak_ratio = min(max(peak_ratio, 0.0), 1.0)
        if peak_ratio <= 0.0:
            weight = 0.5 + 0.5 * math.cos(math.pi * ratio)
        elif peak_ratio >= 1.0 or ratio <= peak_ratio:
            weight = ratio / max(peak_ratio, 1e-12)
        else:
            decay_ratio = (ratio - peak_ratio) / (1.0 - peak_ratio)
            weight = 0.5 + 0.5 * math.cos(math.pi * decay_ratio)
    elif schedule == "plateau_cosine":
        decay_start_t = (
            0.5 * (start_t + end_t)
            if float(decay_start_t) < 0.0
            else float(decay_start_t)
        )
        decay_ratio_start = (decay_start_t - start_t) / (end_t - start_t)
        decay_ratio_start = min(max(decay_ratio_start, 0.0), 1.0)
        if ratio <= decay_ratio_start or decay_ratio_start >= 1.0:
            weight = 1.0
        else:
            local_ratio = (ratio - decay_ratio_start) / (1.0 - decay_ratio_start)
            weight = 0.5 + 0.5 * math.cos(math.pi * local_ratio)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")
    floor_ratio = min(max(float(floor_ratio), 0.0), 1.0)
    weight = floor_ratio + (1.0 - floor_ratio) * weight
    return float(max_strength) * weight


def step_invariant_projection_strength(args, reference_strength, dt=None):
    """Convert a reference per-event blend to the current ODE discretization.

    If ``alpha_ref`` is calibrated at ``N_ref`` steps, this is equivalent to
    deriving a continuous rate from alpha_ref and integrating it over the
    current event interval:

        alpha_N = 1 - (1 - alpha_ref) ** (N_ref / N).

    Spectral velocity guidance is already multiplied by the ODE ``dt`` and is
    therefore step-count stable without this conversion.
    """

    strength = float(reference_strength)
    if not args.projection_step_invariant_strength:
        return strength
    if args.spectral_update_mode == "velocity_rms":
        return strength
    if strength <= 0.0:
        return 0.0
    if strength >= 1.0:
        return 1.0

    if dt is None:
        exponent = float(args.projection_strength_reference_steps) / float(args.steps)
    else:
        exponent = float(args.projection_strength_reference_steps) * float(dt)
    return -math.expm1(exponent * math.log1p(-strength))


def scheduled_projection_strengths(args, t_value, dt=None):
    """Return low- and medium-band strengths at one projection event time."""

    if getattr(args, "projection_spectral_solver", "blend") == "quadratic":
        # This is an activation marker; the exact solver has no blend strength.
        return 1.0, 0.0
    schedule_weight = projection_schedule_weight(args, t_value)
    low_strength = float(args.projection_strength) * schedule_weight
    mid_strength = float(args.projection_spectral_mid_strength) * schedule_weight
    return (
        step_invariant_projection_strength(args, low_strength, dt=dt),
        step_invariant_projection_strength(args, mid_strength, dt=dt),
    )


def projection_schedule_weight(args, t_value):
    """Return an unnormalized projection schedule weight in [0, 1]."""

    return scheduled_strength(
        t_value,
        args.project_start_t,
        args.project_end_t,
        1.0,
        args.projection_power,
        args.projection_schedule,
        args.projection_schedule_curve,
        args.projection_peak_t,
        floor_ratio=getattr(args, "projection_schedule_floor_ratio", 0.0),
        beta_concentration=getattr(
            args,
            "projection_schedule_beta_concentration",
            4.0,
        ),
        decay_start_t=getattr(args, "projection_schedule_decay_start_t", -1.0),
    )


def cumulative_projection_enabled(args):
    return float(getattr(args, "projection_cumulative_weight", -1.0)) >= 0.0


def projection_mid_band_enabled(args):
    if cumulative_projection_enabled(args):
        return float(getattr(args, "projection_spectral_mid_cumulative_weight", 0.0)) > 0.0
    return float(args.projection_spectral_mid_strength) > 0.0


def _cumulative_event_strength(total_weight, normalized_mass):
    total_weight = float(total_weight)
    normalized_mass = float(normalized_mass)
    if total_weight <= 0.0 or normalized_mass <= 0.0:
        return 0.0
    if total_weight == 1.0:
        return 1.0
    return -math.expm1(normalized_mass * math.log1p(-total_weight))


def build_cumulative_projection_plan(args, times):
    """Allocate a fixed total spectral blend over the actual projection events.

    Event schedule masses are integrated with midpoint cells on the supplied ODE
    time grid. If q_k is an event's normalized mass and C is the requested total,
    alpha_k = 1 - (1 - C)**q_k, hence 1-prod_k(1-alpha_k) = C.
    At C=1 the limit is alpha_k=1 for q_k>0 and zero for zero-mass events.
    """

    if not cumulative_projection_enabled(args):
        return {"enabled": False, "events": []}

    time_values = [float(value) for value in times.detach().cpu().tolist()]
    events = []
    for step_index in range(len(time_values) - 1):
        event_time = time_values[step_index + 1]
        if projection_is_active(args, event_time, step_index):
            events.append({"step_index": step_index, "t": event_time})
    if not events:
        raise ValueError(
            "Cumulative projection is enabled, but the time grid and --project_every "
            "produce no events inside the projection window."
        )

    support_start = float(args.project_start_t)
    support_end = float(args.project_end_t)
    event_times = [event["t"] for event in events]
    for event_index, event in enumerate(events):
        if len(events) == 1:
            time_mass = support_end - support_start
        else:
            left = (
                support_start
                if event_index == 0
                else 0.5 * (event_times[event_index - 1] + event["t"])
            )
            right = (
                support_end
                if event_index == len(events) - 1
                else 0.5 * (event["t"] + event_times[event_index + 1])
            )
            time_mass = max(right - left, 0.0)
        if len(events) == 1 and time_mass <= 0.0:
            time_mass = 1.0
        schedule_weight = projection_schedule_weight(args, event["t"])
        event["time_mass"] = float(time_mass)
        event["schedule_weight"] = float(schedule_weight)
        event["raw_mass"] = float(time_mass * schedule_weight)

    total_mass = sum(event["raw_mass"] for event in events)
    if total_mass <= 0.0:
        raise ValueError(
            "The cumulative projection schedule has zero mass at all active events. "
            "Increase --projection_schedule_floor_ratio or change the schedule/window."
        )

    low_total = float(args.projection_cumulative_weight)
    mid_total = float(args.projection_spectral_mid_cumulative_weight)
    for event in events:
        normalized_mass = event["raw_mass"] / total_mass
        event["normalized_mass"] = float(normalized_mass)
        event["low_strength"] = _cumulative_event_strength(low_total, normalized_mass)
        event["mid_strength"] = _cumulative_event_strength(mid_total, normalized_mass)

    realized_low = 1.0 - math.prod(1.0 - event["low_strength"] for event in events)
    realized_mid = 1.0 - math.prod(1.0 - event["mid_strength"] for event in events)
    return {
        "enabled": True,
        "normalization": "time_mass_hazard",
        "formula": "alpha_k=1-(1-C)^q_k",
        "schedule": str(args.projection_schedule),
        "schedule_curve": str(args.projection_schedule_curve),
        "support": [support_start, support_end],
        "event_count": len(events),
        "configured_low_cumulative_weight": low_total,
        "configured_mid_cumulative_weight": mid_total,
        "realized_low_cumulative_weight": realized_low,
        "realized_mid_cumulative_weight": realized_mid,
        "events": events,
    }


def texture_statistics_matching_enabled(args):
    return bool(
        args.use_class_highpass_variance
        or args.use_psd_mean_matching
        or args.use_psd_covariance_matching
        or args.use_inception_feature_matching
    )


def scheduled_texture_match_strength(args, t_value, step_index, check_every=True):
    if not texture_statistics_matching_enabled(args):
        return 0.0
    if check_every and (int(step_index) + 1) % int(args.texture_match_every) != 0:
        return 0.0
    return scheduled_strength(
        t_value,
        args.texture_match_start_t,
        args.texture_match_end_t,
        args.texture_match_strength,
        args.texture_match_power,
        args.texture_match_schedule,
        args.texture_match_schedule_curve,
        args.texture_match_peak_t,
    )


def build_texture_feature_extractor(texture_stats, device):
    if "inception" not in texture_stats:
        raise ValueError(
            "The texture statistics file has no Inception statistics. Rebuild it "
            "with --compute_inception."
        )
    metadata = texture_stats["inception"]
    if metadata.get("model_type") != "inception_v3":
        raise ValueError("Only inception_v3 texture guidance is currently supported.")
    from evaluation.fid_evaluate import InceptionFeatureExtractor

    extractor = InceptionFeatureExtractor(
        model_type="inception_v3",
        checkpoint_path=metadata.get("checkpoint") or None,
    ).to(device)
    extractor.eval()
    for parameter in extractor.parameters():
        parameter.requires_grad_(False)
    return extractor


def build_time_travel_quality_scorer(args, device):
    """Build the repository-compatible Inception scorer only when requested."""

    if args.time_travel_control_metric not in {"fid", "fid_ssim"}:
        return None
    from evaluation.fid_evaluate import InceptionFeatureExtractor

    extractor = InceptionFeatureExtractor(model_type="inception_v3").to(device)
    return FIDSSIMTimeTravelScorer(
        extractor,
        args.time_travel_fid_calibration,
        ssim_weight=args.time_travel_ssim_weight,
        ssim_window_size=args.time_travel_ssim_window_size,
        score_mode=args.time_travel_control_metric,
        device=device,
    )


def rms_per_sample(x):
    return x.flatten(1).pow(2).mean(dim=1).sqrt().view(-1, 1, 1, 1)


def apply_texture_statistics_velocity_guidance(
    x,
    velocity,
    t_value,
    class_masks,
    texture_stats,
    feature_extractor,
    args,
    strength,
):
    """Descend real-texture losses through the predicted clean endpoint."""

    if strength <= 0.0:
        return velocity, {"active": False, "strength": float(strength)}
    remaining_time = max(1.0 - float(t_value), float(args.spectral_guidance_eps))
    with torch.enable_grad():
        clean_x1 = (x + remaining_time * velocity).detach().requires_grad_(True)
        clean_x01 = ((clean_x1 + 1.0) * 0.5).clamp(0.0, 1.0)
        loss, loss_stats = texture_guidance_losses(
            clean_x01,
            class_masks,
            texture_stats,
            use_class_variance=args.use_class_highpass_variance,
            use_psd_mean=args.use_psd_mean_matching,
            use_psd_covariance=args.use_psd_covariance_matching,
            feature_extractor=(
                feature_extractor if args.use_inception_feature_matching else None
            ),
            inception_domain=args.inception_guidance_domain,
            inception_pca_dimensions=args.inception_guidance_pca_dimensions,
            class_variance_weight=args.class_highpass_variance_weight,
            psd_mean_weight=args.psd_mean_weight,
            psd_covariance_weight=args.psd_covariance_weight,
            inception_mean_weight=args.inception_mean_weight,
            inception_covariance_weight=args.inception_covariance_weight,
        )
        gradient = torch.autograd.grad(loss, clean_x1)[0]

    config = texture_stats["config"]
    interior = class_masks.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    gradient = gradient.detach() * interior
    cutoff = float(args.texture_match_gradient_cutoff)
    if cutoff <= 0.0:
        cutoff = float(config["highpass_cutoff"])
    gradient = highpass_residual(
        gradient,
        cutoff=cutoff,
        filter_type=str(config["filter_type"]),
        transition=float(config["transition"]),
        order=int(config["order"]),
    )
    gradient = gradient * interior

    eps = float(args.spectral_guidance_eps)
    velocity_rms = rms_per_sample(velocity.detach()).clamp_min(eps)
    gradient_rms = rms_per_sample(gradient).clamp_min(eps)
    raw_guidance = -gradient / remaining_time
    raw_guidance_rms = rms_per_sample(raw_guidance).clamp_min(eps)
    target_ratio = min(float(strength), float(args.texture_match_max_rms_ratio))
    target_rms = target_ratio * velocity_rms
    scale = (target_rms / raw_guidance_rms).clamp(max=1.0)
    guidance = raw_guidance * scale
    guidance_rms = rms_per_sample(guidance)

    stats = {
        "active": bool((guidance_rms > 0.0).any().item()),
        "strength": float(strength),
        "gradient_cutoff": float(cutoff),
        "gradient_rms": float(gradient_rms.mean().item()),
        "raw_guidance_rms": float(raw_guidance_rms.mean().item()),
        "guidance_rms": float(guidance_rms.mean().item()),
        "velocity_rms": float(velocity_rms.mean().item()),
        "perturb_ratio": float((guidance_rms / velocity_rms).mean().item()),
        "mean_cap_scale": float(scale.mean().item()),
        **loss_stats,
    }
    return velocity + guidance, stats


def structure_phi_loss(x_low, target_low, args, spatial_weights=None):
    loss_type = str(args.structure_loss).lower()
    if loss_type == "mse":
        element_loss = (x_low - target_low).pow(2)
    elif loss_type == "kl":
        eps = float(args.structure_kl_eps)
        generated_prob = ((x_low + 1.0) * 0.5).clamp(eps, 1.0 - eps)
        target_prob = ((target_low + 1.0) * 0.5).clamp(eps, 1.0 - eps)
        element_loss = target_prob * (target_prob.log() - generated_prob.log())
        element_loss = element_loss + (1.0 - target_prob) * (
            (1.0 - target_prob).log() - (1.0 - generated_prob).log()
        )
    else:
        raise ValueError(f"Unknown structure loss: {args.structure_loss}")

    if spatial_weights is None:
        return element_loss.mean()

    weights = spatial_weights.to(device=element_loss.device, dtype=element_loss.dtype)
    if weights.ndim == 3:
        weights = weights.unsqueeze(1)
    if weights.shape[1] == 1 and element_loss.shape[1] > 1:
        weights = weights.expand(-1, element_loss.shape[1], -1, -1)
    if weights.shape != element_loss.shape:
        raise ValueError(
            "Topology structure weights must be broadcastable to the structure loss; "
            f"got weights={tuple(weights.shape)} and loss={tuple(element_loss.shape)}."
        )
    weights = weights.clamp(0.0, 1.0)
    return (element_loss * weights).sum() / weights.sum().clamp_min(1e-8)


def structure_control(
    model_velocity,
    x,
    masks,
    class_means,
    args,
    t_value,
    structure_target=None,
    structure_weights=None,
):
    strength = scheduled_strength(
        t_value,
        args.structure_start_t,
        args.structure_end_t,
        args.structure_strength,
        args.structure_power,
        args.structure_schedule,
        args.structure_schedule_curve,
        args.structure_peak_t,
    )
    if strength <= 0.0:
        return torch.zeros_like(x), {
            "active": False,
            "strength": float(strength),
        }

    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        if args.structure_target == "label":
            target = class_mean_image(masks, class_means, channels=x.shape[1])
            target_type = "label"
        elif args.structure_target == "simulated":
            if structure_target is None:
                raise ValueError("--structure_target simulated requires paired simulated targets.")
            target = structure_target.detach().to(device=x.device, dtype=x.dtype)
            target_type = "simulated"
        else:
            raise ValueError(f"Unknown structure target: {args.structure_target}")
        x_low = box_blur(x_req, args.structure_blur_kernel)
        target_low = box_blur(target, args.structure_blur_kernel)
        loss = structure_phi_loss(
            x_low,
            target_low,
            args,
            spatial_weights=structure_weights,
        )
        grad = torch.autograd.grad(loss, x_req)[0]

    raw_grad = grad.detach()
    model_velocity_rms = rms_per_sample(model_velocity.detach()).clamp_min(1e-8)
    raw_grad_rms = rms_per_sample(raw_grad).clamp_min(1e-8)

    if args.structure_grad_mode == "velocity_rms":
        grad = grad / raw_grad_rms * model_velocity_rms

    control = -float(strength) * grad.detach()
    control_rms = rms_per_sample(control)
    ratio = control_rms / model_velocity_rms
    stats = {
        "active": True,
        "loss_type": str(args.structure_loss),
        "target_type": target_type,
        "loss": float(loss.detach().item()),
        "strength": float(strength),
        "model_velocity_rms": float(model_velocity_rms.mean().item()),
        "raw_grad_rms": float(raw_grad_rms.mean().item()),
        "constraint_velocity_rms": float(control_rms.mean().item()),
        "perturb_ratio": float(ratio.mean().item()),
    }
    if structure_weights is not None:
        weights = structure_weights.detach().float()
        stats.update(
            {
                "topology_weight_mean": float(weights.mean().item()),
                "topology_weight_min": float(weights.min().item()),
                "topology_weight_max": float(weights.max().item()),
            }
        )
    return control, stats


def build_topology_guided_weights(
    masks,
    num_classes,
    boundary_width=8,
    power=1.0,
    min_weight=0.05,
):
    """Approximate normalized distance-to-boundary weights by class-wise erosion."""

    boundary_width = int(boundary_width)
    power = float(power)
    min_weight = float(min_weight)
    if boundary_width <= 0:
        raise ValueError("--topology_boundary_width must be positive.")
    if power <= 0.0:
        raise ValueError("--topology_weight_power must be positive.")
    if not 0.0 <= min_weight <= 1.0:
        raise ValueError("--topology_min_weight must be in [0,1].")

    one_hot = F.one_hot(masks.long(), num_classes=int(num_classes))
    one_hot = one_hot.permute(0, 3, 1, 2).float()
    eroded = one_hot
    distance_confidence = torch.zeros_like(one_hot)
    for _ in range(boundary_width):
        padded = F.pad(eroded, (1, 1, 1, 1), mode="replicate")
        eroded = 1.0 - F.max_pool2d(1.0 - padded, kernel_size=3, stride=1)
        distance_confidence = distance_confidence + eroded

    distance_confidence = (distance_confidence / float(boundary_width)).clamp(0.0, 1.0)
    distance_confidence = distance_confidence.pow(power)
    confidence = min_weight + (1.0 - min_weight) * distance_confidence
    return confidence * one_hot


def build_projection_weights(
    masks,
    num_classes,
    mode="hard",
    kernel_size=7,
    topology_weights=None,
):
    """Return per-class projection weights that avoid hard forcing at label edges."""

    mode = str(mode).lower()
    if mode == "hard":
        return topology_weights

    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return topology_weights
    if kernel_size % 2 == 0:
        raise ValueError("--projection_boundary_kernel must be odd.")

    one_hot = F.one_hot(masks.long(), num_classes=int(num_classes))
    one_hot = one_hot.permute(0, 3, 1, 2).float()
    pad = kernel_size // 2
    padded = F.pad(one_hot, (pad, pad, pad, pad), mode="replicate")
    local_purity = F.avg_pool2d(padded, kernel_size=kernel_size, stride=1)

    if mode == "soft":
        boundary_weights = local_purity * one_hot
    elif mode == "interior":
        boundary_weights = (local_purity >= (1.0 - 1e-6)).float() * one_hot
    else:
        raise ValueError(f"Unknown projection boundary mode: {mode}")

    if topology_weights is not None:
        boundary_weights = boundary_weights * topology_weights.to(
            device=boundary_weights.device,
            dtype=boundary_weights.dtype,
        )
    return boundary_weights


def build_class_interior_mask(masks, num_classes, erosion_radius=5, dtype=None):
    """Return one where a pixel remains inside its label class after erosion."""

    radius = int(erosion_radius)
    if radius < 0:
        raise ValueError("Texture-anchor interior erosion must be non-negative.")
    one_hot = F.one_hot(masks.long(), num_classes=int(num_classes))
    eroded = one_hot.permute(0, 3, 1, 2).float()
    for _ in range(radius):
        padded = F.pad(eroded, (1, 1, 1, 1), mode="replicate")
        eroded = 1.0 - F.max_pool2d(1.0 - padded, kernel_size=3, stride=1)
    interior = eroded.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    return interior if dtype is None else interior.to(dtype=dtype)


def class_kde_kl_loss(
    x01,
    masks,
    target_distributions,
    projection_weights=None,
    num_bins=256,
    kernel="gaussian",
    sigma=0.01,
    eps=1e-6,
):
    """Compute class-wise KDE KL: D_KL(P_y(v|c) || Q(v|c))."""

    eps = float(eps)
    num_bins = int(num_bins)
    if num_bins <= 0:
        raise ValueError("--projection_kl_num_bins must be positive.")

    num_classes = int(target_distributions.shape[0])
    if projection_weights is None:
        class_weights = F.one_hot(masks.long(), num_classes=num_classes)
        class_weights = class_weights.permute(0, 3, 1, 2).to(device=x01.device, dtype=x01.dtype)
    else:
        class_weights = projection_weights.to(device=x01.device, dtype=x01.dtype).clamp(0.0, 1.0)

    bin_centers = torch.linspace(
        0.0,
        1.0,
        num_bins,
        device=x01.device,
        dtype=x01.dtype,
    ).view(1, 1, 1, 1, num_bins)
    z = (x01.unsqueeze(-1) - bin_centers) / (float(sigma) + eps)
    kernel_values = kernel_functions(z, kernel=kernel)

    # kernel_values: [B, image_channels, H, W, num_bins]
    # class_weights: [B, num_classes, H, W]
    # class_hist: [B, image_channels, num_classes, num_bins]
    class_hist = torch.einsum("bkhwn,bchw->bkcn", kernel_values, class_weights)
    p_pred = class_hist / class_hist.sum(dim=-1, keepdim=True).clamp_min(eps)

    q_target = target_distributions.to(device=x01.device, dtype=x01.dtype)
    q_target = q_target / q_target.sum(dim=-1, keepdim=True).clamp_min(eps)
    q_target = q_target.view(1, 1, num_classes, num_bins)

    p_safe = p_pred.clamp_min(eps)
    q_safe = q_target.clamp_min(eps)
    kl_per_sample_channel_class = (p_safe * (p_safe / q_safe).log()).sum(dim=-1)

    pixels_in_class = class_weights.sum(dim=(2, 3))
    valid_mass = pixels_in_class.clamp_min(0.0).unsqueeze(1)
    total_mass = valid_mass.sum() * x01.shape[1]
    if total_mass <= 0:
        return x01.sum() * 0.0

    return (kl_per_sample_channel_class * valid_mass).sum() / total_mass.clamp_min(eps)


def project_to_class_gaussians_by_kl(
    x,
    masks,
    class_means,
    class_stds,
    strength=1.0,
    projection_weights=None,
    kl_steps=5,
    kl_lr=0.05,
    kl_eps=1e-6,
    kl_num_bins=256,
    kl_kernel="gaussian",
    kl_sigma=0.01,
):
    steps = int(kl_steps)
    lr = float(kl_lr)
    if steps <= 0 or lr <= 0.0:
        return x
    target_distributions = build_target_distributions(
        class_means,
        class_stds,
        num_bins=int(kl_num_bins),
        device=x.device,
        kernel=kl_kernel,
        eps=float(kl_eps),
    ).to(device=x.device, dtype=x.dtype)

    with torch.enable_grad():
        x01 = ((x.detach() + 1.0) * 0.5).clamp(0.0, 1.0)
        for _ in range(steps):
            x_req = x01.detach().requires_grad_(True)
            loss = class_kde_kl_loss(
                x_req,
                masks,
                target_distributions,
                projection_weights=projection_weights,
                num_bins=kl_num_bins,
                kernel=kl_kernel,
                sigma=kl_sigma,
                eps=kl_eps,
            )
            grad = torch.autograd.grad(loss, x_req)[0]
            grad = torch.nan_to_num(grad)
            grad_rms = rms_per_sample(grad).clamp_min(float(kl_eps))
            x01 = (x_req - float(strength) * lr * grad / grad_rms).detach().clamp(0.0, 1.0)

    return (x01 * 2.0) - 1.0


def build_spectral_lowpass_filter(
    height,
    width,
    device,
    dtype,
    cutoff=0.05,
    filter_type="cosine",
    transition=0.02,
    order=4,
):
    """Build a radial real-FFT low-pass response in cycles/pixel."""

    cutoff = float(cutoff)
    transition = float(transition)
    order = int(order)
    filter_type = str(filter_type).lower()
    fy = torch.fft.fftfreq(int(height), d=1.0, device=device, dtype=dtype).view(-1, 1)
    fx = torch.fft.rfftfreq(int(width), d=1.0, device=device, dtype=dtype).view(1, -1)
    radius = torch.sqrt(fy.square() + fx.square())

    if filter_type == "cosine":
        if transition <= 0.0:
            response = (radius <= cutoff).to(dtype=dtype)
        else:
            phase = ((radius - cutoff) / transition).clamp(0.0, 1.0)
            taper = 0.5 * (1.0 + torch.cos(math.pi * phase))
            response = torch.where(radius <= cutoff, torch.ones_like(taper), taper)
            response = torch.where(radius >= cutoff + transition, torch.zeros_like(response), response)
    elif filter_type == "gaussian":
        response = torch.exp(-0.5 * (radius / cutoff).square())
    elif filter_type == "butterworth":
        response = 1.0 / (1.0 + (radius / cutoff).pow(2 * order))
    else:
        raise ValueError(f"Unknown spectral projection filter: {filter_type}")

    response[0, 0] = 1.0
    return response.view(1, 1, int(height), int(width) // 2 + 1)


@torch.no_grad()
def apply_paired_texture_anchor(
    constrained_state,
    reference_state,
    interior_mask,
    strength,
    cutoff=0.10,
    filter_type="cosine",
    transition=0.02,
    order=4,
):
    """Transfer a reference trajectory's interior high-frequency residual.

    The inner high pass suppresses low-frequency geometry before masking. The
    outer high pass removes low-frequency leakage introduced by multiplying by
    the spatial interior mask.
    """

    strength = float(strength)
    if strength <= 0.0:
        return constrained_state
    reference = reference_state.to(
        device=constrained_state.device,
        dtype=constrained_state.dtype,
    )
    if reference.shape != constrained_state.shape:
        raise ValueError(
            "Paired texture-anchor states must have identical shapes; "
            f"got {tuple(constrained_state.shape)} and {tuple(reference.shape)}."
        )
    mask = interior_mask.to(
        device=constrained_state.device,
        dtype=constrained_state.dtype,
    )
    if mask.shape != (constrained_state.shape[0], 1, *constrained_state.shape[-2:]):
        raise ValueError(
            "Texture-anchor interior mask must have shape [B,1,H,W]; "
            f"got {tuple(mask.shape)}."
        )

    difference = (reference - constrained_state).float()
    height, width = difference.shape[-2:]
    lowpass = build_spectral_lowpass_filter(
        height,
        width,
        device=difference.device,
        dtype=difference.dtype,
        cutoff=cutoff,
        filter_type=filter_type,
        transition=transition,
        order=order,
    )
    highpass = 1.0 - lowpass
    spectrum = torch.fft.rfft2(difference, dim=(-2, -1), norm="ortho")
    high_difference = torch.fft.irfft2(
        spectrum * highpass,
        s=(height, width),
        dim=(-2, -1),
        norm="ortho",
    )
    masked_high = high_difference * mask.float()
    masked_spectrum = torch.fft.rfft2(masked_high, dim=(-2, -1), norm="ortho")
    correction = torch.fft.irfft2(
        masked_spectrum * highpass,
        s=(height, width),
        dim=(-2, -1),
        norm="ortho",
    ).to(dtype=constrained_state.dtype)
    return constrained_state + strength * correction


def masked_rms_per_sample(values, mask, eps=0.0):
    """RMS over a shared spatial mask, independently for each sample."""

    weights = mask.to(device=values.device, dtype=values.dtype)
    denominator = weights.flatten(1).sum(dim=1) * values.shape[1]
    numerator = (values.square() * weights).flatten(1).sum(dim=1)
    rms = torch.sqrt(numerator / denominator.clamp_min(1.0))
    if eps > 0.0:
        rms = rms.clamp_min(float(eps))
    return rms.view(-1, 1, 1, 1)


def build_spectral_bandpass_filter(
    height,
    width,
    device,
    dtype,
    lower_cutoff,
    upper_cutoff,
    filter_type="cosine",
    transition=0.02,
    order=4,
):
    """Band-pass response made from complementary radial low-pass filters."""

    lower_lowpass = build_spectral_lowpass_filter(
        height,
        width,
        device=device,
        dtype=dtype,
        cutoff=lower_cutoff,
        filter_type=filter_type,
        transition=transition,
        order=order,
    )
    upper_lowpass = build_spectral_lowpass_filter(
        height,
        width,
        device=device,
        dtype=dtype,
        cutoff=upper_cutoff,
        filter_type=filter_type,
        transition=transition,
        order=order,
    )
    return (1.0 - lower_lowpass) * upper_lowpass


def _masked_bandpass(values, interior_mask, response):
    """Band-limit, spatially gate, and band-limit again after mask leakage."""

    height, width = values.shape[-2:]
    band = torch.fft.irfft2(
        torch.fft.rfft2(values.float(), dim=(-2, -1), norm="ortho") * response,
        s=(height, width),
        dim=(-2, -1),
        norm="ortho",
    )
    band = band * interior_mask.float()
    band = torch.fft.irfft2(
        torch.fft.rfft2(band, dim=(-2, -1), norm="ortho") * response,
        s=(height, width),
        dim=(-2, -1),
        norm="ortho",
    )
    return band * interior_mask.float()


@torch.no_grad()
def apply_highpass_stochastic_corrector(
    constrained_state,
    reference_state,
    stochastic_noise,
    interior_mask,
    strength,
    lower_cutoff=0.06,
    upper_cutoff=0.15,
    filter_type="cosine",
    spectrum_shape="reference",
    transition=0.02,
    order=4,
    target_ratio=1.0,
    max_rms_ratio=0.35,
    gap_tolerance=0.05,
    eps=1e-6,
):
    """Restore missing interior texture energy with independent band-pass noise.

    For each sample, the requested correction RMS is the quadrature deficit
    ``sqrt((target_ratio * reference_rms)^2 - state_rms^2)``. This avoids
    injecting noise when the selected band already has sufficient energy.
    """

    reference = reference_state.to(
        device=constrained_state.device,
        dtype=constrained_state.dtype,
    )
    noise = stochastic_noise.to(
        device=constrained_state.device,
        dtype=constrained_state.dtype,
    )
    if reference.shape != constrained_state.shape or noise.shape != constrained_state.shape:
        raise ValueError("Corrector state, reference, and noise tensors must have identical shapes.")
    mask = interior_mask.to(device=constrained_state.device, dtype=constrained_state.dtype)
    expected_mask_shape = (
        constrained_state.shape[0],
        1,
        *constrained_state.shape[-2:],
    )
    if mask.shape != expected_mask_shape:
        raise ValueError(
            "Stochastic-corrector interior mask must have shape [B,1,H,W]; "
            f"got {tuple(mask.shape)}."
        )

    height, width = constrained_state.shape[-2:]
    response = build_spectral_bandpass_filter(
        height,
        width,
        device=constrained_state.device,
        dtype=torch.float32,
        lower_cutoff=lower_cutoff,
        upper_cutoff=upper_cutoff,
        filter_type=filter_type,
        transition=transition,
        order=order,
    )
    state_band = _masked_bandpass(constrained_state, mask, response)
    reference_band = _masked_bandpass(reference, mask, response)
    if str(spectrum_shape) == "reference":
        noise_spectrum = torch.fft.rfft2(noise.float(), dim=(-2, -1), norm="ortho")
        reference_spectrum = torch.fft.rfft2(
            reference.float(), dim=(-2, -1), norm="ortho"
        )
        random_phase = noise_spectrum / noise_spectrum.abs().clamp_min(float(eps))
        colored_noise = torch.fft.irfft2(
            random_phase * reference_spectrum.abs(),
            s=(height, width),
            dim=(-2, -1),
            norm="ortho",
        )
        stochastic_band = _masked_bandpass(colored_noise, mask, response)
    elif str(spectrum_shape) == "flat":
        stochastic_band = _masked_bandpass(noise, mask, response)
    else:
        raise ValueError(f"Unknown stochastic-corrector spectrum: {spectrum_shape}")

    state_rms = masked_rms_per_sample(state_band, mask)
    reference_rms = masked_rms_per_sample(reference_band, mask)
    stochastic_rms = masked_rms_per_sample(stochastic_band, mask)
    target_rms = float(target_ratio) * reference_rms
    missing_rms = torch.sqrt((target_rms.square() - state_rms.square()).clamp_min(0.0))
    active = (
        (state_rms < (1.0 - float(gap_tolerance)) * target_rms)
        & (reference_rms > float(eps))
        & (stochastic_rms > float(eps))
    )
    requested_rms = float(strength) * missing_rms
    requested_rms = torch.minimum(
        requested_rms,
        float(max_rms_ratio) * reference_rms,
    )
    requested_rms = torch.where(active, requested_rms, torch.zeros_like(requested_rms))
    unit_stochastic = stochastic_band / stochastic_rms.clamp_min(float(eps))
    correction = (requested_rms * unit_stochastic).to(dtype=constrained_state.dtype)
    corrected = constrained_state + correction
    return corrected, {
        "state_band_rms": state_rms.flatten(),
        "reference_band_rms": reference_rms.flatten(),
        "target_band_rms": target_rms.flatten(),
        "missing_rms": missing_rms.flatten(),
        "requested_rms": requested_rms.flatten(),
        "applied_rms": masked_rms_per_sample(correction.float(), mask).flatten(),
        "active": active.flatten(),
    }


def build_label_boundary_map(masks, boundary_width, dtype=None):
    """Return a smooth spatial confidence map around label-class transitions."""

    if masks.ndim == 4 and masks.shape[1] == 1:
        labels = masks[:, 0]
    elif masks.ndim == 3:
        labels = masks
    else:
        raise ValueError(
            "Label masks must have shape [B,H,W] or [B,1,H,W] to build a boundary map."
        )

    labels = labels.to(dtype=torch.float32).unsqueeze(1)
    local_max = F.max_pool2d(labels, kernel_size=3, stride=1, padding=1)
    local_min = -F.max_pool2d(-labels, kernel_size=3, stride=1, padding=1)
    boundary = (local_max != local_min).to(dtype=torch.float32)

    width = int(boundary_width)
    if width > 0:
        coordinates = torch.arange(
            -width,
            width + 1,
            device=boundary.device,
            dtype=boundary.dtype,
        )
        sigma = max(float(width) / 2.0, 0.5)
        kernel_1d = torch.exp(-0.5 * (coordinates / sigma).square())
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d).view(
            1,
            1,
            2 * width + 1,
            2 * width + 1,
        )
        boundary = F.conv2d(
            boundary,
            kernel_2d,
            padding=width,
        )
        boundary = boundary / boundary.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    if dtype is not None:
        boundary = boundary.to(dtype=dtype)
    return boundary


def restore_spatial_moments(x, reference, eps=1e-6):
    """Match per-sample/channel spatial mean and standard deviation."""

    dims = (-2, -1)
    reference_mean = reference.mean(dim=dims, keepdim=True)
    reference_std = reference.var(dim=dims, keepdim=True, unbiased=False).sqrt()
    x_mean = x.mean(dim=dims, keepdim=True)
    x_std = x.var(dim=dims, keepdim=True, unbiased=False).sqrt().clamp_min(float(eps))
    return (x - x_mean) * (reference_std / x_std) + reference_mean


def _apply_spectral_response(values, response):
    """Apply a real-valued FFT response without changing the spatial shape."""

    height, width = values.shape[-2:]
    return torch.fft.irfft2(
        torch.fft.rfft2(values.float(), dim=(-2, -1), norm="ortho") * response,
        s=(height, width),
        dim=(-2, -1),
        norm="ortho",
    )


def configure_quadratic_projection(args):
    """Validate the quadratic objective and reject incompatible options."""
    ratio = getattr(args, "projection_residual_ratio", None)
    epsilon = getattr(args, "projection_residual_epsilon", None)
    epsilon_start = getattr(args, "projection_residual_epsilon_start", None)
    schedule = getattr(args, "projection_residual_schedule", "constant")
    if ratio is not None and epsilon is not None:
        raise ValueError("Specify residual ratio OR absolute epsilon, not both")
    if epsilon is not None and (not math.isfinite(epsilon) or epsilon <= 0):
        raise ValueError("Absolute residual epsilon must be positive and finite")
    if epsilon_start is not None and (epsilon is None or schedule != "linear"):
        raise ValueError("epsilon_start requires an absolute linear schedule")
    if epsilon is not None and schedule == "linear" and (epsilon_start is None or
            not math.isfinite(epsilon_start) or epsilon_start < epsilon):
        raise ValueError("Absolute linear schedule requires epsilon_start >= epsilon")
    if schedule != "constant" and ratio is None and epsilon is None:
        raise ValueError("Residual schedule requires ratio or absolute epsilon")
    if ratio is not None:
        if not math.isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError("--projection_residual_ratio must be in (0, 1]")
    if ratio is not None or epsilon is not None:
        if getattr(args, "projection_spectral_solver", "blend") != "quadratic":
            raise ValueError("Adaptive residual projection requires the quadratic solver")
        if args.projection_adaptive_stop or args.use_paired_texture_anchor or args.use_highpass_stochastic_corrector or texture_statistics_matching_enabled(args):
            raise ValueError("Adaptive residual projection currently requires standard ODE updates without other adaptive/texture controls")
    if getattr(args, "projection_spectral_solver", "blend") != "quadratic":
        return
    if not args.use_projection or args.projection_method != "spectral":
        raise ValueError("quadratic requires --use_projection --projection_method spectral")
    if cumulative_projection_enabled(args):
        raise ValueError("quadratic uses a direct lambda penalty; remove --projection_cumulative_weight")
    penalty = float(args.projection_spectral_lambda)
    if not math.isfinite(penalty) or penalty < 0.0:
        raise ValueError("--projection_spectral_lambda must be finite and non-negative")
    if (
        args.projection_spectral_mid_strength != 0.0
        or args.projection_spectral_mid_cumulative_weight != 0.0
        or args.projection_boundary_mode != "hard"
        or args.use_topology_guided_weight
        or args.projection_preserve_dc
        or args.projection_preserve_moments
    ):
        raise ValueError("quadratic requires a global low-pass objective without spatial/mid-band weights or moment restoration")
    if args.spectral_update_mode != "projected_state" or args.projection_x0_source != "pred":
        raise ValueError("quadratic requires projected_state updates with predicted x0")
    if args.use_blur_time_shift_projection or args.use_flow_manifold_projection or args.final_projection:
        raise ValueError("quadratic currently supports the standard ODE projection window")
    args.projection_strength = 0.0  # Unused; no blend strength in this mode.
    args.projection_schedule = "constant"
    args.projection_step_invariant_strength = False
    args.projection_clamp_endpoint = False


@torch.no_grad()
def quadratic_project_lowpass_spectrum(x, target, cutoff=0.05,
                                      filter_type="cosine", transition=0.01, order=4,
                                      penalty_lambda=1.0):
    """Exact unconstrained minimizer of ||z-x||² + lambda*||L(z-target)||².

    L is a real, self-adjoint Fourier multiplier H. Normal equations give
    Z=(X+lambda*H²Y)/(1+lambda*H²). Frequencies with H=0 are unchanged. No clipping or
    moment restoration is applied: either would alter the stated minimizer.
    """
    if target is None or target.shape != x.shape:
        raise ValueError("quadratic target must have the same shape as the clean endpoint")
    penalty_lambda = float(penalty_lambda)
    if not math.isfinite(penalty_lambda) or penalty_lambda < 0.0:
        raise ValueError("quadratic lambda must be finite and non-negative")
    if penalty_lambda == 0.0:
        return x
    fft_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    anchor = x.to(dtype=fft_dtype)
    target = target.to(device=x.device, dtype=fft_dtype)
    response = build_spectral_lowpass_filter(
        *x.shape[-2:], device=x.device, dtype=fft_dtype, cutoff=cutoff,
        filter_type=filter_type, transition=transition, order=order,
    )
    anchor_fft = torch.fft.rfft2(anchor, dim=(-2, -1), norm="ortho")
    target_fft = torch.fft.rfft2(target, dim=(-2, -1), norm="ortho")
    penalty = penalty_lambda * response.square()
    solution = torch.fft.irfft2(
        (anchor_fft + penalty * target_fft) / (1.0 + penalty),
        s=x.shape[-2:], dim=(-2, -1), norm="ortho",
    )
    return solution.to(dtype=x.dtype)


def _blend_strength_to_proximal_penalty(strength, lambda_scale, eps=1e-6):
    """Map blend alpha to the equivalent binary-band proximal penalty."""

    alpha = min(max(float(strength), 0.0), 1.0 - float(eps))
    return float(lambda_scale) * alpha / max(1.0 - alpha, float(eps))


@torch.no_grad()
def proximal_project_lowpass_spectrum(
    x,
    target,
    strength=1.0,
    projection_weights=None,
    cutoff=0.05,
    filter_type="cosine",
    transition=0.02,
    order=4,
    mid_strength=0.0,
    mid_cutoff=0.10,
    mid_transition=0.015,
    boundary_map=None,
    lambda_scale=1.0,
    steps=20,
    step_size=1.0,
    tolerance=1e-5,
):
    """Solve a quadratic proximal problem for low/mid-frequency alignment.

    The clean endpoint ``z`` minimizes

        0.5 ||z-x||^2 + 0.5 lambda_low ||L(M(z-target))||^2
        + 0.5 lambda_mid ||B Q(z-target)||^2,

    where ``L`` is the low-pass response, ``Q`` is the medium-band response,
    ``M`` contains optional spatial projection weights, and ``B`` is the
    boundary confidence map. Scheduled blend strengths are converted through
    ``lambda = lambda_scale * alpha / (1-alpha)``. For a binary unmasked band,
    this gives the same gain alpha while making proximity to ``x`` explicit.
    """

    if target is None:
        raise ValueError("Proximal spectral projection requires a target image.")
    if int(steps) <= 0:
        return x

    target = target.to(device=x.device, dtype=torch.float32)
    anchor = x.detach().float()
    if target.shape != anchor.shape:
        raise ValueError(
            "Proximal spectral target must match the generated tensor shape; "
            f"got target={tuple(target.shape)} and x={tuple(anchor.shape)}."
        )

    spatial_weights = None
    if projection_weights is not None:
        spatial_weights = projection_weights.to(device=x.device, dtype=torch.float32)
        if spatial_weights.ndim != 4:
            raise ValueError("Projection weights must have shape [B,C,H,W].")
        spatial_weights = spatial_weights.sum(dim=1, keepdim=True).clamp(0.0, 1.0)

    height, width = anchor.shape[-2:]
    lowpass = build_spectral_lowpass_filter(
        height,
        width,
        device=x.device,
        dtype=torch.float32,
        cutoff=cutoff,
        filter_type=filter_type,
        transition=transition,
        order=order,
    )
    lambda_low = _blend_strength_to_proximal_penalty(strength, lambda_scale)
    lambda_mid = _blend_strength_to_proximal_penalty(mid_strength, lambda_scale)

    medium_band = None
    active_boundary = None
    if lambda_mid > 0.0:
        if float(mid_cutoff) <= float(cutoff):
            raise ValueError(
                "The medium spectral cutoff must be larger than the low spectral cutoff."
            )
        if boundary_map is None:
            raise ValueError("Proximal medium-band projection requires a boundary map.")
        medium_lowpass = build_spectral_lowpass_filter(
            height,
            width,
            device=x.device,
            dtype=torch.float32,
            cutoff=mid_cutoff,
            filter_type=filter_type,
            transition=mid_transition,
            order=order,
        )
        medium_band = (medium_lowpass - lowpass).clamp_min(0.0)
        active_boundary = boundary_map.to(device=x.device, dtype=torch.float32)
        active_boundary = active_boundary.clamp(0.0, 1.0)
        if active_boundary.shape != (x.shape[0], 1, height, width):
            raise ValueError(
                "Boundary map must have shape [B,1,H,W]; "
                f"got {tuple(active_boundary.shape)}."
            )
        if spatial_weights is not None:
            active_boundary = active_boundary * spatial_weights

    # Each spectral/masking operator has norm at most one, so this bounds the
    # Hessian norm of the quadratic objective.
    lipschitz_bound = 1.0 + lambda_low + lambda_mid
    normalized_step = float(step_size) / lipschitz_bound
    z = anchor.clone()
    for _ in range(int(steps)):
        residual = z - target
        gradient = z - anchor
        if lambda_low > 0.0:
            weighted_residual = (
                residual if spatial_weights is None else residual * spatial_weights
            )
            low_once = _apply_spectral_response(weighted_residual, lowpass)
            low_gradient = _apply_spectral_response(low_once, lowpass)
            if spatial_weights is not None:
                low_gradient = low_gradient * spatial_weights
            gradient = gradient + lambda_low * low_gradient
        if lambda_mid > 0.0:
            mid_once = _apply_spectral_response(residual, medium_band)
            mid_weighted = mid_once * active_boundary.square()
            mid_gradient = _apply_spectral_response(mid_weighted, medium_band)
            gradient = gradient + lambda_mid * mid_gradient

        update = normalized_step * gradient
        z = z - update
        if float(tolerance) > 0.0:
            update_rms = update.square().mean(dim=(1, 2, 3)).sqrt()
            if bool((update_rms <= float(tolerance)).all()):
                break
    return z.to(dtype=x.dtype)


@torch.no_grad()
def project_lowpass_spectrum(
    x,
    target,
    strength=1.0,
    projection_weights=None,
    cutoff=0.05,
    filter_type="cosine",
    transition=0.02,
    order=4,
    mid_strength=0.0,
    mid_cutoff=0.10,
    mid_transition=0.015,
    boundary_map=None,
    preserve_dc=False,
    preserve_moments=False,
    clamp_endpoint=True,
    solver="blend",
    prox_lambda_scale=1.0,
    prox_steps=20,
    prox_step_size=1.0,
    prox_tolerance=1e-5,
    quadratic_lambda=1.0,
):
    """Apply global low-band and boundary-localized medium-band corrections.

    In ``blend`` mode, for residual r=target-x, the correction is
    alpha_low F^-1(H_low F(r)) + alpha_mid b F^-1((H_mid-H_low) F(r)),
    where b is the smooth label-boundary confidence map. ``proximal`` mode
    instead solves the regularized quadratic problem documented by
    :func:`proximal_project_lowpass_spectrum`. ``quadratic`` computes the exact
    global solution using quadratic_lambda, ignoring blend strength and endpoint clipping.
    """

    if target is None:
        raise ValueError("Spectral projection requires a label or simulated target image.")
    target = target.to(device=x.device, dtype=x.dtype)
    if target.shape != x.shape:
        raise ValueError(
            "Spectral projection target must match the generated tensor shape; "
            f"got target={tuple(target.shape)} and x={tuple(x.shape)}."
        )

    if str(solver).lower() == "quadratic":
        if projection_weights is not None or mid_strength != 0.0 or preserve_dc or preserve_moments:
            raise ValueError("quadratic supports only the unweighted global low-pass objective")
        return quadratic_project_lowpass_spectrum(
            x, target, cutoff=cutoff, filter_type=filter_type,
            transition=transition, order=order, penalty_lambda=quadratic_lambda,
        )

    if str(solver).lower() == "proximal":
        projected = proximal_project_lowpass_spectrum(
            x,
            target,
            strength=strength,
            projection_weights=projection_weights,
            cutoff=cutoff,
            filter_type=filter_type,
            transition=transition,
            order=order,
            mid_strength=mid_strength,
            mid_cutoff=mid_cutoff,
            mid_transition=mid_transition,
            boundary_map=boundary_map,
            lambda_scale=prox_lambda_scale,
            steps=prox_steps,
            step_size=prox_step_size,
            tolerance=prox_tolerance,
        )
        correction = projected - x
        if preserve_dc:
            correction = correction - correction.mean(dim=(-2, -1), keepdim=True)
        projected = x + correction
        if preserve_moments:
            projected = restore_spatial_moments(projected, reference=x)
        return projected.clamp(-1.0, 1.0) if clamp_endpoint else projected
    if str(solver).lower() != "blend":
        raise ValueError(f"Unknown spectral projection solver: {solver}")

    residual = target - x
    spatial_weights = None
    if projection_weights is not None:
        spatial_weights = projection_weights.to(device=x.device, dtype=x.dtype)
        if spatial_weights.ndim != 4:
            raise ValueError("Projection weights must have shape [B,C,H,W].")
        spatial_weights = spatial_weights.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    global_residual = residual if spatial_weights is None else residual * spatial_weights

    # Float32 FFTs are stable and work across CUDA devices even when model tensors use lower precision.
    residual_fft_input = global_residual.float()
    height, width = residual.shape[-2:]
    lowpass = build_spectral_lowpass_filter(
        height,
        width,
        device=x.device,
        dtype=residual_fft_input.dtype,
        cutoff=cutoff,
        filter_type=filter_type,
        transition=transition,
        order=order,
    )
    residual_spectrum = torch.fft.rfft2(residual_fft_input, dim=(-2, -1), norm="ortho")
    low_frequency_correction = torch.fft.irfft2(
        residual_spectrum * lowpass,
        s=(height, width),
        dim=(-2, -1),
        norm="ortho",
    ).to(dtype=x.dtype)

    correction = float(strength) * low_frequency_correction
    if float(mid_strength) > 0.0:
        if float(mid_cutoff) <= float(cutoff):
            raise ValueError(
                "The medium spectral cutoff must be larger than the low spectral cutoff."
            )
        if boundary_map is None:
            raise ValueError("Medium-frequency spectral projection requires a label boundary map.")

        medium_lowpass = build_spectral_lowpass_filter(
            height,
            width,
            device=x.device,
            dtype=residual_fft_input.dtype,
            cutoff=mid_cutoff,
            filter_type=filter_type,
            transition=mid_transition,
            order=order,
        )
        medium_band = (medium_lowpass - lowpass).clamp_min(0.0)
        medium_spectrum = torch.fft.rfft2(residual.float(), dim=(-2, -1), norm="ortho")
        medium_frequency_correction = torch.fft.irfft2(
            medium_spectrum * medium_band,
            s=(height, width),
            dim=(-2, -1),
            norm="ortho",
        ).to(dtype=x.dtype)

        active_boundary = boundary_map.to(device=x.device, dtype=x.dtype).clamp(0.0, 1.0)
        if active_boundary.shape != (x.shape[0], 1, height, width):
            raise ValueError(
                "Boundary map must have shape [B,1,H,W]; "
                f"got {tuple(active_boundary.shape)}."
            )
        if spatial_weights is not None:
            active_boundary = active_boundary * spatial_weights
        correction = correction + float(mid_strength) * active_boundary * medium_frequency_correction

    if preserve_dc:
        correction = correction - correction.mean(dim=(-2, -1), keepdim=True)

    projected = x + correction
    if preserve_moments:
        projected = restore_spatial_moments(projected, reference=x)
    return projected.clamp(-1.0, 1.0) if clamp_endpoint else projected


@torch.no_grad()
def spectral_lowpass_residual_rms(
    x,
    target,
    projection_weights=None,
    cutoff=0.05,
    filter_type="cosine",
    transition=0.02,
    order=4,
):
    """Return per-sample RMS of the weighted low-band endpoint residual."""

    if target is None:
        raise ValueError("Adaptive spectral stopping requires a projection target.")
    target = target.to(device=x.device, dtype=x.dtype)
    if target.shape != x.shape:
        raise ValueError(
            "Adaptive residual target must match the clean endpoint shape; "
            f"got target={tuple(target.shape)} and x={tuple(x.shape)}."
        )
    residual = target - x
    if projection_weights is not None:
        spatial_weights = projection_weights.to(device=x.device, dtype=x.dtype)
        if spatial_weights.ndim != 4:
            raise ValueError("Projection weights must have shape [B,C,H,W].")
        residual = residual * spatial_weights.sum(dim=1, keepdim=True).clamp(0.0, 1.0)

    residual_float = residual.float()
    height, width = residual.shape[-2:]
    lowpass = build_spectral_lowpass_filter(
        height,
        width,
        device=x.device,
        dtype=residual_float.dtype,
        cutoff=cutoff,
        filter_type=filter_type,
        transition=transition,
        order=order,
    )
    spectrum = torch.fft.rfft2(residual_float, dim=(-2, -1), norm="ortho")
    low_residual = torch.fft.irfft2(
        spectrum * lowpass,
        s=(height, width),
        dim=(-2, -1),
        norm="ortho",
    )
    return low_residual.flatten(1).square().mean(dim=1).sqrt()


class AdaptiveProjectionController:
    """Track per-sample low-band convergence and disable completed guidance."""

    def __init__(
        self,
        batch_size,
        device,
        threshold,
        min_events,
        patience,
        eps=1e-8,
        boundary_threshold=None,
    ):
        self.threshold = float(threshold)
        self.boundary_threshold = (
            None if boundary_threshold is None else float(boundary_threshold)
        )
        self.min_events = int(min_events)
        self.patience = int(patience)
        self.eps = float(eps)
        self.reference_rms = torch.full(
            (int(batch_size),), float("nan"), device=device, dtype=torch.float32
        )
        self.applied_events = torch.zeros(int(batch_size), device=device, dtype=torch.long)
        self.below_count = torch.zeros(int(batch_size), device=device, dtype=torch.long)
        self.stopped = torch.zeros(int(batch_size), device=device, dtype=torch.bool)
        self.boundary_reference_rms = torch.full_like(self.reference_rms, float("nan"))

    @torch.no_grad()
    def assess(self, residual_rms, boundary_residual_rms=None):
        residual_rms = residual_rms.detach().to(
            device=self.reference_rms.device,
            dtype=self.reference_rms.dtype,
        )
        if residual_rms.shape != self.reference_rms.shape:
            raise ValueError(
                "Adaptive residual RMS must have one value per sample; "
                f"got {tuple(residual_rms.shape)} for {len(self.reference_rms)} samples."
            )

        active_before = ~self.stopped
        first_event = active_before & torch.isnan(self.reference_rms)
        self.reference_rms[first_event] = residual_rms[first_event].clamp_min(self.eps)
        ratio = residual_rms / self.reference_rms.clamp_min(self.eps)

        if self.boundary_threshold is None:
            boundary_rms = torch.full_like(residual_rms, float("nan"))
            boundary_ratio = torch.full_like(residual_rms, float("nan"))
            boundary_below = torch.ones_like(active_before)
        else:
            if boundary_residual_rms is None:
                raise ValueError(
                    "Adaptive boundary stopping requires a boundary residual RMS."
                )
            boundary_rms = boundary_residual_rms.detach().to(
                device=self.reference_rms.device,
                dtype=self.reference_rms.dtype,
            )
            if boundary_rms.shape != self.reference_rms.shape:
                raise ValueError(
                    "Adaptive boundary residual RMS must have one value per sample; "
                    f"got {tuple(boundary_rms.shape)}."
                )
            self.boundary_reference_rms[first_event] = boundary_rms[first_event].clamp_min(
                self.eps
            )
            boundary_ratio = boundary_rms / self.boundary_reference_rms.clamp_min(self.eps)
            boundary_below = boundary_ratio <= self.boundary_threshold

        eligible = active_before & (self.applied_events >= self.min_events)
        below = eligible & (ratio <= self.threshold) & boundary_below
        self.below_count = torch.where(
            active_before,
            torch.where(below, self.below_count + 1, torch.zeros_like(self.below_count)),
            self.below_count,
        )
        stopped_now = active_before & (self.below_count >= self.patience)
        apply_mask = active_before & ~stopped_now
        events_before = self.applied_events.clone()
        self.applied_events = self.applied_events + apply_mask.long()
        self.stopped = self.stopped | stopped_now
        return {
            "active_before": active_before,
            "apply_mask": apply_mask,
            "stopped_now": stopped_now,
            "active_after": ~self.stopped,
            "reference_rms": self.reference_rms.clone(),
            "residual_ratio": ratio,
            "boundary_residual_rms": boundary_rms,
            "boundary_reference_rms": self.boundary_reference_rms.clone(),
            "boundary_residual_ratio": boundary_ratio,
            "events_before": events_before,
            "events_after": self.applied_events.clone(),
        }


class AdaptiveProjectionRecorder:
    """Write the residual history and exact per-sample adaptive stop event."""

    FIELDS = (
        "image_name",
        "batch_index",
        "step_index",
        "t",
        "residual_rms",
        "reference_rms",
        "residual_ratio",
        "boundary_residual_rms",
        "boundary_reference_rms",
        "boundary_residual_ratio",
        "events_before",
        "events_after",
        "projection_applied",
        "stopped_now",
        "active_after",
    )

    def __init__(self, output_csv):
        self.output_csv = Path(output_csv)
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.output_csv.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self.rows_written = 0

    @torch.no_grad()
    def record(self, names, batch_index, step_index, t, residual_rms, assessment):
        values = {
            "residual_rms": residual_rms.detach().float().cpu(),
            "reference_rms": assessment["reference_rms"].detach().float().cpu(),
            "residual_ratio": assessment["residual_ratio"].detach().float().cpu(),
            "boundary_residual_rms": assessment["boundary_residual_rms"].detach().float().cpu(),
            "boundary_reference_rms": assessment["boundary_reference_rms"].detach().float().cpu(),
            "boundary_residual_ratio": assessment["boundary_residual_ratio"].detach().float().cpu(),
            "events_before": assessment["events_before"].detach().cpu(),
            "events_after": assessment["events_after"].detach().cpu(),
            "projection_applied": assessment["apply_mask"].detach().cpu(),
            "stopped_now": assessment["stopped_now"].detach().cpu(),
            "active_after": assessment["active_after"].detach().cpu(),
            "active_before": assessment["active_before"].detach().cpu(),
        }
        for index, name in enumerate(names):
            if not bool(values["active_before"][index]):
                continue
            self._writer.writerow(
                {
                    "image_name": Path(str(name)).with_suffix(".png").name,
                    "batch_index": int(batch_index),
                    "step_index": int(step_index),
                    "t": float(t),
                    "residual_rms": float(values["residual_rms"][index]),
                    "reference_rms": float(values["reference_rms"][index]),
                    "residual_ratio": float(values["residual_ratio"][index]),
                    "boundary_residual_rms": float(values["boundary_residual_rms"][index]),
                    "boundary_reference_rms": float(values["boundary_reference_rms"][index]),
                    "boundary_residual_ratio": float(values["boundary_residual_ratio"][index]),
                    "events_before": int(values["events_before"][index]),
                    "events_after": int(values["events_after"][index]),
                    "projection_applied": int(values["projection_applied"][index]),
                    "stopped_now": int(values["stopped_now"][index]),
                    "active_after": int(values["active_after"][index]),
                }
            )
            self.rows_written += 1
        self._handle.flush()

    def close(self):
        if not self._handle.closed:
            self._handle.close()


class StochasticCorrectorRecorder:
    """Write per-sample texture-energy deficits and injected RMS values."""

    FIELDS = (
        "image_name",
        "batch_index",
        "step_index",
        "t",
        "scheduled_strength",
        "state_band_rms",
        "reference_band_rms",
        "target_band_rms",
        "missing_rms",
        "requested_rms",
        "applied_rms",
        "active",
    )

    def __init__(self, output_csv):
        self.output_csv = Path(output_csv)
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.output_csv.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self.rows_written = 0

    @torch.no_grad()
    def record(self, names, batch_index, step_index, t, strength, stats):
        values = {
            key: value.detach().float().cpu()
            for key, value in stats.items()
            if key != "active"
        }
        active = stats["active"].detach().cpu()
        for index, name in enumerate(names):
            self._writer.writerow(
                {
                    "image_name": Path(str(name)).with_suffix(".png").name,
                    "batch_index": int(batch_index),
                    "step_index": int(step_index),
                    "t": float(t),
                    "scheduled_strength": float(strength),
                    "state_band_rms": float(values["state_band_rms"][index]),
                    "reference_band_rms": float(values["reference_band_rms"][index]),
                    "target_band_rms": float(values["target_band_rms"][index]),
                    "missing_rms": float(values["missing_rms"][index]),
                    "requested_rms": float(values["requested_rms"][index]),
                    "applied_rms": float(values["applied_rms"][index]),
                    "active": int(active[index]),
                }
            )
            self.rows_written += 1
        self._handle.flush()

    def close(self):
        if not self._handle.closed:
            self._handle.close()


class TextureGuidanceRecorder:
    """Write one distribution-loss and velocity-control row per guidance event."""

    FIELDS = (
        "batch_index",
        "step_index",
        "t",
        "scheduled_strength",
        "class_variance_loss",
        "psd_mean_loss",
        "psd_covariance_loss",
        "inception_mean_loss",
        "inception_covariance_loss",
        "inception_pca_dimensions",
        "total_texture_loss",
        "gradient_rms",
        "raw_guidance_rms",
        "guidance_rms",
        "velocity_rms",
        "perturb_ratio",
        "mean_cap_scale",
        "active",
    )

    def __init__(self, output_csv):
        self.output_csv = Path(output_csv)
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.output_csv.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self.rows_written = 0

    def record(self, batch_index, step_index, t, strength, stats):
        row = {
            "batch_index": int(batch_index),
            "step_index": int(step_index),
            "t": float(t),
            "scheduled_strength": float(strength),
            "active": int(bool(stats.get("active", False))),
        }
        for field in self.FIELDS:
            if field in row:
                continue
            row[field] = stats.get(field, "")
        self._writer.writerow(row)
        self.rows_written += 1
        self._handle.flush()

    def close(self):
        if not self._handle.closed:
            self._handle.close()


class FlowManifoldProjectionRecorder:
    """Write per-sample candidate selection and latent proximal diagnostics."""

    FIELDS = (
        "image_name",
        "batch_index",
        "cycle",
        "selected_candidate",
        "candidate_residual_rms",
        "initial_residual_rms",
        "residual_before_rms",
        "endpoint_projection_rms",
        "inverse_latent_delta_rms",
        "accepted_step_rms",
        "total_latent_drift_rms",
        "original_latent_rms",
        "step_cap_scale",
        "total_cap_scale",
        "residual_after_rms",
        "active_before",
        "active_after",
    )

    def __init__(self, output_csv):
        self.output_csv = Path(output_csv)
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.output_csv.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self.rows_written = 0

    @torch.no_grad()
    def record(
        self,
        names,
        batch_index,
        cycle,
        selected_candidate,
        candidate_residual_rms,
        stats,
    ):
        values = {
            key: value.detach().float().cpu()
            for key, value in stats.items()
            if torch.is_tensor(value)
        }
        selected = selected_candidate.detach().cpu()
        candidate_residual = candidate_residual_rms.detach().float().cpu()
        for index, name in enumerate(names):
            self._writer.writerow(
                {
                    "image_name": Path(str(name)).with_suffix(".png").name,
                    "batch_index": int(batch_index),
                    "cycle": int(cycle),
                    "selected_candidate": int(selected[index]),
                    "candidate_residual_rms": float(candidate_residual[index]),
                    "initial_residual_rms": float(values["initial_residual_rms"][index]),
                    "residual_before_rms": float(values["residual_before_rms"][index]),
                    "endpoint_projection_rms": float(
                        values["endpoint_projection_rms"][index]
                    ),
                    "inverse_latent_delta_rms": float(
                        values["inverse_latent_delta_rms"][index]
                    ),
                    "accepted_step_rms": float(values["accepted_step_rms"][index]),
                    "total_latent_drift_rms": float(
                        values["total_latent_drift_rms"][index]
                    ),
                    "original_latent_rms": float(values["original_latent_rms"][index]),
                    "step_cap_scale": float(values["step_cap_scale"][index]),
                    "total_cap_scale": float(values["total_cap_scale"][index]),
                    "residual_after_rms": float(values["residual_after_rms"][index]),
                    "active_before": int(values["active_before"][index]),
                    "active_after": int(values["active_after"][index]),
                }
            )
            self.rows_written += 1
        self._handle.flush()

    def close(self):
        if not self._handle.closed:
            self._handle.close()


class BlurTimeShiftRecorder:
    """Write the unconditional blur clock and bounded Time-Travel decisions."""

    REFERENCE_FIELDS = (
        "image_name",
        "batch_index",
        "step_index",
        "t",
        *INTERIOR_TEXTURE_METRICS,
        "control_metric",
        "fid_proxy",
        "ssim",
        "raw_control_score",
        "monotone_control_score",
        "raw_blur_score",
        "monotone_blur_score",
    )
    EVENT_FIELDS = (
        "image_name",
        "batch_index",
        "solver_iteration",
        "projection_count_before",
        "projection_count_after",
        "time_travel_count_before",
        "time_travel_count_after",
        "event_action",
        "t_before",
        "matched_unconditional_t",
        "rewind_t",
        "delta_t",
        "requested_delta_t",
        "applied_delta_t",
        "time_gap",
        "control_metric",
        "pre_projection_fid_proxy",
        "post_projection_fid_proxy",
        "model_repredicted_fid_proxy",
        "pre_projection_ssim",
        "post_projection_ssim",
        "model_repredicted_ssim",
        "pre_projection_control_score",
        "post_projection_control_score",
        "model_repredicted_control_score",
        "matched_unconditional_control_score",
        "control_score_match_error",
        "pre_projection_blur_score",
        "post_projection_blur_score",
        "model_repredicted_blur_score",
        "matched_unconditional_blur_score",
        "blur_score_match_error",
        "projection_state_rms",
        "rewind_state_rms",
        "projection_accepted",
        "candidate_discarded",
        "shift_capped",
        "rewound",
        "converged",
        "budget_exhausted",
        "armed",
        "low_strength",
        "mid_strength",
    )

    def __init__(self, event_csv, reference_csv):
        self.event_csv = Path(event_csv)
        self.reference_csv = Path(reference_csv)
        self.event_csv.parent.mkdir(parents=True, exist_ok=True)
        self.reference_csv.parent.mkdir(parents=True, exist_ok=True)
        self._event_handle = self.event_csv.open("w", newline="", encoding="utf-8")
        self._reference_handle = self.reference_csv.open(
            "w", newline="", encoding="utf-8"
        )
        self._event_writer = csv.DictWriter(
            self._event_handle, fieldnames=self.EVENT_FIELDS
        )
        self._reference_writer = csv.DictWriter(
            self._reference_handle, fieldnames=self.REFERENCE_FIELDS
        )
        self._event_writer.writeheader()
        self._reference_writer.writeheader()
        self.event_rows_written = 0
        self.reference_rows_written = 0

    @torch.no_grad()
    def record_reference(self, names, batch_index, clock):
        metric_values = clock["metric_values"].detach().float().cpu()
        raw_scores = clock["raw_scores"].detach().float().cpu()
        monotone_scores = clock["monotone_scores"].detach().float().cpu()
        times = clock["times"].detach().float().cpu()
        components = {
            key: value.detach().float().cpu()
            for key, value in clock.get("score_components", {}).items()
        }
        control_metric = str(clock.get("control_metric", "interior_blur"))
        for image_index, name in enumerate(names):
            normalized_name = Path(str(name)).with_suffix(".png").name
            for step_index, t_value in enumerate(times):
                row = {
                    "image_name": normalized_name,
                    "batch_index": int(batch_index),
                    "step_index": int(step_index),
                    "t": float(t_value),
                    "control_metric": control_metric,
                    "fid_proxy": (
                        float(components["fid_proxy"][image_index, step_index])
                        if "fid_proxy" in components
                        else float("nan")
                    ),
                    "ssim": (
                        float(components["ssim"][image_index, step_index])
                        if "ssim" in components
                        else float("nan")
                    ),
                    "raw_control_score": float(raw_scores[image_index, step_index]),
                    "monotone_control_score": float(
                        monotone_scores[image_index, step_index]
                    ),
                    # Legacy aliases keep existing Time-Travel visualizers usable.
                    "raw_blur_score": float(raw_scores[image_index, step_index]),
                    "monotone_blur_score": float(
                        monotone_scores[image_index, step_index]
                    ),
                }
                for metric_index, metric_name in enumerate(INTERIOR_TEXTURE_METRICS):
                    row[metric_name] = float(
                        metric_values[image_index, step_index, metric_index]
                    )
                self._reference_writer.writerow(row)
                self.reference_rows_written += 1
        self._reference_handle.flush()

    @torch.no_grad()
    def record_events(self, names, batch_index, solver_iteration, values):
        cpu_values = {
            key: value.detach().cpu() if torch.is_tensor(value) else value
            for key, value in values.items()
        }
        for index, name in enumerate(names):
            def numeric(key, default=float("nan")):
                value = cpu_values.get(key, default)
                if torch.is_tensor(value):
                    return float(value[index])
                if isinstance(value, (list, tuple)):
                    return float(value[index])
                return float(value)

            projection_accepted = int(cpu_values["projection_accepted"][index])
            rewound = int(cpu_values["rewound"][index])
            budget_exhausted = int(cpu_values["budget_exhausted"][index])
            if projection_accepted:
                event_action = "accept_projection"
            elif rewound:
                event_action = "time_travel"
            elif budget_exhausted:
                event_action = "budget_stop"
            else:
                event_action = "ineffective_projection"
            self._event_writer.writerow(
                {
                    "image_name": Path(str(name)).with_suffix(".png").name,
                    "batch_index": int(batch_index),
                    "solver_iteration": int(solver_iteration),
                    "projection_count_before": int(
                        cpu_values["projection_count_before"][index]
                    ),
                    "projection_count_after": int(
                        cpu_values["projection_count_after"][index]
                    ),
                    "time_travel_count_before": int(
                        cpu_values["time_travel_count_before"][index]
                    ),
                    "time_travel_count_after": int(
                        cpu_values["time_travel_count_after"][index]
                    ),
                    "event_action": event_action,
                    "t_before": float(cpu_values["t_before"][index]),
                    "matched_unconditional_t": float(
                        cpu_values["matched_unconditional_t"][index]
                    ),
                    "rewind_t": float(cpu_values["rewind_t"][index]),
                    "delta_t": float(cpu_values["delta_t"][index]),
                    "requested_delta_t": float(
                        cpu_values["requested_delta_t"][index]
                    ),
                    "applied_delta_t": float(
                        cpu_values["applied_delta_t"][index]
                    ),
                    "time_gap": float(cpu_values["time_gap"][index]),
                    "control_metric": str(
                        cpu_values.get("control_metric", "interior_blur")
                    ),
                    "pre_projection_fid_proxy": numeric(
                        "pre_projection_fid_proxy"
                    ),
                    "post_projection_fid_proxy": numeric(
                        "post_projection_fid_proxy"
                    ),
                    "model_repredicted_fid_proxy": numeric(
                        "model_repredicted_fid_proxy"
                    ),
                    "pre_projection_ssim": numeric("pre_projection_ssim"),
                    "post_projection_ssim": numeric("post_projection_ssim"),
                    "model_repredicted_ssim": numeric(
                        "model_repredicted_ssim"
                    ),
                    "pre_projection_control_score": numeric(
                        "pre_projection_control_score"
                    ),
                    "post_projection_control_score": numeric(
                        "post_projection_control_score"
                    ),
                    "model_repredicted_control_score": numeric(
                        "model_repredicted_control_score"
                    ),
                    "matched_unconditional_control_score": numeric(
                        "matched_unconditional_control_score"
                    ),
                    "control_score_match_error": numeric(
                        "control_score_match_error"
                    ),
                    "pre_projection_blur_score": float(
                        cpu_values["pre_projection_blur_score"][index]
                    ),
                    "post_projection_blur_score": float(
                        cpu_values["post_projection_blur_score"][index]
                    ),
                    "model_repredicted_blur_score": float(
                        cpu_values["model_repredicted_blur_score"][index]
                    ),
                    "matched_unconditional_blur_score": float(
                        cpu_values["matched_unconditional_blur_score"][index]
                    ),
                    "blur_score_match_error": float(
                        cpu_values["blur_score_match_error"][index]
                    ),
                    "projection_state_rms": float(
                        cpu_values["projection_state_rms"][index]
                    ),
                    "rewind_state_rms": float(
                        cpu_values["rewind_state_rms"][index]
                    ),
                    "projection_accepted": projection_accepted,
                    "candidate_discarded": int(
                        cpu_values["candidate_discarded"][index]
                    ),
                    "shift_capped": int(cpu_values["shift_capped"][index]),
                    "rewound": rewound,
                    "converged": int(cpu_values["converged"][index]),
                    "budget_exhausted": budget_exhausted,
                    "armed": int(cpu_values["armed"][index]),
                    "low_strength": float(cpu_values["low_strength"]),
                    "mid_strength": float(cpu_values["mid_strength"]),
                }
            )
            self.event_rows_written += 1
        self._event_handle.flush()

    def close(self):
        if not self._event_handle.closed:
            self._event_handle.close()
        if not self._reference_handle.closed:
            self._reference_handle.close()


@torch.no_grad()
def project_to_class_gaussians(
    x,
    masks,
    class_means,
    class_stds,
    strength=1.0,
    method="kl",
    projection_weights=None,
    kl_steps=5,
    kl_lr=0.05,
    kl_eps=1e-6,
    kl_num_bins=256,
    kl_kernel="gaussian",
    kl_sigma=0.01,
    spectral_target=None,
    spectral_cutoff=0.05,
    spectral_filter="cosine",
    spectral_transition=0.02,
    spectral_order=4,
    spectral_mid_strength=0.0,
    spectral_mid_cutoff=0.10,
    spectral_mid_transition=0.015,
    spectral_boundary_width=8,
    spectral_boundary_map=None,
    spectral_preserve_dc=False,
    spectral_preserve_moments=False,
    spectral_clamp_endpoint=True,
    spectral_solver="blend",
    spectral_prox_lambda_scale=1.0,
    spectral_prox_steps=20,
    spectral_prox_step_size=1.0,
    spectral_prox_tolerance=1e-5,
    spectral_quadratic_lambda=1.0,
):
    strength = float(strength)
    method = method.lower()
    if method == "spectral":
        spectral_mid_strength = float(spectral_mid_strength)
        if spectral_solver != "quadratic" and strength <= 0.0 and spectral_mid_strength <= 0.0:
            return x
        boundary_map = spectral_boundary_map
        if spectral_mid_strength > 0.0:
            if boundary_map is None:
                boundary_map = build_label_boundary_map(
                    masks,
                    spectral_boundary_width,
                    dtype=x.dtype,
                )
            boundary_map = boundary_map.to(device=x.device, dtype=x.dtype)
        return project_lowpass_spectrum(
            x,
            spectral_target,
            strength=strength,
            projection_weights=projection_weights,
            cutoff=spectral_cutoff,
            filter_type=spectral_filter,
            transition=spectral_transition,
            order=spectral_order,
            mid_strength=spectral_mid_strength,
            mid_cutoff=spectral_mid_cutoff,
            mid_transition=spectral_mid_transition,
            boundary_map=boundary_map,
            preserve_dc=spectral_preserve_dc,
            preserve_moments=spectral_preserve_moments,
            clamp_endpoint=spectral_clamp_endpoint,
            solver=spectral_solver,
            prox_lambda_scale=spectral_prox_lambda_scale,
            prox_steps=spectral_prox_steps,
            prox_step_size=spectral_prox_step_size,
            prox_tolerance=spectral_prox_tolerance,
            quadratic_lambda=spectral_quadratic_lambda,
        )
    if strength <= 0.0:
        return x

    class_means = class_means.to(device=x.device, dtype=x.dtype)
    class_stds = class_stds.to(device=x.device, dtype=x.dtype).clamp_min(1e-6)
    if method == "kl":
        return project_to_class_gaussians_by_kl(
            x,
            masks,
            class_means,
            class_stds,
            strength=strength,
            projection_weights=projection_weights,
            kl_steps=kl_steps,
            kl_lr=kl_lr,
            kl_eps=kl_eps,
            kl_num_bins=kl_num_bins,
            kl_kernel=kl_kernel,
            kl_sigma=kl_sigma,
        )

    x01 = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
    projected = x01.clone()
    batch_size, channels, _, _ = x01.shape
    num_classes = int(class_means.numel())

    for batch_index in range(batch_size):
        for class_index in range(num_classes):
            class_mask = (masks[batch_index] == class_index).flatten()
            if projection_weights is None:
                active_mask = class_mask
                active_weights = None
            else:
                weight_flat = projection_weights[batch_index, class_index].flatten()
                active_mask = class_mask & (weight_flat > 0.0)
                active_weights = weight_flat[active_mask].clamp(0.0, 1.0)

            if not bool(active_mask.any()):
                continue
            for channel_index in range(channels):
                values = x01[batch_index, channel_index].flatten()[active_mask]
                if values.numel() <= 1:
                    target_values = values.new_full(values.shape, class_means[class_index])
                elif method == "moment":
                    current_mean = values.mean()
                    current_std = values.std(unbiased=False).clamp_min(1e-6)
                    target_values = (values - current_mean) / current_std
                    target_values = target_values * class_stds[class_index] + class_means[class_index]
                elif method == "quantile":
                    sorted_values, sorted_indices = torch.sort(values)
                    del sorted_values
                    probabilities = (
                        torch.arange(values.numel(), device=x.device, dtype=x.dtype) + 0.5
                    ) / float(values.numel())
                    normal = torch.distributions.Normal(
                        class_means[class_index],
                        class_stds[class_index],
                    )
                    quantiles = normal.icdf(probabilities).clamp(0.0, 1.0)
                    target_values = values.clone()
                    target_values[sorted_indices] = quantiles
                else:
                    raise ValueError(f"Unknown projection method: {method}")

                target_values = target_values.clamp(0.0, 1.0)
                if active_weights is None:
                    blend = strength
                else:
                    blend = strength * active_weights.to(dtype=values.dtype)
                new_values = (1.0 - blend) * values + blend * target_values
                flat = projected[batch_index, channel_index].flatten()
                flat[active_mask] = new_values

    return (projected.clamp(0.0, 1.0) * 2.0) - 1.0


def projection_is_active(args, t_value, step_index):
    if not args.use_projection:
        return False
    if args.project_every <= 0:
        return False
    if (step_index + 1) % args.project_every != 0:
        return False
    return args.project_start_t <= t_value <= args.project_end_t


def texture_anchor_strength(args, t_value, step_index):
    if not args.use_paired_texture_anchor or args.texture_anchor_every <= 0:
        return 0.0
    if (step_index + 1) % int(args.texture_anchor_every) != 0:
        return 0.0
    return scheduled_strength(
        t_value,
        args.texture_anchor_start_t,
        args.texture_anchor_end_t,
        args.texture_anchor_strength,
        args.texture_anchor_power,
        args.texture_anchor_schedule,
        args.texture_anchor_schedule_curve,
        args.texture_anchor_peak_t,
    )


def stochastic_corrector_strength(args, t_value, step_index):
    if (
        not args.use_highpass_stochastic_corrector
        or args.stochastic_corrector_every <= 0
        or (step_index + 1) % int(args.stochastic_corrector_every) != 0
    ):
        return 0.0
    return scheduled_strength(
        t_value,
        args.stochastic_corrector_start_t,
        args.stochastic_corrector_end_t,
        args.stochastic_corrector_strength,
        args.stochastic_corrector_power,
        args.stochastic_corrector_schedule,
        args.stochastic_corrector_schedule_curve,
        args.stochastic_corrector_peak_t,
    )


def step_from_projected_interpolation_state(
    model,
    x,
    velocity,
    t_value,
    dt,
    masks,
    class_means,
    class_stds,
    args,
    projection_weights=None,
    spectral_target=None,
    structure_target=None,
    structure_weights=None,
    origin_x0=None,
    projection_strength=None,
    spectral_mid_strength=None,
    spectral_boundary_map=None,
    projection_sample_mask=None,
    integrator="euler",
    state_callback=None,
    step_index=0,
    residual_controller=None,
):
    # Rectified-flow interpolation: x_t = x0 + t * (x1 - x0), v = x1 - x0.
    # Estimate endpoints, project clean x1, rebuild x_t on the projected path,
    # then take the next ODE step from that corrected current-time state.

    x0_pred = x - float(t_value) * velocity
    if args.projection_x0_source == "pred":
        x0_for_projection = x0_pred
    elif args.projection_x0_source == "origin":
        if origin_x0 is None:
            raise ValueError("--projection_x0_source origin requires the initial sampled x0.")
        x0_for_projection = origin_x0
    else:
        raise ValueError(f"Unknown projection x0 source: {args.projection_x0_source}")

    x1_pred = x + (1.0 - float(t_value)) * velocity
    if projection_strength is None:
        projection_strength = args.projection_strength
    if spectral_mid_strength is None:
        spectral_mid_strength = args.projection_spectral_mid_strength
    if residual_controller is not None:
        x1_projected = residual_controller.project(x1_pred, spectral_target, step_index, t_value)
    else:
        x1_projected = project_to_class_gaussians(
            x1_pred,
            masks,
            class_means,
            class_stds,
            strength=projection_strength,
            method=args.projection_method,
            projection_weights=projection_weights,
            kl_steps=args.projection_kl_steps,
            kl_lr=args.projection_kl_lr,
            kl_eps=args.projection_kl_eps,
            kl_num_bins=args.projection_kl_num_bins,
            kl_kernel=args.projection_kl_kernel,
            kl_sigma=args.projection_kl_sigma,
            spectral_target=spectral_target,
            spectral_cutoff=args.projection_spectral_cutoff,
            spectral_filter=args.projection_spectral_filter,
            spectral_transition=args.projection_spectral_transition,
            spectral_order=args.projection_spectral_order,
            spectral_mid_strength=spectral_mid_strength,
            spectral_mid_cutoff=args.projection_spectral_mid_cutoff,
            spectral_mid_transition=args.projection_spectral_mid_transition,
            spectral_boundary_width=args.projection_spectral_boundary_width,
            spectral_boundary_map=spectral_boundary_map,
            spectral_preserve_dc=args.projection_preserve_dc,
            spectral_preserve_moments=args.projection_preserve_moments,
            spectral_clamp_endpoint=args.projection_clamp_endpoint,
            spectral_solver=getattr(args, "projection_spectral_solver", "blend"),
            spectral_quadratic_lambda=getattr(args, "projection_spectral_lambda", 1.0),
            spectral_prox_lambda_scale=getattr(
                args, "projection_spectral_prox_lambda_scale", 1.0
            ),
            spectral_prox_steps=getattr(args, "projection_spectral_prox_steps", 20),
            spectral_prox_step_size=getattr(
                args, "projection_spectral_prox_step_size", 1.0
            ),
            spectral_prox_tolerance=getattr(args, "projection_spectral_prox_tol", 1e-5),
        )
    if projection_sample_mask is not None:
        sample_mask = projection_sample_mask.to(
            device=x.device,
            dtype=x.dtype,
        ).view(-1, 1, 1, 1)
        x1_projected = x1_pred + sample_mask * (x1_projected - x1_pred)
    if state_callback is not None:
        state_callback(
            x,
            phase="current_state_pre_projection",
            step_index=step_index,
            t=t_value,
            projection_active=True,
            low_strength=projection_strength,
            mid_strength=spectral_mid_strength,
            force=True,
        )
        state_callback(
            x1_pred,
            phase="clean_endpoint_pre_projection",
            step_index=step_index,
            t=t_value,
            projection_active=True,
            low_strength=projection_strength,
            mid_strength=spectral_mid_strength,
            force=True,
        )
        state_callback(
            x1_projected,
            phase="clean_endpoint_post_projection",
            step_index=step_index,
            t=t_value,
            projection_active=True,
            low_strength=projection_strength,
            mid_strength=spectral_mid_strength,
            force=True,
        )
    x_projected_t = (1.0 - float(t_value)) * x0_for_projection + float(t_value) * x1_projected
    if projection_sample_mask is not None:
        sample_mask = projection_sample_mask.to(
            device=x.device,
            dtype=x.dtype,
        ).view(-1, 1, 1, 1)
        x_projected_t = x + sample_mask * (x_projected_t - x)
    if state_callback is not None:
        state_callback(
            x_projected_t,
            phase="current_state_post_projection",
            step_index=step_index,
            t=t_value,
            projection_active=True,
            low_strength=projection_strength,
            mid_strength=spectral_mid_strength,
            force=True,
        )
    projected_velocity = constrained_velocity(
        model,
        x_projected_t,
        t_value,
        masks,
        class_means,
        args,
        structure_target=structure_target,
        structure_weights=structure_weights,
    )
    integrator = str(integrator).lower()
    if integrator == "euler":
        return x_projected_t + float(dt) * projected_velocity
    if integrator != "heun":
        raise ValueError("Projected-state integrator must be 'euler' or 'heun'.")

    # Projection is a single state correction at t. Heun then integrates the
    # learned vector field from that corrected state without projecting again.
    x_euler = x_projected_t + float(dt) * projected_velocity
    t_next_value = min(float(t_value) + float(dt), 1.0)
    projected_velocity_next = constrained_velocity(
        model,
        x_euler,
        t_next_value,
        masks,
        class_means,
        args,
        structure_target=structure_target,
        structure_weights=structure_weights,
    )
    return x_projected_t + 0.5 * float(dt) * (
        projected_velocity + projected_velocity_next
    )


@torch.no_grad()
def apply_rms_spectral_velocity_guidance(
    x,
    velocity,
    t_value,
    masks,
    class_means,
    class_stds,
    args,
    projection_strength,
    spectral_mid_strength,
    projection_weights=None,
    spectral_target=None,
    spectral_boundary_map=None,
    projection_sample_mask=None,
    state_callback=None,
    step_index=0,
):
    """Guide the clean endpoint without rebuilding the current ODE state.

    Rectified flow estimates ``x1 = x_t + (1-t) v``. A projected endpoint
    displacement therefore corresponds to ``delta_v = delta_x1 / (1-t)``.
    The correction is capped independently for each sample so its RMS cannot
    exceed a configured fraction of the current velocity RMS.
    """

    if args.projection_method != "spectral":
        raise ValueError("velocity_rms spectral guidance requires --projection_method spectral.")

    x1_pred = x + (1.0 - float(t_value)) * velocity
    x1_projected = project_to_class_gaussians(
        x1_pred,
        masks,
        class_means,
        class_stds,
        strength=projection_strength,
        method="spectral",
        projection_weights=projection_weights,
        spectral_target=spectral_target,
        spectral_cutoff=args.projection_spectral_cutoff,
        spectral_filter=args.projection_spectral_filter,
        spectral_transition=args.projection_spectral_transition,
        spectral_order=args.projection_spectral_order,
        spectral_mid_strength=spectral_mid_strength,
        spectral_mid_cutoff=args.projection_spectral_mid_cutoff,
        spectral_mid_transition=args.projection_spectral_mid_transition,
        spectral_boundary_width=args.projection_spectral_boundary_width,
        spectral_boundary_map=spectral_boundary_map,
        spectral_preserve_dc=args.projection_preserve_dc,
        spectral_preserve_moments=args.projection_preserve_moments,
        spectral_clamp_endpoint=args.projection_clamp_endpoint,
        spectral_solver=getattr(args, "projection_spectral_solver", "blend"),
        spectral_quadratic_lambda=getattr(args, "projection_spectral_lambda", 1.0),
        spectral_prox_lambda_scale=getattr(
            args, "projection_spectral_prox_lambda_scale", 1.0
        ),
        spectral_prox_steps=getattr(args, "projection_spectral_prox_steps", 20),
        spectral_prox_step_size=getattr(
            args, "projection_spectral_prox_step_size", 1.0
        ),
        spectral_prox_tolerance=getattr(args, "projection_spectral_prox_tol", 1e-5),
    )
    if projection_sample_mask is not None:
        sample_mask = projection_sample_mask.to(
            device=x.device,
            dtype=x.dtype,
        ).view(-1, 1, 1, 1)
        x1_projected = x1_pred + sample_mask * (x1_projected - x1_pred)
    if state_callback is not None:
        state_callback(
            x1_pred,
            phase="clean_endpoint_pre_projection",
            step_index=step_index,
            t=t_value,
            projection_active=True,
            low_strength=projection_strength,
            mid_strength=spectral_mid_strength,
            force=True,
        )
        state_callback(
            x1_projected,
            phase="clean_endpoint_post_projection",
            step_index=step_index,
            t=t_value,
            projection_active=True,
            low_strength=projection_strength,
            mid_strength=spectral_mid_strength,
            force=True,
        )

    endpoint_delta = x1_projected - x1_pred
    remaining_time = max(1.0 - float(t_value), float(args.spectral_guidance_eps))
    raw_guidance = endpoint_delta / remaining_time

    eps = float(args.spectral_guidance_eps)
    velocity_rms = rms_per_sample(velocity).clamp_min(eps)
    raw_guidance_rms = rms_per_sample(raw_guidance)
    max_guidance_rms = float(args.spectral_guidance_max_rms_ratio) * velocity_rms
    guidance_scale = (max_guidance_rms / raw_guidance_rms.clamp_min(eps)).clamp(max=1.0)
    guidance = raw_guidance * guidance_scale
    guidance_rms = rms_per_sample(guidance)

    stats = {
        "active": bool((guidance_rms > 0.0).any().item()),
        "low_strength": float(projection_strength),
        "mid_strength": float(spectral_mid_strength),
        "endpoint_delta_rms": float(rms_per_sample(endpoint_delta).mean().item()),
        "raw_guidance_rms": float(raw_guidance_rms.mean().item()),
        "guidance_rms": float(guidance_rms.mean().item()),
        "velocity_rms": float(velocity_rms.mean().item()),
        "perturb_ratio": float((guidance_rms / velocity_rms).mean().item()),
        "mean_cap_scale": float(guidance_scale.mean().item()),
    }
    return velocity + guidance, stats


def constrained_velocity(
    model,
    x,
    t_value,
    masks,
    class_means,
    args,
    structure_target=None,
    structure_weights=None,
    structure_alpha_map=None,
    return_stats=False,
):
    t = torch.full((x.shape[0],), float(t_value), device=x.device)
    with torch.no_grad():
        velocity = model(x, t)
    stats = None
    if args.use_structure_constraint:
        control, stats = structure_control(
            velocity,
            x,
            masks,
            class_means,
            args,
            t_value,
            structure_target=structure_target,
            structure_weights=structure_weights,
        )
        if structure_alpha_map is not None:
            alpha = structure_alpha_map.to(device=control.device, dtype=control.dtype)
            if alpha.ndim == 3:
                alpha = alpha.unsqueeze(1)
            control = control * alpha.clamp(0.0, 1.0)
            if stats is not None and stats.get("active", False):
                model_velocity_rms = rms_per_sample(velocity.detach()).clamp_min(1e-8)
                control_rms = rms_per_sample(control)
                stats["constraint_velocity_rms_before_alpha"] = stats["constraint_velocity_rms"]
                stats["constraint_velocity_rms"] = float(control_rms.mean().item())
                stats["perturb_ratio"] = float((control_rms / model_velocity_rms).mean().item())
                stats["structure_alpha_mean"] = float(alpha.mean().item())
                stats["structure_alpha_min"] = float(alpha.min().item())
                stats["structure_alpha_max"] = float(alpha.max().item())
        velocity = velocity + control
    if return_stats:
        return velocity, stats
    return velocity


def sample_training_p0(shape, device, generator=None):
    """Draw x0 from the same p0=N(0,I) used by rectified-flow training."""

    if generator is not None and torch.device(generator.device).type == "cpu":
        return torch.randn(shape, device="cpu", generator=generator).to(device)
    return torch.randn(shape, device=device, generator=generator)


@torch.no_grad()
def interior_detail_metric_logs(images_minus1_1, interior_mask):
    """Return log interior-detail metrics used by the online blur clock."""

    metrics = compute_blur_metrics_batch(
        (0.5 * (images_minus1_1.float() + 1.0)).clamp(0.0, 1.0),
        interior_mask=interior_mask,
    )
    values = torch.stack(
        [metrics[name] for name in INTERIOR_TEXTURE_METRICS], dim=-1
    )
    return values.clamp_min(1.0e-12).log(), values


def normalized_blur_score(metric_logs, center, scale):
    """Equal-weight robust log-detail deficit; larger values mean blurrier."""

    return -((metric_logs - center) / scale).mean(dim=-1)


@torch.no_grad()
def build_unconditional_blur_clock(
    model,
    initial_x0,
    masks,
    steps,
    sampler="heun",
    boundary_margin=5,
    quality_scorer=None,
    paired_target=None,
):
    """Build a seed-matched predicted-clean control curve for each sample."""

    steps = int(steps)
    if steps <= 0:
        raise ValueError("Blur-clock construction requires positive ODE steps.")
    sampler = str(sampler).lower()
    if sampler not in {"euler", "heun"}:
        raise ValueError("Blur-clock sampler must be 'euler' or 'heun'.")

    state = initial_x0.detach().clone()
    batch_size = state.shape[0]
    times = torch.linspace(0.0, 1.0, steps + 1, device=state.device)
    interior_mask = build_label_interior_mask(
        masks, margin=int(boundary_margin)
    ).to(device=state.device, dtype=state.dtype)
    metric_logs = []
    metric_values = []
    quality_scores = []
    quality_fid_proxies = []
    quality_ssim_values = []
    if quality_scorer is not None and paired_target is None:
        raise ValueError("FID/SSIM clock construction requires a paired target.")
    for step_index in range(steps + 1):
        t_value = float(times[step_index].item())
        if step_index < steps:
            t = torch.full((batch_size,), t_value, device=state.device)
            velocity = model(state, t)
            predicted_clean = state + (1.0 - t_value) * velocity
        else:
            velocity = None
            predicted_clean = state

        logs, values = interior_detail_metric_logs(predicted_clean, interior_mask)
        metric_logs.append(logs)
        metric_values.append(values)
        if quality_scorer is not None:
            quality = quality_scorer(predicted_clean, paired_target)
            quality_scores.append(quality["score"])
            quality_fid_proxies.append(quality["fid_proxy"])
            quality_ssim_values.append(quality["ssim"])
        if step_index == steps:
            continue

        dt = float(times[step_index + 1].item()) - t_value
        if sampler == "euler":
            state = state + dt * velocity
            continue
        euler_state = state + dt * velocity
        t_next = torch.full(
            (batch_size,), float(times[step_index + 1].item()), device=state.device
        )
        velocity_next = model(euler_state, t_next)
        state = state + 0.5 * dt * (velocity + velocity_next)

    logs_over_time = torch.stack(metric_logs, dim=1)
    values_over_time = torch.stack(metric_values, dim=1)
    center = logs_over_time.median(dim=1).values
    lower = torch.quantile(logs_over_time, 0.10, dim=1)
    upper = torch.quantile(logs_over_time, 0.90, dim=1)
    scale = (upper - lower).clamp_min(0.05)
    score_components = {}
    if quality_scorer is None:
        raw_scores = normalized_blur_score(
            logs_over_time,
            center.unsqueeze(1),
            scale.unsqueeze(1),
        )
        control_metric = "interior_blur"
    else:
        raw_scores = torch.stack(quality_scores, dim=1)
        score_components = {
            "fid_proxy": torch.stack(quality_fid_proxies, dim=1),
            "ssim": torch.stack(quality_ssim_values, dim=1),
        }
        control_metric = quality_scorer.metric_name
    # Both supported scores are lower-is-better along the unconditional clock.
    # The cumulative minimum removes small metric wiggles and gives a causal inverse.
    monotone_scores = torch.cummin(raw_scores, dim=1).values
    return {
        "times": times,
        "metric_values": values_over_time,
        "metric_logs": logs_over_time,
        "center": center,
        "scale": scale,
        "raw_scores": raw_scores,
        "monotone_scores": monotone_scores,
        "control_metric": control_metric,
        "score_components": score_components,
        "interior_mask": interior_mask,
    }


def match_unconditional_blur_times(
    reference_times,
    monotone_reference_scores,
    current_times,
    candidate_scores,
):
    """Invert monotone blur curves and return the latest matching earlier time."""

    reference_times = reference_times.detach()
    matched_times = torch.empty_like(current_times)
    matched_scores = torch.empty_like(candidate_scores)
    for batch_index in range(current_times.numel()):
        tau = float(current_times[batch_index].item())
        target = float(candidate_scores[batch_index].item())
        scores = monotone_reference_scores[batch_index]
        insertion = int(
            torch.searchsorted(
                reference_times,
                reference_times.new_tensor(tau),
                right=True,
            ).item()
        )
        last_index = max(0, min(insertion - 1, reference_times.numel() - 1))
        curve_times = reference_times[: last_index + 1]
        curve_scores = scores[: last_index + 1]

        if tau > float(curve_times[-1].item()) + 1.0e-8:
            next_index = min(last_index + 1, reference_times.numel() - 1)
            left_t = float(reference_times[last_index].item())
            right_t = float(reference_times[next_index].item())
            if right_t > left_t:
                ratio = (tau - left_t) / (right_t - left_t)
                current_score = float(
                    scores[last_index].item()
                    + ratio * (scores[next_index] - scores[last_index]).item()
                )
            else:
                current_score = float(scores[last_index].item())
            curve_times = torch.cat(
                (curve_times, reference_times.new_tensor([tau]))
            )
            curve_scores = torch.cat(
                (curve_scores, scores.new_tensor([current_score]))
            )

        current_score = float(curve_scores[-1].item())
        if target <= current_score:
            match_t = tau
            match_score = current_score
        elif target >= float(curve_scores[0].item()):
            match_t = float(curve_times[0].item())
            match_score = float(curve_scores[0].item())
        else:
            above = torch.nonzero(curve_scores >= target, as_tuple=False).flatten()
            lower_index = int(above[-1].item())
            upper_index = min(lower_index + 1, curve_scores.numel() - 1)
            score_left = float(curve_scores[lower_index].item())
            score_right = float(curve_scores[upper_index].item())
            time_left = float(curve_times[lower_index].item())
            time_right = float(curve_times[upper_index].item())
            denominator = score_left - score_right
            if denominator <= 1.0e-8:
                match_t = time_right
            else:
                ratio = (score_left - target) / denominator
                match_t = time_left + ratio * (time_right - time_left)
            match_score = target

        matched_times[batch_index] = min(max(match_t, 0.0), tau)
        matched_scores[batch_index] = match_score
    return matched_times, matched_scores


def decide_time_travel_actions(
    effective_projection,
    time_gaps,
    time_travel_counts,
    *,
    epsilon,
    max_time_travels,
    tolerance=1.0e-7,
):
    """Classify each projected candidate as accept, travel, or stop."""

    within_epsilon = time_gaps <= float(epsilon) + float(tolerance)
    accept_projection = effective_projection & within_epsilon
    needs_time_travel = effective_projection & ~within_epsilon
    time_travel = needs_time_travel & (
        time_travel_counts < int(max_time_travels)
    )
    budget_exhausted = needs_time_travel & ~time_travel
    ineffective_projection = ~effective_projection
    return {
        "within_epsilon": within_epsilon,
        "accept_projection": accept_projection,
        "time_travel": time_travel,
        "budget_exhausted": budget_exhausted,
        "ineffective_projection": ineffective_projection,
        "candidate_discarded": budget_exhausted | ineffective_projection,
    }


@torch.no_grad()
def projected_interpolation_state_at_times(
    x,
    velocity,
    current_times,
    masks,
    class_means,
    class_stds,
    args,
    *,
    projection_weights,
    spectral_target,
    spectral_boundary_map,
    origin_x0,
    projection_strength,
    spectral_mid_strength,
):
    """Project predicted x1 and rebuild each sample at its own current time."""

    time_view = current_times.to(dtype=x.dtype).view(-1, 1, 1, 1)
    x0_pred = x - time_view * velocity
    if args.projection_x0_source == "pred":
        x0_for_projection = x0_pred
    elif args.projection_x0_source == "origin":
        x0_for_projection = origin_x0
    else:
        raise ValueError(f"Unknown projection x0 source: {args.projection_x0_source}")
    x1_pred = x + (1.0 - time_view) * velocity
    x1_projected = project_to_class_gaussians(
        x1_pred,
        masks,
        class_means,
        class_stds,
        strength=projection_strength,
        method=args.projection_method,
        projection_weights=projection_weights,
        kl_steps=args.projection_kl_steps,
        kl_lr=args.projection_kl_lr,
        kl_eps=args.projection_kl_eps,
        kl_num_bins=args.projection_kl_num_bins,
        kl_kernel=args.projection_kl_kernel,
        kl_sigma=args.projection_kl_sigma,
        spectral_target=spectral_target,
        spectral_cutoff=args.projection_spectral_cutoff,
        spectral_filter=args.projection_spectral_filter,
        spectral_transition=args.projection_spectral_transition,
        spectral_order=args.projection_spectral_order,
        spectral_mid_strength=spectral_mid_strength,
        spectral_mid_cutoff=args.projection_spectral_mid_cutoff,
        spectral_mid_transition=args.projection_spectral_mid_transition,
        spectral_boundary_width=args.projection_spectral_boundary_width,
        spectral_boundary_map=spectral_boundary_map,
        spectral_preserve_dc=args.projection_preserve_dc,
        spectral_preserve_moments=args.projection_preserve_moments,
        spectral_clamp_endpoint=args.projection_clamp_endpoint,
        spectral_solver=getattr(args, "projection_spectral_solver", "blend"),
        spectral_quadratic_lambda=getattr(args, "projection_spectral_lambda", 1.0),
        spectral_prox_lambda_scale=getattr(
            args, "projection_spectral_prox_lambda_scale", 1.0
        ),
        spectral_prox_steps=getattr(args, "projection_spectral_prox_steps", 20),
        spectral_prox_step_size=getattr(
            args, "projection_spectral_prox_step_size", 1.0
        ),
        spectral_prox_tolerance=getattr(args, "projection_spectral_prox_tol", 1e-5),
    )
    x_projected_t = (1.0 - time_view) * x0_for_projection + time_view * x1_projected
    return x_projected_t, x1_pred, x0_for_projection, x1_projected


def interpolate_endpoint_pair_at_times(x0, x1, times):
    """Reconstruct linear-flow states from endpoint estimates at per-sample times."""

    time_view = times.to(device=x0.device, dtype=x0.dtype).view(-1, 1, 1, 1)
    return (1.0 - time_view) * x0 + time_view * x1


@torch.no_grad()
def advance_unconditional_variable_times(
    model,
    x,
    current_times,
    base_dt,
    sampler,
    *,
    stop_times=None,
):
    """Advance independent timestamps without stepping past an event time."""

    remaining = (1.0 - current_times).clamp_min(0.0)
    if stop_times is not None:
        stop_times = stop_times.to(
            device=current_times.device,
            dtype=current_times.dtype,
        )
        remaining = torch.minimum(
            remaining,
            (stop_times - current_times).clamp_min(0.0),
        )
    dt = torch.minimum(torch.full_like(current_times, float(base_dt)), remaining)
    dt_view = dt.to(dtype=x.dtype).view(-1, 1, 1, 1)
    velocity = model(x, current_times.float())
    if str(sampler).lower() == "euler":
        return x + dt_view * velocity, current_times + dt
    if str(sampler).lower() != "heun":
        raise ValueError("Time-Travel sampler must be 'euler' or 'heun'.")
    euler_state = x + dt_view * velocity
    next_times = current_times + dt
    velocity_next = model(euler_state, next_times.float())
    return x + 0.5 * dt_view * (velocity + velocity_next), next_times


@torch.no_grad()
def sample_blur_time_shift_flow(
    model,
    initial_x0,
    masks,
    class_means,
    class_stds,
    args,
    *,
    projection_weights,
    spectral_target,
    spectral_boundary_map,
    sample_names=None,
    batch_index=0,
    recorder=None,
    quality_scorer=None,
    simulated_target=None,
    trajectory_recorder=None,
    trajectory_labels=None,
    progress=False,
):
    """Project, blur-match, and boundedly Time-Travel before ODE replay."""

    if recorder is not None and sample_names is None:
        raise ValueError("Blur-time diagnostics require sample_names.")
    state = initial_x0.detach().clone()
    origin_x0 = initial_x0.detach().clone()
    batch_size = state.shape[0]
    steps = int(args.steps)
    base_dt = 1.0 / float(steps)
    clock = build_unconditional_blur_clock(
        model,
        origin_x0,
        masks,
        steps,
        sampler=args.sampler,
        boundary_margin=args.blur_time_shift_boundary_margin,
        quality_scorer=quality_scorer,
        paired_target=simulated_target,
    )
    if recorder is not None:
        recorder.record_reference(sample_names, batch_index, clock)

    current_times = torch.zeros(batch_size, device=state.device, dtype=torch.float32)
    trajectory_snapshot_steps = getattr(
        trajectory_recorder, "snapshot_steps", None
    )
    trajectory_snapshot_phases = getattr(
        trajectory_recorder, "snapshot_phases", set()
    )
    explicit_schedule_types = (set, frozenset, list, tuple)
    canonical_endpoint_snapshots = (
        trajectory_recorder is not None
        and isinstance(trajectory_snapshot_steps, explicit_schedule_types)
        and isinstance(trajectory_snapshot_phases, explicit_schedule_types)
        and bool(trajectory_snapshot_steps)
        and "predicted_clean_endpoint" in trajectory_snapshot_phases
    )
    trajectory_snapshot_times = None
    if canonical_endpoint_snapshots:
        trajectory_snapshot_steps = {
            int(step) for step in trajectory_snapshot_steps
        }
        invalid_snapshot_steps = [
            step
            for step in trajectory_snapshot_steps
            if step < 0 or step > steps
        ]
        if invalid_snapshot_steps:
            raise ValueError(
                "Trajectory snapshot steps must be within [0, steps]; "
                f"received {sorted(invalid_snapshot_steps)}."
            )
        trajectory_snapshot_times = torch.tensor(
            sorted(trajectory_snapshot_steps),
            device=state.device,
            dtype=current_times.dtype,
        ) / float(steps)
    min_projection_t = float(args.blur_time_shift_min_t)
    max_projection_t = float(args.blur_time_shift_max_t)
    next_projection_times = torch.full_like(current_times, min_projection_t)
    time_travel_counts = torch.zeros(
        batch_size, device=state.device, dtype=torch.long
    )
    ever_time_travelled = torch.zeros(
        batch_size, device=state.device, dtype=torch.bool
    )
    projection_accepted_once = torch.zeros_like(ever_time_travelled)
    projection_finished = torch.zeros_like(ever_time_travelled)
    low_strength = step_invariant_projection_strength(
        args, args.projection_strength
    )
    mid_strength = step_invariant_projection_strength(
        args, args.projection_spectral_mid_strength
    )
    epsilon = float(args.blur_time_shift_epsilon)
    max_time_travels = min(
        int(args.blur_time_shift_max_projections),
        int(args.blur_time_shift_max_rewinds),
    )
    max_shift = float(args.blur_time_shift_max_shift)
    recovery_delay = int(args.blur_time_shift_recovery_steps) * base_dt
    max_iterations = int(args.blur_time_shift_max_iterations)
    if max_iterations <= 0:
        travel_steps = int(math.ceil(max_shift / base_dt))
        max_iterations = (
            steps + max_time_travels * (travel_steps + 2) + 10
        )
    tolerance = 1.0e-7
    iterator = range(max_iterations)
    if progress:
        iterator = tqdm(iterator, desc="Time-Travel ODE", leave=False)

    recorder_labels = masks if trajectory_labels is None else trajectory_labels

    if trajectory_recorder is not None:
        trajectory_recorder.record(
            state,
            sample_names,
            batch_index=batch_index,
            phase="accepted_state",
            step_index=0,
            t=current_times,
            labels=recorder_labels,
            force=True,
        )
        initial_velocity = model(state, current_times)
        initial_endpoint = state + initial_velocity
        trajectory_recorder.record(
            initial_endpoint,
            sample_names,
            batch_index=batch_index,
            phase="predicted_clean_endpoint",
            step_index=0,
            t=current_times,
            labels=recorder_labels,
            force=True,
        )

    completed = False
    for solver_iteration in iterator:
        projection_finished |= current_times > max_projection_t + tolerance
        needs_work = (current_times < 1.0 - tolerance) | ~projection_finished
        if not bool(needs_work.any().item()):
            completed = True
            break

        time_travelled_this_iteration = torch.zeros_like(projection_finished)
        projected_this_iteration = torch.zeros_like(projection_finished)
        eligible = (
            ~projection_finished
            & (current_times >= next_projection_times - tolerance)
            & (current_times >= min_projection_t - tolerance)
            & (current_times <= max_projection_t + tolerance)
        )
        eligible_indices = torch.nonzero(eligible, as_tuple=False).flatten()
        if eligible_indices.numel() > 0:
            x_active = state.index_select(0, eligible_indices)
            t_active = current_times.index_select(0, eligible_indices)
            masks_active = masks.index_select(0, eligible_indices)
            origin_active = origin_x0.index_select(0, eligible_indices)
            weights_active = (
                None
                if projection_weights is None
                else projection_weights.index_select(0, eligible_indices)
            )
            target_active = spectral_target.index_select(0, eligible_indices)
            boundary_active = (
                None
                if spectral_boundary_map is None
                else spectral_boundary_map.index_select(0, eligible_indices)
            )
            simulated_active = (
                None
                if simulated_target is None
                else simulated_target.index_select(0, eligible_indices)
            )
            velocity = model(x_active, t_active.float())
            (
                projected_state,
                pre_endpoint,
                x0_for_projection,
                x1_projected,
            ) = projected_interpolation_state_at_times(
                x_active,
                velocity,
                t_active,
                masks_active,
                class_means,
                class_stds,
                args,
                projection_weights=weights_active,
                spectral_target=target_active,
                spectral_boundary_map=boundary_active,
                origin_x0=origin_active,
                projection_strength=low_strength,
                spectral_mid_strength=mid_strength,
            )
            projected_velocity = model(projected_state, t_active.float())
            time_view = t_active.to(dtype=state.dtype).view(-1, 1, 1, 1)
            repredicted_endpoint = (
                projected_state + (1.0 - time_view) * projected_velocity
            )
            if quality_scorer is None:
                interior_active = clock["interior_mask"].index_select(
                    0, eligible_indices
                )
                pre_logs, _ = interior_detail_metric_logs(
                    pre_endpoint,
                    interior_active,
                )
                projected_logs, _ = interior_detail_metric_logs(
                    x1_projected,
                    interior_active,
                )
                repredicted_logs, _ = interior_detail_metric_logs(
                    repredicted_endpoint,
                    interior_active,
                )
                center = clock["center"].index_select(0, eligible_indices)
                scale = clock["scale"].index_select(0, eligible_indices)
                pre_scores = normalized_blur_score(pre_logs, center, scale)
                post_scores = normalized_blur_score(projected_logs, center, scale)
                repredicted_scores = normalized_blur_score(
                    repredicted_logs, center, scale
                )
                nan_components = torch.full_like(pre_scores, float("nan"))
                pre_quality = {
                    "fid_proxy": nan_components,
                    "ssim": nan_components,
                }
                post_quality = pre_quality
                repredicted_quality = pre_quality
            else:
                pre_quality = quality_scorer(pre_endpoint, simulated_active)
                post_quality = quality_scorer(x1_projected, simulated_active)
                repredicted_quality = quality_scorer(
                    repredicted_endpoint, simulated_active
                )
                pre_scores = pre_quality["score"]
                post_scores = post_quality["score"]
                repredicted_scores = repredicted_quality["score"]
            matched_times, matched_scores = match_unconditional_blur_times(
                clock["times"],
                clock["monotone_scores"].index_select(0, eligible_indices),
                t_active,
                post_scores,
            )
            requested_delta_t = (t_active - matched_times).clamp_min(0.0)
            counts_before = time_travel_counts.index_select(0, eligible_indices)
            travelled_before = ever_time_travelled.index_select(
                0, eligible_indices
            )
            projection_rms = rms_per_sample(projected_state - x_active).flatten()
            effective_projection = projection_rms > float(args.spectral_guidance_eps)
            actions = decide_time_travel_actions(
                effective_projection,
                requested_delta_t,
                counts_before,
                epsilon=epsilon,
                max_time_travels=max_time_travels,
                tolerance=tolerance,
            )
            accept_projection = actions["accept_projection"]
            time_travel = actions["time_travel"]
            budget_exhausted = actions["budget_exhausted"]
            applied_delta_t = torch.where(
                time_travel,
                requested_delta_t.clamp(max=max_shift),
                torch.zeros_like(requested_delta_t),
            )
            travel_times = (t_active - applied_delta_t).clamp_min(0.0)
            time_travel_state = interpolate_endpoint_pair_at_times(
                x0_for_projection,
                x1_projected,
                travel_times,
            )
            unprojected_travel_state = interpolate_endpoint_pair_at_times(
                x0_for_projection,
                pre_endpoint,
                travel_times,
            )
            time_travel_state_rms = torch.where(
                time_travel,
                rms_per_sample(
                    time_travel_state - unprojected_travel_state
                ).flatten(),
                torch.zeros_like(requested_delta_t),
            )
            shift_capped = time_travel & (
                requested_delta_t > max_shift + tolerance
            )
            counts_after = counts_before + time_travel.long()

            if bool(accept_projection.any().item()):
                accepted_indices = eligible_indices[accept_projection]
                state[accepted_indices] = projected_state[accept_projection]
                projected_this_iteration[accepted_indices] = True
                projection_accepted_once[accepted_indices] = True

            if bool(time_travel.any().item()):
                travelled_indices = eligible_indices[time_travel]
                state[travelled_indices] = time_travel_state[time_travel]
                current_times[travelled_indices] = travel_times[time_travel]
                time_travel_counts[travelled_indices] = counts_after[time_travel]
                projected_this_iteration[travelled_indices] = True
                next_projection_times[travelled_indices] = (
                    t_active[time_travel] + recovery_delay
                ).clamp(max=max_projection_t)
                ever_time_travelled[travelled_indices] = True
                time_travelled_this_iteration[travelled_indices] = True

            stop_now = (
                accept_projection
                | budget_exhausted
                | actions["ineffective_projection"]
            )
            if bool(stop_now.any().item()):
                projection_finished[eligible_indices[stop_now]] = True

            if recorder is not None:
                active_names = [
                    sample_names[index]
                    for index in eligible_indices.detach().cpu().tolist()
                ]
                recorder.record_events(
                    active_names,
                    batch_index,
                    solver_iteration,
                    {
                        "projection_count_before": counts_before,
                        "projection_count_after": counts_after,
                        "time_travel_count_before": counts_before,
                        "time_travel_count_after": counts_after,
                        "t_before": t_active,
                        "matched_unconditional_t": matched_times,
                        "rewind_t": travel_times,
                        "delta_t": requested_delta_t,
                        "requested_delta_t": requested_delta_t,
                        "applied_delta_t": applied_delta_t,
                        "time_gap": requested_delta_t,
                        "control_metric": clock["control_metric"],
                        "pre_projection_fid_proxy": pre_quality["fid_proxy"],
                        "post_projection_fid_proxy": post_quality["fid_proxy"],
                        "model_repredicted_fid_proxy": repredicted_quality[
                            "fid_proxy"
                        ],
                        "pre_projection_ssim": pre_quality["ssim"],
                        "post_projection_ssim": post_quality["ssim"],
                        "model_repredicted_ssim": repredicted_quality["ssim"],
                        "pre_projection_control_score": pre_scores,
                        "post_projection_control_score": post_scores,
                        "model_repredicted_control_score": repredicted_scores,
                        "matched_unconditional_control_score": matched_scores,
                        "control_score_match_error": (
                            post_scores - matched_scores
                        ).abs(),
                        "pre_projection_blur_score": pre_scores,
                        "post_projection_blur_score": post_scores,
                        "model_repredicted_blur_score": repredicted_scores,
                        "matched_unconditional_blur_score": matched_scores,
                        "blur_score_match_error": (
                            post_scores - matched_scores
                        ).abs(),
                        "projection_state_rms": projection_rms,
                        "rewind_state_rms": time_travel_state_rms,
                        "projection_accepted": accept_projection,
                        "candidate_discarded": actions["candidate_discarded"],
                        "shift_capped": shift_capped,
                        "rewound": time_travel,
                        "converged": accept_projection,
                        "budget_exhausted": budget_exhausted,
                        "armed": travelled_before,
                        "low_strength": low_strength,
                        "mid_strength": mid_strength,
                    },
                )

        advance = (
            (current_times < 1.0 - tolerance)
            & ~time_travelled_this_iteration
        )
        advance_indices = torch.nonzero(advance, as_tuple=False).flatten()
        if advance_indices.numel() > 0:
            advance_finished = projection_finished.index_select(
                0, advance_indices
            )
            advance_next_projection = next_projection_times.index_select(
                0, advance_indices
            )
            advance_stop_times = torch.where(
                ~advance_finished
                & (advance_next_projection <= max_projection_t + tolerance),
                advance_next_projection,
                torch.ones_like(advance_next_projection),
            )
            if canonical_endpoint_snapshots:
                advance_current_times = current_times.index_select(
                    0, advance_indices
                )
                snapshot_positions = torch.searchsorted(
                    trajectory_snapshot_times,
                    advance_current_times + tolerance,
                )
                has_snapshot = (
                    snapshot_positions < trajectory_snapshot_times.numel()
                )
                safe_positions = snapshot_positions.clamp(
                    max=trajectory_snapshot_times.numel() - 1
                )
                next_snapshot_times = torch.where(
                    has_snapshot,
                    trajectory_snapshot_times.index_select(0, safe_positions),
                    torch.ones_like(advance_current_times),
                )
                advance_stop_times = torch.minimum(
                    advance_stop_times, next_snapshot_times
                )
            advanced_state, advanced_times = advance_unconditional_variable_times(
                model,
                state.index_select(0, advance_indices),
                current_times.index_select(0, advance_indices),
                base_dt,
                args.sampler,
                stop_times=advance_stop_times,
            )
            state[advance_indices] = advanced_state
            current_times[advance_indices] = advanced_times.clamp(max=1.0)

        if trajectory_recorder is not None:
            record_indices = torch.nonzero(needs_work, as_tuple=False).flatten()
            if record_indices.numel() > 0:
                record_state = state.index_select(0, record_indices)
                record_times = current_times.index_select(0, record_indices)
                record_masks = recorder_labels.index_select(0, record_indices)
                record_projected = projected_this_iteration.index_select(
                    0, record_indices
                )
                record_names = [
                    sample_names[index]
                    for index in record_indices.detach().cpu().tolist()
                ]
                trajectory_recorder.record(
                    record_state,
                    record_names,
                    batch_index=batch_index,
                    phase="accepted_state",
                    step_index=solver_iteration + 1,
                    t=record_times,
                    projection_active=record_projected,
                    low_strength=low_strength,
                    mid_strength=mid_strength,
                    labels=record_masks,
                )
                record_endpoint_now = (
                    canonical_endpoint_snapshots
                    or (solver_iteration + 1) % trajectory_recorder.every == 0
                )
                if record_endpoint_now:
                    record_velocity = model(record_state, record_times.float())
                    time_view = record_times.to(dtype=record_state.dtype).view(
                        -1, 1, 1, 1
                    )
                    record_endpoint = record_state + (1.0 - time_view) * record_velocity
                    if canonical_endpoint_snapshots:
                        scaled_times = record_times * float(steps)
                        canonical_steps = torch.round(scaled_times).to(torch.long)
                        on_snapshot_grid = (
                            torch.abs(scaled_times - canonical_steps) <= 1.0e-5
                        )
                        for canonical_step in torch.unique(
                            canonical_steps[on_snapshot_grid]
                        ).tolist():
                            canonical_step = int(canonical_step)
                            if canonical_step not in trajectory_snapshot_steps:
                                continue
                            step_indices = torch.nonzero(
                                on_snapshot_grid
                                & (canonical_steps == canonical_step),
                                as_tuple=False,
                            ).flatten()
                            step_names = [
                                record_names[index]
                                for index in step_indices.detach().cpu().tolist()
                            ]
                            trajectory_recorder.record(
                                record_endpoint.index_select(0, step_indices),
                                step_names,
                                batch_index=batch_index,
                                phase="predicted_clean_endpoint",
                                step_index=canonical_step,
                                t=float(canonical_step) / float(steps),
                                projection_active=record_projected.index_select(
                                    0, step_indices
                                ),
                                low_strength=low_strength,
                                mid_strength=mid_strength,
                                labels=record_masks.index_select(0, step_indices),
                            )
                    else:
                        trajectory_recorder.record(
                            record_endpoint,
                            record_names,
                            batch_index=batch_index,
                            phase="predicted_clean_endpoint",
                            step_index=solver_iteration + 1,
                            t=record_times,
                            projection_active=record_projected,
                            low_strength=low_strength,
                            mid_strength=mid_strength,
                            labels=record_masks,
                        )

    if not completed:
        needs_work = (current_times < 1.0 - tolerance) | ~projection_finished
        if bool(needs_work.any().item()):
            unfinished = int(needs_work.sum().item())
            raise RuntimeError(
                "Time-Travel sampler reached its iteration cap with "
                f"{unfinished} unfinished samples. Increase "
                "--blur_time_shift_max_iterations or reduce the projection budget."
            )
    print(
        f"[time-travel] batch={batch_index} "
        f"time_travel_count_mean={time_travel_counts.float().mean().item():.2f} "
        f"time_travel_count_max={time_travel_counts.max().item()} "
        f"travelled_samples={ever_time_travelled.sum().item()}/{batch_size} "
        f"accepted_projections={projection_accepted_once.sum().item()}/{batch_size}",
        flush=True,
    )
    if trajectory_recorder is not None:
        final_step_index = solver_iteration + 1
        trajectory_recorder.record(
            state,
            sample_names,
            batch_index=batch_index,
            phase="accepted_state",
            step_index=final_step_index,
            t=current_times,
            labels=recorder_labels,
            force=True,
        )
        final_velocity = model(state, current_times.float())
        final_time_view = current_times.to(dtype=state.dtype).view(-1, 1, 1, 1)
        final_endpoint = state + (1.0 - final_time_view) * final_velocity
        trajectory_recorder.record(
            final_endpoint,
            sample_names,
            batch_index=batch_index,
            phase="predicted_clean_endpoint",
            step_index=final_step_index,
            t=current_times,
            labels=recorder_labels,
            force=True,
        )
    return state.clamp(-1.0, 1.0)


@torch.no_grad()
def integrate_unconditional_flow(model, x, start_t, end_t, steps, sampler="heun"):
    """Integrate the learned unconditional ODE over an arbitrary time interval."""

    steps = int(steps)
    if steps <= 0:
        raise ValueError("Unconditional interval integration requires positive steps.")
    sampler = str(sampler).lower()
    if sampler not in {"euler", "heun"}:
        raise ValueError("Unconditional interval sampler must be 'euler' or 'heun'.")

    state = x.detach().clone()
    times = torch.linspace(
        float(start_t),
        float(end_t),
        steps + 1,
        device=state.device,
        dtype=torch.float32,
    )
    for step_index in range(steps):
        t_value = float(times[step_index].item())
        t_next_value = float(times[step_index + 1].item())
        dt = t_next_value - t_value
        t = torch.full((state.shape[0],), t_value, device=state.device)
        velocity = model(state, t)
        if sampler == "euler":
            state = state + dt * velocity
            continue
        euler_state = state + dt * velocity
        t_next = torch.full((state.shape[0],), t_next_value, device=state.device)
        velocity_next = model(euler_state, t_next)
        state = state + 0.5 * dt * (velocity + velocity_next)
    return state


@torch.no_grad()
def spectral_lowpass(x, cutoff, transition=0.01):
    """Return the cosine-filtered low-frequency component of a BCHW tensor."""

    work = x.float()
    height, width = work.shape[-2:]
    response = build_spectral_lowpass_filter(
        height,
        width,
        device=work.device,
        dtype=work.dtype,
        cutoff=float(cutoff),
        filter_type="cosine",
        transition=float(transition),
        order=4,
    )
    spectrum = torch.fft.rfft2(work, dim=(-2, -1), norm="ortho")
    low = torch.fft.irfft2(
        spectrum * response,
        s=(height, width),
        dim=(-2, -1),
        norm="ortho",
    )
    return low.to(dtype=x.dtype)


@torch.no_grad()
def low_frequency_residual_rms(x, target, cutoff, transition):
    residual = spectral_lowpass(
        target.to(device=x.device, dtype=x.dtype) - x,
        cutoff=cutoff,
        transition=transition,
    )
    return rms_per_sample(residual).flatten()


@torch.no_grad()
def cap_delta_rms(delta, reference_rms, max_ratio, eps=1e-8):
    delta_rms = rms_per_sample(delta)
    cap = float(max_ratio) * reference_rms
    scale = torch.minimum(torch.ones_like(delta_rms), cap / delta_rms.clamp_min(eps))
    return delta * scale, scale.flatten()


@torch.no_grad()
def restore_latent_moments(latent, reference, eps=1e-6):
    dims = tuple(range(1, latent.ndim))
    latent_mean = latent.mean(dim=dims, keepdim=True)
    latent_std = latent.std(dim=dims, keepdim=True, unbiased=False).clamp_min(eps)
    reference_mean = reference.mean(dim=dims, keepdim=True)
    reference_std = reference.std(dim=dims, keepdim=True, unbiased=False).clamp_min(eps)
    return (latent - latent_mean) * (reference_std / latent_std) + reference_mean


@torch.no_grad()
def sample_flow_manifold_projection(
    model,
    masks,
    class_means,
    class_stds,
    args,
    config,
    device,
    simulated_target=None,
    noise_generator=None,
    sample_names=None,
    batch_index=0,
    recorder=None,
):
    """Alternate structure projection with a Gaussian-latent flow-manifold proximal step.

    Temporary projected endpoints are never exported. Each endpoint is inverted through
    the learned ODE, only a bounded low-frequency part of the inferred latent displacement
    is accepted, and the saved sample comes from a fresh unconditional forward ODE solve.
    """

    if sample_names is None:
        sample_names = [f"sample_{index:06d}.png" for index in range(masks.shape[0])]
    shape = (
        masks.shape[0],
        config["channels"],
        config["image_size"],
        config["image_size"],
    )
    spectral_target = resolve_spectral_projection_target(
        masks,
        class_means,
        channels=config["channels"],
        target_type=args.projection_spectral_target,
        simulated_target=simulated_target,
    ).to(device=device, dtype=torch.float32)
    candidate_target = spectral_target
    if args.manifold_candidate_target == "simulated":
        if simulated_target is None:
            raise ValueError(
                "--manifold_candidate_target simulated requires paired simulated images."
            )
        candidate_target = simulated_target.detach().to(
            device=device,
            dtype=torch.float32,
        )
    projection_weights = build_projection_weights(
        masks,
        num_classes=int(class_means.numel()),
        mode=args.projection_boundary_mode,
        kernel_size=args.projection_boundary_kernel,
        topology_weights=None,
    )
    spectral_boundary_map = None
    if args.projection_spectral_mid_strength > 0.0:
        spectral_boundary_map = build_label_boundary_map(
            masks,
            args.projection_spectral_boundary_width,
            dtype=torch.float32,
        ).to(device=device)

    best_latent = None
    best_endpoint = None
    best_score = None
    best_index = None
    candidate_steps = int(args.manifold_candidate_steps)
    for candidate_index in range(int(args.manifold_candidate_count)):
        latent = sample_training_p0(shape, device=device, generator=noise_generator)
        endpoint = integrate_unconditional_flow(
            model,
            latent,
            0.0,
            1.0,
            candidate_steps,
            sampler=args.sampler,
        )
        score = low_frequency_residual_rms(
            endpoint,
            candidate_target,
            cutoff=args.projection_spectral_cutoff,
            transition=args.projection_spectral_transition,
        )
        if best_score is None:
            best_latent = latent.clone()
            best_endpoint = endpoint.clone()
            best_score = score.clone()
            best_index = torch.full(
                (shape[0],),
                candidate_index,
                device=device,
                dtype=torch.long,
            )
            continue
        better = score < best_score
        selector = better.view(-1, 1, 1, 1)
        best_latent = torch.where(selector, latent, best_latent)
        best_endpoint = torch.where(selector, endpoint, best_endpoint)
        best_score = torch.where(better, score, best_score)
        best_index = torch.where(
            better,
            torch.full_like(best_index, candidate_index),
            best_index,
        )

    origin_latent = best_latent.clone()
    current_latent = best_latent.clone()
    if candidate_steps == int(args.steps):
        current_endpoint = best_endpoint
    else:
        current_endpoint = integrate_unconditional_flow(
            model,
            current_latent,
            0.0,
            1.0,
            int(args.steps),
            sampler=args.sampler,
        )
    initial_residual = low_frequency_residual_rms(
        current_endpoint,
        spectral_target,
        cutoff=args.projection_spectral_cutoff,
        transition=args.projection_spectral_transition,
    )
    active = torch.ones(shape[0], device=device, dtype=torch.bool)
    origin_rms = rms_per_sample(origin_latent).clamp_min(1e-8)
    reverse_steps = (
        int(args.steps)
        if int(args.manifold_reverse_steps) == 0
        else int(args.manifold_reverse_steps)
    )

    if int(args.manifold_projection_cycles) == 0 and recorder is not None:
        zeros = torch.zeros_like(initial_residual)
        recorder.record(
            sample_names,
            batch_index,
            0,
            best_index,
            best_score,
            {
                "residual_before_rms": initial_residual,
                "initial_residual_rms": initial_residual,
                "endpoint_projection_rms": zeros,
                "inverse_latent_delta_rms": zeros,
                "accepted_step_rms": zeros,
                "total_latent_drift_rms": zeros,
                "original_latent_rms": origin_rms.flatten(),
                "step_cap_scale": torch.ones_like(zeros),
                "total_cap_scale": torch.ones_like(zeros),
                "residual_after_rms": initial_residual,
                "active_before": active.float(),
                "active_after": active.float(),
            },
        )

    for cycle_index in range(int(args.manifold_projection_cycles)):
        active_before = active.clone()
        residual_before = low_frequency_residual_rms(
            current_endpoint,
            spectral_target,
            cutoff=args.projection_spectral_cutoff,
            transition=args.projection_spectral_transition,
        )
        projected_endpoint = project_to_class_gaussians(
            current_endpoint,
            masks,
            class_means,
            class_stds,
            strength=args.manifold_endpoint_strength,
            method="spectral",
            projection_weights=projection_weights,
            spectral_target=spectral_target,
            spectral_cutoff=args.projection_spectral_cutoff,
            spectral_filter=args.projection_spectral_filter,
            spectral_transition=args.projection_spectral_transition,
            spectral_order=args.projection_spectral_order,
            spectral_mid_strength=args.projection_spectral_mid_strength,
            spectral_mid_cutoff=args.projection_spectral_mid_cutoff,
            spectral_mid_transition=args.projection_spectral_mid_transition,
            spectral_boundary_width=args.projection_spectral_boundary_width,
            spectral_boundary_map=spectral_boundary_map,
            spectral_preserve_dc=args.projection_preserve_dc,
            spectral_preserve_moments=args.projection_preserve_moments,
            spectral_clamp_endpoint=False,
            spectral_solver=getattr(args, "projection_spectral_solver", "blend"),
            spectral_quadratic_lambda=getattr(args, "projection_spectral_lambda", 1.0),
            spectral_prox_lambda_scale=getattr(
                args, "projection_spectral_prox_lambda_scale", 1.0
            ),
            spectral_prox_steps=getattr(args, "projection_spectral_prox_steps", 20),
            spectral_prox_step_size=getattr(
                args, "projection_spectral_prox_step_size", 1.0
            ),
            spectral_prox_tolerance=getattr(
                args, "projection_spectral_prox_tol", 1e-5
            ),
        )
        active_view = active_before.view(-1, 1, 1, 1)
        projected_endpoint = torch.where(
            active_view,
            projected_endpoint,
            current_endpoint,
        )
        endpoint_projection_rms = rms_per_sample(
            projected_endpoint - current_endpoint
        ).flatten()
        inverse_latent = integrate_unconditional_flow(
            model,
            projected_endpoint,
            1.0,
            0.0,
            reverse_steps,
            sampler=args.sampler,
        )
        inverse_delta = inverse_latent - current_latent
        latent_low_delta = spectral_lowpass(
            inverse_delta,
            cutoff=args.manifold_latent_cutoff,
            transition=args.manifold_latent_transition,
        )
        proposed_step = float(args.manifold_latent_strength) * latent_low_delta
        proposed_step = torch.where(active_view, proposed_step, torch.zeros_like(proposed_step))
        accepted_step, step_cap_scale = cap_delta_rms(
            proposed_step,
            origin_rms,
            args.manifold_max_step_rms_ratio,
        )
        proposed_latent = current_latent + accepted_step
        if args.manifold_restandardize_latent:
            proposed_latent = restore_latent_moments(proposed_latent, origin_latent)
        total_delta, total_cap_scale = cap_delta_rms(
            proposed_latent - origin_latent,
            origin_rms,
            args.manifold_max_total_rms_ratio,
        )
        proposed_latent = origin_latent + total_delta
        proposed_latent = torch.where(active_view, proposed_latent, current_latent)
        next_endpoint = integrate_unconditional_flow(
            model,
            proposed_latent,
            0.0,
            1.0,
            int(args.steps),
            sampler=args.sampler,
        )
        residual_after = low_frequency_residual_rms(
            next_endpoint,
            spectral_target,
            cutoff=args.projection_spectral_cutoff,
            transition=args.projection_spectral_transition,
        )
        if args.manifold_stop_residual_ratio > 0.0:
            reached = residual_after <= (
                float(args.manifold_stop_residual_ratio) * initial_residual.clamp_min(1e-8)
            )
            active = active_before & ~reached
        else:
            active = active_before

        if recorder is not None:
            recorder.record(
                sample_names,
                batch_index,
                cycle_index + 1,
                best_index,
                best_score,
                {
                    "residual_before_rms": residual_before,
                    "initial_residual_rms": initial_residual,
                    "endpoint_projection_rms": endpoint_projection_rms,
                    "inverse_latent_delta_rms": rms_per_sample(inverse_delta).flatten(),
                    "accepted_step_rms": rms_per_sample(
                        proposed_latent - current_latent
                    ).flatten(),
                    "total_latent_drift_rms": rms_per_sample(
                        proposed_latent - origin_latent
                    ).flatten(),
                    "original_latent_rms": origin_rms.flatten(),
                    "step_cap_scale": step_cap_scale,
                    "total_cap_scale": total_cap_scale,
                    "residual_after_rms": residual_after,
                    "active_before": active_before.float(),
                    "active_after": active.float(),
                },
            )
        current_latent = proposed_latent
        current_endpoint = next_endpoint
        if not bool(active.any()):
            break

    return current_endpoint.clamp(-1.0, 1.0)


def build_sampling_time_grid(args, device):
    """Build a uniform or piecewise-uniform ODE time grid."""

    boundaries_text = str(args.time_grid_boundaries).strip()
    interval_steps_text = str(args.time_grid_steps).strip()
    if bool(boundaries_text) != bool(interval_steps_text):
        raise ValueError(
            "--time_grid_boundaries and --time_grid_steps must be provided together."
        )
    if not boundaries_text:
        return torch.linspace(0.0, 1.0, int(args.steps) + 1, device=device)

    try:
        boundaries = [float(value.strip()) for value in boundaries_text.split(",")]
        interval_steps = [
            int(value.strip()) for value in interval_steps_text.split(",")
        ]
    except ValueError as exc:
        raise ValueError(
            "Invalid piecewise time grid. Expected comma-separated numeric values."
        ) from exc

    if len(boundaries) < 2:
        raise ValueError("--time_grid_boundaries must contain at least 0 and 1.")
    if len(interval_steps) != len(boundaries) - 1:
        raise ValueError(
            "--time_grid_steps must contain exactly one count per boundary interval."
        )
    if not math.isclose(boundaries[0], 0.0, abs_tol=1e-8):
        raise ValueError("--time_grid_boundaries must start at 0.")
    if not math.isclose(boundaries[-1], 1.0, abs_tol=1e-8):
        raise ValueError("--time_grid_boundaries must end at 1.")
    if any(right <= left for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError("--time_grid_boundaries must be strictly increasing.")
    if any(count <= 0 for count in interval_steps):
        raise ValueError("Every --time_grid_steps count must be positive.")

    segments = []
    for interval_index, (start, end, count) in enumerate(
        zip(boundaries, boundaries[1:], interval_steps)
    ):
        segment = torch.linspace(start, end, count + 1, device=device)
        if interval_index > 0:
            segment = segment[1:]
        segments.append(segment)
    return torch.cat(segments)


@torch.no_grad()
def sample_constrained_flow(
    model,
    masks,
    class_means,
    class_stds,
    args,
    config,
    device,
    progress=False,
    batch_index=0,
    structure_target=None,
    simulated_target=None,
    noise_generator=None,
    sample_names=None,
    trajectory_recorder=None,
    adaptive_projection_recorder=None,
    texture_reference_collector=None,
    stochastic_corrector_recorder=None,
    stochastic_generator=None,
    texture_stats=None,
    texture_feature_extractor=None,
    texture_guidance_recorder=None,
    blur_time_shift_recorder=None,
    time_travel_quality_scorer=None,
    initial_x0=None,
    trajectory_labels=None,
):
    """Integrate the learned flow from p0 noise at t=0 to p1 data at t=1."""

    configure_quadratic_projection(args)
    shape = (masks.shape[0], config["channels"], config["image_size"], config["image_size"])
    # Training uses x_t = (1 - t) * x0 + t * x1 with x0~N(0,I), x1~pdata.
    # Sampling therefore starts from p0 at t=0 and integrates forward to p1 at t=1.
    if initial_x0 is None:
        x = sample_training_p0(shape, device=device, generator=noise_generator)
    else:
        if tuple(initial_x0.shape) != shape:
            raise ValueError(
                f"initial_x0 shape {tuple(initial_x0.shape)} does not match {shape}."
            )
        x = initial_x0.detach().clone().to(device=device, dtype=torch.float32)
    origin_x0 = x.clone()
    if trajectory_recorder is not None:
        if sample_names is None:
            raise ValueError("Trajectory recording requires sample_names.")

        def record_state(
            state,
            *,
            phase,
            step_index,
            t,
            projection_active=False,
            low_strength=0.0,
            mid_strength=0.0,
            force=False,
        ):
            trajectory_recorder.record(
                state,
                sample_names,
                batch_index=batch_index,
                phase=phase,
                step_index=step_index,
                t=t,
                projection_active=projection_active,
                low_strength=low_strength,
                mid_strength=mid_strength,
                labels=masks if trajectory_labels is None else trajectory_labels,
                force=force,
            )

        record_state(
            x,
            phase="initial_state",
            step_index=0,
            t=0.0,
            force=True,
        )
    else:
        record_state = None
    times = build_sampling_time_grid(args, device=x.device)
    steps = int(times.numel()) - 1
    cumulative_projection_plan = build_cumulative_projection_plan(args, times)
    cumulative_strengths_by_step = {
        int(event["step_index"]): (
            float(event["low_strength"]),
            float(event["mid_strength"]),
        )
        for event in cumulative_projection_plan["events"]
    }
    topology_class_weights = None
    topology_structure_weights = None
    if args.use_topology_guided_weight:
        topology_class_weights = build_topology_guided_weights(
            masks,
            num_classes=int(class_means.numel()),
            boundary_width=args.topology_boundary_width,
            power=args.topology_weight_power,
            min_weight=args.topology_min_weight,
        )
        topology_structure_weights = topology_class_weights.sum(dim=1, keepdim=True)

    spectral_target = None
    spectral_boundary_map = None
    if args.use_projection and args.projection_method == "spectral":
        spectral_target = resolve_spectral_projection_target(
            masks,
            class_means,
            channels=config["channels"],
            target_type=args.projection_spectral_target,
            simulated_target=simulated_target,
        ).to(device=x.device, dtype=x.dtype)
        if projection_mid_band_enabled(args):
            spectral_boundary_map = build_label_boundary_map(
                masks,
                args.projection_spectral_boundary_width,
                dtype=x.dtype,
            ).to(device=x.device)

    projection_weights = build_projection_weights(
        masks,
        num_classes=int(class_means.numel()),
        mode=args.projection_boundary_mode,
        kernel_size=args.projection_boundary_kernel,
        topology_weights=topology_class_weights,
    )
    if args.use_blur_time_shift_projection:
        return sample_blur_time_shift_flow(
            model,
            x,
            masks,
            class_means,
            class_stds,
            args,
            projection_weights=projection_weights,
            spectral_target=spectral_target,
            spectral_boundary_map=spectral_boundary_map,
            sample_names=sample_names,
            batch_index=batch_index,
            recorder=blur_time_shift_recorder,
            quality_scorer=time_travel_quality_scorer,
            simulated_target=simulated_target,
            trajectory_recorder=trajectory_recorder,
            trajectory_labels=trajectory_labels,
            progress=progress,
        )
    texture_interior_mask = None
    stochastic_interior_mask = None
    needs_texture_reference = (
        args.use_paired_texture_anchor or args.use_highpass_stochastic_corrector
    )
    if needs_texture_reference:
        if texture_reference_collector is None:
            raise ValueError(
                "Paired texture correction requires a seed-matched reference trajectory."
            )
    if args.use_paired_texture_anchor:
        texture_interior_mask = build_class_interior_mask(
            masks,
            num_classes=int(class_means.numel()),
            erosion_radius=args.texture_anchor_interior_erosion,
            dtype=x.dtype,
        ).to(device=x.device)
    if args.use_highpass_stochastic_corrector:
        stochastic_interior_mask = build_class_interior_mask(
            masks,
            num_classes=int(class_means.numel()),
            erosion_radius=args.stochastic_corrector_interior_erosion,
            dtype=x.dtype,
        ).to(device=x.device)
    texture_class_masks = None
    if texture_statistics_matching_enabled(args):
        if texture_stats is None:
            raise ValueError("Texture-statistics matching requires loaded texture statistics.")
        texture_class_masks = eroded_class_masks(
            masks,
            int(class_means.numel()),
            args.texture_match_interior_erosion,
            dtype=x.dtype,
        ).to(device=x.device)
    adaptive_controller = None
    adaptive_boundary_map = None
    if args.projection_adaptive_stop and args.use_projection:
        if args.projection_adaptive_boundary_guard:
            adaptive_boundary_map = build_label_boundary_map(
                masks,
                args.projection_adaptive_boundary_width,
                dtype=x.dtype,
            ).to(device=x.device)
        adaptive_controller = AdaptiveProjectionController(
            batch_size=x.shape[0],
            device=x.device,
            threshold=args.projection_adaptive_residual_ratio,
            min_events=args.projection_adaptive_min_events,
            patience=args.projection_adaptive_patience,
            eps=args.spectral_guidance_eps,
            boundary_threshold=(
                args.projection_adaptive_boundary_residual_ratio
                if args.projection_adaptive_boundary_guard
                else None
            ),
        )

    residual_controller = None
    if (getattr(args, "projection_residual_ratio", None) is not None or
            getattr(args, "projection_residual_epsilon", None) is not None):
        response = build_spectral_lowpass_filter(
            *x.shape[-2:], device=x.device, dtype=x.dtype,
            cutoff=args.projection_spectral_cutoff,
            filter_type=args.projection_spectral_filter,
            transition=args.projection_spectral_transition,
            order=args.projection_spectral_order,
        )
        residual_schedule = getattr(args, "projection_residual_schedule", "constant")
        event_times = [float(times[i].item()) for i in range(steps)
                       if projection_is_active(args, float(times[i + 1].item()), i)]
        if residual_schedule == "linear" and len(event_times) < 2:
            raise ValueError("Linear epsilon tightening requires at least two projection events")
        residual_controller = ResidualBudgetController(
            response, args.projection_residual_ratio, schedule=residual_schedule,
            start_t=event_times[0] if event_times else None,
            end_t=event_times[-1] if event_times else None,
            **(dict(epsilon_final=args.projection_residual_epsilon,
                    epsilon_start=args.projection_residual_epsilon_start)
               if getattr(args, "projection_residual_epsilon", None) is not None else {}),
        )
        if hasattr(residual_controller, 'bind_batch'):
            residual_controller.bind_batch(masks, simulated_target, class_means, class_stds)

    iterator = range(steps)
    if progress:
        iterator = tqdm(iterator, desc="Constrained ODE", leave=False)

    sampler = args.sampler.lower()
    for step_index in iterator:
        t_value = float(times[step_index].item())
        t_next_value = float(times[step_index + 1].item())
        dt = t_next_value - t_value
        should_log = should_log_constraint_stats(args, step_index, steps, batch_index)
        should_project = projection_is_active(args, t_next_value, step_index)
        projection_strength = 0.0
        spectral_mid_strength = 0.0
        if should_project:
            if cumulative_projection_plan["enabled"]:
                projection_strength, spectral_mid_strength = cumulative_strengths_by_step[
                    step_index
                ]
            else:
                projection_strength, spectral_mid_strength = scheduled_projection_strengths(
                    args,
                    t_next_value,
                    dt=dt,
                )
            if args.projection_method == "spectral":
                should_project = projection_strength > 0.0 or spectral_mid_strength > 0.0
            else:
                should_project = projection_strength > 0.0

        if should_log:
            velocity, stats = constrained_velocity(
                model,
                x,
                t_value,
                masks,
                class_means,
                args,
                structure_target=structure_target,
                structure_weights=topology_structure_weights,
                return_stats=True,
            )
        else:
            velocity = constrained_velocity(
                model,
                x,
                t_value,
                masks,
                class_means,
                args,
                structure_target=structure_target,
                structure_weights=topology_structure_weights,
            )
            stats = None

        # Unlike x_t, this estimate is in the clean-image domain at every t.
        predicted_x1 = x + (1.0 - float(t_value)) * velocity
        projection_sample_mask = None
        if should_project and adaptive_controller is not None:
            residual_rms = spectral_lowpass_residual_rms(
                predicted_x1,
                spectral_target,
                projection_weights=projection_weights,
                cutoff=args.projection_spectral_cutoff,
                filter_type=args.projection_spectral_filter,
                transition=args.projection_spectral_transition,
                order=args.projection_spectral_order,
            )
            boundary_residual_rms = None
            if adaptive_boundary_map is not None:
                boundary_residual_rms = spectral_lowpass_residual_rms(
                    predicted_x1,
                    spectral_target,
                    projection_weights=adaptive_boundary_map,
                    cutoff=args.projection_adaptive_boundary_cutoff,
                    filter_type=args.projection_spectral_filter,
                    transition=args.projection_spectral_transition,
                    order=args.projection_spectral_order,
                )
            assessment = adaptive_controller.assess(
                residual_rms,
                boundary_residual_rms=boundary_residual_rms,
            )
            projection_sample_mask = assessment["apply_mask"]
            if adaptive_projection_recorder is not None:
                adaptive_projection_recorder.record(
                    sample_names,
                    batch_index=batch_index,
                    step_index=step_index + 1,
                    t=t_next_value,
                    residual_rms=residual_rms,
                    assessment=assessment,
                )
            should_project = bool(projection_sample_mask.any().item())

        if record_state is not None:
            record_state(
                predicted_x1,
                phase="predicted_clean_endpoint",
                step_index=step_index,
                t=t_value,
                projection_active=should_project,
                low_strength=projection_strength,
                mid_strength=spectral_mid_strength,
                force=step_index == 0,
            )

        spectral_guidance_stats = None
        use_velocity_guidance = should_project and args.spectral_update_mode == "velocity_rms"
        if use_velocity_guidance:
            velocity, spectral_guidance_stats = apply_rms_spectral_velocity_guidance(
                x,
                velocity,
                t_value,
                masks,
                class_means,
                class_stds,
                args,
                projection_strength,
                spectral_mid_strength,
                projection_weights=projection_weights,
                spectral_target=spectral_target,
                spectral_boundary_map=spectral_boundary_map,
                projection_sample_mask=projection_sample_mask,
                state_callback=record_state,
                step_index=step_index + 1,
            )

        texture_guidance_stats = None
        texture_strength = scheduled_texture_match_strength(
            args,
            t_value,
            step_index,
        )
        if texture_strength > 0.0:
            velocity, texture_guidance_stats = apply_texture_statistics_velocity_guidance(
                x,
                velocity,
                t_value,
                texture_class_masks,
                texture_stats,
                texture_feature_extractor,
                args,
                texture_strength,
            )
            if texture_guidance_recorder is not None:
                texture_guidance_recorder.record(
                    batch_index,
                    step_index + 1,
                    t_value,
                    texture_strength,
                    texture_guidance_stats,
                )

        if sampler == "euler":
            if should_project and args.spectral_update_mode == "projected_state":
                x = step_from_projected_interpolation_state(
                    model,
                    x,
                    velocity,
                    t_value,
                    dt,
                    masks,
                    class_means,
                    class_stds,
                    args,
                    projection_weights=projection_weights,
                    spectral_target=spectral_target,
                    structure_target=structure_target,
                    structure_weights=topology_structure_weights,
                    origin_x0=origin_x0,
                    projection_strength=projection_strength,
                    spectral_mid_strength=spectral_mid_strength,
                    spectral_boundary_map=spectral_boundary_map,
                    projection_sample_mask=projection_sample_mask,
                    residual_controller=residual_controller,
                    integrator="euler",
                    state_callback=record_state,
                    step_index=step_index + 1,
                )
            else:
                x = x + dt * velocity
        elif sampler == "heun":
            if should_project and args.spectral_update_mode == "projected_state":
                x = step_from_projected_interpolation_state(
                    model,
                    x,
                    velocity,
                    t_value,
                    dt,
                    masks,
                    class_means,
                    class_stds,
                    args,
                    projection_weights=projection_weights,
                    spectral_target=spectral_target,
                    structure_target=structure_target,
                    structure_weights=topology_structure_weights,
                    origin_x0=origin_x0,
                    projection_strength=projection_strength,
                    spectral_mid_strength=spectral_mid_strength,
                    spectral_boundary_map=spectral_boundary_map,
                    projection_sample_mask=projection_sample_mask,
                    residual_controller=residual_controller,
                    integrator="heun",
                    state_callback=record_state,
                    step_index=step_index + 1,
                )
            else:
                x_euler = x + dt * velocity
                velocity_next = constrained_velocity(
                    model,
                    x_euler,
                    t_next_value,
                    masks,
                    class_means,
                    args,
                    structure_target=structure_target,
                    structure_weights=topology_structure_weights,
                )
                if use_velocity_guidance:
                    velocity_next, _ = apply_rms_spectral_velocity_guidance(
                        x_euler,
                        velocity_next,
                        t_next_value,
                        masks,
                        class_means,
                        class_stds,
                        args,
                        projection_strength,
                        spectral_mid_strength,
                        projection_weights=projection_weights,
                        spectral_target=spectral_target,
                        spectral_boundary_map=spectral_boundary_map,
                        projection_sample_mask=projection_sample_mask,
                    )
                if texture_strength > 0.0:
                    next_texture_strength = scheduled_texture_match_strength(
                        args,
                        t_next_value,
                        step_index,
                        check_every=False,
                    )
                    if next_texture_strength > 0.0:
                        velocity_next, _ = apply_texture_statistics_velocity_guidance(
                            x_euler,
                            velocity_next,
                            t_next_value,
                            texture_class_masks,
                            texture_stats,
                            texture_feature_extractor,
                            args,
                            next_texture_strength,
                        )
                x = x + 0.5 * dt * (velocity + velocity_next)
        else:
            raise ValueError("--sampler must be 'euler' or 'heun'.")

        if texture_reference_collector is not None:
            reference_names, reference_state = texture_reference_collector.pop(
                "accepted_state",
                step_index + 1,
            )
            normalized_names = tuple(
                Path(str(name)).with_suffix(".png").name for name in sample_names
            )
            if reference_names != normalized_names:
                raise ValueError(
                    "Texture-anchor trajectory names differ: "
                    f"unconditioned={reference_names}, constrained={normalized_names}"
                )
            anchor_strength = texture_anchor_strength(
                args,
                t_next_value,
                step_index,
            )
            if anchor_strength > 0.0:
                x = apply_paired_texture_anchor(
                    x,
                    reference_state,
                    texture_interior_mask,
                    strength=anchor_strength,
                    cutoff=args.texture_anchor_cutoff,
                    filter_type=args.texture_anchor_filter,
                    transition=args.texture_anchor_transition,
                    order=args.texture_anchor_order,
                )
            corrector_strength = stochastic_corrector_strength(
                args,
                t_next_value,
                step_index,
            )
            if corrector_strength > 0.0:
                stochastic_noise = sample_training_p0(
                    x.shape,
                    device=x.device,
                    generator=stochastic_generator,
                )
                x, corrector_stats = apply_highpass_stochastic_corrector(
                    x,
                    reference_state,
                    stochastic_noise,
                    stochastic_interior_mask,
                    strength=corrector_strength,
                    lower_cutoff=args.stochastic_corrector_cutoff,
                    upper_cutoff=args.stochastic_corrector_upper_cutoff,
                    filter_type=args.stochastic_corrector_filter,
                    spectrum_shape=args.stochastic_corrector_spectrum,
                    transition=args.stochastic_corrector_transition,
                    order=args.stochastic_corrector_order,
                    target_ratio=args.stochastic_corrector_target_ratio,
                    max_rms_ratio=args.stochastic_corrector_max_rms_ratio,
                    gap_tolerance=args.stochastic_corrector_gap_tolerance,
                    eps=args.spectral_guidance_eps,
                )
                if stochastic_corrector_recorder is not None:
                    stochastic_corrector_recorder.record(
                        sample_names,
                        batch_index=batch_index,
                        step_index=step_index + 1,
                        t=t_next_value,
                        strength=corrector_strength,
                        stats=corrector_stats,
                    )

        if should_log:
            print_constraint_stats(stats, batch_index, step_index, steps, t_value)
            if spectral_guidance_stats is not None:
                print_spectral_guidance_stats(
                    spectral_guidance_stats,
                    batch_index,
                    step_index,
                    steps,
                    t_value,
                )

        if record_state is not None:
            record_state(
                x,
                phase="accepted_state",
                step_index=step_index + 1,
                t=t_next_value,
                projection_active=should_project,
                low_strength=projection_strength,
                mid_strength=spectral_mid_strength,
                force=step_index == steps - 1,
            )

    if record_state is not None:
        # At t=1, x itself is the clean endpoint estimate.
        record_state(
            x,
            phase="predicted_clean_endpoint",
            step_index=steps,
            t=1.0,
            force=True,
        )

    if args.final_projection and args.use_projection:
        for final_projection_index in range(int(args.final_projection_repeats)):
            x = project_to_class_gaussians(
                x,
                masks,
                class_means,
                class_stds,
                strength=args.projection_strength,
                method=args.projection_method,
                projection_weights=projection_weights,
                kl_steps=args.projection_kl_steps,
                kl_lr=args.projection_kl_lr,
                kl_eps=args.projection_kl_eps,
                kl_num_bins=args.projection_kl_num_bins,
                kl_kernel=args.projection_kl_kernel,
                kl_sigma=args.projection_kl_sigma,
                spectral_target=spectral_target,
                spectral_cutoff=args.projection_spectral_cutoff,
                spectral_filter=args.projection_spectral_filter,
                spectral_transition=args.projection_spectral_transition,
                spectral_order=args.projection_spectral_order,
                spectral_mid_strength=args.projection_spectral_mid_strength,
                spectral_mid_cutoff=args.projection_spectral_mid_cutoff,
                spectral_mid_transition=args.projection_spectral_mid_transition,
                spectral_boundary_width=args.projection_spectral_boundary_width,
                spectral_boundary_map=spectral_boundary_map,
                spectral_preserve_dc=args.projection_preserve_dc,
                spectral_preserve_moments=args.projection_preserve_moments,
                spectral_clamp_endpoint=args.projection_clamp_endpoint,
                spectral_solver=getattr(args, "projection_spectral_solver", "blend"),
                spectral_quadratic_lambda=getattr(args, "projection_spectral_lambda", 1.0),
                spectral_prox_lambda_scale=getattr(
                    args, "projection_spectral_prox_lambda_scale", 1.0
                ),
                spectral_prox_steps=getattr(
                    args, "projection_spectral_prox_steps", 20
                ),
                spectral_prox_step_size=getattr(
                    args, "projection_spectral_prox_step_size", 1.0
                ),
                spectral_prox_tolerance=getattr(
                    args, "projection_spectral_prox_tol", 1e-5
                ),
            )
            if record_state is not None:
                record_state(
                    x,
                    phase="final_projection",
                    step_index=steps + final_projection_index + 1,
                    t=1.0,
                    projection_active=True,
                    low_strength=args.projection_strength,
                    mid_strength=args.projection_spectral_mid_strength,
                    force=True,
                )

    # An optional controller hook acts on the completed endpoint, with no ODE
    # integration afterward. Existing controllers and trajectories are unchanged.
    if residual_controller is not None and hasattr(residual_controller, "finalize"):
        x = residual_controller.finalize(x, spectral_target, sample_names, batch_index)
    if residual_controller is not None and getattr(args, "projection_residual_log", None):
        residual_controller.save(args.projection_residual_log, sample_names, batch_index)
    result = x.clamp(-1.0, 1.0)
    if residual_controller is not None and hasattr(residual_controller, "on_sample_complete"):
        residual_controller.on_sample_complete(result)
    return result


def should_log_constraint_stats(args, step_index, steps, batch_index):
    if args.constraint_log_every <= 0:
        return False
    if args.constraint_log_first_batch_only and batch_index > 0:
        return False
    every = int(args.constraint_log_every)
    return step_index == 0 or (step_index + 1) % every == 0 or step_index == steps - 1


def print_spectral_guidance_stats(stats, batch_index, step_index, steps, t_value):
    print(
        f"[spectral-guidance] batch={batch_index} "
        f"step={step_index + 1}/{steps} t={t_value:.4f} "
        f"low={stats['low_strength']:.4e} "
        f"mid={stats['mid_strength']:.4e} "
        f"endpoint_delta_rms={stats['endpoint_delta_rms']:.6e} "
        f"raw_u_rms={stats['raw_guidance_rms']:.6e} "
        f"u_rms={stats['guidance_rms']:.6e} "
        f"v_rms={stats['velocity_rms']:.6e} "
        f"u_over_v={stats['perturb_ratio']:.4f} "
        f"cap_scale={stats['mean_cap_scale']:.4f}",
        flush=True,
    )


def print_constraint_stats(stats, batch_index, step_index, steps, t_value):
    prefix = (
        f"[constraint] batch={batch_index} "
        f"step={step_index + 1}/{steps} t={t_value:.4f}"
    )
    if stats is None:
        print(f"{prefix} inactive/no_structure_constraint", flush=True)
        return
    if not stats.get("active", False):
        print(f"{prefix} inactive eta={stats.get('strength', 0.0):.4e}", flush=True)
        return

    alpha_text = ""
    if "structure_alpha_mean" in stats:
        alpha_text = (
            f" alpha_mean={stats['structure_alpha_mean']:.4f}"
            f" alpha_min={stats['structure_alpha_min']:.4f}"
            f" alpha_max={stats['structure_alpha_max']:.4f}"
        )
    topology_text = ""
    if "topology_weight_mean" in stats:
        topology_text = (
            f" topo_mean={stats['topology_weight_mean']:.4f}"
            f" topo_min={stats['topology_weight_min']:.4f}"
            f" topo_max={stats['topology_weight_max']:.4f}"
        )
    print(
        f"{prefix} "
        f"phi={stats.get('loss_type', 'mse')} "
        f"target={stats.get('target_type', 'label')} "
        f"loss={stats['loss']:.6e} "
        f"eta={stats['strength']:.4e} "
        f"v_rms={stats['model_velocity_rms']:.6e} "
        f"u_rms={stats['constraint_velocity_rms']:.6e} "
        f"u_over_v={stats['perturb_ratio']:.4f} "
        f"raw_grad_rms={stats['raw_grad_rms']:.6e}"
        f"{alpha_text}"
        f"{topology_text}",
        flush=True,
    )


def save_label(mask, path, num_classes):
    denom = max(int(num_classes) - 1, 1)
    save_image(mask.float().unsqueeze(0) / float(denom), path)


def default_sim_dir(label_dir):
    return Path(label_dir).parent / "trainA"


def find_paired_simulated_image(source_name, sim_dir):
    rel_path = Path(source_name)
    candidate = sim_dir / rel_path
    if candidate.is_file():
        return candidate

    parent = sim_dir / rel_path.parent
    for extension in sorted(IMAGE_EXTENSIONS):
        candidate = parent / f"{rel_path.stem}{extension}"
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(f"No paired simulated image found for label {source_name} in {sim_dir}")


def validate_paired_simulated_images(label_files, label_root, sim_dir):
    missing = []
    for label_path in label_files:
        rel_path = str(label_path.relative_to(label_root))
        try:
            find_paired_simulated_image(rel_path, sim_dir)
        except FileNotFoundError:
            missing.append(rel_path)
            if len(missing) >= 10:
                break

    if missing:
        shown = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing paired simulated images in {sim_dir} for selected labels: {shown}"
        )


def load_simulated_image_tensor(sim_path, image_size, channels):
    resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
    with Image.open(sim_path) as image:
        image = image.convert("L")
        target_size = (int(image_size), int(image_size))
        if image.size != target_size:
            image = image.resize(target_size, resample)
        if hasattr(image, "get_flattened_data"):
            flat_pixels = image.get_flattened_data()
        else:
            flat_pixels = image.getdata()
        tensor = torch.tensor(list(flat_pixels), dtype=torch.float32)

    tensor = tensor.view(1, int(image_size), int(image_size)) / 255.0
    if int(channels) > 1:
        tensor = tensor.repeat(int(channels), 1, 1)
    return tensor * 2.0 - 1.0


def load_simulated_target_batch(source_names, sim_dir, image_size, channels, device):
    tensors = []
    for source_name in source_names:
        sim_path = find_paired_simulated_image(source_name, sim_dir)
        tensors.append(load_simulated_image_tensor(sim_path, image_size, channels))
    return torch.stack(tensors, dim=0).to(device=device, non_blocking=True)


def load_trajectory_label_batch(
    sample_names,
    label_dir,
    image_size,
    num_classes,
    device,
):
    """Load recorder-only semantic masks paired by generated sample name."""

    label_dir = Path(label_dir)
    target_size = (int(image_size), int(image_size))
    resample = getattr(getattr(Image, "Resampling", Image), "NEAREST")
    tensors = []
    for sample_name in sample_names:
        label_path = label_dir / Path(str(sample_name)).with_suffix(".png").name
        if not label_path.is_file():
            raise FileNotFoundError(
                f"Missing trajectory-evaluation mask for {sample_name}: {label_path}"
            )
        with Image.open(label_path) as image:
            image = image.convert("L")
            if image.size != target_size:
                image = image.resize(target_size, resample=resample)
            labels = np.asarray(image, dtype=np.int64).copy()
        if labels.ndim != 2:
            raise ValueError(
                f"Trajectory-evaluation mask must be two-dimensional: {label_path}"
            )
        if labels.size:
            minimum = int(labels.min())
            maximum = int(labels.max())
            if minimum < 0 or maximum >= int(num_classes):
                raise ValueError(
                    f"Trajectory-evaluation mask {label_path} contains IDs "
                    f"[{minimum}, {maximum}], expected [0, {int(num_classes) - 1}]."
                )
        tensors.append(torch.from_numpy(labels))
    return torch.stack(tensors, dim=0).to(device=device, non_blocking=True)


def save_simulated_image(sim_path, output_path, image_size):
    resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
    with Image.open(sim_path) as image:
        image = image.convert("L")
        target_size = (int(image_size), int(image_size))
        if image.size != target_size:
            image = image.resize(target_size, resample)
        image.save(output_path)


def main(args=None):
    if args is None:
        args = build_argparser().parse_args()
    configure_quadratic_projection(args)
    class_means, class_stds, class_values, class_names = resolve_class_configuration(args)
    trajectory_image_steps = parse_optional_int_list(args.trajectory_image_steps)
    trajectory_class_ids = tuple(
        parse_optional_int_list(args.trajectory_class_ids) or ()
    )
    trajectory_image_phases = tuple(
        phase.strip()
        for phase in str(args.trajectory_image_phases).split(",")
        if phase.strip()
    )
    if args.steps <= 0:
        raise ValueError("--steps must be positive.")
    validated_time_grid = build_sampling_time_grid(args, device="cpu")
    args.effective_steps = int(validated_time_grid.numel()) - 1
    if args.time_grid_steps and (
        args.use_blur_time_shift_projection or args.use_flow_manifold_projection
    ):
        raise ValueError(
            "Piecewise time grids are currently supported by the standard constrained "
            "ODE sampler, not Time-Travel or flow-manifold projection modes."
        )
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive.")
    if args.projection_strength < 0.0:
        raise ValueError("--projection_strength must be non-negative.")
    if not 0.0 <= args.projection_schedule_floor_ratio <= 1.0:
        raise ValueError("--projection_schedule_floor_ratio must be in [0,1].")
    if args.projection_schedule_beta_concentration <= 0.0:
        raise ValueError("--projection_schedule_beta_concentration must be positive.")
    if not 0.0 <= args.projection_spectral_mid_cumulative_weight < 1.0:
        raise ValueError(
            "--projection_spectral_mid_cumulative_weight must be in [0,1)."
        )
    if cumulative_projection_enabled(args):
        if not 0.0 <= args.projection_cumulative_weight <= 1.0:
            raise ValueError("--projection_cumulative_weight must be in [0,1].")
        if not args.use_projection or args.projection_method != "spectral":
            raise ValueError(
                "--projection_cumulative_weight requires --use_projection and "
                "--projection_method spectral."
            )
        if args.spectral_update_mode != "projected_state":
            raise ValueError(
                "Cumulative blend normalization requires "
                "--spectral_update_mode projected_state."
            )
        if args.projection_step_invariant_strength:
            raise ValueError(
                "--projection_step_invariant_strength is redundant with "
                "--projection_cumulative_weight; use only the cumulative option."
            )
        if (
            args.use_blur_time_shift_projection
            or args.use_flow_manifold_projection
            or args.projection_adaptive_stop
            or args.final_projection
        ):
            raise ValueError(
                "Cumulative projection is currently supported by the standard constrained "
                "ODE sampler without Time-Travel, flow-manifold, adaptive-stop, or final "
                "projection passes."
            )
    elif args.projection_spectral_mid_cumulative_weight > 0.0:
        raise ValueError(
            "--projection_spectral_mid_cumulative_weight requires a non-negative "
            "--projection_cumulative_weight."
        )
    if args.projection_power <= 0.0:
        raise ValueError("--projection_power must be positive.")
    if args.projection_kl_steps < 0:
        raise ValueError("--projection_kl_steps must be non-negative.")
    if args.projection_kl_lr < 0.0:
        raise ValueError("--projection_kl_lr must be non-negative.")
    if not 0.0 < args.projection_kl_eps < 0.5:
        raise ValueError("--projection_kl_eps must be in (0, 0.5).")
    if args.projection_kl_num_bins <= 0:
        raise ValueError("--projection_kl_num_bins must be positive.")
    if args.projection_kl_sigma <= 0.0:
        raise ValueError("--projection_kl_sigma must be positive.")
    if not 0.0 < args.projection_spectral_cutoff <= 0.5:
        raise ValueError("--projection_spectral_cutoff must be in (0,0.5].")
    if args.projection_spectral_transition < 0.0:
        raise ValueError("--projection_spectral_transition must be non-negative.")
    if args.projection_spectral_order <= 0:
        raise ValueError("--projection_spectral_order must be positive.")
    if args.projection_spectral_mid_strength < 0.0:
        raise ValueError("--projection_spectral_mid_strength must be non-negative.")
    if not 0.0 < args.projection_spectral_mid_cutoff <= 0.5:
        raise ValueError("--projection_spectral_mid_cutoff must be in (0,0.5].")
    if args.projection_spectral_mid_transition < 0.0:
        raise ValueError("--projection_spectral_mid_transition must be non-negative.")
    if args.projection_spectral_boundary_width < 0:
        raise ValueError("--projection_spectral_boundary_width must be non-negative.")
    if args.projection_spectral_prox_lambda_scale <= 0.0:
        raise ValueError("--projection_spectral_prox_lambda_scale must be positive.")
    if args.projection_spectral_prox_steps <= 0:
        raise ValueError("--projection_spectral_prox_steps must be positive.")
    if not 0.0 < args.projection_spectral_prox_step_size < 2.0:
        raise ValueError("--projection_spectral_prox_step_size must be in (0,2).")
    if args.projection_spectral_prox_tol < 0.0:
        raise ValueError("--projection_spectral_prox_tol must be non-negative.")
    if args.projection_strength_reference_steps <= 0:
        raise ValueError("--projection_strength_reference_steps must be positive.")
    if not 0.0 < args.projection_adaptive_residual_ratio <= 1.0:
        raise ValueError("--projection_adaptive_residual_ratio must be in (0,1].")
    if args.projection_adaptive_min_events <= 0:
        raise ValueError("--projection_adaptive_min_events must be positive.")
    if args.projection_adaptive_patience <= 0:
        raise ValueError("--projection_adaptive_patience must be positive.")
    if not 0.0 < args.projection_adaptive_boundary_residual_ratio <= 1.0:
        raise ValueError(
            "--projection_adaptive_boundary_residual_ratio must be in (0,1]."
        )
    if args.projection_adaptive_boundary_width <= 0:
        raise ValueError("--projection_adaptive_boundary_width must be positive.")
    if not 0.0 < args.projection_adaptive_boundary_cutoff <= 0.5:
        raise ValueError("--projection_adaptive_boundary_cutoff must be in (0,0.5].")
    if args.projection_adaptive_stop and (
        not args.use_projection or args.projection_method != "spectral"
    ):
        raise ValueError(
            "--projection_adaptive_stop requires --use_projection and "
            "--projection_method spectral."
        )
    if args.projection_adaptive_boundary_guard and not args.projection_adaptive_stop:
        raise ValueError(
            "--projection_adaptive_boundary_guard requires --projection_adaptive_stop."
        )
    if not 0.0 < args.blur_time_shift_epsilon <= 1.0:
        raise ValueError("--time_travel_epsilon must be in (0,1].")
    if args.blur_time_shift_max_projections <= 0:
        raise ValueError("--blur_time_shift_max_projections must be positive.")
    if args.blur_time_shift_max_rewinds <= 0:
        raise ValueError("--time_travel_max_travels must be positive.")
    if not 0.0 < args.blur_time_shift_max_shift <= 1.0:
        raise ValueError("--time_travel_max_shift must be in (0,1].")
    if not 0.0 <= args.blur_time_shift_min_t <= 1.0:
        raise ValueError("--time_travel_start_t must be in [0,1].")
    if not 0.0 <= args.blur_time_shift_max_t <= 1.0:
        raise ValueError("--time_travel_end_t must be in [0,1].")
    if args.blur_time_shift_min_t > args.blur_time_shift_max_t:
        raise ValueError(
            "--time_travel_start_t must not exceed --time_travel_end_t."
        )
    if args.blur_time_shift_boundary_margin < 0:
        raise ValueError("--blur_time_shift_boundary_margin must be non-negative.")
    if args.blur_time_shift_recovery_steps <= 0:
        raise ValueError("--time_travel_recovery_steps must be positive.")
    if args.blur_time_shift_max_iterations < 0:
        raise ValueError("--blur_time_shift_max_iterations must be non-negative.")
    if args.time_travel_ssim_weight < 0.0:
        raise ValueError("--time_travel_ssim_weight must be non-negative.")
    if (
        args.time_travel_ssim_window_size <= 1
        or args.time_travel_ssim_window_size % 2 == 0
    ):
        raise ValueError(
            "--time_travel_ssim_window_size must be an odd integer greater than one."
        )
    if args.use_blur_time_shift_projection:
        if not args.use_projection or args.projection_method != "spectral":
            raise ValueError(
                "--use_time_travel_projection requires --use_projection and "
                "--projection_method spectral."
            )
        if args.spectral_update_mode != "projected_state":
            raise ValueError(
                "--use_time_travel_projection requires "
                "--spectral_update_mode projected_state."
            )
        if (
            args.projection_strength <= 0.0
            and args.projection_spectral_mid_strength <= 0.0
        ):
            raise ValueError(
                "Time-Travel projection requires a positive low- or medium-band strength."
            )
        if args.time_travel_control_metric in {"fid", "fid_ssim"}:
            if not args.time_travel_fid_calibration:
                raise ValueError(
                    "--time_travel_control_metric fid/fid_ssim requires "
                    "--time_travel_fid_calibration."
                )
            if not Path(args.time_travel_fid_calibration).expanduser().is_file():
                raise FileNotFoundError(
                    "Time-Travel FID calibration does not exist: "
                    f"{args.time_travel_fid_calibration}"
                )
        incompatible = []
        if args.use_flow_manifold_projection:
            incompatible.append("--use_flow_manifold_projection")
        if args.use_structure_constraint:
            incompatible.append("--use_structure_constraint")
        if args.final_projection:
            incompatible.append("--final_projection")
        if args.projection_adaptive_stop:
            incompatible.append("--projection_adaptive_stop")
        if args.use_paired_texture_anchor:
            incompatible.append("--use_paired_texture_anchor")
        if args.use_highpass_stochastic_corrector:
            incompatible.append("--use_highpass_stochastic_corrector")
        if texture_statistics_matching_enabled(args):
            incompatible.append("texture-statistics guidance")
        if args.record_paired_state_rms:
            incompatible.append("--record_paired_state_rms")
        if incompatible:
            raise ValueError(
                "Time-Travel projection currently cannot be combined with: "
                + ", ".join(incompatible)
            )
    if args.manifold_projection_cycles < 0:
        raise ValueError("--manifold_projection_cycles must be non-negative.")
    if args.manifold_candidate_count <= 0:
        raise ValueError("--manifold_candidate_count must be positive.")
    if args.manifold_candidate_steps <= 0:
        raise ValueError("--manifold_candidate_steps must be positive.")
    if not 0.0 <= args.manifold_endpoint_strength <= 1.0:
        raise ValueError("--manifold_endpoint_strength must be in [0,1].")
    if args.manifold_reverse_steps < 0:
        raise ValueError("--manifold_reverse_steps must be non-negative.")
    if not 0.0 <= args.manifold_latent_strength <= 1.0:
        raise ValueError("--manifold_latent_strength must be in [0,1].")
    if not 0.0 < args.manifold_latent_cutoff <= 0.5:
        raise ValueError("--manifold_latent_cutoff must be in (0,0.5].")
    if args.manifold_latent_transition < 0.0:
        raise ValueError("--manifold_latent_transition must be non-negative.")
    if args.manifold_max_step_rms_ratio <= 0.0:
        raise ValueError("--manifold_max_step_rms_ratio must be positive.")
    if args.manifold_max_total_rms_ratio <= 0.0:
        raise ValueError("--manifold_max_total_rms_ratio must be positive.")
    if not 0.0 <= args.manifold_stop_residual_ratio <= 1.0:
        raise ValueError("--manifold_stop_residual_ratio must be in [0,1].")
    if args.use_flow_manifold_projection:
        if not args.use_projection or args.projection_method != "spectral":
            raise ValueError(
                "--use_flow_manifold_projection requires --use_projection and "
                "--projection_method spectral."
            )
        incompatible = []
        if args.use_structure_constraint:
            incompatible.append("--use_structure_constraint")
        if args.final_projection:
            incompatible.append("--final_projection")
        if args.projection_adaptive_stop:
            incompatible.append("--projection_adaptive_stop")
        if args.use_paired_texture_anchor:
            incompatible.append("--use_paired_texture_anchor")
        if args.use_highpass_stochastic_corrector:
            incompatible.append("--use_highpass_stochastic_corrector")
        if texture_statistics_matching_enabled(args):
            incompatible.append("texture-statistics guidance")
        if args.record_blur_trajectory:
            incompatible.append("--record_blur_trajectory")
        if args.record_paired_state_rms:
            incompatible.append("--record_paired_state_rms")
        if incompatible:
            raise ValueError(
                "Flow-manifold projection currently cannot be combined with: "
                + ", ".join(incompatible)
            )
    if args.spectral_guidance_max_rms_ratio <= 0.0:
        raise ValueError("--spectral_guidance_max_rms_ratio must be positive.")
    if args.spectral_guidance_eps <= 0.0:
        raise ValueError("--spectral_guidance_eps must be positive.")
    if not 0.0 <= args.texture_anchor_strength <= 1.0:
        raise ValueError("--texture_anchor_strength must be in [0,1].")
    if args.texture_anchor_every <= 0:
        raise ValueError("--texture_anchor_every must be positive.")
    if args.texture_anchor_power <= 0.0:
        raise ValueError("--texture_anchor_power must be positive.")
    if not 0.0 < args.texture_anchor_cutoff <= 0.5:
        raise ValueError("--texture_anchor_cutoff must be in (0,0.5].")
    if args.texture_anchor_transition < 0.0:
        raise ValueError("--texture_anchor_transition must be non-negative.")
    if args.texture_anchor_order <= 0:
        raise ValueError("--texture_anchor_order must be positive.")
    if args.texture_anchor_interior_erosion < 0:
        raise ValueError("--texture_anchor_interior_erosion must be non-negative.")
    if not 0.0 <= args.stochastic_corrector_strength <= 1.0:
        raise ValueError("--stochastic_corrector_strength must be in [0,1].")
    if args.stochastic_corrector_every <= 0:
        raise ValueError("--stochastic_corrector_every must be positive.")
    if args.stochastic_corrector_power <= 0.0:
        raise ValueError("--stochastic_corrector_power must be positive.")
    if not 0.0 < args.stochastic_corrector_cutoff <= 0.5:
        raise ValueError("--stochastic_corrector_cutoff must be in (0,0.5].")
    if not 0.0 < args.stochastic_corrector_upper_cutoff <= 0.5:
        raise ValueError("--stochastic_corrector_upper_cutoff must be in (0,0.5].")
    if args.stochastic_corrector_upper_cutoff <= args.stochastic_corrector_cutoff:
        raise ValueError(
            "--stochastic_corrector_upper_cutoff must exceed "
            "--stochastic_corrector_cutoff."
        )
    if args.stochastic_corrector_transition < 0.0:
        raise ValueError("--stochastic_corrector_transition must be non-negative.")
    if args.stochastic_corrector_order <= 0:
        raise ValueError("--stochastic_corrector_order must be positive.")
    if args.stochastic_corrector_interior_erosion < 0:
        raise ValueError(
            "--stochastic_corrector_interior_erosion must be non-negative."
        )
    if args.stochastic_corrector_target_ratio <= 0.0:
        raise ValueError("--stochastic_corrector_target_ratio must be positive.")
    if args.stochastic_corrector_max_rms_ratio <= 0.0:
        raise ValueError("--stochastic_corrector_max_rms_ratio must be positive.")
    if not 0.0 <= args.stochastic_corrector_gap_tolerance < 1.0:
        raise ValueError("--stochastic_corrector_gap_tolerance must be in [0,1).")
    texture_matching = texture_statistics_matching_enabled(args)
    if texture_matching and not args.texture_stats_file:
        raise ValueError("Texture-statistics matching requires --texture_stats_file.")
    if args.texture_match_strength < 0.0:
        raise ValueError("--texture_match_strength must be non-negative.")
    if args.texture_match_every <= 0:
        raise ValueError("--texture_match_every must be positive.")
    if args.texture_match_power <= 0.0:
        raise ValueError("--texture_match_power must be positive.")
    if args.texture_match_max_rms_ratio <= 0.0:
        raise ValueError("--texture_match_max_rms_ratio must be positive.")
    if args.texture_match_interior_erosion < 0:
        raise ValueError("--texture_match_interior_erosion must be non-negative.")
    if not 0.0 <= args.texture_match_gradient_cutoff <= 0.5:
        raise ValueError("--texture_match_gradient_cutoff must be in [0,0.5].")
    texture_loss_weights = (
        args.class_highpass_variance_weight,
        args.psd_mean_weight,
        args.psd_covariance_weight,
        args.inception_mean_weight,
        args.inception_covariance_weight,
    )
    if any(weight < 0.0 for weight in texture_loss_weights):
        raise ValueError("Texture-statistics loss weights must be non-negative.")
    if args.inception_guidance_pca_dimensions < 0:
        raise ValueError("--inception_guidance_pca_dimensions must be non-negative.")
    if args.use_inception_feature_matching and args.batch_size < 2:
        raise ValueError("Inception covariance guidance requires --batch_size >= 2.")
    if args.spectral_update_mode == "velocity_rms":
        if not args.use_projection or args.projection_method != "spectral":
            raise ValueError(
                "--spectral_update_mode velocity_rms requires --use_projection "
                "and --projection_method spectral."
            )
    spectral_only_option_used = (
        args.projection_preserve_dc
        or args.projection_preserve_moments
        or args.projection_step_invariant_strength
    )
    if spectral_only_option_used and args.use_projection and args.projection_method != "spectral":
        raise ValueError(
            "DC/moment preservation and step-invariant strength are available only "
            "with --projection_method spectral."
        )
    if (
        args.projection_step_invariant_strength
        and args.spectral_update_mode != "velocity_rms"
    ):
        if args.projection_strength > 1.0 or args.projection_spectral_mid_strength > 1.0:
            raise ValueError(
                "Step-invariant spectral strengths must be in [0,1] at the reference steps."
            )
    if projection_mid_band_enabled(args) and (
        args.projection_spectral_mid_cutoff <= args.projection_spectral_cutoff
    ):
        raise ValueError(
            "--projection_spectral_mid_cutoff must exceed --projection_spectral_cutoff "
            "when medium-frequency projection is enabled."
        )
    if args.projection_boundary_kernel > 1 and args.projection_boundary_kernel % 2 == 0:
        raise ValueError("--projection_boundary_kernel must be odd.")
    if args.final_projection_repeats <= 0:
        raise ValueError("--final_projection_repeats must be positive.")
    if args.topology_boundary_width <= 0:
        raise ValueError("--topology_boundary_width must be positive.")
    if args.topology_weight_power <= 0.0:
        raise ValueError("--topology_weight_power must be positive.")
    if not 0.0 <= args.topology_min_weight <= 1.0:
        raise ValueError("--topology_min_weight must be in [0,1].")
    if args.structure_strength < 0.0:
        raise ValueError("--structure_strength must be non-negative.")
    if not 0.0 < args.structure_kl_eps < 0.5:
        raise ValueError("--structure_kl_eps must be in (0, 0.5).")
    if args.constraint_log_every < 0:
        raise ValueError("--constraint_log_every must be non-negative.")
    if args.trajectory_every <= 0:
        raise ValueError("--trajectory_every must be positive.")
    if args.trajectory_max_images < 0:
        raise ValueError("--trajectory_max_images must be non-negative.")
    if args.trajectory_denoise_sigma <= 0.0 or args.trajectory_reblur_sigma <= 0.0:
        raise ValueError("Trajectory blur sigmas must be positive.")
    if args.trajectory_boundary_margin < 0:
        raise ValueError("--trajectory_boundary_margin must be non-negative.")
    if args.trajectory_class_min_pixels <= 0:
        raise ValueError("--trajectory_class_min_pixels must be positive.")
    invalid_class_ids = sorted(
        class_id
        for class_id in set(trajectory_class_ids)
        if class_id < 0 or class_id >= args.num_classes
    )
    if invalid_class_ids:
        raise ValueError(
            "--trajectory_class_ids must be in [0, --num_classes): "
            + ", ".join(str(value) for value in invalid_class_ids)
        )
    if args.trajectory_image_max_samples < 0:
        raise ValueError("--trajectory_image_max_samples must be non-negative.")
    if args.paired_state_rms_every <= 0:
        raise ValueError("--paired_state_rms_every must be positive.")
    if args.paired_state_rms_max_images < 0:
        raise ValueError("--paired_state_rms_max_images must be non-negative.")
    if args.save_trajectory_images and not args.record_blur_trajectory:
        raise ValueError(
            "--save_trajectory_images requires --record_blur_trajectory."
        )
    if args.trajectory_label_dir and not args.record_blur_trajectory:
        raise ValueError(
            "--trajectory_label_dir requires --record_blur_trajectory."
        )
    if args.save_trajectory_images:
        allowed_snapshot_phases = {
            "initial_state",
            "accepted_state",
            "predicted_clean_endpoint",
            "clean_endpoint_pre_projection",
            "clean_endpoint_post_projection",
            "current_state_pre_projection",
            "current_state_post_projection",
            "repaint_rewind_state",
            "final_projection",
        }
        if not trajectory_image_steps:
            raise ValueError("--trajectory_image_steps must contain at least one step.")
        invalid_steps = [
            step for step in trajectory_image_steps if step < 0 or step > args.steps
        ]
        if invalid_steps:
            raise ValueError(
                "--trajectory_image_steps must be in [0, --steps]; invalid values: "
                + ", ".join(str(step) for step in invalid_steps)
            )
        invalid_phases = sorted(set(trajectory_image_phases) - allowed_snapshot_phases)
        if invalid_phases or not trajectory_image_phases:
            raise ValueError(
                "Invalid --trajectory_image_phases: "
                + ", ".join(invalid_phases or ["<empty>"])
            )
    validate_probability_window(args.project_start_t, args.project_end_t, "project")
    validate_probability_window(args.structure_start_t, args.structure_end_t, "structure")
    validate_probability_window(
        args.texture_anchor_start_t,
        args.texture_anchor_end_t,
        "texture_anchor",
    )
    validate_probability_window(
        args.stochastic_corrector_start_t,
        args.stochastic_corrector_end_t,
        "stochastic_corrector",
    )
    validate_probability_window(
        args.texture_match_start_t,
        args.texture_match_end_t,
        "texture_match",
    )
    if args.projection_schedule in {"bump", "beta", "warmup_cosine"} and (
        args.projection_peak_t >= 0.0
    ):
        if not args.project_start_t <= args.projection_peak_t <= args.project_end_t:
            raise ValueError(
                "--projection_peak_t must be inside [--project_start_t, --project_end_t] "
                "for bump, beta, and warmup_cosine projection schedules."
            )
    if args.projection_schedule == "plateau_cosine" and (
        args.projection_schedule_decay_start_t >= 0.0
        and not (
            args.project_start_t
            <= args.projection_schedule_decay_start_t
            <= args.project_end_t
        )
    ):
        raise ValueError(
            "--projection_schedule_decay_start_t must be inside "
            "[--project_start_t, --project_end_t] for plateau_cosine."
        )
    if args.structure_schedule == "bump" and args.structure_peak_t >= 0.0:
        if not args.structure_start_t <= args.structure_peak_t <= args.structure_end_t:
            raise ValueError(
                "--structure_peak_t must be inside [--structure_start_t, --structure_end_t] "
                "when --structure_schedule bump is used."
            )
    if args.texture_anchor_schedule == "bump" and args.texture_anchor_peak_t >= 0.0:
        if not (
            args.texture_anchor_start_t
            <= args.texture_anchor_peak_t
            <= args.texture_anchor_end_t
        ):
            raise ValueError(
                "--texture_anchor_peak_t must be inside "
                "[--texture_anchor_start_t, --texture_anchor_end_t] for a bump schedule."
            )
    if (
        args.stochastic_corrector_schedule == "bump"
        and args.stochastic_corrector_peak_t >= 0.0
        and not (
            args.stochastic_corrector_start_t
            <= args.stochastic_corrector_peak_t
            <= args.stochastic_corrector_end_t
        )
    ):
        raise ValueError(
            "--stochastic_corrector_peak_t must be inside "
            "[--stochastic_corrector_start_t, --stochastic_corrector_end_t] "
            "for a bump schedule."
        )
    if (
        args.texture_match_schedule == "bump"
        and args.texture_match_peak_t >= 0.0
        and not (
            args.texture_match_start_t
            <= args.texture_match_peak_t
            <= args.texture_match_end_t
        )
    ):
        raise ValueError(
            "--texture_match_peak_t must be inside "
            "[--texture_match_start_t, --texture_match_end_t] for a bump schedule."
        )
    if args.structure_blur_kernel > 1 and args.structure_blur_kernel % 2 == 0:
        raise ValueError("--structure_blur_kernel must be odd.")

    num_classes = args.num_classes

    seed_everything(args.seed)
    device = resolve_device(args.device)
    noise_generator_device = torch.device("cpu") if args.cpu_noise else device
    noise_generator = torch.Generator(device=noise_generator_device).manual_seed(int(args.seed))
    stochastic_generator = None
    if args.use_highpass_stochastic_corrector:
        stochastic_generator = torch.Generator(device=noise_generator_device).manual_seed(
            int(args.seed) + int(args.stochastic_corrector_seed_offset)
        )
    label_seed = args.seed if args.label_seed is None else args.label_seed
    checkpoint = torch_load_checkpoint(args.checkpoint, map_location="cpu")
    checkpoint_args = checkpoint.get("args", {})
    config = get_model_config(args, checkpoint_args)
    del checkpoint

    model = load_model(args, config, device)
    class_means_tensor = torch.tensor(class_means, dtype=torch.float32, device=device)
    class_stds_tensor = torch.tensor(class_stds, dtype=torch.float32, device=device)
    texture_stats = None
    texture_feature_extractor = None
    if texture_matching:
        texture_stats = load_texture_stats(args.texture_stats_file, device=device)
        stats_config = texture_stats["config"]
        if int(stats_config["num_classes"]) != num_classes:
            raise ValueError(
                "Texture statistics class count does not match sampler classes: "
                f"{stats_config['num_classes']} != {num_classes}."
            )
        if int(stats_config["image_size"]) != int(config["image_size"]):
            raise ValueError(
                "Texture statistics image size does not match the flow model: "
                f"{stats_config['image_size']} != {config['image_size']}."
            )
        if args.use_inception_feature_matching:
            texture_feature_extractor = build_texture_feature_extractor(
                texture_stats,
                device,
            )
    time_travel_quality_scorer = None
    if (
        args.use_blur_time_shift_projection
        and args.time_travel_control_metric in {"fid", "fid_ssim"}
    ):
        time_travel_quality_scorer = build_time_travel_quality_scorer(args, device)

    all_label_files = list_label_files(args.label_dir, recursive=args.recursive)
    selected_label_files = choose_label_files(
        all_label_files,
        args.num_samples,
        label_seed,
        args.random_labels,
    )
    if getattr(args, 'mmd_resume_count', 0):
        import json
        previous_selection = json.loads((Path(args.output_dir).parent / 'selected_labels.json').read_text())
        selected_names = [str(path.relative_to(Path(args.label_dir))) for path in selected_label_files]
        if previous_selection['files'] != selected_names:
            raise ValueError('Label cohort/order changed since the original MMD run')
    trajectory_label_dir = None
    if args.trajectory_label_dir:
        trajectory_label_dir = Path(args.trajectory_label_dir).expanduser().resolve()
        if not trajectory_label_dir.is_dir():
            raise FileNotFoundError(
                f"Trajectory-evaluation mask directory does not exist: {trajectory_label_dir}"
            )
        missing_trajectory_masks = [
            trajectory_label_dir / f"sample_{index:06d}.png"
            for index in range(len(selected_label_files))
            if not (trajectory_label_dir / f"sample_{index:06d}.png").is_file()
        ]
        if missing_trajectory_masks:
            examples = ", ".join(
                str(path) for path in missing_trajectory_masks[:5]
            )
            raise FileNotFoundError(
                f"Missing {len(missing_trajectory_masks)} recorder-only trajectory "
                f"masks in {trajectory_label_dir}; examples: {examples}"
            )
    dataset = LabelFolderDataset(
        selected_label_files,
        image_size=config["image_size"],
        num_classes=num_classes,
        class_values=class_values,
        label_root=Path(args.label_dir),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir.parent if output_dir.name == "images" else output_dir
    trajectory_path = (
        Path(args.blur_trajectory_file)
        if args.blur_trajectory_file
        else run_dir / "blur_trajectory.csv"
    )
    trajectory_image_dir = (
        Path(args.trajectory_image_dir)
        if args.trajectory_image_dir
        else run_dir / "trajectory_images"
    )
    paired_state_rms_path = (
        Path(args.paired_state_rms_file)
        if args.paired_state_rms_file
        else run_dir / "preclamp_paired_state_rms.csv"
    )
    adaptive_stop_path = (
        Path(args.projection_adaptive_stop_file)
        if args.projection_adaptive_stop_file
        else run_dir / "adaptive_projection_stops.csv"
    )
    stochastic_corrector_path = (
        Path(args.stochastic_corrector_file)
        if args.stochastic_corrector_file
        else run_dir / "highpass_stochastic_corrector.csv"
    )
    texture_guidance_path = (
        Path(args.texture_guidance_file)
        if args.texture_guidance_file
        else run_dir / "texture_statistics_guidance.csv"
    )
    manifold_projection_path = (
        Path(args.manifold_projection_file)
        if args.manifold_projection_file
        else run_dir / "flow_manifold_projection.csv"
    )
    blur_time_shift_path = (
        Path(args.blur_time_shift_file)
        if args.blur_time_shift_file
        else run_dir / "blur_time_shift_projection.csv"
    )
    blur_time_shift_reference_path = (
        Path(args.blur_time_shift_reference_file)
        if args.blur_time_shift_reference_file
        else run_dir / "blur_time_shift_reference.csv"
    )
    trajectory_recorder = None
    if args.record_blur_trajectory:
        trajectory_recorder = BlurTrajectoryRecorder(
            trajectory_path,
            max_images=args.trajectory_max_images,
            every=args.trajectory_every,
            denoise_sigma=args.trajectory_denoise_sigma,
            reblur_sigma=args.trajectory_reblur_sigma,
            boundary_margin=args.trajectory_boundary_margin,
            snapshot_dir=trajectory_image_dir if args.save_trajectory_images else None,
            snapshot_max_images=args.trajectory_image_max_samples,
            snapshot_steps=trajectory_image_steps,
            snapshot_phases=trajectory_image_phases,
            class_ids=trajectory_class_ids,
            class_min_pixels=args.trajectory_class_min_pixels,
        )
    paired_state_rms_recorder = None
    if args.record_paired_state_rms:
        paired_state_rms_recorder = PairedStateRMSRecorder(
            paired_state_rms_path,
            max_images=args.paired_state_rms_max_images,
            every=args.paired_state_rms_every,
        )
    adaptive_projection_recorder = None
    if args.projection_adaptive_stop:
        adaptive_projection_recorder = AdaptiveProjectionRecorder(adaptive_stop_path)
    stochastic_corrector_recorder = None
    if args.use_highpass_stochastic_corrector:
        stochastic_corrector_recorder = StochasticCorrectorRecorder(
            stochastic_corrector_path
        )
    texture_guidance_recorder = None
    if texture_matching:
        texture_guidance_recorder = TextureGuidanceRecorder(texture_guidance_path)
    manifold_projection_recorder = None
    if args.use_flow_manifold_projection:
        manifold_projection_recorder = FlowManifoldProjectionRecorder(
            manifold_projection_path
        )
    blur_time_shift_recorder = None
    if args.use_blur_time_shift_projection:
        blur_time_shift_recorder = BlurTimeShiftRecorder(
            blur_time_shift_path,
            blur_time_shift_reference_path,
        )
    if args.save_labels:
        label_output_dir = Path(args.label_output_dir) if args.label_output_dir else run_dir / "labels"
        label_output_dir.mkdir(parents=True, exist_ok=True)
    else:
        label_output_dir = None

    needs_structure_simulated = (
        args.use_structure_constraint and args.structure_target == "simulated"
    )
    needs_boundary_simulated = getattr(args, 'boundary_mode', 'none') == 'hard'
    needs_spectral_simulated = (
        args.use_projection
        and args.projection_method == "spectral"
        and args.projection_spectral_target == "simulated"
    )
    needs_manifold_candidate_simulated = (
        args.use_flow_manifold_projection
        and args.manifold_candidate_target == "simulated"
    )
    needs_time_travel_quality_simulated = (
        args.use_blur_time_shift_projection
        and args.time_travel_control_metric in {"fid", "fid_ssim"}
    )
    needs_simulated = (
        args.save_simulated
        or needs_boundary_simulated
        or needs_structure_simulated
        or needs_spectral_simulated
        or needs_manifold_candidate_simulated
        or needs_time_travel_quality_simulated
    )
    if needs_simulated:
        sim_dir = Path(args.sim_dir) if args.sim_dir else default_sim_dir(args.label_dir)
        if not sim_dir.is_dir():
            raise FileNotFoundError(f"Simulated image directory does not exist: {sim_dir}")
        validate_paired_simulated_images(selected_label_files, Path(args.label_dir), sim_dir)
    else:
        sim_dir = None

    if args.save_simulated:
        sim_output_dir = Path(args.sim_output_dir) if args.sim_output_dir else run_dir / "simulated"
        sim_output_dir.mkdir(parents=True, exist_ok=True)
    else:
        sim_output_dir = None

    if cumulative_projection_enabled(args):
        projection_plan = build_cumulative_projection_plan(args, validated_time_grid)
        args.projection_cumulative_event_count = projection_plan["event_count"]
        save_json(projection_plan, run_dir / "projection_schedule_plan.json")
        print(
            "Cumulative spectral projection: "
            f"schedule={projection_plan['schedule']}, "
            f"events={projection_plan['event_count']}, "
            f"low={projection_plan['realized_low_cumulative_weight']:.8f}, "
            f"mid={projection_plan['realized_mid_cumulative_weight']:.8f}"
        )

    save_json(vars(args), run_dir / "sample_constrained_spectral_guidance_args.json")
    save_json(
        {
            "sampler_variant": "constrained_spectral_guidance",
            "flow_direction": "p0_to_p1",
            "p0_distribution": "standard_normal_N_0_I",
            "initial_t": 0.0,
            "terminal_t": 1.0,
            "label_dir": str(Path(args.label_dir)),
            "sim_dir": None if sim_dir is None else str(sim_dir),
            "simulated_output_dir": None if sim_output_dir is None else str(sim_output_dir),
            "structure_target": str(args.structure_target),
            "projection_spectral_target": str(args.projection_spectral_target),
            "label_schema": "five_class" if args.five_class_labels else "custom_or_legacy",
            "num_classes": num_classes,
            "class_names": class_names,
            "class_values": class_values,
            "class_means": class_means,
            "class_stds": class_stds,
            "trajectory_label_dir": (
                None if trajectory_label_dir is None else str(trajectory_label_dir)
            ),
            "trajectory_label_role": (
                "conditioning_labels"
                if trajectory_label_dir is None
                else "recorder_only_external_masks"
            ),
            "total_available_labels": len(all_label_files),
            "selected_count": len(selected_label_files),
            "random_labels": bool(args.random_labels),
            "seed": args.seed,
            "generation_seed": args.seed,
            "p0_noise_generator_device": str(noise_generator_device),
            "label_seed": label_seed,
            "files": [str(path.relative_to(Path(args.label_dir))) for path in selected_label_files],
        },
        run_dir / "selected_labels.json",
    )

    saved = 0
    grid_bank = []
    grid_bank_limit = 0
    if args.save_grid:
        grid_bank_limit = max(grid_bank_limit, args.grid_samples)
    if args.save_summary_grid:
        grid_bank_limit = max(grid_bank_limit, args.summary_grid_samples)

    pbar = tqdm(total=len(dataset), desc="Constrained flow sampling")
    for batch_index, (masks, names) in enumerate(loader):
        if getattr(args, 'mmd_resume_count', 0):
            from sampling.resume import skip_completed_batch
            if skip_completed_batch(args, saved, len(names), config, device,
                                    noise_generator, sample_training_p0):
                saved += len(names)
                pbar.update(len(names))
                continue
        masks = masks.to(device, non_blocking=True)
        trajectory_names = [
            f"sample_{saved + item_index:06d}.png"
            for item_index in range(len(names))
        ]
        trajectory_labels = None
        if trajectory_label_dir is not None:
            trajectory_labels = load_trajectory_label_batch(
                trajectory_names,
                trajectory_label_dir,
                config["image_size"],
                num_classes,
                device,
            )
        if (
            needs_structure_simulated
            or needs_boundary_simulated
            or needs_spectral_simulated
            or needs_manifold_candidate_simulated
            or needs_time_travel_quality_simulated
        ):
            simulated_target = load_simulated_target_batch(
                names,
                sim_dir,
                config["image_size"],
                config["channels"],
                device,
            )
            if needs_boundary_simulated:
                from sf_flow.core.boundary_projection import load_exact_source
                if config['channels'] != 1:
                    raise ValueError('Hard boundary requires grayscale flow outputs')
                simulated_target = torch.stack([
                    load_exact_source(find_paired_simulated_image(name, sim_dir), config['image_size'])
                    for name in names
                ]).to(device)
        else:
            simulated_target = None
        structure_target = simulated_target if needs_structure_simulated else None
        pair_this_batch = paired_state_rms_recorder is not None and (
            args.paired_state_rms_max_images == 0
            or saved < args.paired_state_rms_max_images
        )
        needs_reference_batch = (
            pair_this_batch
            or args.use_paired_texture_anchor
            or args.use_highpass_stochastic_corrector
        )
        if args.use_flow_manifold_projection:
            samples = sample_flow_manifold_projection(
                model,
                masks,
                class_means_tensor,
                class_stds_tensor,
                args,
                config,
                device,
                simulated_target=simulated_target,
                noise_generator=noise_generator,
                sample_names=trajectory_names,
                batch_index=batch_index,
                recorder=manifold_projection_recorder,
            )
        elif needs_reference_batch:
            shape = (
                masks.shape[0],
                config["channels"],
                config["image_size"],
                config["image_size"],
            )
            shared_x0 = sample_training_p0(
                shape,
                device=device,
                generator=noise_generator,
            )
            unconditioned_args = copy.copy(args)
            unconditioned_args.use_projection = False
            unconditioned_args.use_structure_constraint = False
            unconditioned_args.use_topology_guided_weight = False
            unconditioned_args.final_projection = False
            unconditioned_args.use_paired_texture_anchor = False
            unconditioned_args.use_highpass_stochastic_corrector = False
            unconditioned_args.use_class_highpass_variance = False
            unconditioned_args.use_psd_mean_matching = False
            unconditioned_args.use_psd_covariance_matching = False
            unconditioned_args.use_inception_feature_matching = False
            unconditioned_args.constraint_log_every = 0
            reference_recorders = []
            paired_reference_collector = None
            if pair_this_batch:
                paired_reference_collector = ReferenceStateCollector(
                    every=args.paired_state_rms_every
                )
                reference_recorders.append(paired_reference_collector)
            texture_reference_collector = None
            if args.use_paired_texture_anchor or args.use_highpass_stochastic_corrector:
                texture_reference_collector = ReferenceStateCollector(
                    every=1,
                    phases=("accepted_state",),
                )
                reference_recorders.append(texture_reference_collector)
            reference_recorder = CompositeTrajectoryRecorder(reference_recorders)
            sample_constrained_flow(
                model,
                masks,
                class_means_tensor,
                class_stds_tensor,
                unconditioned_args,
                config,
                device,
                progress=False,
                batch_index=batch_index,
                noise_generator=None,
                sample_names=trajectory_names,
                trajectory_recorder=reference_recorder,
                initial_x0=shared_x0,
                trajectory_labels=trajectory_labels,
            )
            constrained_recorders = []
            if pair_this_batch:
                paired_state_rms_recorder.set_reference(paired_reference_collector)
                constrained_recorders.append(paired_state_rms_recorder)
            if trajectory_recorder is not None:
                constrained_recorders.append(trajectory_recorder)
            constrained_recorder = CompositeTrajectoryRecorder(constrained_recorders)
            samples = sample_constrained_flow(
                model,
                masks,
                class_means_tensor,
                class_stds_tensor,
                args,
                config,
                device,
                progress=False,
                batch_index=batch_index,
                structure_target=structure_target,
                simulated_target=simulated_target,
                noise_generator=None,
                sample_names=trajectory_names,
                trajectory_recorder=constrained_recorder,
                adaptive_projection_recorder=adaptive_projection_recorder,
                texture_reference_collector=texture_reference_collector,
                stochastic_corrector_recorder=stochastic_corrector_recorder,
                stochastic_generator=stochastic_generator,
                texture_stats=texture_stats,
                texture_feature_extractor=texture_feature_extractor,
                texture_guidance_recorder=texture_guidance_recorder,
                blur_time_shift_recorder=blur_time_shift_recorder,
                time_travel_quality_scorer=time_travel_quality_scorer,
                initial_x0=shared_x0,
                trajectory_labels=trajectory_labels,
            )
            if pair_this_batch:
                paired_state_rms_recorder.finish_batch()
            if texture_reference_collector is not None:
                texture_reference_collector.assert_consumed()
        else:
            samples = sample_constrained_flow(
                model,
                masks,
                class_means_tensor,
                class_stds_tensor,
                args,
                config,
                device,
                progress=False,
                batch_index=batch_index,
                structure_target=structure_target,
                simulated_target=simulated_target,
                noise_generator=noise_generator,
                sample_names=trajectory_names,
                trajectory_recorder=trajectory_recorder,
                adaptive_projection_recorder=adaptive_projection_recorder,
                stochastic_corrector_recorder=stochastic_corrector_recorder,
                stochastic_generator=stochastic_generator,
                texture_stats=texture_stats,
                texture_feature_extractor=texture_feature_extractor,
                texture_guidance_recorder=texture_guidance_recorder,
                blur_time_shift_recorder=blur_time_shift_recorder,
                time_travel_quality_scorer=time_travel_quality_scorer,
                trajectory_labels=trajectory_labels,
            )
        samples_01 = (samples + 1.0) * 0.5
        masks_cpu = masks.detach().cpu()

        for item, mask, source_name in zip(samples_01, masks_cpu, names):
            out_name = f"sample_{saved:06d}.png"
            if getattr(args, 'boundary_mode', 'none') == 'hard':
                from sf_flow.core.boundary_projection import save_boundary_png
                save_boundary_png(item, output_dir / out_name, args.boundary_output_bits)
            else:
                save_image(item, output_dir / out_name)
            if label_output_dir is not None:
                save_label(mask, label_output_dir / out_name, num_classes)
            if sim_output_dir is not None:
                sim_path = find_paired_simulated_image(source_name, sim_dir)
                save_simulated_image(sim_path, sim_output_dir / out_name, config["image_size"])
            if grid_bank_limit > 0 and len(grid_bank) < grid_bank_limit:
                grid_bank.append(item.detach().cpu())
            saved += 1
            pbar.update(1)
            pbar.set_postfix(label=Path(source_name).name)

    pbar.close()
    if trajectory_recorder is not None:
        trajectory_recorder.close()
        save_json(
            {
                "complete": True,
                "trajectory_file": str(trajectory_path.resolve()),
                "rows_written": trajectory_recorder.rows_written,
                "max_images": args.trajectory_max_images,
                "every": args.trajectory_every,
                "includes_projection_pre_post": True,
                "snapshot_dir": (
                    str(trajectory_image_dir.resolve())
                    if args.save_trajectory_images
                    else None
                ),
                "snapshot_manifest": (
                    str((trajectory_image_dir / "snapshot_manifest.csv").resolve())
                    if args.save_trajectory_images
                    else None
                ),
                "snapshots_written": trajectory_recorder.snapshots_written,
                "snapshot_max_images": args.trajectory_image_max_samples,
                "snapshot_steps": trajectory_image_steps,
                "snapshot_phases": list(trajectory_image_phases),
            },
            run_dir / "blur_trajectory_summary.json",
        )
    if paired_state_rms_recorder is not None:
        paired_state_rms_recorder.close()
        paired_report = summarize_paired_state_rms(
            paired_state_rms_path,
            run_dir / "paired_state_rms",
        )
        print(
            "Saved paired pre-clamp state RMS diagnostics to "
            f"{paired_report['figure']}"
        )
    if adaptive_projection_recorder is not None:
        adaptive_projection_recorder.close()
        save_json(
            {
                "complete": True,
                "adaptive_stop_file": str(adaptive_stop_path.resolve()),
                "rows_written": adaptive_projection_recorder.rows_written,
                "residual_ratio_threshold": args.projection_adaptive_residual_ratio,
                "minimum_events": args.projection_adaptive_min_events,
                "patience": args.projection_adaptive_patience,
            },
            run_dir / "adaptive_projection_summary.json",
        )
    if stochastic_corrector_recorder is not None:
        stochastic_corrector_recorder.close()
        save_json(
            {
                "complete": True,
                "diagnostics_file": str(stochastic_corrector_path.resolve()),
                "rows_written": stochastic_corrector_recorder.rows_written,
                "lower_cutoff": args.stochastic_corrector_cutoff,
                "upper_cutoff": args.stochastic_corrector_upper_cutoff,
                "target_ratio": args.stochastic_corrector_target_ratio,
                "gap_tolerance": args.stochastic_corrector_gap_tolerance,
            },
            run_dir / "highpass_stochastic_corrector_summary.json",
        )
    if texture_guidance_recorder is not None:
        texture_guidance_recorder.close()
        save_json(
            {
                "complete": True,
                "diagnostics_file": str(texture_guidance_path.resolve()),
                "rows_written": texture_guidance_recorder.rows_written,
                "texture_stats_file": str(Path(args.texture_stats_file).resolve()),
                "class_highpass_variance": bool(args.use_class_highpass_variance),
                "psd_mean_matching": bool(args.use_psd_mean_matching),
                "psd_covariance_matching": bool(args.use_psd_covariance_matching),
                "inception_feature_matching": bool(args.use_inception_feature_matching),
                "inception_guidance_domain": str(args.inception_guidance_domain),
            },
            run_dir / "texture_statistics_guidance_summary.json",
        )
    if manifold_projection_recorder is not None:
        manifold_projection_recorder.close()
        save_json(
            {
                "complete": True,
                "diagnostics_file": str(manifold_projection_path.resolve()),
                "rows_written": manifold_projection_recorder.rows_written,
                "candidate_count": args.manifold_candidate_count,
                "candidate_steps": args.manifold_candidate_steps,
                "candidate_target": args.manifold_candidate_target,
                "cycles": args.manifold_projection_cycles,
                "endpoint_strength": args.manifold_endpoint_strength,
                "latent_strength": args.manifold_latent_strength,
                "latent_cutoff": args.manifold_latent_cutoff,
                "latent_transition": args.manifold_latent_transition,
                "max_step_rms_ratio": args.manifold_max_step_rms_ratio,
                "max_total_rms_ratio": args.manifold_max_total_rms_ratio,
                "restandardize_latent": bool(args.manifold_restandardize_latent),
                "saved_endpoint_source": "final_unconditional_forward_ode",
            },
            run_dir / "flow_manifold_projection_summary.json",
        )
    if blur_time_shift_recorder is not None:
        blur_time_shift_recorder.close()
        effective_max_time_travels = min(
            args.blur_time_shift_max_projections,
            args.blur_time_shift_max_rewinds,
        )
        time_travel_summary = {
            "complete": True,
            "algorithm": "project_match_bounded_time_travel",
            "event_file": str(blur_time_shift_path.resolve()),
            "reference_file": str(blur_time_shift_reference_path.resolve()),
            "event_rows_written": blur_time_shift_recorder.event_rows_written,
            "reference_rows_written": (
                blur_time_shift_recorder.reference_rows_written
            ),
            "epsilon": args.blur_time_shift_epsilon,
            "acceptance_rule": "effective_projection and (t - t_match) <= epsilon",
            "decision_score_source": "direct_projected_clean_endpoint",
            "max_time_travels": args.blur_time_shift_max_rewinds,
            "effective_max_time_travels": effective_max_time_travels,
            "max_shift_per_travel": args.blur_time_shift_max_shift,
            "start_t": args.blur_time_shift_min_t,
            "end_t": args.blur_time_shift_max_t,
            "boundary_margin": args.blur_time_shift_boundary_margin,
            "recovery_steps": args.blur_time_shift_recovery_steps,
            "projection_schedule": "bounded_time_travel_then_unconditional_tail",
            "state_reconstruction": (
                "x(t_travel)=(1-t_travel)*x0_hat+t_travel*x1_projected"
            ),
            "budget_stop_policy": (
                "discard_latest_projected_candidate_and_continue_unconditional_ode"
            ),
            "reference_curve": "seed_matched_unconditional_predicted_clean_endpoint",
            "reference_monotonicity": "cumulative_minimum",
            "control_metric": args.time_travel_control_metric,
            "score_metrics": (
                ["decomposable_inception_fid_proxy", "paired_ssim_diagnostic"]
                if args.time_travel_control_metric in {"fid", "fid_ssim"}
                else list(INTERIOR_TEXTURE_METRICS)
            ),
            "control_objective": (
                "FID_proxy"
                if args.time_travel_control_metric == "fid"
                else "FID_proxy - lambda * SSIM"
                if args.time_travel_control_metric == "fid_ssim"
                else "robust_normalized_interior_blur"
            ),
            "ssim_weight": args.time_travel_ssim_weight,
            "fid_calibration": (
                str(Path(args.time_travel_fid_calibration).expanduser().resolve())
                if args.time_travel_fid_calibration
                else None
            ),
            "fid_online_semantics": (
                "per-image contribution whose cohort mean is calibrated FID proxy; "
                "final exact FID must be evaluated after sampling"
                if args.time_travel_control_metric in {"fid", "fid_ssim"}
                else None
            ),
            # Legacy names keep older result readers usable.
            "max_projections": args.blur_time_shift_max_projections,
            "max_rewinds": args.blur_time_shift_max_rewinds,
            "effective_max_rewinds": effective_max_time_travels,
            "max_shift": args.blur_time_shift_max_shift,
            "min_t": args.blur_time_shift_min_t,
            "max_t": args.blur_time_shift_max_t,
        }
        save_json(
            time_travel_summary,
            run_dir / "time_travel_projection_summary.json",
        )
        save_json(
            time_travel_summary,
            run_dir / "blur_time_shift_projection_summary.json",
        )

    if args.save_grid and grid_bank:
        grid_dir = Path(args.grid_dir) if args.grid_dir else output_dir
        grid_paths = save_image_grids(
            grid_bank,
            grid_dir=grid_dir,
            grid_filename=args.grid_filename,
            nrow=args.grid_nrow,
            images_per_file=args.grid_images_per_file,
            drop_incomplete=args.drop_incomplete_grid,
        )
        print(f"Saved {len(grid_paths)} grid image(s) to {grid_dir}")

    if args.save_summary_grid and grid_bank:
        default_summary_dir = Path(args.grid_dir) if args.grid_dir else output_dir
        summary_grid_dir = Path(args.summary_grid_dir) if args.summary_grid_dir else default_summary_dir
        summary_paths = save_image_grids(
            grid_bank[:args.summary_grid_samples],
            grid_dir=summary_grid_dir,
            grid_filename=args.summary_grid_filename,
            nrow=args.summary_grid_nrow,
            images_per_file=args.summary_grid_samples,
            drop_incomplete=False,
        )
        print(f"Saved {len(summary_paths)} summary grid image(s) to {summary_grid_dir}")

    message = (
        f"Saved {saved} constrained samples to {output_dir}. "
        f"projection={args.use_projection}; structure_constraint={args.use_structure_constraint}."
    )
    if sim_output_dir is not None:
        message += f" Saved matching simulated inputs to {sim_output_dir}."
    print(message)


if __name__ == "__main__":
    main()
