"""Optional boundary objectives for SF-Flow, independent of the CUT implementation.

Labels use integer class IDs. Images use [-1, 1]. Boundary width is a
Chebyshev dilation radius around both sides of four-connected label changes.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def freeze_segmenter(model):
    model.eval()
    # ScriptModules do not implement nn.Module.requires_grad_.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def boundary_band(labels, width=1):
    if labels.ndim != 3 or labels.is_floating_point() or width < 0:
        raise ValueError('Expected integer B,H,W labels and nonnegative boundary width')
    edge = torch.zeros_like(labels, dtype=torch.bool)
    dx = labels[:, :, 1:] != labels[:, :, :-1]
    dy = labels[:, 1:, :] != labels[:, :-1, :]
    edge[:, :, 1:] |= dx
    edge[:, :, :-1] |= dx
    edge[:, 1:, :] |= dy
    edge[:, :-1, :] |= dy
    band = edge[:, None].float()
    if width:
        band = F.max_pool2d(band, 2 * width + 1, stride=1, padding=width)
    return band.bool()


def boundary_alpha(labels, width, blend_width):
    """One in the protected band; linear taper in successive outside rings."""
    band = boundary_band(labels, width)
    alpha = band.float()
    grown = band
    for distance in range(1, blend_width + 1):
        outer = F.max_pool2d(grown.float(), 3, stride=1, padding=1).bool()
        alpha = alpha + (outer & ~grown).float() * (1 - distance / (blend_width + 1))
        grown = outer
    return band, alpha


def probability_edges(probabilities):
    """Four-neighbor total-variation edges; identical operator for predictions/labels."""
    dx = .5 * (probabilities[:, :, :, 1:] - probabilities[:, :, :, :-1]).abs().sum(1, keepdim=True)
    dy = .5 * (probabilities[:, :, 1:, :] - probabilities[:, :, :-1, :]).abs().sum(1, keepdim=True)
    return torch.stack((F.pad(dx, (1, 0)), F.pad(dx, (0, 1)),
                        F.pad(dy, (0, 0, 1, 0)), F.pad(dy, (0, 0, 0, 1)))).amax(0)


class GaussianMaterialSegmenter(nn.Module):
    """Equal-prior intensity posterior using the sampler's real class statistics.

    This is a differentiable segmentation proxy, not a trained segmentation net.
    Means/stds are in [0,1] units; a one-gray-level std floor avoids singularities.
    """
    def __init__(self, means, stds):
        super().__init__()
        means, stds = means.detach().float(), stds.detach().float()
        if means.ndim != 1 or means.shape != stds.shape or len(means) < 2:
            raise ValueError('Boundary segmentation needs at least two class means/stds')
        if not torch.isfinite(means).all() or not torch.isfinite(stds).all() or (stds < 0).any():
            raise ValueError('Invalid material statistics')
        self.register_buffer('means', means[None, :, None, None])
        self.register_buffer('stds', stds.clamp_min(1 / 255)[None, :, None, None])

    def forward(self, images):
        if images.shape[1] != 1:
            raise ValueError('Gaussian material segmentation requires grayscale images')
        unit = (images + 1) / 2
        return -.5 * ((unit - self.means) / self.stds).square() - self.stds.log()


class BoundaryConstraint:
    def __init__(self, mode, labels, *, source=None, segmenter=None, lambda_boundary=1.,
                 width=1, blend_width=0, temperature=1., segmenter_channels=1,
                 segmenter_input='minus_one_one'):
        if mode not in ('soft', 'hard'):
            raise ValueError('Boundary mode must be soft or hard')
        if width < 0 or blend_width < 0 or temperature <= 0 or not math.isfinite(temperature):
            raise ValueError('Invalid boundary widths or temperature')
        if lambda_boundary < 0 or not math.isfinite(lambda_boundary):
            raise ValueError('lambda_boundary must be finite and nonnegative')
        self.mode, self.labels = mode, labels.detach()
        self.band, self.alpha = boundary_alpha(labels, width, blend_width)
        self.source = source.detach().float() if source is not None else None
        self.segmenter = segmenter
        self.weight, self.temperature = lambda_boundary, temperature
        self.channels, self.input_scale = segmenter_channels, segmenter_input
        if mode == 'hard':
            if self.source is None or self.source.shape != self.band.shape:
                raise ValueError('Hard boundary requires aligned B,1,H,W simulated images')
            if not torch.isfinite(self.source).all() or (self.source.abs() > 1).any():
                raise ValueError('Invalid hard boundary source')
        elif segmenter is None:
            raise ValueError('Soft boundary requires a differentiable segmenter')
        if segmenter is not None:
            freeze_segmenter(segmenter)

    def transform(self, image):
        if image.shape != self.source.shape:
            raise ValueError('Source and generated image shapes differ')
        mixed = self.alpha * self.source + (1 - self.alpha) * image
        # Explicit selection gives bit-exact float equality in the protected core.
        return torch.where(self.band, self.source, mixed)

    def loss(self, image):
        inputs = image if self.input_scale == 'minus_one_one' else (image + 1) / 2
        if self.channels == 3:
            inputs = inputs.repeat(1, 3, 1, 1)
        logits = self.segmenter(inputs)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
            raise ValueError('Segmenter must return B,C,H,W logits as a tensor')
        if logits.shape[0] != len(image) or logits.shape[-2:] != image.shape[-2:]:
            raise ValueError('Segmenter output must preserve image geometry')
        logits = logits / self.temperature
        if logits.shape[1] == 1:
            p = logits.sigmoid()
            probabilities = torch.cat((1 - p, p), 1)
        else:
            probabilities = logits.softmax(1)
        if self.labels.min() < 0 or self.labels.max() >= probabilities.shape[1]:
            raise ValueError('Label IDs do not match segmenter output classes')
        target = F.one_hot(self.labels.long(), probabilities.shape[1]).permute(0, 3, 1, 2).float()
        return F.mse_loss(probability_edges(probabilities), probability_edges(target))

    def objective(self, image):
        return self.weight * self.loss(image)

    @torch.no_grad()
    def audit(self, image):
        if self.mode == 'soft':
            return dict(boundary_mode='soft', boundary_loss=float(self.loss(image)))
        difference = torch.where(self.band, (image - self.source).abs(), 0.)
        source_bytes = ((self.source + 1) * 127.5).add(.5).floor().clamp(0, 255)
        image_bytes = ((image + 1) * 127.5).add(.5).floor().clamp(0, 255)
        mismatches = ((source_bytes != image_bytes) & self.band).flatten(1).sum(1)
        return dict(boundary_mode='hard', protected_pixels=self.band.flatten(1).sum(1).cpu().tolist(),
                    boundary_max_abs_error=difference.flatten(1).amax(1).cpu().tolist(),
                    boundary_uint8_mismatches=mismatches.cpu().tolist())


def source_array(path, image_size):
    """No resize, clipping or bit-depth conversion of the simulated source."""
    with Image.open(path) as im:
        array = np.array(im)
    if array.dtype not in (np.uint8, np.uint16) or array.shape[:2] != (image_size, image_size):
        raise ValueError(f'Hard boundary source must be native-size uint8/uint16: {path}')
    if array.ndim == 3 and array.shape[2] == 3 and np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(array[..., 0], array[..., 2]):
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f'Hard boundary source must be grayscale: {path}')
    return array


def load_exact_source(path, image_size):
    array = source_array(path, image_size)
    return torch.from_numpy(array.astype(np.float32))[None] / (np.iinfo(array.dtype).max / 2) - 1


def quantize_output(image, bits):
    maximum = (1 << bits) - 1
    return ((image.clamp(-1, 1) + 1) * (maximum / 2)).add(.5).floor() / (maximum / 2) - 1


def save_boundary_png(unit_image, path, bits):
    maximum = (1 << bits) - 1
    encoded = (unit_image.detach().clamp(0, 1) * maximum).add(.5).floor().cpu().numpy()
    if encoded.shape[0] != 1 or bits not in (8, 16):
        raise ValueError('Boundary PNGs require grayscale and 8 or 16 bits')
    Image.fromarray(encoded[0].astype(np.uint8 if bits == 8 else np.uint16)).save(path)


def add_boundary_arguments(parser):
    parser.add_argument('--boundary_mode', choices=['none', 'soft', 'hard'], default='none')
    parser.add_argument('--lambda_boundary', type=float, default=1.)
    parser.add_argument('--boundary_width', type=int, default=1, help='Dilation radius in pixels; zero keeps detected edges')
    parser.add_argument('--boundary_blend_width', type=int, default=0, help='Number of outside taper rings')
    parser.add_argument('--boundary_segmenter', choices=['gaussian', 'torchscript'], default='gaussian')
    parser.add_argument('--boundary_segmenter_checkpoint', type=Path)
    parser.add_argument('--boundary_temperature', type=float, default=1.)
    parser.add_argument('--boundary_segmenter_channels', type=int, choices=[1, 3], default=1)
    parser.add_argument('--boundary_segmenter_input', choices=['minus_one_one', 'zero_one'], default='minus_one_one')
    return parser


def prepare_boundary(args, parser, base):
    """Validate and fingerprint selected conditioning inputs before resume checks."""
    if args.boundary_mode == 'none':
        return None
    if not args.terminal_mmd:
        parser.error('Boundary runs require --terminal_mmd for the final output constraint')
    if getattr(args, 'constraint_mode', 'both') != 'both':
        parser.error('Boundary baseline must retain both spectral and MMD constraints')
    if (args.projection_method != 'spectral' or args.projection_spectral_target != 'label'
            or args.projection_spectral_solver != 'quadratic'
            or args.spectral_update_mode != 'projected_state'):
        parser.error('Boundary baseline requires the standard spectral/quadratic, label-target, projected-state SF-Flow path')
    if args.boundary_width < 0 or args.boundary_blend_width < 0:
        parser.error('Boundary widths must be nonnegative')
    if not math.isfinite(args.lambda_boundary) or args.lambda_boundary < 0:
        parser.error('lambda_boundary must be finite and nonnegative')
    if not math.isfinite(args.boundary_temperature) or args.boundary_temperature <= 0:
        parser.error('boundary_temperature must be finite and positive')
    if args.boundary_mode == 'soft' and args.boundary_blend_width:
        parser.error('Blending applies only to hard boundary mode')
    if args.boundary_mode == 'hard' and not args.sim_dir:
        parser.error('Hard boundary requires explicit --sim_dir with the paired simulated images')
    checkpoint = args.boundary_segmenter_checkpoint
    predictor = None
    if args.boundary_mode == 'soft':
        if args.boundary_segmenter == 'torchscript':
            if checkpoint is None:
                parser.error('TorchScript boundary segmentation requires its checkpoint')
            predictor = freeze_segmenter(torch.jit.load(str(checkpoint), map_location='cpu'))
        elif checkpoint or args.boundary_segmenter_channels != 1 or args.boundary_segmenter_input != 'minus_one_one':
            parser.error('Gaussian segmentation uses grayscale [-1,1] images and sampler class statistics')
    digest = hashlib.sha256()
    label_seed = args.seed if args.label_seed is None else args.label_seed
    files = base.choose_label_files(base.list_label_files(args.label_dir, recursive=args.recursive),
                                   args.num_samples, label_seed, args.random_labels)
    source_bits = set()
    for label in files:
        relative = str(label.relative_to(Path(args.label_dir)))
        digest.update(relative.encode() + b'\0' + label.read_bytes())
        if args.boundary_mode == 'hard':
            source = base.find_paired_simulated_image(relative, Path(args.sim_dir))
            with Image.open(label) as im:
                if im.width != im.height:
                    raise ValueError('Boundary labels must have native square geometry')
                array = source_array(source, im.width)
            source_bits.add(array.dtype.itemsize * 8)
            digest.update(str(source.resolve()).encode() + b'\0' + source.read_bytes())
    if args.boundary_mode == 'hard':
        if len(source_bits) != 1:
            raise ValueError('Hard boundary cohort must have one shared source bit depth')
        args.boundary_output_bits = source_bits.pop()
    if checkpoint:
        digest.update(checkpoint.read_bytes())
        args.boundary_segmenter_checkpoint = str(checkpoint)
    args.boundary_input_sha256 = digest.hexdigest()
    args.boundary_loss_definition = 'four_neighbor_probability_edge_mse_v1'
    args.boundary_band_definition = 'both_sides_4_connected_then_chebyshev_radius_v1'
    return predictor
