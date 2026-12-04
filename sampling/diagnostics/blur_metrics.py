#!/usr/bin/env python3
"""Blur, coherent-detail, and noise metrics for grayscale XCT images.

Raw edge energy is not a reliable blur metric on generated images because
pixel noise also raises Laplacian and gradient energy.  This module therefore
reports raw sharpness, sharpness after a small fixed denoising blur, coherent
detail energy, a robust high-pass noise estimate, and radial Fourier bands.
The same torch implementation is used for saved-image tests and ODE traces.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


EPS = 1.0e-12
REFERENCE_SHARPNESS_METRICS = (
    "denoised_laplacian_variance",
    "denoised_tenengrad",
    "reblur_sensitivity",
    "spectral_centroid",
)
INTERIOR_TEXTURE_METRICS = (
    "interior_denoised_laplacian_variance",
    "interior_denoised_tenengrad",
    "interior_coherent_detail_rms",
)
TRAJECTORY_METRIC_NAMES = (
    "image_mean",
    "image_std",
    "clipped_fraction",
    "laplacian_variance",
    "denoised_laplacian_variance",
    "tenengrad",
    "denoised_tenengrad",
    "reblur_sensitivity",
    "coherent_detail_rms",
    "noise_sigma_haar",
    "flat_highpass_sigma",
    "detail_to_noise_ratio",
    "fft_low_fraction",
    "fft_mid_fraction",
    "fft_high_fraction",
    "spectral_centroid",
    "interior_denoised_laplacian_variance",
    "interior_denoised_tenengrad",
    "interior_coherent_detail_rms",
)


def _as_grayscale(images: torch.Tensor) -> torch.Tensor:
    if images.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], received shape {tuple(images.shape)}")
    if images.shape[1] == 1:
        return images
    if images.shape[1] == 3:
        weights = images.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
        return (images * weights).sum(dim=1, keepdim=True)
    return images.mean(dim=1, keepdim=True)


def _gaussian_kernel(
    sigma: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    sigma = float(sigma)
    if sigma <= 0.0:
        raise ValueError("Gaussian sigma must be positive.")
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coordinates = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    kernel_1d = torch.exp(-0.5 * (coordinates / sigma).square())
    kernel_1d = kernel_1d / kernel_1d.sum()
    return torch.outer(kernel_1d, kernel_1d).view(1, 1, 2 * radius + 1, 2 * radius + 1)


def gaussian_blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    kernel = _gaussian_kernel(sigma, dtype=images.dtype, device=images.device)
    padding = kernel.shape[-1] // 2
    padded = F.pad(images, (padding, padding, padding, padding), mode="reflect")
    return F.conv2d(padded, kernel)


def _filter(images: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    kernel = kernel.to(device=images.device, dtype=images.dtype).view(1, 1, 3, 3)
    return F.conv2d(F.pad(images, (1, 1, 1, 1), mode="reflect"), kernel)


def _mask_like(mask: torch.Tensor | None, values: torch.Tensor) -> torch.Tensor | None:
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.shape != values.shape:
        if mask.shape[0] != values.shape[0] or mask.shape[-2:] != values.shape[-2:]:
            raise ValueError(
                f"Mask shape {tuple(mask.shape)} is incompatible with {tuple(values.shape)}"
            )
        mask = mask[:, :1]
    return mask.to(device=values.device, dtype=values.dtype).clamp(0.0, 1.0)


def _spatial_mean(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    mask = _mask_like(mask, values)
    if mask is None:
        return values.flatten(1).mean(dim=1)
    denominator = mask.flatten(1).sum(dim=1).clamp_min(1.0)
    return (values * mask).flatten(1).sum(dim=1) / denominator


def _spatial_variance(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    mask = _mask_like(mask, values)
    mean = _spatial_mean(values, mask).view(-1, 1, 1, 1)
    return _spatial_mean((values - mean).square(), mask)


def build_label_interior_mask(labels: torch.Tensor, margin: int = 5) -> torch.Tensor:
    """Return pixels farther than ``margin`` pixels from a semantic boundary."""

    if labels.ndim == 4:
        labels = labels[:, 0]
    if labels.ndim != 3:
        raise ValueError(f"Expected labels [B,H,W], received {tuple(labels.shape)}")
    margin = int(margin)
    if margin < 0:
        raise ValueError("Boundary margin must be non-negative.")

    boundary = torch.zeros_like(labels, dtype=torch.bool)
    horizontal = labels[:, :, 1:] != labels[:, :, :-1]
    vertical = labels[:, 1:, :] != labels[:, :-1, :]
    boundary[:, :, 1:] |= horizontal
    boundary[:, :, :-1] |= horizontal
    boundary[:, 1:, :] |= vertical
    boundary[:, :-1, :] |= vertical

    boundary_float = boundary.float().unsqueeze(1)
    if margin > 0:
        kernel_size = 2 * margin + 1
        boundary_float = F.max_pool2d(
            boundary_float,
            kernel_size=kernel_size,
            stride=1,
            padding=margin,
        )
    return 1.0 - boundary_float.clamp(0.0, 1.0)


def _gradient_energy(images: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    sobel_x = images.new_tensor(
        ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))
    ) / 8.0
    sobel_y = sobel_x.T.contiguous()
    gx = _filter(images, sobel_x)
    gy = _filter(images, sobel_y)
    return _spatial_mean(gx.square() + gy.square(), mask)


def _gradient_energy_map(images: torch.Tensor) -> torch.Tensor:
    sobel_x = images.new_tensor(
        ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))
    ) / 8.0
    sobel_y = sobel_x.T.contiguous()
    gx = _filter(images, sobel_x)
    gy = _filter(images, sobel_y)
    return gx.square() + gy.square()


def _laplacian_variance(
    images: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    kernel = images.new_tensor(((0.0, 1.0, 0.0), (1.0, -4.0, 1.0), (0.0, 1.0, 0.0)))
    return _spatial_variance(_filter(images, kernel), mask)


def _haar_noise_sigma(images: torch.Tensor) -> torch.Tensor:
    height = images.shape[-2] - images.shape[-2] % 2
    width = images.shape[-1] - images.shape[-1] % 2
    cropped = images[..., :height, :width]
    hh = (
        cropped[..., 0::2, 0::2]
        - cropped[..., 0::2, 1::2]
        - cropped[..., 1::2, 0::2]
        + cropped[..., 1::2, 1::2]
    ) / 2.0
    flattened = hh.flatten(1)
    center = flattened.median(dim=1).values.unsqueeze(1)
    mad = (flattened - center).abs().median(dim=1).values
    return mad / 0.6744897501960817


def _flat_highpass_sigma(
    images: torch.Tensor,
    denoised: torch.Tensor,
    *,
    flat_fraction: float = 0.5,
    residual_trim_quantile: float = 0.9,
) -> torch.Tensor:
    """Estimate fine stochastic residuals in locally flat image regions.

    Selecting pixels by the gradient of the denoised image suppresses true
    material boundaries. A trimmed RMS remains usable for quantized images
    where the conventional median wavelet estimator is often exactly zero.
    """

    gradient = _gradient_energy_map(denoised).flatten(1)
    residual = (images - denoised).flatten(1)
    count = max(16, int(round(flat_fraction * gradient.shape[1])))
    count = min(count, gradient.shape[1])
    flat_indices = torch.topk(gradient, k=count, dim=1, largest=False).indices
    flat_residual = residual.gather(1, flat_indices)
    trim = torch.quantile(
        flat_residual.abs(), float(residual_trim_quantile), dim=1, keepdim=True
    )
    retained = flat_residual.abs() <= trim
    denominator = retained.sum(dim=1).clamp_min(1)
    return (
        (flat_residual.square() * retained).sum(dim=1) / denominator
    ).sqrt()


def _frequency_metrics(
    images: torch.Tensor,
    low_cutoff: float,
    high_cutoff: float,
) -> dict[str, torch.Tensor]:
    if not 0.0 < low_cutoff < high_cutoff <= 0.5:
        raise ValueError("Frequency cutoffs must satisfy 0 < low < high <= 0.5.")
    centered = images - images.mean(dim=(-2, -1), keepdim=True)
    spectrum = torch.fft.rfft2(centered, norm="ortho")
    power = spectrum.abs().square().mean(dim=1)
    fy = torch.fft.fftfreq(images.shape[-2], device=images.device, dtype=images.dtype)
    fx = torch.fft.rfftfreq(images.shape[-1], device=images.device, dtype=images.dtype)
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    non_dc = radius > 0.0
    total = (power * non_dc).flatten(1).sum(dim=1).clamp_min(EPS)

    def fraction(active: torch.Tensor) -> torch.Tensor:
        return (power * active).flatten(1).sum(dim=1) / total

    low = non_dc & (radius < low_cutoff)
    mid = (radius >= low_cutoff) & (radius < high_cutoff)
    high = radius >= high_cutoff
    centroid = (power * radius * non_dc).flatten(1).sum(dim=1) / total
    return {
        "fft_low_fraction": fraction(low),
        "fft_mid_fraction": fraction(mid),
        "fft_high_fraction": fraction(high),
        "spectral_centroid": centroid,
    }


@torch.no_grad()
def compute_blur_metrics_batch(
    images_01: torch.Tensor,
    *,
    interior_mask: torch.Tensor | None = None,
    denoise_sigma: float = 1.0,
    reblur_sigma: float = 1.5,
    detail_sigma: float = 2.0,
    fft_low_cutoff: float = 0.06,
    fft_high_cutoff: float = 0.15,
) -> dict[str, torch.Tensor]:
    """Compute one value per image for every blur/noise metric.

    Inputs are interpreted in intensity space [0,1]. Values outside that range
    are counted before clamping, which is useful for intermediate ODE states.
    """

    images = _as_grayscale(images_01.float())
    clipped_fraction = ((images < 0.0) | (images > 1.0)).float().flatten(1).mean(dim=1)
    images = images.clamp(0.0, 1.0)
    denoised = gaussian_blur(images, denoise_sigma)
    reblurred = gaussian_blur(denoised, reblur_sigma)
    detail = denoised - gaussian_blur(denoised, detail_sigma)

    raw_tenengrad = _gradient_energy(images)
    denoised_tenengrad = _gradient_energy(denoised)
    reblur_tenengrad = _gradient_energy(reblurred)
    coherent_detail_rms = _spatial_mean(detail.square()).sqrt()
    noise_sigma = _haar_noise_sigma(images)
    flat_highpass_sigma = _flat_highpass_sigma(images, denoised)

    metrics: dict[str, torch.Tensor] = {
        "image_mean": _spatial_mean(images),
        "image_std": _spatial_variance(images).sqrt(),
        "clipped_fraction": clipped_fraction,
        "laplacian_variance": _laplacian_variance(images),
        "denoised_laplacian_variance": _laplacian_variance(denoised),
        "tenengrad": raw_tenengrad,
        "denoised_tenengrad": denoised_tenengrad,
        "reblur_sensitivity": (
            1.0 - reblur_tenengrad / denoised_tenengrad.clamp_min(EPS)
        ).clamp(0.0, 1.0),
        "coherent_detail_rms": coherent_detail_rms,
        "noise_sigma_haar": noise_sigma,
        "flat_highpass_sigma": flat_highpass_sigma,
        "detail_to_noise_ratio": coherent_detail_rms / flat_highpass_sigma.clamp_min(EPS),
    }
    raw_frequency_metrics = _frequency_metrics(images, fft_low_cutoff, fft_high_cutoff)
    denoised_frequency_metrics = _frequency_metrics(
        denoised, fft_low_cutoff, fft_high_cutoff
    )
    metrics.update(raw_frequency_metrics)
    # The centroid contributes to the blur score, so use the denoised spectrum
    # to prevent white noise from masquerading as coherent high frequencies.
    metrics["spectral_centroid"] = denoised_frequency_metrics["spectral_centroid"]

    nan_values = torch.full_like(raw_tenengrad, float("nan"))
    if interior_mask is None:
        metrics.update(
            {
                "interior_denoised_laplacian_variance": nan_values,
                "interior_denoised_tenengrad": nan_values,
                "interior_coherent_detail_rms": nan_values,
            }
        )
    else:
        metrics.update(
            {
                "interior_denoised_laplacian_variance": _laplacian_variance(
                    denoised, interior_mask
                ),
                "interior_denoised_tenengrad": _gradient_energy(denoised, interior_mask),
                "interior_coherent_detail_rms": _spatial_mean(
                    detail.square(), interior_mask
                ).sqrt(),
            }
        )
    return metrics


@torch.no_grad()
def compute_classwise_interior_texture_metrics_batch(
    images_01: torch.Tensor,
    labels: torch.Tensor,
    *,
    class_ids: Sequence[int],
    boundary_margin: int = 5,
    denoise_sigma: float = 1.0,
    detail_sigma: float = 2.0,
    min_pixels: int = 16,
) -> dict[int, dict[str, torch.Tensor]]:
    """Compute interior texture sharpness separately for each semantic class."""

    if min_pixels <= 0:
        raise ValueError("Class-wise minimum pixel count must be positive.")
    images = _as_grayscale(images_01.float()).clamp(0.0, 1.0)
    if labels.ndim == 4:
        labels = labels[:, 0]
    if labels.ndim != 3 or labels.shape[0] != images.shape[0]:
        raise ValueError(
            "Class-wise blur labels must have shape [B,H,W] and match the images."
        )
    if labels.shape[-2:] != images.shape[-2:]:
        raise ValueError(
            "Class-wise blur labels and images must have identical spatial shapes."
        )

    denoised = gaussian_blur(images, denoise_sigma)
    detail = denoised - gaussian_blur(denoised, detail_sigma)
    shared_interior = build_label_interior_mask(labels, margin=boundary_margin)
    results: dict[int, dict[str, torch.Tensor]] = {}
    for class_id in class_ids:
        class_id = int(class_id)
        class_mask = shared_interior * (labels == class_id).unsqueeze(1).to(images.dtype)
        pixel_count = class_mask.flatten(1).sum(dim=1)
        valid = pixel_count >= int(min_pixels)
        metric_values = {
            "interior_denoised_laplacian_variance": _laplacian_variance(
                denoised, class_mask
            ),
            "interior_denoised_tenengrad": _gradient_energy(denoised, class_mask),
            "interior_coherent_detail_rms": _spatial_mean(
                detail.square(), class_mask
            ).sqrt(),
        }
        for metric, values in metric_values.items():
            metric_values[metric] = values.masked_fill(~valid, float("nan"))
        results[class_id] = {
            "interior_pixel_count": pixel_count,
            **metric_values,
        }
    return results


def fit_real_sharpness_calibration(
    rows: Sequence[Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Fit robust log-domain centers/scales on real reference images."""

    calibration: dict[str, dict[str, float]] = {}
    for metric in REFERENCE_SHARPNESS_METRICS:
        values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
        transformed = np.log(np.clip(values, EPS, None))
        center = float(np.median(transformed))
        mad_scale = float(1.4826 * np.median(np.abs(transformed - center)))
        if not math.isfinite(mad_scale) or mad_scale < 1.0e-8:
            mad_scale = float(np.std(transformed, ddof=1))
        calibration[metric] = {
            "transform": "natural_log",
            "real_median": center,
            "real_robust_scale": max(mad_scale, 1.0e-8),
            "blur_direction": "lower_is_blurrier",
        }
    return calibration


def fit_metric_calibration(
    rows: Sequence[Mapping[str, float]],
    metrics: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Fit robust log calibration for arbitrary positive detail metrics."""

    calibration: dict[str, dict[str, float]] = {}
    for metric in metrics:
        values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        if len(values) < 2:
            raise ValueError(f"Need at least two finite values to calibrate {metric}.")
        transformed = np.log(np.clip(values, EPS, None))
        center = float(np.median(transformed))
        scale = float(1.4826 * np.median(np.abs(transformed - center)))
        if not math.isfinite(scale) or scale < 1.0e-8:
            scale = float(np.std(transformed, ddof=1))
        calibration[metric] = {
            "transform": "natural_log",
            "reference_median": center,
            "reference_robust_scale": max(scale, 1.0e-8),
            "blur_direction": "lower_is_blurrier",
        }
    return calibration


def fit_paired_metric_calibration(
    reference_rows: Sequence[Mapping[str, float]],
    comparison_rows: Sequence[Mapping[str, float]],
    metrics: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Use a reference center and a label-swap-invariant pooled robust scale."""

    if len(reference_rows) != len(comparison_rows):
        raise ValueError("Paired calibration groups must have the same number of rows.")
    calibration: dict[str, dict[str, float]] = {}
    for metric in metrics:
        reference = np.asarray(
            [float(row[metric]) for row in reference_rows], dtype=np.float64
        )
        comparison = np.asarray(
            [float(row[metric]) for row in comparison_rows], dtype=np.float64
        )
        if not np.isfinite(reference).all() or not np.isfinite(comparison).all():
            raise ValueError(f"Paired calibration metric {metric} contains non-finite values.")
        transformed_reference = np.log(np.clip(reference, EPS, None))
        transformed_pooled = np.log(
            np.clip(np.concatenate((reference, comparison)), EPS, None)
        )
        center = float(np.median(transformed_reference))
        pooled_median = float(np.median(transformed_pooled))
        scale = float(
            1.4826 * np.median(np.abs(transformed_pooled - pooled_median))
        )
        if not math.isfinite(scale) or scale < 1.0e-8:
            scale = float(np.std(transformed_pooled, ddof=1))
        calibration[metric] = {
            "transform": "natural_log",
            "reference_median": center,
            "reference_robust_scale": max(scale, 1.0e-8),
            "center_population": "matched_unconstrained",
            "scale_population": "pooled_matched_unconstrained_and_constrained",
            "blur_direction": "lower_is_blurrier",
        }
    return calibration


def calibrated_detail_deficit_score(
    row: Mapping[str, float],
    calibration: Mapping[str, Mapping[str, float]],
) -> float:
    """Average robust z detail deficit; positive means blurrier than reference."""

    deficits = []
    for metric, parameters in calibration.items():
        value = float(row[metric])
        if not math.isfinite(value):
            return float("nan")
        transformed = math.log(max(value, EPS))
        center = float(parameters.get("reference_median", parameters.get("real_median")))
        scale = float(
            parameters.get("reference_robust_scale", parameters.get("real_robust_scale"))
        )
        deficits.append((center - transformed) / scale)
    return float(np.mean(deficits))


def real_calibrated_blur_score(
    row: Mapping[str, float],
    calibration: Mapping[str, Mapping[str, float]],
) -> float:
    """Return mean robust z deficit from real sharpness; positive means blurrier."""

    return calibrated_detail_deficit_score(row, calibration)


class BlurTrajectoryRecorder:
    """Stream per-image blur/noise values from live ODE states to CSV."""

    METADATA_FIELDS = (
        "image_name",
        "batch_index",
        "phase",
        "step_index",
        "repeat_index",
        "repeat_count",
        "t",
        "projection_active",
        "low_strength",
        "mid_strength",
    )

    def __init__(
        self,
        output_csv: str | Path,
        *,
        max_images: int = 64,
        every: int = 1,
        denoise_sigma: float = 1.0,
        reblur_sigma: float = 1.5,
        boundary_margin: int = 5,
        snapshot_dir: str | Path | None = None,
        snapshot_max_images: int = 4,
        snapshot_steps: Sequence[int] | None = None,
        snapshot_phases: Sequence[str] = (
            "initial_state",
            "accepted_state",
            "predicted_clean_endpoint",
        ),
        class_ids: Sequence[int] = (),
        class_min_pixels: int = 16,
    ) -> None:
        if every <= 0:
            raise ValueError("Trajectory interval must be positive.")
        if max_images < 0:
            raise ValueError("Trajectory max_images must be non-negative.")
        if snapshot_max_images < 0:
            raise ValueError("Snapshot max_images must be non-negative.")
        if class_min_pixels <= 0:
            raise ValueError("Class-wise minimum pixel count must be positive.")
        self.output_csv = Path(output_csv)
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self.max_images = int(max_images)
        self.every = int(every)
        self.denoise_sigma = float(denoise_sigma)
        self.reblur_sigma = float(reblur_sigma)
        self.boundary_margin = int(boundary_margin)
        self.class_ids = tuple(dict.fromkeys(int(value) for value in class_ids))
        if any(value < 0 for value in self.class_ids):
            raise ValueError("Trajectory class IDs must be non-negative.")
        self.class_min_pixels = int(class_min_pixels)
        self._seen_names: set[str] = set()
        self.snapshot_dir = None if snapshot_dir is None else Path(snapshot_dir)
        self.snapshot_max_images = int(snapshot_max_images)
        self.snapshot_steps = (
            None if snapshot_steps is None else {int(step) for step in snapshot_steps}
        )
        self.snapshot_phases = {str(phase) for phase in snapshot_phases}
        self._snapshot_names: set[str] = set()
        self._snapshot_keys: set[tuple[str, str, int, int]] = set()
        self._snapshot_handle = None
        self._snapshot_writer = None
        self.snapshots_written = 0
        self._handle = self.output_csv.open("w", newline="", encoding="utf-8")
        classwise_fields = []
        for class_id in self.class_ids:
            prefix = f"class_{class_id}_"
            classwise_fields.append(prefix + "interior_pixel_count")
            classwise_fields.extend(prefix + metric for metric in INTERIOR_TEXTURE_METRICS)
        self._writer = csv.DictWriter(
            self._handle,
            fieldnames=(
                *self.METADATA_FIELDS,
                *TRAJECTORY_METRIC_NAMES,
                *classwise_fields,
            ),
        )
        self._writer.writeheader()
        self.rows_written = 0
        if self.snapshot_dir is not None:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            self._snapshot_handle = (self.snapshot_dir / "snapshot_manifest.csv").open(
                "w", newline="", encoding="utf-8"
            )
            self._snapshot_writer = csv.DictWriter(
                self._snapshot_handle,
                fieldnames=(
                    *self.METADATA_FIELDS,
                    "relative_path",
                ),
            )
            self._snapshot_writer.writeheader()

    def _eligible_indices(self, names: Sequence[str]) -> list[int]:
        selected = []
        for index, name in enumerate(names):
            normalized = Path(str(name)).with_suffix(".png").name
            if normalized in self._seen_names:
                selected.append(index)
                continue
            if self.max_images == 0 or len(self._seen_names) < self.max_images:
                self._seen_names.add(normalized)
                selected.append(index)
        return selected

    def _snapshot_indices(self, names: Sequence[str]) -> list[int]:
        selected = []
        for index, name in enumerate(names):
            normalized = Path(str(name)).with_suffix(".png").name
            if normalized in self._snapshot_names:
                selected.append(index)
                continue
            if (
                self.snapshot_max_images == 0
                or len(self._snapshot_names) < self.snapshot_max_images
            ):
                self._snapshot_names.add(normalized)
                selected.append(index)
        return selected

    @staticmethod
    def _per_image_metadata(
        value,
        names: Sequence[str],
        *,
        field: str,
        cast,
    ) -> list:
        """Expand scalar or batched metadata to one value per image."""

        if torch.is_tensor(value):
            raw_values = value.detach().flatten().cpu().tolist()
        elif isinstance(value, np.ndarray):
            raw_values = value.reshape(-1).tolist()
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            raw_values = list(value)
        else:
            return [cast(value)] * len(names)
        if len(raw_values) != len(names):
            raise ValueError(
                f"Trajectory metadata {field!r} has {len(raw_values)} values "
                f"for {len(names)} images."
            )
        return [cast(item) for item in raw_values]

    @torch.no_grad()
    def _record_snapshots(
        self,
        state_minus1_1: torch.Tensor,
        names: Sequence[str],
        *,
        batch_index: int,
        phase: str,
        step_index: int,
        repeat_index: int,
        repeat_count: int,
        t: float | Sequence[float] | torch.Tensor,
        projection_active: bool | Sequence[bool] | torch.Tensor,
        low_strength: float | Sequence[float] | torch.Tensor,
        mid_strength: float | Sequence[float] | torch.Tensor,
    ) -> None:
        if self._snapshot_writer is None or phase not in self.snapshot_phases:
            return
        if self.snapshot_steps is not None and int(step_index) not in self.snapshot_steps:
            return
        if repeat_index <= 0 or repeat_count <= 0 or repeat_index > repeat_count:
            raise ValueError(
                f"Invalid trajectory repeat {repeat_index}/{repeat_count}."
            )
        t_values = self._per_image_metadata(t, names, field="t", cast=float)
        projection_values = self._per_image_metadata(
            projection_active,
            names,
            field="projection_active",
            cast=bool,
        )
        low_values = self._per_image_metadata(
            low_strength,
            names,
            field="low_strength",
            cast=float,
        )
        mid_values = self._per_image_metadata(
            mid_strength,
            names,
            field="mid_strength",
            cast=float,
        )
        indices = self._snapshot_indices(names)
        if not indices:
            return
        index_tensor = torch.as_tensor(indices, device=state_minus1_1.device)
        selected = _as_grayscale(
            state_minus1_1.index_select(0, index_tensor).detach().float()
        )
        selected = (0.5 * (selected + 1.0)).clamp(0.0, 1.0).cpu()
        for local_index, original_index in enumerate(indices):
            image_name = Path(str(names[original_index])).with_suffix(".png").name
            image_t = t_values[original_index]
            t_tag = f"{image_t:.4f}".replace(".", "p")
            relative_path = (
                Path(phase)
                / Path(image_name).stem
                / (
                    f"step_{int(step_index):03d}_repeat_{repeat_index:03d}"
                    f"_of_{repeat_count:03d}_t_{t_tag}.png"
                )
            )
            output_path = self.snapshot_dir / relative_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            array = (
                selected[local_index, 0]
                .mul(255.0)
                .round()
                .to(torch.uint8)
                .numpy()
            )
            Image.fromarray(array).save(output_path)
            snapshot_key = (
                str(phase), image_name, int(step_index), int(repeat_index)
            )
            if snapshot_key in self._snapshot_keys:
                continue
            self._snapshot_keys.add(snapshot_key)
            self._snapshot_writer.writerow(
                {
                    "image_name": image_name,
                    "batch_index": int(batch_index),
                    "phase": str(phase),
                    "step_index": int(step_index),
                    "repeat_index": int(repeat_index),
                    "repeat_count": int(repeat_count),
                    "t": image_t,
                    "projection_active": int(projection_values[original_index]),
                    "low_strength": low_values[original_index],
                    "mid_strength": mid_values[original_index],
                    "relative_path": str(relative_path),
                }
            )
            self.snapshots_written += 1
        self._snapshot_handle.flush()

    @torch.no_grad()
    def record(
        self,
        state_minus1_1: torch.Tensor,
        names: Sequence[str],
        *,
        batch_index: int,
        phase: str,
        step_index: int,
        repeat_index: int = 1,
        repeat_count: int = 1,
        t: float | Sequence[float] | torch.Tensor,
        projection_active: bool | Sequence[bool] | torch.Tensor = False,
        low_strength: float | Sequence[float] | torch.Tensor = 0.0,
        mid_strength: float | Sequence[float] | torch.Tensor = 0.0,
        labels: torch.Tensor | None = None,
        force: bool = False,
    ) -> None:
        self._record_snapshots(
            state_minus1_1,
            names,
            batch_index=batch_index,
            phase=phase,
            step_index=step_index,
            repeat_index=repeat_index,
            repeat_count=repeat_count,
            t=t,
            projection_active=projection_active,
            low_strength=low_strength,
            mid_strength=mid_strength,
        )
        if not force and step_index % self.every != 0:
            return
        indices = self._eligible_indices(names)
        if not indices:
            return
        t_values = self._per_image_metadata(t, names, field="t", cast=float)
        projection_values = self._per_image_metadata(
            projection_active,
            names,
            field="projection_active",
            cast=bool,
        )
        low_values = self._per_image_metadata(
            low_strength,
            names,
            field="low_strength",
            cast=float,
        )
        mid_values = self._per_image_metadata(
            mid_strength,
            names,
            field="mid_strength",
            cast=float,
        )
        index_tensor = torch.as_tensor(indices, device=state_minus1_1.device)
        selected = state_minus1_1.index_select(0, index_tensor)
        selected_labels = None
        interior_mask = None
        if labels is not None:
            selected_labels = labels.index_select(0, index_tensor)
            interior_mask = build_label_interior_mask(
                selected_labels, margin=self.boundary_margin
            )
        metrics = compute_blur_metrics_batch(
            (0.5 * (selected + 1.0)).clamp(0.0, 1.0),
            interior_mask=interior_mask,
            denoise_sigma=self.denoise_sigma,
            reblur_sigma=self.reblur_sigma,
        )
        metric_values = {
            key: value.detach().cpu().numpy() for key, value in metrics.items()
        }
        classwise_values: dict[int, dict[str, np.ndarray]] = {}
        if self.class_ids:
            if selected_labels is None:
                raise ValueError(
                    "Class-wise trajectory recording requires semantic labels."
                )
            classwise_metrics = compute_classwise_interior_texture_metrics_batch(
                (0.5 * (selected + 1.0)).clamp(0.0, 1.0),
                selected_labels,
                class_ids=self.class_ids,
                boundary_margin=self.boundary_margin,
                denoise_sigma=self.denoise_sigma,
                detail_sigma=self.reblur_sigma,
                min_pixels=self.class_min_pixels,
            )
            classwise_values = {
                class_id: {
                    key: value.detach().cpu().numpy()
                    for key, value in values.items()
                }
                for class_id, values in classwise_metrics.items()
            }
        for local_index, original_index in enumerate(indices):
            row = {
                "image_name": Path(str(names[original_index])).with_suffix(".png").name,
                "batch_index": int(batch_index),
                "phase": str(phase),
                "step_index": int(step_index),
                "repeat_index": int(repeat_index),
                "repeat_count": int(repeat_count),
                "t": t_values[original_index],
                "projection_active": int(projection_values[original_index]),
                "low_strength": low_values[original_index],
                "mid_strength": mid_values[original_index],
            }
            for metric in TRAJECTORY_METRIC_NAMES:
                row[metric] = float(metric_values[metric][local_index])
            for class_id, values in classwise_values.items():
                prefix = f"class_{class_id}_"
                row[prefix + "interior_pixel_count"] = int(
                    values["interior_pixel_count"][local_index]
                )
                for metric in INTERIOR_TEXTURE_METRICS:
                    row[prefix + metric] = float(values[metric][local_index])
            self._writer.writerow(row)
            self.rows_written += 1
        self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()
        if self._snapshot_handle is not None and not self._snapshot_handle.closed:
            self._snapshot_handle.close()

    def __enter__(self) -> "BlurTrajectoryRecorder":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
