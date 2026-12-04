"""Frequency- and feature-domain statistics used by texture guidance."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


TEXTURE_STATS_VERSION = 1


def build_lowpass_response(
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    cutoff: float,
    filter_type: str = "cosine",
    transition: float = 0.02,
    order: int = 4,
) -> torch.Tensor:
    """Build a radial real-FFT low-pass response in cycles per pixel."""

    cutoff = float(cutoff)
    transition = float(transition)
    order = int(order)
    if not 0.0 < cutoff <= 0.5:
        raise ValueError("cutoff must be in (0, 0.5].")
    if transition < 0.0:
        raise ValueError("transition must be non-negative.")
    if order <= 0:
        raise ValueError("order must be positive.")

    fy = torch.fft.fftfreq(height, d=1.0, device=device, dtype=dtype).view(-1, 1)
    fx = torch.fft.rfftfreq(width, d=1.0, device=device, dtype=dtype).view(1, -1)
    radius = torch.sqrt(fy.square() + fx.square())
    filter_type = str(filter_type).lower()
    if filter_type == "cosine":
        if transition <= 0.0:
            response = (radius <= cutoff).to(dtype=dtype)
        else:
            phase = ((radius - cutoff) / transition).clamp(0.0, 1.0)
            taper = 0.5 * (1.0 + torch.cos(math.pi * phase))
            response = torch.where(radius <= cutoff, torch.ones_like(taper), taper)
            response = torch.where(
                radius >= cutoff + transition,
                torch.zeros_like(response),
                response,
            )
    elif filter_type == "gaussian":
        response = torch.exp(-0.5 * (radius / cutoff).square())
    elif filter_type == "butterworth":
        response = 1.0 / (1.0 + (radius / cutoff).pow(2 * order))
    else:
        raise ValueError(f"Unknown spectral filter: {filter_type}")
    response[0, 0] = 1.0
    return response.view(1, 1, height, width // 2 + 1)


def apply_frequency_response(x: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
    """Apply a real-valued frequency response while retaining input precision."""

    height, width = x.shape[-2:]
    spectrum = torch.fft.rfft2(x.float(), dim=(-2, -1), norm="ortho")
    filtered = torch.fft.irfft2(
        spectrum * response.to(device=x.device, dtype=spectrum.real.dtype),
        s=(height, width),
        dim=(-2, -1),
        norm="ortho",
    )
    return filtered.to(dtype=x.dtype)


def highpass_residual(
    x: torch.Tensor,
    *,
    cutoff: float,
    filter_type: str = "cosine",
    transition: float = 0.02,
    order: int = 4,
) -> torch.Tensor:
    response = build_lowpass_response(
        x.shape[-2],
        x.shape[-1],
        device=x.device,
        dtype=torch.float32,
        cutoff=cutoff,
        filter_type=filter_type,
        transition=transition,
        order=order,
    )
    return x - apply_frequency_response(x, response)


def bandpass_residuals(
    x: torch.Tensor,
    band_edges: Sequence[float],
    *,
    filter_type: str = "cosine",
    transition: float = 0.02,
    order: int = 4,
) -> torch.Tensor:
    """Return spatial residuals for consecutive radial frequency bands."""

    edges = tuple(float(value) for value in band_edges)
    if len(edges) < 2:
        raise ValueError("At least two PSD band edges are required.")
    if any(not 0.0 <= value <= 0.5 for value in edges):
        raise ValueError("PSD band edges must be in [0, 0.5].")
    if any(right <= left for left, right in zip(edges[:-1], edges[1:])):
        raise ValueError("PSD band edges must be strictly increasing.")

    height, width = x.shape[-2:]
    spectrum = torch.fft.rfft2(x.float(), dim=(-2, -1), norm="ortho")
    responses = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        upper_response = build_lowpass_response(
            height,
            width,
            device=x.device,
            dtype=spectrum.real.dtype,
            cutoff=upper,
            filter_type=filter_type,
            transition=transition,
            order=order,
        )
        if lower <= 0.0:
            lower_response = torch.zeros_like(upper_response)
        else:
            lower_response = build_lowpass_response(
                height,
                width,
                device=x.device,
                dtype=spectrum.real.dtype,
                cutoff=lower,
                filter_type=filter_type,
                transition=transition,
                order=order,
            )
        responses.append((upper_response - lower_response).clamp_min(0.0))

    bands = [
        torch.fft.irfft2(
            spectrum * response,
            s=(height, width),
            dim=(-2, -1),
            norm="ortho",
        ).to(dtype=x.dtype)
        for response in responses
    ]
    return torch.stack(bands, dim=1)


def eroded_class_masks(
    labels: torch.Tensor,
    num_classes: int,
    erosion_radius: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build one eroded mask per semantic class with shape ``[B,C,H,W]``."""

    radius = int(erosion_radius)
    if radius < 0:
        raise ValueError("erosion_radius must be non-negative.")
    masks = F.one_hot(labels.long(), num_classes=int(num_classes))
    masks = masks.permute(0, 3, 1, 2).to(dtype=torch.float32)
    for _ in range(radius):
        padded = F.pad(masks, (1, 1, 1, 1), mode="replicate")
        masks = 1.0 - F.max_pool2d(1.0 - padded, kernel_size=3, stride=1)
    return masks.to(dtype=dtype)


def masked_class_log_rms(
    values: torch.Tensor,
    class_masks: torch.Tensor,
    *,
    min_pixels: int = 16,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Measure log RMS for each image and class."""

    if values.ndim != 4 or class_masks.ndim != 4:
        raise ValueError("values and class_masks must both have four dimensions.")
    if values.shape[0] != class_masks.shape[0] or values.shape[-2:] != class_masks.shape[-2:]:
        raise ValueError("values and class_masks must share batch and spatial dimensions.")
    energy = values.square().mean(dim=1, keepdim=True)
    weights = class_masks.to(device=values.device, dtype=values.dtype)
    counts = weights.sum(dim=(-2, -1))
    mean_energy = (energy * weights).sum(dim=(-2, -1)) / counts.clamp_min(1.0)
    log_rms = 0.5 * torch.log(mean_energy.clamp_min(float(eps)))
    valid = counts >= int(min_pixels)
    return log_rms, valid


def class_psd_log_rms(
    x: torch.Tensor,
    class_masks: torch.Tensor,
    band_edges: Sequence[float],
    *,
    filter_type: str = "cosine",
    transition: float = 0.02,
    order: int = 4,
    min_pixels: int = 16,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Measure class-conditional log RMS in each radial frequency band."""

    bands = bandpass_residuals(
        x,
        band_edges,
        filter_type=filter_type,
        transition=transition,
        order=order,
    )
    rows = []
    validity = []
    for band_index in range(bands.shape[1]):
        values, valid = masked_class_log_rms(
            bands[:, band_index],
            class_masks,
            min_pixels=min_pixels,
            eps=eps,
        )
        rows.append(values)
        validity.append(valid)
    return torch.stack(rows, dim=-1), torch.stack(validity, dim=-1)


def highpass_feature_view(
    x01: torch.Tensor,
    *,
    cutoff: float,
    filter_type: str = "cosine",
    transition: float = 0.02,
    order: int = 4,
) -> torch.Tensor:
    """Map a signed high-pass residual into the same [0,1] FID input range."""

    residual = highpass_residual(
        x01,
        cutoff=cutoff,
        filter_type=filter_type,
        transition=transition,
        order=order,
    )
    return (0.5 + 0.5 * residual).clamp(0.0, 1.0)


def finite_distribution_stats(
    rows: torch.Tensor,
    *,
    minimum_std: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Compute finite-value mean, std, covariance, and correlation."""

    if rows.ndim != 2:
        raise ValueError("rows must have shape [N,D].")
    finite = torch.isfinite(rows)
    counts = finite.sum(dim=0)
    if bool((counts == 0).any()):
        missing = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
        raise ValueError(f"No finite observations for statistic dimensions: {missing}")
    safe_rows = torch.where(finite, rows, torch.zeros_like(rows))
    mean = safe_rows.sum(dim=0) / counts.clamp_min(1)
    centered = torch.where(finite, rows - mean, torch.zeros_like(rows))
    variance = centered.square().sum(dim=0) / (counts - 1).clamp_min(1)
    std = variance.sqrt().clamp_min(float(minimum_std))

    pair_counts = finite.T.to(rows.dtype) @ finite.to(rows.dtype)
    covariance = centered.T @ centered / (pair_counts - 1.0).clamp_min(1.0)
    correlation = covariance / (std[:, None] * std[None, :]).clamp_min(
        float(minimum_std) ** 2
    )
    correlation = correlation.clamp(-1.0, 1.0)
    correlation.fill_diagonal_(1.0)
    return {
        "mean": mean,
        "std": std,
        "covariance": covariance,
        "correlation": correlation,
        "valid_counts": counts,
        "pair_counts": pair_counts,
    }


def pca_whitening_stats(features: torch.Tensor, dimensions: int) -> dict[str, torch.Tensor]:
    """Fit a compact PCA whitening transform to real feature vectors."""

    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("At least two feature vectors are required for PCA statistics.")
    features = features.float()
    mean = features.mean(dim=0)
    centered = features - mean
    rank = min(int(dimensions), features.shape[0] - 1, features.shape[1])
    if rank <= 0:
        raise ValueError("PCA dimensions must be positive.")
    _, singular_values, components = torch.pca_lowrank(
        centered,
        q=rank,
        center=False,
        niter=4,
    )
    eigenvalues = singular_values.square() / float(features.shape[0] - 1)
    scales = eigenvalues.clamp_min(1e-8).sqrt()
    return {
        "mean": mean.cpu(),
        "components": components.cpu(),
        "scales": scales.cpu(),
        "eigenvalues": eigenvalues.cpu(),
        "num_features": torch.tensor(features.shape[0], dtype=torch.int64),
    }


def load_texture_stats(path: str | Path, device: torch.device | None = None) -> dict[str, Any]:
    stats_path = Path(path)
    if not stats_path.is_file():
        raise FileNotFoundError(f"Texture statistics file does not exist: {stats_path}")
    try:
        value = torch.load(stats_path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(stats_path, map_location="cpu")
    if not isinstance(value, dict):
        raise TypeError(f"Texture statistics must be a dictionary: {stats_path}")
    if int(value.get("version", -1)) != TEXTURE_STATS_VERSION:
        raise ValueError(
            f"Unsupported texture statistics version {value.get('version')}; "
            f"expected {TEXTURE_STATS_VERSION}."
        )
    if device is not None:
        value = move_tensors(value, device)
    return value


def move_tensors(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: move_tensors(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_tensors(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_tensors(item, device) for item in value)
    return value


def _masked_mean_loss(
    values: torch.Tensor,
    valid: torch.Tensor,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
    *,
    minimum_scale: float = 0.05,
) -> torch.Tensor:
    weights = valid.to(dtype=values.dtype)
    counts = weights.sum(dim=0)
    generated_mean = (values * weights).sum(dim=0) / counts.clamp_min(1.0)
    active = counts > 0
    normalized = (generated_mean - target_mean) / target_std.clamp_min(minimum_scale)
    return normalized.square()[active].mean() if bool(active.any()) else values.sum() * 0.0


def _masked_covariance_loss(
    values: torch.Tensor,
    valid: torch.Tensor,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
    target_correlation: torch.Tensor,
    *,
    minimum_scale: float = 0.05,
) -> torch.Tensor:
    if values.shape[0] < 2:
        return values.sum() * 0.0
    scales = target_std.clamp_min(minimum_scale)
    standardized = (values - target_mean) / scales
    weights = valid.to(dtype=values.dtype)
    counts = weights.sum(dim=0)
    generated_mean = (standardized * weights).sum(dim=0) / counts.clamp_min(1.0)
    centered = torch.where(valid, standardized - generated_mean, torch.zeros_like(values))
    pair_counts = weights.T @ weights
    covariance = centered.T @ centered / (pair_counts - 1.0).clamp_min(1.0)
    active = pair_counts > 1.0
    if not bool(active.any()):
        return values.sum() * 0.0
    return (covariance - target_correlation).square()[active].mean()


def _feature_losses(
    features: torch.Tensor,
    whitening: Mapping[str, torch.Tensor],
    requested_dimensions: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    available = int(whitening["components"].shape[1])
    rank_limit = max(1, int(features.shape[0]) - 1)
    requested = available if int(requested_dimensions) <= 0 else int(requested_dimensions)
    dimensions = min(available, requested, rank_limit)
    components = whitening["components"][:, :dimensions].to(
        device=features.device,
        dtype=features.dtype,
    )
    mean = whitening["mean"].to(device=features.device, dtype=features.dtype)
    scales = whitening["scales"][:dimensions].to(
        device=features.device,
        dtype=features.dtype,
    ).clamp_min(1e-6)
    whitened = ((features - mean) @ components) / scales
    mean_loss = whitened.mean(dim=0).square().mean()
    if whitened.shape[0] < 2:
        covariance_loss = whitened.sum() * 0.0
    else:
        centered = whitened - whitened.mean(dim=0, keepdim=True)
        covariance = centered.T @ centered / float(whitened.shape[0] - 1)
        identity = torch.eye(dimensions, device=features.device, dtype=features.dtype)
        covariance_loss = (covariance - identity).square().mean()
    return mean_loss, covariance_loss, dimensions


def texture_guidance_losses(
    x01: torch.Tensor,
    class_masks: torch.Tensor,
    stats: Mapping[str, Any],
    *,
    use_class_variance: bool,
    use_psd_mean: bool,
    use_psd_covariance: bool,
    feature_extractor: torch.nn.Module | None = None,
    inception_domain: str = "highpass",
    inception_pca_dimensions: int = 0,
    class_variance_weight: float = 1.0,
    psd_mean_weight: float = 1.0,
    psd_covariance_weight: float = 0.1,
    inception_mean_weight: float = 0.25,
    inception_covariance_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Build differentiable texture-distribution losses for a clean image batch."""

    config = stats["config"]
    cutoff = float(config["highpass_cutoff"])
    filter_type = str(config["filter_type"])
    transition = float(config["transition"])
    order = int(config["order"])
    min_pixels = int(config.get("minimum_class_pixels", 16))
    total = x01.sum() * 0.0
    diagnostics: dict[str, float | int] = {}

    highpass = None
    if use_class_variance:
        highpass = highpass_residual(
            x01,
            cutoff=cutoff,
            filter_type=filter_type,
            transition=transition,
            order=order,
        )
        values, valid = masked_class_log_rms(
            highpass,
            class_masks,
            min_pixels=min_pixels,
        )
        target = stats["class_highpass"]
        loss = _masked_mean_loss(
            values,
            valid,
            target["mean"].to(values),
            target["std"].to(values),
        )
        total = total + float(class_variance_weight) * loss
        diagnostics["class_variance_loss"] = float(loss.detach().item())

    if use_psd_mean or use_psd_covariance:
        values, valid = class_psd_log_rms(
            x01,
            class_masks,
            config["psd_band_edges"],
            filter_type=filter_type,
            transition=transition,
            order=order,
            min_pixels=min_pixels,
        )
        values = values.flatten(1)
        valid = valid.flatten(1)
        target = stats["class_psd"]
        if use_psd_mean:
            loss = _masked_mean_loss(
                values,
                valid,
                target["mean"].to(values),
                target["std"].to(values),
            )
            total = total + float(psd_mean_weight) * loss
            diagnostics["psd_mean_loss"] = float(loss.detach().item())
        if use_psd_covariance:
            loss = _masked_covariance_loss(
                values,
                valid,
                target["mean"].to(values),
                target["std"].to(values),
                target["correlation"].to(values),
            )
            total = total + float(psd_covariance_weight) * loss
            diagnostics["psd_covariance_loss"] = float(loss.detach().item())

    if feature_extractor is not None:
        domains = ("full", "highpass") if inception_domain == "both" else (inception_domain,)
        mean_losses = []
        covariance_losses = []
        dimensions_used = []
        for domain in domains:
            if domain == "full":
                feature_input = x01.clamp(0.0, 1.0)
            elif domain == "highpass":
                feature_input = highpass_feature_view(
                    x01,
                    cutoff=cutoff,
                    filter_type=filter_type,
                    transition=transition,
                    order=order,
                )
            else:
                raise ValueError(f"Unknown Inception guidance domain: {domain}")
            features = feature_extractor(feature_input)
            if isinstance(features, tuple):
                features = features[0]
            mean_loss, covariance_loss, dimensions = _feature_losses(
                features,
                stats["inception"][domain],
                inception_pca_dimensions,
            )
            mean_losses.append(mean_loss)
            covariance_losses.append(covariance_loss)
            dimensions_used.append(dimensions)
        mean_loss = torch.stack(mean_losses).mean()
        covariance_loss = torch.stack(covariance_losses).mean()
        total = total + float(inception_mean_weight) * mean_loss
        total = total + float(inception_covariance_weight) * covariance_loss
        diagnostics["inception_mean_loss"] = float(mean_loss.detach().item())
        diagnostics["inception_covariance_loss"] = float(covariance_loss.detach().item())
        diagnostics["inception_pca_dimensions"] = int(min(dimensions_used))

    diagnostics["total_texture_loss"] = float(total.detach().item())
    return total, diagnostics
