from pathlib import Path

import numpy as np
from PIL import Image
import torch


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def freedman_diaconis_num_bins(values, value_min=0.0, value_max=1.0, min_bins=32, max_bins=512):
    """Estimate histogram bin count from data with the Freedman-Diaconis rule."""

    if not torch.is_tensor(values):
        values = torch.as_tensor(values)

    x = values.detach().reshape(-1).float()
    x = x[torch.isfinite(x)]

    if x.numel() < 2:
        return int(min_bins)

    q1 = torch.quantile(x, 0.25)
    q3 = torch.quantile(x, 0.75)
    iqr = float((q3 - q1).item())
    n = int(x.numel())

    data_range = float(value_max - value_min)
    if data_range <= 0:
        data_range = float((x.max() - x.min()).item())
    if data_range <= 0:
        return int(min_bins)

    if iqr > 0:
        bin_width = 2.0 * iqr * (n ** (-1.0 / 3.0))
    else:
        bin_width = data_range / float(min_bins)

    if bin_width <= 0:
        return int(min_bins)

    num_bins = int(np.ceil(data_range / bin_width))
    return int(np.clip(num_bins, min_bins, max_bins))


def kernel_functions(z, kernel="gaussian"):
    """Compute unnormalized kernel values."""

    kernel = str(kernel).lower()
    if kernel == "gaussian":
        return torch.exp(-0.5 * (z ** 2))
    if kernel == "laplace":
        return torch.exp(-torch.abs(z))
    if kernel == "cauchy":
        return 1.0 / (1.0 + z ** 2)
    if kernel == "epanechnikov":
        return torch.clamp(1.0 - z ** 2, min=0.0)
    if kernel == "tophat":
        return (torch.abs(z) <= 1.0).float()
    raise ValueError(
        f"Unknown kernel '{kernel}'. Choose from: gaussian, laplace, cauchy, epanechnikov, tophat"
    )


def build_target_distributions(means, sigmas, num_bins=256, device="cuda", kernel="gaussian", eps=1e-8):
    """Build class-conditional target distributions from means and sigmas.

    Args:
        means: Target intensities for each class in [0, 1].
        sigmas: Kernel scales for each class.
        num_bins: Number of histogram bins.
        device: Torch device for the returned tensor.
        kernel: One of gaussian, laplace, cauchy, epanechnikov, or tophat.
        eps: Small value used to avoid zero-probability rows.

    Returns:
        Tensor with shape [num_classes, num_bins].
    """

    means = torch.as_tensor(means, dtype=torch.float32, device=device).reshape(-1, 1)
    sigmas = torch.as_tensor(sigmas, dtype=torch.float32, device=device).reshape(-1, 1)
    if means.shape[0] != sigmas.shape[0]:
        raise ValueError(f"means and sigmas must have the same length, got {means.shape[0]} and {sigmas.shape[0]}")

    num_bins = int(num_bins)
    if num_bins <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins}")

    bins = torch.linspace(0.0, 1.0, num_bins, device=device)
    z = (bins.unsqueeze(0) - means) / sigmas.clamp_min(eps)
    distributions = kernel_functions(z, kernel=kernel)

    row_sums = distributions.sum(dim=1, keepdim=True)
    empty_rows = row_sums.squeeze(1) <= eps
    if empty_rows.any():
        distributions[empty_rows] = eps
        row_sums = distributions.sum(dim=1, keepdim=True)

    distributions = distributions / row_sums.clamp_min(eps)
    distributions = distributions + eps
    return distributions / distributions.sum(dim=1, keepdim=True)


def _list_image_files(folder):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Directory does not exist: {folder}")
    return sorted(
        path
        for path in folder.glob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _find_matching_image(image_dir, stem):
    for extension in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{extension}"
        if candidate.exists():
            return candidate
    return None


def _decode_mask_to_class_indices(mask, num_classes):
    """Decode nearest-neighbor grayscale masks into class-index masks."""

    mask = np.asarray(mask, dtype=np.float32)
    if num_classes <= 1:
        return np.zeros(mask.shape, dtype=np.int64)

    max_value = float(np.nanmax(mask)) if mask.size else 0.0
    if max_value <= max(num_classes - 1, 1):
        decoded = np.rint(mask).astype(np.int64)
    else:
        decoded = np.rint(mask / 255.0 * float(num_classes - 1)).astype(np.int64)

    return np.clip(decoded, 0, num_classes - 1)


def build_empirical_target_distributions(
    target_image_dir,
    target_mask_dir,
    num_classes,
    num_bins=256,
    image_size=128,
    device="cuda",
    eps=1e-8,
):
    """Build empirical class-conditional target distributions from image/mask pairs.

    The mask decoder handles both class-index masks such as 0, 1, 2, 3 and
    grayscale-encoded masks such as 0, 85, 170, 255. Images and masks are
    matched by filename stem.
    """

    image_dir = Path(target_image_dir)
    mask_dir = Path(target_mask_dir)
    mask_files = _list_image_files(mask_dir)
    if not mask_files:
        raise ValueError(f"No mask files found in {mask_dir}")

    num_classes = int(num_classes)
    num_bins = int(num_bins)
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")
    if num_bins <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins}")

    hist = np.zeros((num_classes, num_bins), dtype=np.float64)
    valid_pairs = 0

    for mask_path in mask_files:
        image_path = _find_matching_image(image_dir, mask_path.stem)
        if image_path is None:
            continue

        with Image.open(image_path) as image:
            image = image.convert("L").resize((image_size, image_size), Image.BILINEAR)
            image_np = np.asarray(image, dtype=np.float32) / 255.0

        with Image.open(mask_path) as mask:
            mask = mask.convert("L").resize((image_size, image_size), Image.NEAREST)
            mask_np = _decode_mask_to_class_indices(mask, num_classes)

        for class_idx in range(num_classes):
            values = image_np[mask_np == class_idx]
            if values.size == 0:
                continue
            counts, _ = np.histogram(values, bins=num_bins, range=(0.0, 1.0))
            hist[class_idx] += counts

        valid_pairs += 1

    if valid_pairs == 0:
        raise ValueError(f"No matching image/mask pairs found between {image_dir} and {mask_dir}")

    for class_idx in range(num_classes):
        if hist[class_idx].sum() <= 0:
            hist[class_idx] = 1.0 / float(num_bins)
        else:
            hist[class_idx] = hist[class_idx] / hist[class_idx].sum()

    distributions = torch.as_tensor(hist, dtype=torch.float32, device=device)
    distributions = distributions + float(eps)
    return distributions / distributions.sum(dim=1, keepdim=True)


__all__ = [
    "freedman_diaconis_num_bins",
    "kernel_functions",
    "build_target_distributions",
    "build_empirical_target_distributions",
]
