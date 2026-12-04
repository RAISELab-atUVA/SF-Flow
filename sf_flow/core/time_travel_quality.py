"""Online quality score for FID/SSIM-controlled Time-Travel sampling.

True FID is a distribution statistic and is therefore unavailable for one
sample inside the ODE loop.  The calibration used here is deliberately
decomposable: a ridge model is fitted on cohort means of Inception features
and squared features.  Its per-image outputs average to the fitted cohort FID.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def structural_similarity_per_image(
    images: torch.Tensor,
    references: torch.Tensor,
    *,
    data_range: float = 1.0,
    window_size: int = 7,
    k1: float = 0.01,
    k2: float = 0.03,
) -> torch.Tensor:
    """Match skimage's default grayscale SSIM and retain one value per image."""

    if images.shape != references.shape:
        raise ValueError(
            f"SSIM inputs must have the same shape, got {images.shape} and "
            f"{references.shape}."
        )
    if images.ndim != 4:
        raise ValueError("SSIM inputs must have shape [batch, channels, height, width].")
    if window_size <= 1 or window_size % 2 == 0:
        raise ValueError("SSIM window_size must be an odd integer greater than one.")
    if min(images.shape[-2:]) < window_size:
        raise ValueError("SSIM inputs are smaller than the requested window.")

    images = images.float()
    references = references.float()
    pool = lambda value: F.avg_pool2d(value, window_size, stride=1)
    mean_x = pool(images)
    mean_y = pool(references)
    mean_x_sq = mean_x.square()
    mean_y_sq = mean_y.square()
    mean_xy = mean_x * mean_y

    covariance_norm = float(window_size * window_size) / float(
        window_size * window_size - 1
    )
    variance_x = covariance_norm * (pool(images.square()) - mean_x_sq)
    variance_y = covariance_norm * (pool(references.square()) - mean_y_sq)
    covariance_xy = covariance_norm * (pool(images * references) - mean_xy)
    c1 = (float(k1) * float(data_range)) ** 2
    c2 = (float(k2) * float(data_range)) ** 2
    numerator = (2.0 * mean_xy + c1) * (2.0 * covariance_xy + c2)
    denominator = (mean_x_sq + mean_y_sq + c1) * (
        variance_x + variance_y + c2
    )
    score_map = numerator / denominator.clamp_min(torch.finfo(images.dtype).eps)
    return score_map.flatten(1).mean(dim=1)


class FIDSSIMTimeTravelScorer:
    """Compute a decomposable FID proxy, optionally combined with paired SSIM."""

    def __init__(
        self,
        feature_extractor,
        calibration_path,
        *,
        ssim_weight: float = 10.0,
        ssim_window_size: int = 7,
        score_mode: str = "fid_ssim",
        device=None,
    ):
        if score_mode not in {"fid", "fid_ssim"}:
            raise ValueError("score_mode must be 'fid' or 'fid_ssim'.")
        calibration_path = Path(calibration_path).expanduser().resolve()
        if not calibration_path.is_file():
            raise FileNotFoundError(
                f"Time-Travel FID calibration does not exist: {calibration_path}"
            )
        data = np.load(calibration_path, allow_pickle=False)
        required = {"moment_center", "moment_scale", "coefficient", "intercept"}
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(
                f"FID calibration {calibration_path} is missing: {', '.join(missing)}"
            )

        center = np.asarray(data["moment_center"], dtype=np.float32)
        scale = np.asarray(data["moment_scale"], dtype=np.float32)
        coefficient = np.asarray(data["coefficient"], dtype=np.float32)
        if center.ndim != 1 or center.shape != scale.shape or center.shape != coefficient.shape:
            raise ValueError("FID calibration vectors must be one-dimensional and equal-sized.")
        if center.size % 2:
            raise ValueError("FID calibration must contain first and second feature moments.")
        if not np.all(np.isfinite(center)) or not np.all(np.isfinite(scale)):
            raise ValueError("FID calibration normalization contains non-finite values.")
        if np.any(scale <= 0.0) or not np.all(np.isfinite(coefficient)):
            raise ValueError("FID calibration scale/coefficients are invalid.")

        if device is None:
            try:
                device = next(feature_extractor.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        self.device = torch.device(device)
        self.feature_extractor = feature_extractor.to(self.device).eval()
        for parameter in self.feature_extractor.parameters():
            parameter.requires_grad_(False)
        self.moment_center = torch.from_numpy(center).to(self.device)
        self.moment_scale = torch.from_numpy(scale).to(self.device)
        self.coefficient = torch.from_numpy(coefficient).to(self.device)
        self.intercept = float(np.asarray(data["intercept"]).item())
        self.feature_dimensions = center.size // 2
        self.ssim_weight = float(ssim_weight)
        self.ssim_window_size = int(ssim_window_size)
        self.score_mode = score_mode
        self.metric_name = (
            "fid_proxy"
            if score_mode == "fid"
            else "fid_proxy_minus_weighted_ssim"
        )
        self.calibration_path = calibration_path
        self.calibration_protocol = (
            str(np.asarray(data["protocol"]).item())
            if "protocol" in data.files
            else "inception_first_second_moment_ridge"
        )

    @torch.no_grad()
    def __call__(
        self,
        images_minus1_1: torch.Tensor,
        references_minus1_1: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if references_minus1_1 is None:
            raise ValueError("FID/SSIM Time-Travel scoring requires paired simulated images.")
        images_01 = (0.5 * (images_minus1_1.float() + 1.0)).clamp(0.0, 1.0)
        references_01 = (
            0.5 * (references_minus1_1.float() + 1.0)
        ).clamp(0.0, 1.0)
        features = self.feature_extractor(images_01)
        if isinstance(features, (tuple, list)):
            features = features[0]
        features = features.flatten(1).float()
        if features.shape[1] != self.feature_dimensions:
            raise ValueError(
                f"Calibration expects {self.feature_dimensions} Inception features, "
                f"extractor returned {features.shape[1]}."
            )

        image_moments = torch.cat((features, features.square()), dim=1)
        fid_proxy = (
            ((image_moments - self.moment_center) / self.moment_scale)
            * self.coefficient
        ).sum(dim=1) + self.intercept
        ssim = structural_similarity_per_image(
            images_01,
            references_01,
            window_size=self.ssim_window_size,
        )
        control_score = (
            fid_proxy
            if self.score_mode == "fid"
            else fid_proxy - self.ssim_weight * ssim
        )
        if not bool(torch.isfinite(control_score).all()):
            raise FloatingPointError("FID/SSIM Time-Travel score became non-finite.")
        return {
            "score": control_score,
            "fid_proxy": fid_proxy,
            "ssim": ssim,
        }
