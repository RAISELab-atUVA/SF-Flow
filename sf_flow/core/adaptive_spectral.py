"""Minimum-distance projection onto an RMS low-pass residual ball.

The cutoff is fixed. Each image gets its own KKT multiplier (lambda), found
without model evaluations. Tolerances use the model's [-1, 1] intensity scale.
"""
import json
import math
from pathlib import Path

import torch


def _spectral_energy(spectrum, shape):
    # Parseval with the conjugate frequencies omitted by rfft2 restored.
    weights = spectrum.real.new_full((shape[-1] // 2 + 1,), 2)
    weights[0] = 1
    if shape[-1] % 2 == 0:
        weights[-1] = 1
    return (spectrum.abs().square() * weights).flatten(1).sum(1) / math.prod(shape[1:])


@torch.no_grad()
def residual_ball_projection(anchor, target, response, epsilon, iterations=40):
    """Return the constrained minimizer and per-image diagnostics.

    Minimize ||z-anchor||² subject to RMS(L(z-target)) <= epsilon. A positive
    epsilon is required; exact zero residual is a separate hard projection.
    The upper (feasible) bisection bracket is used for the returned solution.
    """
    if anchor.ndim != 4 or target.shape != anchor.shape:
        raise ValueError("Expected matching BCHW anchor and target")
    dtype = torch.float64 if anchor.dtype == torch.float64 else torch.float32
    x, y = anchor.to(dtype), target.to(device=anchor.device, dtype=dtype)
    h = response.to(device=x.device, dtype=dtype)
    if h.shape[-2:] != (x.shape[-2], x.shape[-1] // 2 + 1):
        raise ValueError("Response does not match the rfft2 shape")
    eps = torch.as_tensor(epsilon, device=x.device, dtype=dtype).expand(x.shape[0])
    if not bool(torch.isfinite(eps).all()) or bool((eps <= 0).any()):
        raise ValueError("epsilon must be positive and finite")
    if not bool(torch.isfinite(x).all() & torch.isfinite(y).all() & torch.isfinite(h).all()):
        raise ValueError("Projection inputs must be finite")
    a = torch.fft.rfft2(x, norm="ortho")
    b = torch.fft.rfft2(y, norm="ortho")
    difference = a - b
    h2 = h.square()
    weighted = h * difference

    def residual(lam):
        return _spectral_energy(weighted / (1 + lam[:, None, None, None] * h2), x.shape).sqrt()

    low = torch.zeros_like(eps)
    before = residual(low)
    active = before > eps
    high = torch.ones_like(eps)
    for _ in range(100):
        too_small = active & (residual(high) > eps)
        if not bool(too_small.any()):
            break
        high = torch.where(too_small, high * 2, high)
    else:
        raise RuntimeError("Could not bracket the residual constraint")
    for _ in range(iterations):
        mid = (low + high) / 2
        too_small = residual(mid) > eps
        low = torch.where(too_small, mid, low)
        high = torch.where(too_small, high, mid)
    lam = torch.where(active, high, torch.zeros_like(high))
    penalty = lam[:, None, None, None] * h2
    # Difference form avoids cancellation of the anchor's high frequencies.
    z = x + torch.fft.irfft2(-penalty / (1 + penalty) * difference,
                           s=x.shape[-2:], norm="ortho")
    z = torch.where(active[:, None, None, None], z, x).to(anchor.dtype)
    # Independently measure the returned spatial tensor, including FFT rounding.
    after = _spectral_energy(h * torch.fft.rfft2(z.to(dtype) - y, norm="ortho"), x.shape).sqrt()
    if bool((after > eps + 2e-6).any()):
        raise RuntimeError("Returned projection violates the residual tolerance")
    return z, dict(penalty_lambda=lam, epsilon=eps, residual_before=before,
                   residual_after=after,
                   correction_rms=(z.to(dtype) - x).square().flatten(1).mean(1).sqrt())


class ResidualBudgetController:
    """Anchor the final budget once; optionally tighten linearly across events."""
    def __init__(self, response, ratio=None, schedule="constant", start_t=None, end_t=None,
                 epsilon_final=None, epsilon_start=None):
        if (ratio is None) == (epsilon_final is None):
            raise ValueError("Specify exactly one of residual ratio or absolute epsilon_final")
        if ratio is not None and (not math.isfinite(ratio) or not 0 < ratio <= 1):
            raise ValueError("residual ratio must be in (0, 1]")
        if epsilon_final is not None:
            if not math.isfinite(epsilon_final) or epsilon_final <= 0:
                raise ValueError("Absolute epsilon_final must be positive and finite")
            if schedule == "linear" and (epsilon_start is None or
                    not math.isfinite(epsilon_start) or epsilon_start < epsilon_final):
                raise ValueError("Absolute linear schedule requires epsilon_start >= epsilon_final")
        if epsilon_start is not None and (epsilon_final is None or schedule != "linear"):
            raise ValueError("epsilon_start requires an absolute linear schedule")
        if schedule not in ("constant", "linear"):
            raise ValueError("Unknown residual schedule")
        if schedule == "linear" and (
            start_t is None or end_t is None or not math.isfinite(start_t)
            or not math.isfinite(end_t) or end_t <= start_t
        ):
            raise ValueError("Linear residual schedule requires finite start_t < end_t")
        self.response, self.ratio = response, ratio
        self.absolute_final, self.absolute_start = epsilon_final, epsilon_start
        self.schedule, self.start_t, self.end_t = schedule, start_t, end_t
        self.initial_residual = None
        self.epsilon_final = None
        self.epsilon = None
        self.events = []

    def budget(self, anchor, target, t):
        """Return this event's budget without changing the image."""
        if self.initial_residual is None:
            dtype = torch.float64 if anchor.dtype == torch.float64 else torch.float32
            diff = torch.fft.rfft2(anchor.to(dtype) - target.to(dtype), norm="ortho")
            initial = _spectral_energy(self.response * diff, anchor.shape).sqrt()
            self.initial_residual = initial.detach()
            # A near-zero residual needs no correction; avoid a singular lambda.
            self.epsilon_final = ((self.ratio * initial).clamp_min(1e-8).detach()
                                  if self.absolute_final is None else
                                  torch.full_like(initial, self.absolute_final))
        progress = 1.0 if self.schedule == "constant" else min(
            1.0, max(0.0, (float(t) - self.start_t) / (self.end_t - self.start_t)))
        start = (self.initial_residual if self.absolute_final is None else
                 torch.full_like(self.initial_residual, self.absolute_start or self.absolute_final))
        self.epsilon = ((1.0 - progress) * start
                        + progress * self.epsilon_final).clamp_min(1e-8)
        return self.epsilon, progress

    def project(self, anchor, target, step_index, t):
        _, progress = self.budget(anchor, target, t)
        projected, values = residual_ball_projection(anchor, target, self.response, self.epsilon)
        values.update(initial_residual=self.initial_residual, epsilon_final=self.epsilon_final,
                      schedule_progress=torch.full_like(self.epsilon, progress))
        self.events.append((step_index, t, {key: value.detach().cpu().tolist()
                                           for key, value in values.items()}))
        return projected

    def save(self, path, sample_names, batch_index):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            for step, t, values in self.events:
                for i in range(len(values["epsilon"])):
                    row = dict(batch_index=batch_index, sample_index=i,
                               sample_name=str(sample_names[i]) if sample_names is not None else None,
                               step=step, t=t, residual_ratio=self.ratio,
                               residual_schedule=self.schedule,
                               budget_mode="absolute" if self.absolute_final is not None else "relative")
                    row.update({key: value[i] for key, value in values.items()})
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
