"""Fixed-size MMD windows initialized from calibrated unconditional features."""
import json
import math

import torch

from sf_flow.core.mmd_projection import FeatureMMD, empirical_mmd, polynomial_kernel
from sf_flow.core.mmd_terminal_projection import TerminalMMDController, PairedTerminalMMDController


class RollingFeatureMMD(FeatureMMD):
    """Use the newest K-B completed/initial features and B differentiable features.

    The full generated history is retained for output numbering and final-cohort
    auditing. Only its newest K-B entries participate in each rolling constraint.
    Unconditional features fill any missing entries, without consuming noise RNG.
    """
    history_mode = 'rolling'

    def __init__(self, extractor, cache, device, unconditional_features,
                 cohort_size=500, chunk_size=1):
        super().__init__(extractor, cache, device, chunk_size)
        if not isinstance(cohort_size, int) or not 1 <= cohort_size <= len(self.limits):
            raise ValueError('Rolling cohort size must have a calibrated threshold')
        seed = unconditional_features.detach().to(device=device, dtype=torch.float64)
        if (seed.ndim != 2 or seed.shape != (len(self.limits), self.reference.shape[1])
                or not bool(torch.isfinite(seed).all())):
            raise ValueError('Require the complete finite calibrated unconditional feature tensor')
        # The full-prefix statistic is permutation invariant. Reject mismatched
        # features/references instead of silently using an unrelated baseline.
        baseline = empirical_mmd(seed, self.reference).clamp_min(1e-10)
        if not torch.allclose(baseline, self.limits[-1], rtol=1e-5, atol=1e-10):
            raise ValueError('Unconditional features do not reproduce the cached full-cohort MMD bound')
        self.cohort_size = cohort_size
        self.register_buffer('unconditional', seed[:cohort_size])
        self._window_key = None

    @torch.no_grad()
    def window(self, batch_size):
        if not 1 <= batch_size <= self.cohort_size:
            raise ValueError('Active batch must fit in the rolling cohort')
        key = (len(self.history), batch_size)
        if key != self._window_key:
            needed = self.cohort_size - batch_size
            combined = torch.cat([self.unconditional, self.history])
            self.window_history = combined[-needed:] if needed else combined[:0]
            self.window_within = polynomial_kernel(self.window_history, self.window_history).sum()
            self.window_reference = polynomial_kernel(self.window_history, self.reference).sum()
            self._window_key = key
        return self.window_history

    def distance(self, current):
        history = self.window(len(current))
        within = (self.window_within + polynomial_kernel(current, current).sum()
                  + 2 * polynomial_kernel(current, history).sum())
        cross = self.window_reference + polynomial_kernel(current, self.reference).sum()
        n = self.cohort_size
        return (within / n**2 + self.reference_term
                - 2 * cross / (n * len(self.reference))).clamp_min(0).float()

    def limit(self, batch_size, factor):
        if not 1 <= batch_size <= self.cohort_size or not math.isfinite(factor) or factor <= 0:
            raise ValueError('Invalid rolling MMD batch size or threshold factor')
        return float(self.limits[self.cohort_size - 1]) * factor

    @torch.no_grad()
    def remember(self, images):
        encoded = (((images.clamp(-1, 1) + 1) * 127.5).add(.5).floor().clamp(0, 255) / 127.5 - 1)
        current = self.features(encoded).detach()
        self.completed_window_mmd = float(self.distance(current))
        within = polynomial_kernel(current, current).sum()
        if len(self.history):
            within += 2 * polynomial_kernel(current, self.history).sum()
        self.history_within_sum.add_(within)
        self.history_reference_sum.add_(polynomial_kernel(current, self.reference).sum())
        self.history = torch.cat([self.history, current])
        self._window_key = None


class RollingHistoryMixin:
    def on_sample_complete(self, images):
        if self.active_batch_size != len(images):
            raise ValueError('Completed batch differs from rolling active batch')
        # Cache returned terminal outputs even when also saving pre-terminal pairs.
        self.fidelity.remember(images)
        if hasattr(self, 'baseline_output'):
            self.baseline_output = None
        if hasattr(self, 'memory_trace'):
            n = len(self.fidelity.history)
            generated_mmd = (self.fidelity.history_within_sum / n**2
                             + self.fidelity.reference_term
                             - 2 * self.fidelity.history_reference_sum / (n * len(self.fidelity.reference)))
            with self.memory_trace.open('a') as stream:
                stream.write(json.dumps(dict(
                    completed_images=n, window_count=self.fidelity.cohort_size,
                    mmd_squared=self.fidelity.completed_window_mmd,
                    generated_prefix_mmd_squared=float(generated_mmd.clamp_min(0)),
                    fidelity_limit=self.fidelity_limit,
                    scope='fixed rolling cohort; history uses encoded final corrected outputs'),
                    allow_nan=False) + '\n')


class RollingTerminalMMDController(RollingHistoryMixin, TerminalMMDController):
    pass


class RollingPairedTerminalMMDController(RollingHistoryMixin, PairedTerminalMMDController):
    """Save before/after pairs, but let corrected outputs influence future batches."""
