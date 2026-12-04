"""Differentiable polynomial MMD with a detached history of completed images.

Uses the diagonal-including empirical MMD² (V-statistic), not unbiased KID.
The current image is optimized; previous completed-image features stay fixed.
"""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from sf_flow.core.primal_dual_projection import TwoConstraintController


def polynomial_kernel(x, y):
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError('Expected two feature matrices with matching dimensions')
    return (1 + x.double() @ y.double().T / x.shape[1]).pow(3)


def empirical_mmd(features, reference):
    """Nonnegative population-form distance between two empirical measures."""
    return (polynomial_kernel(features, features).mean()
            + polynomial_kernel(reference, reference).mean()
            - 2 * polynomial_kernel(features, reference).mean()).clamp_min(0)


@torch.no_grad()
def calibrate_prefix_limits(unconditional, reference, permutations=25, seed=1234):
    """75th percentile over shuffled unconditional prefixes at each memory size.

The permutations reuse the same unconditional images; they are not independent
replications of a 500-image experiment. Return a separate bound for n=1..N.
"""
    if len(unconditional) < 2 or permutations < 2:
        raise ValueError('Need at least two images and permutations')
    gg = polynomial_kernel(unconditional, unconditional)
    gr = polynomial_kernel(unconditional, reference).mean(1)
    rr = polynomial_kernel(reference, reference).mean()
    generator = torch.Generator(device='cpu').manual_seed(seed)
    count = torch.arange(1, len(unconditional) + 1, device=gg.device, dtype=torch.float64)
    scores = []
    for _ in range(permutations):
        order = torch.randperm(len(unconditional), generator=generator).to(gg.device)
        within = gg[order][:, order].cumsum(0).cumsum(1).diagonal()
        scores.append((within / count.square() + rr - 2 * gr[order].cumsum(0) / count).clamp_min(0))
    scores = torch.stack(scores)
    limits = torch.quantile(scores, .75, dim=0).clamp_min(1e-10)
    if not torch.isfinite(limits).all():
        raise FloatingPointError('Invalid MMD calibration')
    return limits, scores


class FeatureMMD(nn.Module):
    def __init__(self, extractor, cache, device, chunk_size=1):
        super().__init__()
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError('Feature chunk size must be a positive integer')
        if cache.get('metric') != 'poly3_mmd_vstat_full_inception_memory':
            raise ValueError('Wrong MMD reference cache format')
        self.extractor = extractor.to(device).eval().requires_grad_(False)
        ref = cache['reference_features'].to(device).double()
        self.register_buffer('reference', ref)
        self.register_buffer('reference_term', polynomial_kernel(ref, ref).mean())
        self.register_buffer('limits', cache['baseline_limits'].to(device).double())
        self.register_buffer('history', ref.new_empty((0, ref.shape[1])))
        self.register_buffer('history_within_sum', ref.new_zeros(()))
        self.register_buffer('history_reference_sum', ref.new_zeros(()))
        self.chunk_size = chunk_size

    def features(self, images):
        chunks = []
        for part in images.split(self.chunk_size):
            unit = (part + 1) / 2
            features = (checkpoint(self.extractor, unit, use_reentrant=False)
                        if unit.requires_grad else self.extractor(unit))
            chunks.append(features.double())
        return torch.cat(chunks)

    def distance(self, current):
        n = len(self.history) + len(current)
        within = self.history_within_sum + polynomial_kernel(current, current).sum()
        if len(self.history):
            within = within + 2 * polynomial_kernel(current, self.history).sum()
        cross = self.history_reference_sum + polynomial_kernel(current, self.reference).sum()
        return (within / (n * n) + self.reference_term
                - 2 * cross / (n * len(self.reference))).clamp_min(0).float()

    def forward(self, images):
        return self.distance(self.features(images))

    def limit(self, batch_size, factor):
        n = len(self.history) + batch_size
        if not 1 <= n <= len(self.limits) or not math.isfinite(factor) or factor <= 0:
            raise ValueError('MMD batch/memory count or fidelity factor outside calibration')
        return float(self.limits[n - 1]) * factor

    @torch.no_grad()
    def remember(self, images):
        # Match final PNG encoding used for calibration/evaluation.
        encoded = (((images.clamp(-1, 1) + 1) * 127.5).add(.5).floor().clamp(0, 255) / 127.5 - 1)
        current = self.features(encoded).detach()
        within = polynomial_kernel(current, current).sum()
        if len(self.history):
            within = within + 2 * polynomial_kernel(current, self.history).sum()
        self.history_within_sum.add_(within)
        self.history_reference_sum.add_(polynomial_kernel(current, self.reference).sum())
        self.history = torch.cat([self.history, current])


class MMDConstraintController(TwoConstraintController):
    def __init__(self, response, ratio, fidelity, factor, options, **kwargs):
        super().__init__(response, ratio, fidelity, fidelity.limit(1, factor), options, **kwargs)
        self.factor=factor
        self.active_batch_size=None

    def project(self,anchor,target,step_index,t):
        size=len(anchor)
        if self.active_batch_size is not None and self.active_batch_size!=size:
            raise ValueError('Active batch size changed inside a trajectory')
        self.active_batch_size=size
        # Calibrate at the full empirical measure size, including the partial final batch.
        self.fidelity_limit=self.fidelity.limit(size,self.factor)
        return super().project(anchor,target,step_index,t)

    def on_sample_complete(self, images):
        if self.active_batch_size!=len(images):raise ValueError('Completed batch does not match projected batch')
        self.fidelity.remember(images)
        if hasattr(self, 'memory_trace'):
            import json
            n = len(self.fidelity.history)
            value = (self.fidelity.history_within_sum / n**2 + self.fidelity.reference_term
                     - 2 * self.fidelity.history_reference_sum / (n * len(self.fidelity.reference)))
            with self.memory_trace.open('a') as handle:
                handle.write(json.dumps(dict(completed_images=n, mmd_squared=float(value.clamp_min(0)),
                    fidelity_limit=self.fidelity_limit), allow_nan=False)+'\n')

    def save(self, path, sample_names, batch_index):
        from pathlib import Path
        super().save(path, sample_names, batch_index)
        self.memory_trace = Path(path).with_name('mmd_completed_memory.jsonl')
