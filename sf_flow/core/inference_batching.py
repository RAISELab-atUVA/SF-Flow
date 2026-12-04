"""Bound UNet forward memory while preserving the full sampling batch."""

import torch
from torch import nn


class AutoMicrobatchModel(nn.Module):
    """Retry CUDA OOMs with smaller forward batches, retaining sample order."""

    def __init__(self, model, batch_size):
        super().__init__()
        self.model = model
        self.max_batch_size = int(batch_size)

    def forward(self, x, t):
        count = x.shape[0]
        if count > self.max_batch_size:
            size = self.max_batch_size
            return torch.cat([
                self(x[start:start + size], t[start:start + size])
                for start in range(0, count, size)
            ], dim=0)
        try:
            return self.model(x, t)
        except torch.cuda.OutOfMemoryError:
            if count == 1:
                raise
            self.max_batch_size = max(1, count // 2)
        # Leave the exception scope so failed forward tensors can be released.
        torch.cuda.empty_cache()
        print(
            f"CUDA OOM: reducing model forward batch to {self.max_batch_size}; "
            "the sampling batch and initial noise remain unchanged.",
            flush=True,
        )
        return self(x, t)
