import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(channels):
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def timestep_embedding(timesteps, dim, max_period=10000):
    """Create sinusoidal embeddings for continuous timesteps."""

    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
        / max(half, 1)
    )
    args = timesteps.float()[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(_num_groups(out_channels), out_channels)
        self.dropout = nn.Dropout(float(dropout))
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x, time_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(time_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.op(x)


class FlowUNet(nn.Module):
    """U-Net velocity field v_theta(x_t, t) for flow matching."""

    def __init__(
        self,
        in_channels=1,
        base_channels=64,
        channel_mults=(1, 2, 4, 4),
        num_res_blocks=2,
        dropout=0.0,
    ):
        super().__init__()
        if num_res_blocks < 1:
            raise ValueError("num_res_blocks must be at least 1")

        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        self.channel_mults = tuple(int(v) for v in channel_mults)
        self.num_res_blocks = int(num_res_blocks)
        self.dropout = float(dropout)

        time_dim = self.base_channels * 4
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(self.base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.init_conv = nn.Conv2d(self.in_channels, self.base_channels, kernel_size=3, padding=1)

        self.downs = nn.ModuleList()
        skip_channels = []
        current_channels = self.base_channels
        for level, mult in enumerate(self.channel_mults):
            out_channels = self.base_channels * mult
            blocks = []
            for block_idx in range(self.num_res_blocks):
                block_in = current_channels if block_idx == 0 else out_channels
                blocks.append(ResBlock(block_in, out_channels, time_dim, self.dropout))
            current_channels = out_channels
            skip_channels.append(current_channels)
            down = Downsample(current_channels) if level < len(self.channel_mults) - 1 else nn.Identity()
            self.downs.append(nn.ModuleDict({"blocks": nn.ModuleList(blocks), "down": down}))

        self.mid = nn.ModuleList(
            [
                ResBlock(current_channels, current_channels, time_dim, self.dropout),
                ResBlock(current_channels, current_channels, time_dim, self.dropout),
            ]
        )

        self.ups = nn.ModuleList()
        for level, skip_ch in reversed(list(enumerate(skip_channels))):
            out_channels = skip_ch
            blocks = [ResBlock(current_channels + skip_ch, out_channels, time_dim, self.dropout)]
            for _ in range(self.num_res_blocks - 1):
                blocks.append(ResBlock(out_channels, out_channels, time_dim, self.dropout))
            current_channels = out_channels
            up = Upsample(current_channels) if level > 0 else nn.Identity()
            self.ups.append(nn.ModuleDict({"blocks": nn.ModuleList(blocks), "up": up}))

        self.out_norm = nn.GroupNorm(_num_groups(current_channels), current_channels)
        self.out_conv = nn.Conv2d(current_channels, self.in_channels, kernel_size=3, padding=1)

    def forward(self, x, t):
        if t.ndim == 0:
            t = t[None].repeat(x.shape[0])
        if t.ndim == 2 and t.shape[1] == 1:
            t = t[:, 0]
        if t.shape[0] != x.shape[0]:
            raise ValueError(f"t batch {t.shape[0]} does not match x batch {x.shape[0]}")

        time_emb = timestep_embedding(t * 1000.0, self.base_channels)
        time_emb = self.time_mlp(time_emb)

        h = self.init_conv(x)
        skips = []
        for level in self.downs:
            for block in level["blocks"]:
                h = block(h, time_emb)
            skips.append(h)
            h = level["down"](h)

        for block in self.mid:
            h = block(h, time_emb)

        for level in self.ups:
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            for block in level["blocks"]:
                h = block(h, time_emb)
            h = level["up"](h)

        return self.out_conv(F.silu(self.out_norm(h)))

