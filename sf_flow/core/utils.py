import json
import math
import os
import random
import shutil
import uuid
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_int_tuple(value):
    if isinstance(value, (tuple, list)):
        return tuple(int(v) for v in value)
    return tuple(int(v.strip()) for v in str(value).split(",") if v.strip())


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def save_image_grids(
    images,
    grid_dir,
    grid_filename="sample_grid.png",
    nrow=4,
    images_per_file=16,
    drop_incomplete=False,
):
    """Save tensors as one or more image grids."""

    if not images:
        return []

    grid_dir = Path(grid_dir)
    grid_dir.mkdir(parents=True, exist_ok=True)

    images_per_file = int(images_per_file)
    if images_per_file <= 0:
        images_per_file = len(images)
    nrow = int(nrow)
    if nrow <= 0:
        raise ValueError("grid nrow must be positive")

    filename = Path(grid_filename)
    suffix = filename.suffix or ".png"
    stem = filename.stem or "sample_grid"
    multi_grid = len(images) > images_per_file

    saved_paths = []
    grid_index = 0
    for start in range(0, len(images), images_per_file):
        chunk = images[start:start + images_per_file]
        if drop_incomplete and len(chunk) < images_per_file:
            break

        chunk_nrow = nrow
        if len(chunk) < images_per_file:
            chunk_nrow = max(1, int(math.ceil(math.sqrt(len(chunk)))))

        if multi_grid:
            out_name = f"{stem}_{grid_index:04d}{suffix}"
        else:
            out_name = f"{stem}{suffix}"

        path = grid_dir / out_name
        save_image(torch.stack(chunk, dim=0), path, nrow=chunk_nrow)
        saved_paths.append(path)
        grid_index += 1

    return saved_paths


def save_checkpoint(path, model, optimizer, scaler, ema, args, epoch, global_step, metrics=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "ema": ema.state_dict() if ema is not None else None,
        "args": vars(args) if hasattr(args, "__dict__") else args,
        "epoch": int(epoch),
        "global_step": int(global_step),
    }
    if metrics is not None:
        checkpoint["metrics"] = metrics

    # Write to a new inode and replace the destination atomically. Besides
    # protecting checkpoints from partial writes, this allows immutable best
    # checkpoint aliases to use hard links without a later save truncating all
    # names that reference the same inode.
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(checkpoint, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def replace_with_link_or_copy(source, destination):
    """Atomically replace destination with a hard link, or a copied fallback."""

    source = Path(source)
    destination = Path(destination)
    if source == destination:
        return
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint alias source does not exist: {source}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        try:
            os.link(source, temp_path)
        except OSError:
            shutil.copy2(source, temp_path)
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)


def torch_load_checkpoint(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_checkpoint(path, model, optimizer=None, scaler=None, ema=None, map_location="cpu"):
    checkpoint = torch_load_checkpoint(path, map_location=map_location)
    model.load_state_dict(checkpoint["model"], strict=True)
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    if ema is not None and checkpoint.get("ema") is not None:
        ema.load_state_dict(checkpoint["ema"])
    return checkpoint
