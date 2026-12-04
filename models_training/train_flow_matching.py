#!/usr/bin/env python
import argparse
import itertools
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision.utils import save_image
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sf_flow.core import EMA, FlowUNet, ImageFolderDataset, sample_flow
from sf_flow.core.utils import (
    load_checkpoint,
    parse_int_tuple,
    replace_with_link_or_copy,
    resolve_device,
    save_checkpoint,
    save_json,
    seed_everything,
    torch_load_checkpoint,
)


DEFAULT_DATA_DIR = (
    "/bigtemp/wjq8vw/Material/XCT_Diffusion/Datasets/XCT_microstructure/"
    "Crop256/trainB"
)
DEFAULT_OUTPUT_DIR = (
    "/bigtemp/wjq8vw/Material/XCT_Diffusion/Datasets/XCT_microstructure/"
    "Crop256/XCT_FlowMatching_runs"
)


def parse_step_cutoffs(value):
    """Parse strictly increasing positive optimizer-step cutoffs."""

    if value is None or value == "":
        return ()
    if isinstance(value, (tuple, list)):
        cutoffs = tuple(int(item) for item in value)
    else:
        try:
            cutoffs = tuple(
                int(item.strip()) for item in str(value).split(",") if item.strip()
            )
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "step cutoffs must be comma-separated integers"
            ) from exc

    if not cutoffs:
        return ()
    if any(cutoff <= 0 for cutoff in cutoffs):
        raise argparse.ArgumentTypeError("step cutoffs must be positive")
    if any(current >= following for current, following in zip(cutoffs, cutoffs[1:])):
        raise argparse.ArgumentTypeError(
            "step cutoffs must be unique and strictly increasing"
        )
    return cutoffs


def build_argparser():
    parser = argparse.ArgumentParser(description="Train a flow-matching model on XCT trainB images.")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--val_data_dir", default="", help="Optional validation image folder.")
    parser.add_argument("--val_split", type=float, default=0.05, help="Validation split from data_dir if val_data_dir is empty. Set 0 to disable validation.")
    parser.add_argument("--val_batches", type=int, default=10, help="Number of validation batches per validation pass. Set 0 to use all validation batches.")
    parser.add_argument("--validate_every", type=int, default=1, help="Validate every N epochs. Set 0 to disable validation.")
    parser.add_argument("--validate_every_steps", type=int, default=0, help="Validate every N optimizer steps. Set 0 to disable step validation.")
    parser.add_argument("--best_min_delta", type=float, default=0.0, help="Minimum validation improvement needed to update best_model.pt.")
    parser.add_argument(
        "--val_objective",
        choices=["velocity_mse", "endpoint_mse"],
        default="velocity_mse",
        help="Validation metric used to select best-model checkpoints.",
    )
    parser.add_argument(
        "--val_deterministic",
        action="store_true",
        help="Use fixed Gaussian noise and a stratified time grid for validation.",
    )
    parser.add_argument(
        "--val_time_steps",
        type=int,
        default=8,
        help="Number of stratified time points for deterministic validation.",
    )
    parser.add_argument(
        "--val_noise_draws",
        type=int,
        default=1,
        help="Fixed Gaussian draws per validation image.",
    )
    parser.add_argument(
        "--val_seed",
        type=int,
        default=12345,
        help="Seed for deterministic validation noise.",
    )
    parser.add_argument(
        "--best_step_cutoffs",
        type=parse_step_cutoffs,
        default=(),
        help=(
            "Optional cumulative strict step limits, for example "
            "50000,100000,150000,200000. Saves best_model_lt_<limit>.pt "
            "using validation results with global_step < limit; empty keeps "
            "the legacy single-best behavior."
        ),
    )
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument(
        "--max_images",
        type=int,
        default=0,
        help="Maximum images selected from data_dir before validation splitting; 0 uses all images.",
    )
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--grad_accum_steps", type=int, default=1,
        help="Microbatches per optimizer update; incomplete groups at epoch end are dropped.",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--max_steps", type=int, default=0, help="Stop after this many optimizer steps; 0 disables.")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min_lr", type=float, default=2e-5)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--channel_mults", default="1,2,4,4")
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=5000)
    parser.add_argument("--sample_every", type=int, default=2500)
    parser.add_argument("--preview_samples", type=int, default=16)
    parser.add_argument("--preview_steps", type=int, default=40)
    parser.add_argument("--sampler", choices=["euler", "heun"], default="heun")
    parser.add_argument("--resume", default="", help="Path to a checkpoint to resume.")
    parser.add_argument("--use_wandb", action="store_true", help="Use Weights & Biases logging.")
    parser.add_argument("--wandb_project", default="xct_flow_matching", help="W&B project name.")
    parser.add_argument("--wandb_entity", default="", help="Optional W&B entity or team.")
    parser.add_argument("--wandb_run_name", default="", help="Optional W&B run name.")
    parser.add_argument("--wandb_log_previews", action="store_true", help="Log preview sample grids to W&B.")
    return parser


def set_lr(optimizer, step, args, total_steps):
    if args.warmup_steps > 0 and step < args.warmup_steps:
        lr = args.lr * float(step + 1) / float(args.warmup_steps)
    elif total_steps > args.warmup_steps:
        progress = (step - args.warmup_steps) / max(total_steps - args.warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))
    else:
        lr = args.lr

    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def flow_matching_loss(model, x1):
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device)
    t_view = t[:, None, None, None]
    xt = (1.0 - t_view) * x0 + t_view * x1
    target_velocity = x1 - x0
    predicted_velocity = model(xt, t)
    return F.mse_loss(predicted_velocity, target_velocity)


def accumulation_groups(batches, accumulation_steps):
    """Yield complete groups so every update has the same effective batch size."""
    if accumulation_steps < 1:
        raise ValueError("grad_accum_steps must be positive")
    iterator = iter(batches)
    while True:
        group = list(itertools.islice(iterator, accumulation_steps))
        if len(group) < accumulation_steps:
            return
        yield group


def accumulated_backward(model, batches, device, scaler, amp_enabled):
    """Average image losses across microbatches, retaining one GPU graph at a time."""
    image_count = sum(images.shape[0] for images, _names in batches)
    average_loss = 0.0
    for images, _names in batches:
        images = images.to(device, non_blocking=True)
        weight = images.shape[0] / image_count
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            loss = flow_matching_loss(model, images)
        scaler.scale(loss * weight).backward()
        average_loss += float(loss.detach().item()) * weight
    return average_loss


def flow_matching_validation_losses(model, x1, x0, t):
    """Return velocity error and its induced clean-endpoint error."""

    t_view = t[:, None, None, None]
    xt = (1.0 - t_view) * x0 + t_view * x1
    target_velocity = x1 - x0
    predicted_velocity = model(xt, t)
    predicted_x1 = xt + (1.0 - t_view) * predicted_velocity
    return {
        "velocity_mse": F.mse_loss(predicted_velocity, target_velocity),
        "endpoint_mse": F.mse_loss(predicted_x1, x1),
    }


def select_image_files(image_files, max_images, seed):
    """Return all image files or a deterministic random subset without replacement."""

    image_files = list(image_files)
    if max_images <= 0 or max_images >= len(image_files):
        return image_files

    generator = torch.Generator().manual_seed(int(seed))
    indices = torch.randperm(len(image_files), generator=generator)[:max_images].tolist()
    return [image_files[index] for index in indices]


def make_loader(dataset, args, shuffle, drop_last):
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        persistent_workers=args.num_workers > 0,
    )


def create_train_val_loaders(args):
    train_dataset = ImageFolderDataset(
        image_dir=args.data_dir,
        image_size=args.image_size,
        channels=args.channels,
        recursive=args.recursive,
    )
    total_available = len(train_dataset)
    train_dataset.image_files = select_image_files(
        train_dataset.image_files,
        args.max_images,
        args.seed,
    )
    if len(train_dataset) < total_available:
        print(
            f"Selected {len(train_dataset)} of {total_available} images from "
            f"{args.data_dir} with seed={args.seed}"
        )
    else:
        print(f"Using all {len(train_dataset)} images from {args.data_dir}")

    val_dataset = None
    if args.val_data_dir:
        val_dataset = ImageFolderDataset(
            image_dir=args.val_data_dir,
            image_size=args.image_size,
            channels=args.channels,
            recursive=args.recursive,
        )
    elif args.val_split > 0.0:
        if len(train_dataset) < 2:
            raise ValueError("Need at least two images to create a validation split.")
        val_size = int(round(len(train_dataset) * args.val_split))
        val_size = min(max(val_size, 1), len(train_dataset) - 1)
        train_size = len(train_dataset) - val_size
        generator = torch.Generator().manual_seed(args.seed)
        train_dataset, val_dataset = random_split(
            train_dataset,
            [train_size, val_size],
            generator=generator,
        )

    train_loader = make_loader(train_dataset, args, shuffle=True, drop_last=True)
    val_loader = None
    if val_dataset is not None:
        val_loader = make_loader(val_dataset, args, shuffle=False, drop_last=False)

    return train_dataset, val_dataset, train_loader, val_loader


@torch.no_grad()
def validate(model, dataloader, device, args, ema=None):
    if dataloader is None:
        return None

    was_training = model.training
    model.eval()
    if ema is not None:
        ema.store(model)
        ema.copy_to(model)

    metric_totals = {"velocity_mse": 0.0, "endpoint_mse": 0.0}
    evaluated_examples = 0
    num_batches = 0
    generator = None
    if args.val_deterministic:
        if args.val_time_steps < 1 or args.val_noise_draws < 1:
            raise ValueError("val_time_steps and val_noise_draws must be positive")
        generator = torch.Generator(device="cpu").manual_seed(args.val_seed)
        validation_times = [
            (index + 0.5) / args.val_time_steps
            for index in range(args.val_time_steps)
        ]

    try:
        for images, _names in dataloader:
            images = images.to(device, non_blocking=True)
            batch_size = images.shape[0]
            if args.val_deterministic:
                cases = []
                for _draw in range(args.val_noise_draws):
                    x0 = torch.randn(
                        images.shape,
                        dtype=images.dtype,
                        generator=generator,
                        device="cpu",
                    ).to(device, non_blocking=True)
                    for time_value in validation_times:
                        t = torch.full(
                            (batch_size,),
                            time_value,
                            dtype=images.dtype,
                            device=device,
                        )
                        cases.append((x0, t))
            else:
                cases = [
                    (
                        torch.randn_like(images),
                        torch.rand(batch_size, device=device),
                    )
                ]

            for x0, t in cases:
                losses = flow_matching_validation_losses(model, images, x0, t)
                for metric_name, loss in losses.items():
                    metric_totals[metric_name] += float(loss.item()) * batch_size
                evaluated_examples += batch_size

            num_batches += 1
            if args.val_batches > 0 and num_batches >= args.val_batches:
                break
    finally:
        if ema is not None:
            ema.restore(model)
        if was_training:
            model.train()

    if evaluated_examples == 0:
        return None
    metrics = {
        name: total / evaluated_examples
        for name, total in metric_totals.items()
    }
    metrics["objective"] = metrics[args.val_objective]
    return metrics


def initialize_cutoff_records(step_cutoffs):
    return {
        int(cutoff): {"loss": float("inf"), "global_step": None}
        for cutoff in step_cutoffs
    }


def cutoff_records_from_metrics(metrics, step_cutoffs):
    """Restore valid per-cutoff best records from checkpoint metrics."""

    records = initialize_cutoff_records(step_cutoffs)
    stored = metrics.get("best_val_by_step_cutoff", {}) if isinstance(metrics, dict) else {}
    if not isinstance(stored, dict):
        return records

    for cutoff in records:
        item = stored.get(str(cutoff), stored.get(cutoff))
        if not isinstance(item, dict):
            continue
        try:
            loss = float(item["loss"])
            selected_step = int(item["global_step"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(loss) and 0 <= selected_step < cutoff:
            records[cutoff] = {"loss": loss, "global_step": selected_step}
    return records


def validate_cutoff_checkpoint_files(ckpt_dir, cutoff_records, require_ema):
    """Ensure restored cutoff records have matching raw/EMA checkpoint files."""

    ckpt_dir = Path(ckpt_dir)
    problems = []
    for cutoff, record in cutoff_records.items():
        selected_step = record["global_step"]
        if selected_step is None:
            continue
        suffixes = ("", "_ema") if require_ema else ("",)
        for suffix in suffixes:
            path = ckpt_dir / f"best_model_lt_{cutoff}{suffix}.pt"
            try:
                saved_step = int(
                    torch_load_checkpoint(path, map_location="cpu").get(
                        "global_step", -1
                    )
                )
            except (TypeError, ValueError, OSError, FileNotFoundError):
                saved_step = -1
            if saved_step != selected_step:
                problems.append(
                    f"{path.name} (expected step {selected_step}, found {saved_step})"
                )
    if problems:
        raise ValueError(
            "Resume checkpoint cutoff records do not match checkpoint files: "
            + "; ".join(problems)
        )


def improved_step_cutoffs(cutoff_records, global_step, val_loss, min_delta):
    """Return cumulative strict cutoffs improved by this validation result."""

    return tuple(
        cutoff
        for cutoff, record in cutoff_records.items()
        if global_step < cutoff and val_loss < (record["loss"] - min_delta)
    )


def build_metrics(best_val_loss, last_val_loss=None, cutoff_records=None):
    metrics = {}
    if best_val_loss is not None and math.isfinite(best_val_loss):
        metrics["best_val_loss"] = float(best_val_loss)
    if last_val_loss is not None and math.isfinite(last_val_loss):
        metrics["last_val_loss"] = float(last_val_loss)
    if cutoff_records:
        stored_records = {}
        for cutoff, record in cutoff_records.items():
            loss = record.get("loss", float("inf"))
            selected_step = record.get("global_step")
            if math.isfinite(loss) and selected_step is not None:
                stored_records[str(cutoff)] = {
                    "loss": float(loss),
                    "global_step": int(selected_step),
                }
        metrics["best_val_by_step_cutoff"] = stored_records
    return metrics


def init_wandb(args, output_dir):
    if not args.use_wandb:
        return
    if wandb is None:
        raise ImportError("wandb is not installed. Install wandb or run without --use_wandb.")

    run_name = args.wandb_run_name or Path(args.output_dir).name
    print(f"Initializing W&B project: {args.wandb_project}, run: {run_name}")
    wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity or None,
        name=run_name,
        config=vars(args),
        dir=str(output_dir),
    )


def log_wandb(args, metrics, step=None):
    if args.use_wandb and wandb is not None:
        wandb.log(metrics, step=step)


def save_ema_checkpoint(path, model, optimizer, scaler, ema, args, epoch, global_step, metrics=None):
    if ema is None:
        return
    ema.store(model)
    ema.copy_to(model)
    try:
        save_checkpoint(
            path,
            model,
            optimizer,
            scaler,
            ema,
            args,
            epoch,
            global_step,
            metrics=metrics,
        )
    finally:
        ema.restore(model)


def save_best_checkpoints(ckpt_dir, model, optimizer, scaler, ema, args, epoch, global_step, val_loss, best_val_loss):
    metrics = build_metrics(best_val_loss, val_loss)
    save_checkpoint(
        ckpt_dir / "best_model.pt",
        model,
        optimizer,
        scaler,
        ema,
        args,
        epoch,
        global_step,
        metrics=metrics,
    )
    save_ema_checkpoint(
        ckpt_dir / "best_model_ema.pt",
        model,
        optimizer,
        scaler,
        ema,
        args,
        epoch,
        global_step,
        metrics=metrics,
    )


def save_cutoff_best_checkpoints(
    ckpt_dir,
    improved_cutoffs,
    cutoff_records,
    model,
    optimizer,
    scaler,
    ema,
    args,
    epoch,
    global_step,
    val_loss,
):
    """Save one checkpoint pair and alias all cutoffs improved at this step."""

    if not improved_cutoffs:
        return

    overall_cutoff = max(cutoff_records)
    overall_loss = cutoff_records[overall_cutoff]["loss"]
    metrics = build_metrics(overall_loss, val_loss, cutoff_records)

    source_cutoff = max(improved_cutoffs)
    raw_source = ckpt_dir / f"best_model_lt_{source_cutoff}.pt"
    ema_source = ckpt_dir / f"best_model_lt_{source_cutoff}_ema.pt"
    save_checkpoint(
        raw_source,
        model,
        optimizer,
        scaler,
        ema,
        args,
        epoch,
        global_step,
        metrics=metrics,
    )
    save_ema_checkpoint(
        ema_source,
        model,
        optimizer,
        scaler,
        ema,
        args,
        epoch,
        global_step,
        metrics=metrics,
    )

    for cutoff in improved_cutoffs:
        if cutoff == source_cutoff:
            continue
        replace_with_link_or_copy(
            raw_source,
            ckpt_dir / f"best_model_lt_{cutoff}.pt",
        )
        if ema is not None:
            replace_with_link_or_copy(
                ema_source,
                ckpt_dir / f"best_model_lt_{cutoff}_ema.pt",
            )

    if overall_cutoff in improved_cutoffs:
        replace_with_link_or_copy(raw_source, ckpt_dir / "best_model.pt")
        if ema is not None:
            replace_with_link_or_copy(ema_source, ckpt_dir / "best_model_ema.pt")


def validate_and_maybe_save_best(
    model,
    val_loader,
    device,
    args,
    ema,
    ckpt_dir,
    optimizer,
    scaler,
    epoch,
    global_step,
    best_val_loss,
    label,
    cutoff_records=None,
):
    val_metrics = validate(model, val_loader, device, args, ema=ema)
    if val_metrics is None:
        print(f"{label} validation skipped because no validation batches were available")
        return best_val_loss, None, cutoff_records
    val_loss = val_metrics["objective"]

    log_wandb(
        args,
        {
            "val/loss": val_loss,
            "val/objective": val_loss,
            "val/velocity_mse": val_metrics["velocity_mse"],
            "val/endpoint_mse": val_metrics["endpoint_mse"],
            "val/epoch": epoch + 1,
            "val/global_step": global_step,
        },
        step=global_step,
    )

    if cutoff_records:
        improved_cutoffs = improved_step_cutoffs(
            cutoff_records,
            global_step,
            val_loss,
            args.best_min_delta,
        )
        for cutoff in improved_cutoffs:
            cutoff_records[cutoff] = {
                "loss": float(val_loss),
                "global_step": int(global_step),
            }

        overall_cutoff = max(cutoff_records)
        best_val_loss = cutoff_records[overall_cutoff]["loss"]
        if improved_cutoffs:
            cutoff_text = ", ".join(f"<{cutoff}" for cutoff in improved_cutoffs)
            print(
                f"{label} new best {args.val_objective}={val_loss:.6f} "
                f"(velocity_mse={val_metrics['velocity_mse']:.6f}, "
                f"endpoint_mse={val_metrics['endpoint_mse']:.6f}) for {cutoff_text}. "
                "Saving cutoff checkpoints."
            )
            log_wandb(
                args,
                {
                    f"val/best_loss_lt_{cutoff}": cutoff_records[cutoff]["loss"]
                    for cutoff in improved_cutoffs
                },
                step=global_step,
            )
            save_cutoff_best_checkpoints(
                ckpt_dir,
                improved_cutoffs,
                cutoff_records,
                model,
                optimizer,
                scaler,
                ema,
                args,
                epoch,
                global_step,
                val_loss,
            )
        else:
            eligible = [cutoff for cutoff in cutoff_records if global_step < cutoff]
            if eligible:
                best_text = ", ".join(
                    f"<{cutoff}: {cutoff_records[cutoff]['loss']:.6f}"
                    for cutoff in eligible
                )
                print(
                    f"{label} {args.val_objective}={val_loss:.6f} "
                    f"(velocity_mse={val_metrics['velocity_mse']:.6f}, "
                    f"endpoint_mse={val_metrics['endpoint_mse']:.6f}; "
                    f"best {best_text})"
                )
            else:
                print(
                    f"{label} val_loss={val_loss:.6f}; no configured strict "
                    "step cutoff remains eligible"
                )
    elif val_loss < (best_val_loss - args.best_min_delta):
        best_val_loss = val_loss
        print(
            f"{label} new best {args.val_objective}={best_val_loss:.6f}. "
            "Saving best_model.pt"
        )
        log_wandb(args, {"val/best_loss": best_val_loss}, step=global_step)
        save_best_checkpoints(
            ckpt_dir,
            model,
            optimizer,
            scaler,
            ema,
            args,
            epoch,
            global_step,
            val_loss,
            best_val_loss,
        )
    else:
        best_text = f"{best_val_loss:.6f}" if math.isfinite(best_val_loss) else "inf"
        print(f"{label} {args.val_objective}={val_loss:.6f} (best={best_text})")

    return best_val_loss, val_loss, cutoff_records


def bootstrap_legacy_cutoff_records(
    cutoff_records,
    resume_path,
    resume_step,
    ckpt_dir,
    require_ema,
):
    """Recover cutoff state from a legacy rolling best checkpoint when safe."""

    legacy_raw = Path(resume_path).parent / "best_model.pt"
    if Path(resume_path).name == "best_model.pt":
        legacy_raw = Path(resume_path)
    if not legacy_raw.is_file():
        return ()

    try:
        legacy_checkpoint = torch_load_checkpoint(legacy_raw, map_location="cpu")
        legacy_step = int(legacy_checkpoint.get("global_step", -1))
        legacy_metrics = legacy_checkpoint.get("metrics", {})
        legacy_loss = float(legacy_metrics["best_val_loss"])
    except (KeyError, TypeError, ValueError, OSError):
        return ()
    if legacy_step < 0 or legacy_step > resume_step or not math.isfinite(legacy_loss):
        return ()

    legacy_ema = legacy_raw.with_name("best_model_ema.pt")
    ema_matches = False
    if legacy_ema.is_file():
        try:
            ema_matches = (
                int(torch_load_checkpoint(legacy_ema, map_location="cpu").get("global_step", -1))
                == legacy_step
            )
        except (TypeError, ValueError, OSError):
            ema_matches = False
    if require_ema and not ema_matches:
        return ()

    restored = tuple(cutoff for cutoff in cutoff_records if legacy_step < cutoff)
    for cutoff in restored:
        cutoff_records[cutoff] = {
            "loss": legacy_loss,
            "global_step": legacy_step,
        }
        replace_with_link_or_copy(
            legacy_raw,
            ckpt_dir / f"best_model_lt_{cutoff}.pt",
        )

    if ema_matches:
        for cutoff in restored:
            replace_with_link_or_copy(
                legacy_ema,
                ckpt_dir / f"best_model_lt_{cutoff}_ema.pt",
            )
    return restored


@torch.no_grad()
def save_preview(model, ema, args, device, global_step):
    model.eval()
    used_ema = ema is not None
    if used_ema:
        ema.store(model)
        ema.copy_to(model)

    samples = sample_flow(
        model,
        shape=(args.preview_samples, args.channels, args.image_size, args.image_size),
        steps=args.preview_steps,
        sampler=args.sampler,
        device=device,
        clamp=True,
        progress=False,
    )
    preview_dir = Path(args.output_dir) / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_path = preview_dir / f"step_{global_step:08d}.png"
    save_image((samples + 1.0) * 0.5, preview_path, nrow=4)
    if args.use_wandb and args.wandb_log_previews and wandb is not None:
        wandb.log(
            {"samples/preview": wandb.Image(str(preview_path), caption=f"step {global_step}")},
            step=global_step,
        )

    if used_ema:
        ema.restore(model)
    model.train()


def main():
    args = build_argparser().parse_args()
    if args.grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be positive")
    args.channel_mults = parse_int_tuple(args.channel_mults)
    seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    ckpt_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_json(vars(args), output_dir / "train_args.json")
    init_wandb(args, output_dir)

    device = resolve_device(args.device)
    train_dataset, val_dataset, loader, val_loader = create_train_val_loaders(args)
    if len(loader) < args.grad_accum_steps:
        raise ValueError("Training data must contain at least one complete accumulation group")
    print(f"Loaded {len(train_dataset)} training images from {args.data_dir}")
    if val_dataset is not None:
        val_source = args.val_data_dir if args.val_data_dir else f"{args.val_split:.3f} split from data_dir"
        print(f"Loaded {len(val_dataset)} validation images ({val_source})")
    else:
        print("Validation disabled; best-model checkpoints will not be updated.")
    print(
        f"Training on {device} with batch_size={args.batch_size}, "
        f"grad_accum_steps={args.grad_accum_steps}, "
        f"effective_batch_size={args.batch_size * args.grad_accum_steps}"
    )
    incomplete_batches = len(loader) % args.grad_accum_steps
    if incomplete_batches:
        print(f"Dropping {incomplete_batches} microbatches at each epoch end to keep the effective batch fixed")

    model = FlowUNet(
        in_channels=args.channels,
        base_channels=args.base_channels,
        channel_mults=args.channel_mults,
        num_res_blocks=args.num_res_blocks,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = EMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    last_val_loss = None
    cutoff_records = initialize_cutoff_records(args.best_step_cutoffs)
    if args.resume:
        checkpoint = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            ema=ema,
            map_location=device,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        global_step = int(checkpoint.get("global_step", 0))
        metrics = checkpoint.get("metrics", {})
        if "last_val_loss" in metrics:
            last_val_loss = float(metrics["last_val_loss"])
        stored_cutoff_metrics = metrics.get("best_val_by_step_cutoff", {})
        checkpoint_args = checkpoint.get("args", {})
        stored_cutoffs = ()
        has_saved_cutoff_config = (
            isinstance(checkpoint_args, dict)
            and "best_step_cutoffs" in checkpoint_args
        )
        if has_saved_cutoff_config:
            stored_cutoffs = parse_step_cutoffs(
                checkpoint_args.get("best_step_cutoffs", ())
            )
        if isinstance(stored_cutoff_metrics, dict) and stored_cutoff_metrics:
            stored_record_cutoffs = tuple(sorted(int(key) for key in stored_cutoff_metrics))
            if not has_saved_cutoff_config or any(
                cutoff not in stored_cutoffs for cutoff in stored_record_cutoffs
            ):
                raise ValueError(
                    "Resume checkpoint cutoff metadata is inconsistent: "
                    f"args={stored_cutoffs}, records={stored_record_cutoffs}."
                )
        if has_saved_cutoff_config and stored_cutoffs != args.best_step_cutoffs:
            raise ValueError(
                "Cannot resume with different --best_step_cutoffs: "
                f"checkpoint has {stored_cutoffs}, current run has "
                f"{args.best_step_cutoffs}."
            )
        if cutoff_records and isinstance(stored_cutoff_metrics, dict) and stored_cutoff_metrics:
            cutoff_records = cutoff_records_from_metrics(metrics, args.best_step_cutoffs)
            future_records = [
                cutoff
                for cutoff, record in cutoff_records.items()
                if record["global_step"] is not None
                and record["global_step"] > global_step
            ]
            if future_records:
                raise ValueError(
                    "Resume checkpoint contains best records selected after its "
                    f"global step for cutoffs {future_records}."
                )
            validate_cutoff_checkpoint_files(
                ckpt_dir,
                cutoff_records,
                require_ema=ema is not None,
            )
            largest_record = cutoff_records[max(cutoff_records)]
            best_val_loss = largest_record["loss"]
            missing_elapsed = [
                cutoff
                for cutoff, record in cutoff_records.items()
                if global_step >= cutoff and record["global_step"] is None
            ]
            if missing_elapsed:
                print(
                    "Warning: resume checkpoint lacks valid historical best records for "
                    f"elapsed cutoffs {missing_elapsed}; those files cannot be reconstructed."
                )
        elif cutoff_records:
            restored = bootstrap_legacy_cutoff_records(
                cutoff_records,
                args.resume,
                global_step,
                ckpt_dir,
                require_ema=ema is not None,
            )
            if restored:
                best_val_loss = cutoff_records[max(restored)]["loss"]
                print(
                    "Bootstrapped legacy best checkpoint for strict cutoffs: "
                    + ", ".join(f"<{cutoff}" for cutoff in restored)
                )
            elif global_step > 0:
                print(
                    "Warning: no compatible legacy best_model.pt was found; "
                    "open cutoff comparisons will restart from the next validation."
                )
            unavailable = [
                cutoff
                for cutoff, record in cutoff_records.items()
                if global_step >= cutoff and record["global_step"] is None
            ]
            if unavailable:
                print(
                    "Warning: legacy resume cannot reconstruct historical best models "
                    f"for elapsed cutoffs {unavailable}."
                )
        elif "best_val_loss" in metrics:
            best_val_loss = float(metrics["best_val_loss"])
        print(f"Resumed {args.resume} at epoch={start_epoch}, step={global_step}")

    steps_per_epoch = len(loader) // args.grad_accum_steps
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    running_loss = 0.0
    last_epoch = start_epoch - 1
    model.train()

    for epoch in range(start_epoch, args.epochs):
        last_epoch = epoch
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for batches in accumulation_groups(pbar, args.grad_accum_steps):
            lr = set_lr(optimizer, global_step, args, total_steps)
            optimizer.zero_grad(set_to_none=True)
            loss = accumulated_backward(model, batches, device, scaler, amp_enabled)
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(model)

            global_step += 1
            running_loss += loss
            if global_step % args.log_every == 0:
                avg_loss = running_loss / args.log_every
                running_loss = 0.0
                print(f"step={global_step} epoch={epoch + 1} loss={avg_loss:.6f} lr={lr:.6e}")
                log_wandb(
                    args,
                    {
                        "train/loss": loss,
                        "train/avg_loss": avg_loss,
                        "train/lr": lr,
                        "train/epoch": epoch + 1,
                        "train/global_step": global_step,
                    },
                    step=global_step,
                )

            pbar.set_postfix(loss=f"{loss:.4f}", lr=f"{lr:.2e}", step=global_step)

            if args.sample_every > 0 and global_step % args.sample_every == 0:
                save_preview(model, ema, args, device, global_step)

            should_validate_step = (
                val_loader is not None
                and args.validate_every_steps > 0
                and global_step % args.validate_every_steps == 0
            )
            if should_validate_step:
                best_val_loss, last_val_loss, cutoff_records = validate_and_maybe_save_best(
                    model,
                    val_loader,
                    device,
                    args,
                    ema,
                    ckpt_dir,
                    optimizer,
                    scaler,
                    last_epoch,
                    global_step,
                    best_val_loss,
                    f"step={global_step} epoch={epoch + 1}",
                    cutoff_records=cutoff_records,
                )

            if args.save_every > 0 and global_step % args.save_every == 0:
                save_checkpoint(
                    ckpt_dir / f"step_{global_step:08d}.pt",
                    model,
                    optimizer,
                    scaler,
                    ema,
                    args,
                    last_epoch,
                    global_step,
                    metrics=build_metrics(best_val_loss, last_val_loss, cutoff_records),
                )
                save_checkpoint(
                    ckpt_dir / "latest.pt",
                    model,
                    optimizer,
                    scaler,
                    ema,
                    args,
                    last_epoch,
                    global_step,
                    metrics=build_metrics(best_val_loss, last_val_loss, cutoff_records),
                )

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        should_validate = (
            val_loader is not None
            and args.validate_every > 0
            and ((epoch + 1) % args.validate_every == 0 or args.max_steps > 0)
        )
        if should_validate:
            best_val_loss, last_val_loss, cutoff_records = validate_and_maybe_save_best(
                model,
                val_loader,
                device,
                args,
                ema,
                ckpt_dir,
                optimizer,
                scaler,
                last_epoch,
                global_step,
                best_val_loss,
                f"epoch={epoch + 1}",
                cutoff_records=cutoff_records,
            )

        save_checkpoint(
            ckpt_dir / "latest.pt",
            model,
            optimizer,
            scaler,
            ema,
            args,
            last_epoch,
            global_step,
            metrics=build_metrics(best_val_loss, last_val_loss, cutoff_records),
        )

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    final_metrics = build_metrics(best_val_loss, last_val_loss, cutoff_records)
    final_path = ckpt_dir / f"final_step_{global_step:08d}.pt"
    save_checkpoint(
        final_path,
        model,
        optimizer,
        scaler,
        ema,
        args,
        last_epoch,
        global_step,
        metrics=final_metrics,
    )
    save_ema_checkpoint(
        ckpt_dir / f"final_step_{global_step:08d}_ema.pt",
        model,
        optimizer,
        scaler,
        ema,
        args,
        last_epoch,
        global_step,
        metrics=final_metrics,
    )
    save_checkpoint(
        ckpt_dir / "latest.pt",
        model,
        optimizer,
        scaler,
        ema,
        args,
        last_epoch,
        global_step,
        metrics=build_metrics(best_val_loss, last_val_loss, cutoff_records),
    )
    save_preview(model, ema, args, device, global_step)
    print(f"Training complete. Checkpoints saved in {ckpt_dir}")
    if args.use_wandb and wandb is not None:
        print("Finishing W&B run...")
        wandb.finish()


if __name__ == "__main__":
    main()
