#!/usr/bin/env python3
"""Exact paired pre-clamp distances between two Flow Matching trajectories."""

from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch


PAIRED_PHASES = (
    "initial_state",
    "accepted_state",
    "predicted_clean_endpoint",
)
CSV_FIELDS = (
    "image_name",
    "batch_index",
    "phase",
    "step_index",
    "t",
    "projection_active",
    "low_strength",
    "mid_strength",
    "preclamp_rms_distance",
    "preclamp_mae_distance",
    "unconditioned_state_rms",
    "constrained_state_rms",
    "relative_rms_distance",
)


def _normalized_names(names: Sequence[str]) -> tuple[str, ...]:
    return tuple(Path(str(name)).with_suffix(".png").name for name in names)


def _record_this_state(
    phase: str,
    step_index: int,
    *,
    phases: set[str],
    every: int,
    force: bool,
) -> bool:
    return phase in phases and (force or int(step_index) % every == 0)


class ReferenceStateCollector:
    """Hold one batch of unconditioned states until its paired run consumes them."""

    def __init__(
        self,
        *,
        every: int = 1,
        phases: Sequence[str] = PAIRED_PHASES,
    ) -> None:
        if every <= 0:
            raise ValueError("Paired state interval must be positive.")
        self.every = int(every)
        self.phases = {str(phase) for phase in phases}
        self.states: dict[tuple[str, int], tuple[tuple[str, ...], torch.Tensor]] = {}

    @torch.no_grad()
    def record(
        self,
        state_minus1_1: torch.Tensor,
        names: Sequence[str],
        *,
        phase: str,
        step_index: int,
        force: bool = False,
        **_metadata,
    ) -> None:
        if not _record_this_state(
            phase,
            step_index,
            phases=self.phases,
            every=self.every,
            force=force,
        ):
            return
        key = (str(phase), int(step_index))
        if key in self.states:
            raise ValueError(f"Duplicate unconditioned trajectory state: {key}")
        self.states[key] = (
            _normalized_names(names),
            state_minus1_1.detach().float().cpu(),
        )

    def pop(
        self,
        phase: str,
        step_index: int,
    ) -> tuple[tuple[str, ...], torch.Tensor]:
        key = (str(phase), int(step_index))
        try:
            return self.states.pop(key)
        except KeyError as error:
            raise KeyError(f"Missing paired unconditioned state: {key}") from error

    def peek(
        self,
        phase: str,
        step_index: int,
    ) -> tuple[tuple[str, ...], torch.Tensor]:
        """Return a stored state without consuming it."""

        key = (str(phase), int(step_index))
        try:
            return self.states[key]
        except KeyError as error:
            raise KeyError(f"Missing paired unconditioned state: {key}") from error

    def assert_consumed(self) -> None:
        if self.states:
            remaining = ", ".join(
                f"{phase}@{step}" for phase, step in sorted(self.states)
            )
            raise RuntimeError(f"Unmatched unconditioned trajectory states: {remaining}")


class PairedStateRMSRecorder:
    """Compare constrained callbacks with a matched unconditioned batch."""

    def __init__(
        self,
        output_csv: str | Path,
        *,
        max_images: int = 64,
        every: int = 1,
        phases: Sequence[str] = PAIRED_PHASES,
    ) -> None:
        if max_images < 0:
            raise ValueError("Paired state max_images must be non-negative.")
        if every <= 0:
            raise ValueError("Paired state interval must be positive.")
        self.output_csv = Path(output_csv)
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self.max_images = int(max_images)
        self.every = int(every)
        self.phases = {str(phase) for phase in phases}
        self._seen_names: set[str] = set()
        self._reference: ReferenceStateCollector | None = None
        self._handle = self.output_csv.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=CSV_FIELDS)
        self._writer.writeheader()
        self.rows_written = 0

    def set_reference(self, collector: ReferenceStateCollector) -> None:
        if self._reference is not None:
            raise RuntimeError("A paired reference batch is already active.")
        self._reference = collector

    def finish_batch(self) -> None:
        if self._reference is None:
            raise RuntimeError("No paired reference batch is active.")
        self._reference.assert_consumed()
        self._reference = None

    def _eligible_indices(self, names: Sequence[str]) -> list[int]:
        selected = []
        for index, name in enumerate(names):
            if name in self._seen_names:
                selected.append(index)
                continue
            if self.max_images == 0 or len(self._seen_names) < self.max_images:
                self._seen_names.add(name)
                selected.append(index)
        return selected

    @torch.no_grad()
    def record(
        self,
        state_minus1_1: torch.Tensor,
        names: Sequence[str],
        *,
        batch_index: int,
        phase: str,
        step_index: int,
        t: float,
        projection_active: bool = False,
        low_strength: float = 0.0,
        mid_strength: float = 0.0,
        force: bool = False,
        **_metadata,
    ) -> None:
        if not _record_this_state(
            phase,
            step_index,
            phases=self.phases,
            every=self.every,
            force=force,
        ):
            return
        if self._reference is None:
            raise RuntimeError("Set the unconditioned reference before comparison.")

        normalized_names = _normalized_names(names)
        reference_names, reference_state = self._reference.pop(phase, step_index)
        if reference_names != normalized_names:
            raise ValueError(
                "Paired trajectory names differ: "
                f"unconditioned={reference_names}, constrained={normalized_names}"
            )
        constrained_state = state_minus1_1.detach().float().cpu()
        if constrained_state.shape != reference_state.shape:
            raise ValueError(
                "Paired trajectory state shapes differ: "
                f"{tuple(reference_state.shape)} vs {tuple(constrained_state.shape)}"
            )

        indices = self._eligible_indices(normalized_names)
        if not indices:
            return
        index_tensor = torch.as_tensor(indices, dtype=torch.long)
        unconditioned = reference_state.index_select(0, index_tensor)
        constrained = constrained_state.index_select(0, index_tensor)
        difference = constrained - unconditioned
        rms = difference.square().flatten(1).mean(dim=1).sqrt()
        mae = difference.abs().flatten(1).mean(dim=1)
        unconditioned_rms = unconditioned.square().flatten(1).mean(dim=1).sqrt()
        constrained_rms = constrained.square().flatten(1).mean(dim=1).sqrt()
        relative_rms = rms / unconditioned_rms.clamp_min(1.0e-12)

        for local_index, original_index in enumerate(indices):
            self._writer.writerow(
                {
                    "image_name": normalized_names[original_index],
                    "batch_index": int(batch_index),
                    "phase": str(phase),
                    "step_index": int(step_index),
                    "t": float(t),
                    "projection_active": int(bool(projection_active)),
                    "low_strength": float(low_strength),
                    "mid_strength": float(mid_strength),
                    "preclamp_rms_distance": float(rms[local_index]),
                    "preclamp_mae_distance": float(mae[local_index]),
                    "unconditioned_state_rms": float(unconditioned_rms[local_index]),
                    "constrained_state_rms": float(constrained_rms[local_index]),
                    "relative_rms_distance": float(relative_rms[local_index]),
                }
            )
            self.rows_written += 1
        self._handle.flush()

    def close(self) -> None:
        if self._reference is not None:
            raise RuntimeError("Finish the active paired batch before closing.")
        if not self._handle.closed:
            self._handle.close()


class CompositeTrajectoryRecorder:
    """Forward sampler callbacks to multiple recorder implementations."""

    def __init__(self, recorders: Sequence[object]) -> None:
        self.recorders = tuple(recorder for recorder in recorders if recorder is not None)

    def record(self, *args, **kwargs) -> None:
        for recorder in self.recorders:
            recorder.record(*args, **kwargs)


def _series_for_phase(phase: str) -> str:
    if phase in {"initial_state", "accepted_state"}:
        return "raw_x_t"
    if phase == "predicted_clean_endpoint":
        return "predicted_clean_endpoint"
    return phase


def _mean_ci(values: np.ndarray) -> tuple[float, float, float, float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (float("nan"),) * 5
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    median = float(np.median(values))
    if len(values) > 1:
        try:
            from scipy import stats

            critical = float(stats.t.ppf(0.975, len(values) - 1))
        except ImportError:
            critical = 1.96
        half_width = critical * std / math.sqrt(len(values))
    else:
        half_width = 0.0
    return mean, std, median, mean - half_width, mean + half_width


def summarize_paired_state_rms(
    input_csv: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    """Aggregate exact paired distances and create absolute/relative RMS plots."""

    input_csv = Path(input_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with input_csv.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Paired RMS trajectory is empty: {input_csv}")

    grouped: dict[tuple[str, int, float], list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        key = (
            _series_for_phase(row["phase"]),
            int(row["step_index"]),
            float(row["t"]),
        )
        grouped[key].append(row)

    metric_names = (
        "preclamp_rms_distance",
        "preclamp_mae_distance",
        "unconditioned_state_rms",
        "constrained_state_rms",
        "relative_rms_distance",
    )
    summaries = []
    for (series, step_index, t), group_rows in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][2])
    ):
        summary: dict[str, object] = {
            "series": series,
            "step_index": step_index,
            "t": t,
            "projection_active": max(int(row["projection_active"]) for row in group_rows),
            "n_pairs": len(group_rows),
        }
        for metric in metric_names:
            values = np.asarray([float(row[metric]) for row in group_rows])
            mean, std, median, lower, upper = _mean_ci(values)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
            summary[f"{metric}_median"] = median
            summary[f"{metric}_ci95_lower"] = lower
            summary[f"{metric}_ci95_upper"] = upper
        summaries.append(summary)

    summary_path = output_dir / "preclamp_paired_rms_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/xct-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), constrained_layout=True)
    series_styles = {
        "raw_x_t": (r"Raw state $x_t$", "#1f77b4"),
        "predicted_clean_endpoint": (
            r"Predicted clean $\hat{x}_1(t)$",
            "#d95f02",
        ),
    }
    distance_metrics = (
        (
            axes[0],
            "preclamp_rms_distance",
            "Absolute paired RMS distance",
            "RMS in model intensity space",
        ),
        (
            axes[2],
            "relative_rms_distance",
            "Relative paired RMS distance",
            r"RMS difference / RMS($x_t^{uncond}$)",
        ),
    )
    for axis, metric, title, ylabel in distance_metrics:
        for series, (label, color) in series_styles.items():
            points = sorted(
                (row for row in summaries if row["series"] == series),
                key=lambda row: float(row["t"]),
            )
            if not points:
                continue
            t_values = np.asarray([float(row["t"]) for row in points])
            means = np.asarray([float(row[f"{metric}_mean"]) for row in points])
            lower = np.asarray([float(row[f"{metric}_ci95_lower"]) for row in points])
            upper = np.asarray([float(row[f"{metric}_ci95_upper"]) for row in points])
            axis.plot(t_values, means, label=label, color=color, linewidth=2.0)
            axis.fill_between(t_values, lower, upper, color=color, alpha=0.16)
            active = [row for row in points if int(row["projection_active"])]
            if active:
                axis.scatter(
                    [float(row["t"]) for row in active],
                    [float(row[f"{metric}_mean"]) for row in active],
                    color=color,
                    s=18,
                    zorder=3,
                )
        axis.set_title(title)
        axis.set_xlabel("Flow time t")
        axis.set_ylabel(ylabel)
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(bottom=0.0)
        axis.grid(alpha=0.25)

    raw_points = sorted(
        (row for row in summaries if row["series"] == "raw_x_t"),
        key=lambda row: float(row["t"]),
    )
    state_rms_styles = (
        ("unconditioned_state_rms", "Unconditioned", "#4d4d4d"),
        ("constrained_state_rms", "Constrained", "#1b9e77"),
    )
    for metric, label, color in state_rms_styles:
        t_values = np.asarray([float(row["t"]) for row in raw_points])
        means = np.asarray([float(row[f"{metric}_mean"]) for row in raw_points])
        lower = np.asarray([float(row[f"{metric}_ci95_lower"]) for row in raw_points])
        upper = np.asarray([float(row[f"{metric}_ci95_upper"]) for row in raw_points])
        axes[1].plot(t_values, means, label=label, color=color, linewidth=2.0)
        axes[1].fill_between(t_values, lower, upper, color=color, alpha=0.14)
    axes[1].set_title(r"Pre-clamp raw-state RMS magnitude")
    axes[1].set_xlabel("Flow time t")
    axes[1].set_ylabel(r"RMS($x_t$)")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(bottom=0.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=9, loc="best")
    axes[0].legend(fontsize=9, loc="best")
    figure.suptitle(
        "Matched constrained vs unconditioned trajectories (pre-clamp)\n"
        "Dots mark ODE steps receiving spectral projection",
        fontsize=13,
    )
    figure_path = output_dir / "preclamp_paired_rms_over_time.png"
    figure.savefig(figure_path, dpi=180, facecolor="white")
    plt.close(figure)

    clean_points = sorted(
        (row for row in summaries if row["series"] == "predicted_clean_endpoint"),
        key=lambda row: float(row["t"]),
    )
    initial_raw_rms = float(raw_points[0]["preclamp_rms_distance_mean"])
    if abs(initial_raw_rms) > 1.0e-10:
        raise RuntimeError(
            "Paired trajectories do not share x0: "
            f"pre-clamp RMS at t=0 is {initial_raw_rms:.6e}."
        )
    final_raw_rms = float(raw_points[-1]["preclamp_rms_distance_mean"])
    report = {
        "protocol": "paired-preclamp-flow-state-rms-v1",
        "definition": "sqrt(mean((x_constrained - x_unconditioned)^2))",
        "model_space": "unclamped [-1,1]-parameterized Flow Matching state",
        "image_01_distance_scale": "model-space RMS multiplied by 0.5",
        "input_csv": str(input_csv.resolve()),
        "summary_csv": str(summary_path.resolve()),
        "figure": str(figure_path.resolve()),
        "n_pairs": max(int(row["n_pairs"]) for row in summaries),
        "shared_x0_verified": True,
        "initial_raw_rms_distance": initial_raw_rms,
        "final_raw_rms_distance": final_raw_rms,
        "final_raw_rms_distance_image_01_scale": 0.5 * final_raw_rms,
        "peak_raw_rms_distance": max(
            float(row["preclamp_rms_distance_mean"]) for row in raw_points
        ),
        "peak_clean_rms_distance": (
            max(float(row["preclamp_rms_distance_mean"]) for row in clean_points)
            if clean_points
            else None
        ),
    }
    with (output_dir / "preclamp_paired_rms_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return report
