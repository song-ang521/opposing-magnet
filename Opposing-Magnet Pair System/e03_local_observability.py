"""E03 local-observability audit for a single magnet and an opposing pair.

The script implements the frozen E03 pre-registration.  ``--smoke`` runs only
the implementation checks and must not be interpreted as a scientific result.
Formal mode requires the explicit ``--formal`` flag so it cannot start by
accident.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from magnet_model import MagnetModel, OpposingMagnetPair
from symmetry_audit import SENSOR_POSITIONS, c2_equivalent_pose, frame_from_pose


FieldFunction = Callable[[np.ndarray], np.ndarray]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/E03_local_observability/config.yaml"),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Run the 32-pose implementation smoke test only.",
    )
    mode.add_argument(
        "--formal",
        action="store_true",
        help="Run the pre-registered formal experiment (explicit opt-in).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override the mode-specific output directory.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summary(values: np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = array[np.isfinite(array)]
    result: dict[str, float | int] = {
        "count": int(array.size),
        "finite_count": int(finite.size),
        "nonfinite_count": int(array.size - finite.size),
    }
    if finite.size == 0:
        return result
    result.update(
        {
            "min": float(np.min(finite)),
            "p05": float(np.percentile(finite, 5)),
            "p25": float(np.percentile(finite, 25)),
            "median": float(np.median(finite)),
            "mean": float(np.mean(finite)),
            "p75": float(np.percentile(finite, 75)),
            "p95": float(np.percentile(finite, 95)),
            "p99": float(np.percentile(finite, 99)),
            "max": float(np.max(finite)),
        }
    )
    return result


def relative_residual(reference: np.ndarray, candidate: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(reference)), np.finfo(np.float64).tiny)
    return float(np.linalg.norm(reference - candidate) / denominator)


def build_systems(config: dict) -> tuple[MagnetModel, OpposingMagnetPair]:
    magnet_cfg = config["magnet"]
    kwargs = {
        "radius": float(magnet_cfg["radius_m"]),
        "height": float(magnet_cfg["height_m"]),
        "M": float(magnet_cfg["magnetization_a_per_m"]),
        "mu_r": float(magnet_cfg["relative_permeability"]),
    }
    single = MagnetModel(**kwargs)
    pair = OpposingMagnetPair(MagnetModel(**kwargs), MagnetModel(**kwargs))
    return single, pair


def single_field(single: MagnetModel, pose: np.ndarray) -> np.ndarray:
    frame = frame_from_pose(pose)
    yt = frame[:, 1]
    return single.compute_field_vectorized(pose[:3], yt, SENSOR_POSITIONS).reshape(-1)


def pair_field(pair: OpposingMagnetPair, pose: np.ndarray) -> np.ndarray:
    return pair.compute_total_field(pose, SENSOR_POSITIONS).reshape(-1)


def sample_poses(config: dict, count: int) -> np.ndarray:
    rng = np.random.default_rng(int(config["seed"]))
    workspace = config["workspace"]
    fd = config["finite_difference"]
    position_margin = max(float(value) for value in fd["position_steps_m"])
    angle_margin = max(float(value) for value in fd["angle_steps_deg"])

    bounds = [
        (float(workspace["x_m"][0]) + position_margin, float(workspace["x_m"][1]) - position_margin),
        (float(workspace["y_m"][0]) + position_margin, float(workspace["y_m"][1]) - position_margin),
        (float(workspace["z_m"][0]) + position_margin, float(workspace["z_m"][1]) - position_margin),
        (float(workspace["alpha_deg"][0]), float(workspace["alpha_deg"][1])),
        (float(workspace["beta_deg"][0]) + angle_margin, float(workspace["beta_deg"][1]) - angle_margin),
        (float(workspace["gamma_deg"][0]), float(workspace["gamma_deg"][1])),
    ]
    poses = np.empty((count, 6), dtype=np.float64)
    for column, (low, high) in enumerate(bounds):
        if not low < high:
            raise ValueError(f"Invalid sampling bounds for pose column {column}: {low}, {high}")
        poses[:, column] = rng.uniform(low, high, size=count)
    return poses


def perturb_pose(pose: np.ndarray, column: int, delta: float) -> np.ndarray:
    result = np.asarray(pose, dtype=np.float64).copy()
    result[column] += delta
    if column in (3, 5):
        result[column] %= 360.0
    return result


def central_jacobian(
    field_function: FieldFunction,
    pose: np.ndarray,
    position_step_m: float,
    angle_step_deg: float,
) -> np.ndarray:
    jacobian = np.empty((SENSOR_POSITIONS.shape[0] * 3, 6), dtype=np.float64)
    for column in range(6):
        if column < 3:
            step = position_step_m
            denominator = 2.0 * step
        else:
            step = angle_step_deg
            denominator = 2.0 * np.deg2rad(step)
        plus = field_function(perturb_pose(pose, column, step))
        minus = field_function(perturb_pose(pose, column, -step))
        jacobian[:, column] = (plus - minus) / denominator
    return jacobian


def evaluate_condition(
    name: str,
    poses: np.ndarray,
    center_fields: np.ndarray,
    field_function: FieldFunction,
    position_step_m: float,
    angle_step_deg: float,
    pose_scales: np.ndarray,
    epsilon_field: float,
    rank_thresholds: list[float],
) -> dict[str, np.ndarray]:
    count = len(poses)
    output: dict[str, np.ndarray] = {
        "field_norm": np.linalg.norm(center_fields, axis=1),
        "gamma_raw": np.empty(count, dtype=np.float64),
        "gamma_relative": np.empty(count, dtype=np.float64),
        "min_relative_singular": np.empty(count, dtype=np.float64),
        "condition_number": np.empty(count, dtype=np.float64),
        "raw_min_scaled_singular": np.empty(count, dtype=np.float64),
        "all_finite": np.empty(count, dtype=bool),
    }
    for threshold in rank_thresholds:
        output[f"rank_at_{threshold:.0e}"] = np.empty(count, dtype=np.int8)

    progress_interval = max(1, count // 10)
    for index, pose in enumerate(poses):
        jacobian = central_jacobian(
            field_function, pose, position_step_m, angle_step_deg
        )
        scaled = jacobian * pose_scales.reshape(1, -1)
        field_norm = float(output["field_norm"][index])
        relative = scaled / max(field_norm, epsilon_field)

        singular = np.linalg.svd(relative, compute_uv=False)
        raw_singular = np.linalg.svd(scaled, compute_uv=False)
        if singular[0] > 0.0:
            ratios = singular / singular[0]
        else:
            ratios = np.zeros_like(singular)

        gamma_raw = float(np.linalg.norm(jacobian[:, 5]))
        output["gamma_raw"][index] = gamma_raw
        output["gamma_relative"][index] = gamma_raw / max(field_norm, epsilon_field)
        output["min_relative_singular"][index] = float(ratios[-1])
        output["condition_number"][index] = (
            float(singular[0] / singular[-1]) if singular[-1] > 0.0 else math.inf
        )
        output["raw_min_scaled_singular"][index] = float(raw_singular[-1])
        output["all_finite"][index] = bool(
            np.isfinite(jacobian).all()
            and np.isfinite(relative).all()
            and np.isfinite(singular).all()
        )
        for threshold in rank_thresholds:
            output[f"rank_at_{threshold:.0e}"][index] = int(
                np.count_nonzero(ratios >= threshold)
            )

        if count >= 1000 and (index + 1) % progress_interval == 0:
            print(f"{name}: {index + 1}/{count} poses")
    return output


def field_invariants(
    poses: np.ndarray,
    single_fn: FieldFunction,
    pair_fn: FieldFunction,
) -> dict[str, float | int | bool]:
    audit_count = min(len(poses), 256)
    single_gamma_residuals = []
    c2_residuals = []
    gamma180_opposite_residuals = []
    for pose in poses[:audit_count]:
        single_reference = single_fn(pose)
        gamma_shift = pose.copy()
        gamma_shift[5] = (gamma_shift[5] + 123.0) % 360.0
        single_gamma_residuals.append(
            relative_residual(single_reference, single_fn(gamma_shift))
        )

        pair_reference = pair_fn(pose)
        c2_residuals.append(
            relative_residual(pair_reference, pair_fn(c2_equivalent_pose(pose)))
        )
        gamma180 = pose.copy()
        gamma180[5] = (gamma180[5] + 180.0) % 360.0
        gamma180_opposite_residuals.append(
            relative_residual(pair_reference, -pair_fn(gamma180))
        )

    return {
        "audit_pose_count": audit_count,
        "single_gamma_invariance_max": float(np.max(single_gamma_residuals)),
        "pair_c2_same_field_max": float(np.max(c2_residuals)),
        "pair_gamma180_opposite_field_max": float(
            np.max(gamma180_opposite_residuals)
        ),
        "sensor_output_dimension": int(SENSOR_POSITIONS.shape[0] * 3),
    }


def condition_summary(
    metrics: dict[str, np.ndarray], rank_thresholds: list[float]
) -> dict:
    result = {
        "field_norm": summary(metrics["field_norm"]),
        "gamma_raw_per_rad": summary(metrics["gamma_raw"]),
        "gamma_relative_per_rad": summary(metrics["gamma_relative"]),
        "min_relative_singular": summary(metrics["min_relative_singular"]),
        "condition_number_finite": summary(metrics["condition_number"]),
        "condition_number_infinite_count": int(
            np.count_nonzero(~np.isfinite(metrics["condition_number"]))
        ),
        "raw_min_scaled_singular": summary(metrics["raw_min_scaled_singular"]),
        "nonfinite_pose_count": int(np.count_nonzero(~metrics["all_finite"])),
    }
    result["effective_rank"] = {}
    for threshold in rank_thresholds:
        ranks = metrics[f"rank_at_{threshold:.0e}"]
        result["effective_rank"][f"{threshold:.0e}"] = {
            "rank6_fraction": float(np.mean(ranks == 6)),
            "distribution": {
                str(rank): int(np.count_nonzero(ranks == rank)) for rank in range(7)
            },
        }
    return result


def metrics_for_mask(
    metrics: dict[str, np.ndarray], mask: np.ndarray
) -> dict[str, object]:
    rank = metrics["rank_at_1e-06"][mask]
    return {
        "count": int(np.count_nonzero(mask)),
        "field_norm": summary(metrics["field_norm"][mask]),
        "gamma_relative_per_rad": summary(metrics["gamma_relative"][mask]),
        "min_relative_singular": summary(
            metrics["min_relative_singular"][mask]
        ),
        "rank6_fraction_at_1e-6": float(np.mean(rank == 6)) if rank.size else None,
    }


def binned_metrics(
    values: np.ndarray,
    edges: np.ndarray,
    single: dict[str, np.ndarray],
    pair: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    result = []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        if index == len(edges) - 2:
            mask = (values >= low) & (values <= high)
        else:
            mask = (values >= low) & (values < high)
        result.append(
            {
                "low": float(low),
                "high": float(high),
                "single": metrics_for_mask(single, mask),
                "pair": metrics_for_mask(pair, mask),
            }
        )
    return result


def stratified_metrics(
    poses: np.ndarray,
    config: dict,
    single: dict[str, np.ndarray],
    pair: dict[str, np.ndarray],
) -> dict[str, object]:
    strata = config["strata"]
    gamma_step = float(strata["gamma_deg_step"])
    gamma_edges = np.arange(0.0, 360.0 + gamma_step, gamma_step)
    radial_mm = np.linalg.norm(poses[:, :2], axis=1) * 1000.0
    return {
        "z_mm": binned_metrics(
            poses[:, 2] * 1000.0,
            np.asarray(strata["z_mm_edges"], dtype=np.float64),
            single,
            pair,
        ),
        "beta_deg": binned_metrics(
            poses[:, 4],
            np.asarray(strata["beta_deg_edges"], dtype=np.float64),
            single,
            pair,
        ),
        "gamma_deg": binned_metrics(
            poses[:, 5], gamma_edges, single, pair
        ),
        "xy_radius_mm": binned_metrics(
            radial_mm,
            np.asarray(strata["xy_radius_mm_edges"], dtype=np.float64),
            single,
            pair,
        ),
    }


def convergence_metrics(
    pair_by_step: list[dict[str, np.ndarray]], numerical_floor: float
) -> dict:
    half = pair_by_step[0]["gamma_relative"]
    primary = pair_by_step[1]["gamma_relative"]
    double = pair_by_step[2]["gamma_relative"]
    denominator = np.maximum(np.abs(primary), numerical_floor)
    relative_difference = np.maximum(
        np.abs(half - primary) / denominator,
        np.abs(double - primary) / denominator,
    )
    return {
        "pair_gamma_max_relative_difference": summary(relative_difference),
        "pair_rank6_fraction_by_step_at_1e-6": [
            float(np.mean(metrics["rank_at_1e-06"] == 6))
            for metrics in pair_by_step
        ],
        "pair_min_relative_singular_by_step": [
            summary(metrics["min_relative_singular"]) for metrics in pair_by_step
        ],
    }


def classify_formal_result(
    config: dict,
    primary_single: dict[str, np.ndarray],
    primary_pair: dict[str, np.ndarray],
    numerical_floor: float,
    convergence: dict,
    amplitude_factor: float,
) -> tuple[str, dict[str, bool]]:
    thresholds = config["preregistered_thresholds"]
    pair_gamma = summary(primary_pair["gamma_relative"])
    rank_key = "rank_at_1e-06"
    checks = {
        "pair_gamma_median": bool(
            pair_gamma["median"]
            > float(thresholds["pair_gamma_median_floor_multiplier"])
            * numerical_floor
        ),
        "pair_gamma_p05": bool(
            pair_gamma["p05"]
            > float(thresholds["pair_gamma_p05_floor_multiplier"])
            * numerical_floor
        ),
        "pair_rank6_fraction": bool(
            np.mean(primary_pair[rank_key] == 6)
            >= float(thresholds["pair_rank6_fraction_min"])
        ),
        "single_rank6_fraction": bool(
            np.mean(primary_single[rank_key] == 6)
            <= float(thresholds["single_rank6_fraction_max"])
        ),
        "fixed_amplitude_match_direction": bool(
            np.median(primary_pair["gamma_raw"])
            > np.median(primary_single["gamma_raw"] * amplitude_factor)
        ),
        "step_convergence_median": bool(
            convergence["pair_gamma_max_relative_difference"]["median"]
            <= float(thresholds["step_convergence_median_relative_max"])
        ),
        "step_convergence_p95": bool(
            convergence["pair_gamma_max_relative_difference"]["p95"]
            <= float(thresholds["step_convergence_p95_relative_max"])
        ),
        "all_finite": bool(
            np.all(primary_single["all_finite"])
            and np.all(primary_pair["all_finite"])
        ),
    }
    if not checks["all_finite"] or not (
        checks["step_convergence_median"] and checks["step_convergence_p95"]
    ):
        return "NO_CONCLUSION_NUMERICAL_CHECK_FAILED", checks
    if all(checks.values()):
        return "STRONG_SUPPORT_H1", checks
    if checks["pair_gamma_median"] and checks["pair_gamma_p05"]:
        return "PARTIAL_SUPPORT_H1", checks
    return "DOES_NOT_SUPPORT_H1", checks


def write_samples_csv(
    path: Path,
    poses: np.ndarray,
    single: dict[str, np.ndarray],
    pair: dict[str, np.ndarray],
    low_signal_single: np.ndarray,
    low_signal_pair: np.ndarray,
) -> None:
    fields = [
        "x_m",
        "y_m",
        "z_m",
        "alpha_deg",
        "beta_deg",
        "gamma_deg",
        "single_field_norm_T",
        "pair_field_norm_T",
        "single_gamma_relative_per_rad",
        "pair_gamma_relative_per_rad",
        "single_rank_at_1e-6",
        "pair_rank_at_1e-6",
        "single_min_relative_singular",
        "pair_min_relative_singular",
        "single_condition_number",
        "pair_condition_number",
        "single_low_signal",
        "pair_low_signal",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, pose in enumerate(poses):
            writer.writerow(
                {
                    "x_m": pose[0],
                    "y_m": pose[1],
                    "z_m": pose[2],
                    "alpha_deg": pose[3],
                    "beta_deg": pose[4],
                    "gamma_deg": pose[5],
                    "single_field_norm_T": single["field_norm"][index],
                    "pair_field_norm_T": pair["field_norm"][index],
                    "single_gamma_relative_per_rad": single["gamma_relative"][index],
                    "pair_gamma_relative_per_rad": pair["gamma_relative"][index],
                    "single_rank_at_1e-6": single["rank_at_1e-06"][index],
                    "pair_rank_at_1e-6": pair["rank_at_1e-06"][index],
                    "single_min_relative_singular": single["min_relative_singular"][index],
                    "pair_min_relative_singular": pair["min_relative_singular"][index],
                    "single_condition_number": single["condition_number"][index],
                    "pair_condition_number": pair["condition_number"][index],
                    "single_low_signal": bool(low_signal_single[index]),
                    "pair_low_signal": bool(low_signal_pair[index]),
                }
            )


def write_degeneracies_csv(
    path: Path,
    poses: np.ndarray,
    pair: dict[str, np.ndarray],
    low_signal_pair: np.ndarray,
) -> None:
    rank = pair["rank_at_1e-06"]
    mask = (rank < 6) | low_signal_pair | (~pair["all_finite"])
    fields = [
        "sample_index",
        "x_m",
        "y_m",
        "z_m",
        "alpha_deg",
        "beta_deg",
        "gamma_deg",
        "pair_field_norm_T",
        "pair_gamma_relative_per_rad",
        "pair_rank_at_1e-6",
        "pair_min_relative_singular",
        "pair_condition_number",
        "pair_low_signal",
        "all_finite",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index in np.flatnonzero(mask):
            pose = poses[index]
            writer.writerow(
                {
                    "sample_index": int(index),
                    "x_m": pose[0],
                    "y_m": pose[1],
                    "z_m": pose[2],
                    "alpha_deg": pose[3],
                    "beta_deg": pose[4],
                    "gamma_deg": pose[5],
                    "pair_field_norm_T": pair["field_norm"][index],
                    "pair_gamma_relative_per_rad": pair["gamma_relative"][index],
                    "pair_rank_at_1e-6": rank[index],
                    "pair_min_relative_singular": pair["min_relative_singular"][index],
                    "pair_condition_number": pair["condition_number"][index],
                    "pair_low_signal": bool(low_signal_pair[index]),
                    "all_finite": bool(pair["all_finite"][index]),
                }
            )


def save_figures(
    figure_dir: Path,
    poses: np.ndarray,
    single: dict[str, np.ndarray],
    pair: dict[str, np.ndarray],
    numerical_floor: float,
    rank_thresholds: list[float],
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    floor = max(numerical_floor, np.finfo(np.float64).tiny)

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(
        np.log10(np.maximum(single["gamma_relative"], floor)),
        bins=40,
        alpha=0.65,
        label="单磁体",
    )
    axis.hist(
        np.log10(np.maximum(pair["gamma_relative"], floor)),
        bins=40,
        alpha=0.65,
        label="对置双磁体",
    )
    axis.set_xlabel(r"$\log_{10}$ 相对 Gamma 灵敏度（rad$^{-1}$）")
    axis.set_ylabel("位姿数量")
    axis.set_title("E03 局部 Gamma 灵敏度分布")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "gamma_sensitivity_distribution.png", dpi=180)
    plt.close(fig)

    labels = [f"{value:.0e}" for value in rank_thresholds]
    x = np.arange(len(labels))
    width = 0.36
    single_fraction = [
        np.mean(single[f"rank_at_{value:.0e}"] == 6) for value in rank_thresholds
    ]
    pair_fraction = [
        np.mean(pair[f"rank_at_{value:.0e}"] == 6) for value in rank_thresholds
    ]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.bar(x - width / 2, single_fraction, width, label="单磁体")
    axis.bar(x + width / 2, pair_fraction, width, label="对置双磁体")
    axis.set_xticks(x, labels)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("相对奇异值阈值")
    axis.set_ylabel("有效秩 6 比例")
    axis.set_title("E03 尺度化相对 Jacobian 有效秩")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "rank6_fraction.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    scatter = axis.scatter(
        poses[:, 2] * 1000.0,
        poses[:, 4],
        c=np.log10(np.maximum(pair["gamma_relative"], floor)),
        s=14,
        alpha=0.75,
        cmap="viridis",
    )
    axis.set_xlabel("Z（mm）")
    axis.set_ylabel("Beta（度）")
    axis.set_title("对置双磁体局部 Gamma 灵敏度")
    colorbar = fig.colorbar(scatter, ax=axis)
    colorbar.set_label(r"$\log_{10}$ 相对灵敏度（rad$^{-1}$）")
    fig.tight_layout()
    fig.savefig(figure_dir / "pair_gamma_z_beta.png", dpi=180)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    config = load_json(args.config)
    mode = "smoke" if args.smoke else "formal"
    if mode == "smoke":
        count = int(config["sampling"]["smoke_pose_count"])
        output_dir = args.output_dir or Path(
            "experiments/E03_local_observability/smoke"
        )
    else:
        count = int(config["sampling"]["main_pose_count"])
        output_dir = args.output_dir or Path(
            f"experiments/E03_local_observability/{config['run_id']}"
        )

    protected = ["metrics.json", "samples.csv", "notes.md"]
    if output_dir.exists() and any((output_dir / name).exists() for name in protected):
        raise FileExistsError(
            f"Refusing to overwrite existing E03 output directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    source_cfg = config["source"]
    runtime_hashes = {
        "forward_model_sha256": sha256_file(Path(source_cfg["forward_model_path"])),
        "sensor_layout_source_sha256": sha256_file(
            Path(source_cfg["sensor_layout_source"])
        ),
        "symmetry_reference_sha256": sha256_file(
            Path(source_cfg["symmetry_reference_path"])
        ),
        "script_sha256": sha256_file(Path(__file__)),
        "config_sha256": sha256_file(args.config),
    }
    expected_hashes = {
        key: str(source_cfg[key])
        for key in (
            "forward_model_sha256",
            "sensor_layout_source_sha256",
            "symmetry_reference_sha256",
        )
    }
    hash_checks = {
        key: runtime_hashes[key].lower() == expected_hashes[key].lower()
        for key in expected_hashes
    }
    if not all(hash_checks.values()):
        raise RuntimeError(f"Frozen source hash mismatch: {hash_checks}")

    poses = sample_poses(config, count)
    single, pair = build_systems(config)
    single_fn = lambda pose: single_field(single, pose)
    pair_fn = lambda pose: pair_field(pair, pose)

    single_centers = np.vstack([single_fn(pose) for pose in poses])
    pair_centers = np.vstack([pair_fn(pose) for pose in poses])
    if not (np.isfinite(single_centers).all() and np.isfinite(pair_centers).all()):
        raise RuntimeError("Non-finite center field detected before Jacobian evaluation")

    single_norm = np.linalg.norm(single_centers, axis=1)
    pair_norm = np.linalg.norm(pair_centers, axis=1)
    single_median = float(np.median(single_norm))
    pair_median = float(np.median(pair_norm))
    amplitude_factor = pair_median / single_median
    epsilon_single = max(
        np.finfo(np.float64).tiny, 1e-12 * single_median
    )
    epsilon_pair = max(np.finfo(np.float64).tiny, 1e-12 * pair_median)
    low_signal_single = single_norm < 1e-6 * single_median
    low_signal_pair = pair_norm < 1e-6 * pair_median

    scales_cfg = config["pose_column_scales"]
    pose_scales = np.array(
        [
            scales_cfg["x_m"],
            scales_cfg["y_m"],
            scales_cfg["z_m"],
            np.deg2rad(scales_cfg["alpha_deg"]),
            np.deg2rad(scales_cfg["beta_deg"]),
            np.deg2rad(scales_cfg["gamma_deg"]),
        ],
        dtype=np.float64,
    )
    rank_thresholds = [
        float(value) for value in config["effective_rank"]["sensitivity_thresholds"]
    ]
    position_steps = [
        float(value) for value in config["finite_difference"]["position_steps_m"]
    ]
    angle_steps = [
        float(value) for value in config["finite_difference"]["angle_steps_deg"]
    ]
    if len(position_steps) != 3 or len(angle_steps) != 3:
        raise ValueError("E03 convergence check requires exactly three paired step sizes")

    single_by_step = []
    pair_by_step = []
    for position_step, angle_step in zip(position_steps, angle_steps):
        label = f"position={position_step:g}m angle={angle_step:g}deg"
        print(f"Evaluating {label}")
        single_by_step.append(
            evaluate_condition(
                "single",
                poses,
                single_centers,
                single_fn,
                position_step,
                angle_step,
                pose_scales,
                epsilon_single,
                rank_thresholds,
            )
        )
        pair_by_step.append(
            evaluate_condition(
                "pair",
                poses,
                pair_centers,
                pair_fn,
                position_step,
                angle_step,
                pose_scales,
                epsilon_pair,
                rank_thresholds,
            )
        )

    primary_index = position_steps.index(
        float(config["finite_difference"]["primary_position_step_m"])
    )
    expected_primary_angle = float(
        config["finite_difference"]["primary_angle_step_deg"]
    )
    if angle_steps[primary_index] != expected_primary_angle:
        raise ValueError(
            "Primary position and angle finite-difference steps are not paired"
        )
    primary_single = single_by_step[primary_index]
    primary_pair = pair_by_step[primary_index]
    single_all_gamma = np.concatenate(
        [metrics["gamma_relative"] for metrics in single_by_step]
    )
    numerical_floor = max(
        float(config["preregistered_thresholds"]["absolute_numerical_floor"]),
        float(np.percentile(single_all_gamma, 99)),
    )
    convergence = convergence_metrics(pair_by_step, numerical_floor)
    formal_verdict, formal_checks = classify_formal_result(
        config,
        primary_single,
        primary_pair,
        numerical_floor,
        convergence,
        amplitude_factor,
    )
    reported_verdict = (
        "SMOKE_ONLY_NO_SCIENTIFIC_CONCLUSION" if args.smoke else formal_verdict
    )

    invariants = field_invariants(poses, single_fn, pair_fn)
    invariants.update(
        {
            "source_hash_checks": hash_checks,
            "all_center_fields_finite": True,
            "single_all_steps_finite": bool(
                all(np.all(metrics["all_finite"]) for metrics in single_by_step)
            ),
            "pair_all_steps_finite": bool(
                all(np.all(metrics["all_finite"]) for metrics in pair_by_step)
            ),
        }
    )

    metrics = {
        "experiment_id": config["experiment_id"],
        "run_id": config["run_id"],
        "mode": mode,
        "scientific_conclusion_allowed": not args.smoke,
        "reported_verdict": reported_verdict,
        "formal_criteria_diagnostic_only_when_smoke": {
            "would_be_verdict": formal_verdict,
            "checks": formal_checks,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": count,
        "seed": int(config["seed"]),
        "source": runtime_hashes,
        "invariants": invariants,
        "amplitude_matching": {
            "single_median_field_norm_T": single_median,
            "pair_median_field_norm_T": pair_median,
            "fixed_single_multiplier": amplitude_factor,
            "single_matched_field_norm_T": summary(single_norm * amplitude_factor),
            "pair_field_norm_T": summary(pair_norm),
            "single_matched_gamma_raw_per_rad": summary(
                primary_single["gamma_raw"] * amplitude_factor
            ),
            "pair_gamma_raw_per_rad": summary(primary_pair["gamma_raw"]),
            "single_matched_raw_min_scaled_singular": summary(
                primary_single["raw_min_scaled_singular"] * amplitude_factor
            ),
            "pair_raw_min_scaled_singular": summary(
                primary_pair["raw_min_scaled_singular"]
            ),
            "pose_dependent_scaling_used": False,
        },
        "relative_normalization": {
            "single_epsilon_T": epsilon_single,
            "pair_epsilon_T": epsilon_pair,
            "single_low_signal_count": int(np.count_nonzero(low_signal_single)),
            "pair_low_signal_count": int(np.count_nonzero(low_signal_pair)),
            "low_signal_samples_excluded": False,
        },
        "numerical_floor_gamma_relative_per_rad": numerical_floor,
        "step_sizes": [
            {
                "position_step_m": position_step,
                "angle_step_deg": angle_step,
                "single": condition_summary(single_metrics, rank_thresholds),
                "pair": condition_summary(pair_metrics, rank_thresholds),
            }
            for position_step, angle_step, single_metrics, pair_metrics in zip(
                position_steps, angle_steps, single_by_step, pair_by_step
            )
        ],
        "primary_step": {
            "position_step_m": position_steps[primary_index],
            "angle_step_deg": angle_steps[primary_index],
            "single": condition_summary(primary_single, rank_thresholds),
            "pair": condition_summary(primary_pair, rank_thresholds),
        },
        "stratified_primary": stratified_metrics(
            poses, config, primary_single, primary_pair
        ),
        "convergence": convergence,
        "limitations": [
            "Ideal dipole forward model only",
            "Identity equal-variance whitening surrogate",
            "Local P2 evidence only; no global-identifiability claim",
            "Smoke mode cannot support a scientific conclusion" if args.smoke else "",
        ],
    }
    metrics["limitations"] = [item for item in metrics["limitations"] if item]

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    write_samples_csv(
        output_dir / "samples.csv",
        poses,
        primary_single,
        primary_pair,
        low_signal_single,
        low_signal_pair,
    )
    write_degeneracies_csv(
        output_dir / "degeneracies.csv", poses, primary_pair, low_signal_pair
    )
    save_figures(
        output_dir / "figures",
        poses,
        primary_single,
        primary_pair,
        numerical_floor,
        rank_thresholds,
    )

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }
    with (output_dir / "environment.txt").open("w", encoding="utf-8") as handle:
        for key, value in environment.items():
            handle.write(f"{key}: {value}\n")
    with (output_dir / "source_version.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"git_head_at_preregistration: {source_cfg['git_head_at_preregistration']}\n")
        for key, value in runtime_hashes.items():
            handle.write(f"{key}: {value}\n")
    with (output_dir / "notes.md").open("w", encoding="utf-8") as handle:
        mode_zh = "冒烟测试" if args.smoke else "正式实验"
        handle.write(f"# E03 {mode_zh}记录\n\n")
        handle.write(f"- 样本数：{count}\n")
        handle.write(f"- 程序判定：`{reported_verdict}`\n")
        handle.write("- 正式实验：" + ("是\n" if not args.smoke else "否\n"))
        if args.smoke:
            handle.write(
                "- 解释：仅用于工程冒烟测试，不得把诊断判据引用为科研结论。\n"
            )
        handle.write(f"- 全部不变量：`{json.dumps(invariants, ensure_ascii=False)}`\n")

    print(f"E03 {mode_zh}结果目录：{output_dir}")
    print(f"程序判定：{reported_verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
