"""Locked-test evaluation for E06.

This entry refuses to open test arrays until all twelve validation-selected
checkpoints, the Smoke result, the pre-run audit, and explicit researcher
authorization are present.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from e06_dataset import CELL_SPECS, E06AlignedDataset, build_dataloader, load_config
from e06_model import E06PoseNet, c2_geodesic_rad, so3_geodesic_rad


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "experiments/E06_magnet_time_2x2/config.yaml"
EXPERIMENT_ROOT = ROOT / "experiments/E06_magnet_time_2x2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--locked-test", action="store_true", required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _verify_frozen_and_audited_sources(audit: dict[str, Any]) -> None:
    lock = json.loads(
        (EXPERIMENT_ROOT / "preregistration.lock.json").read_text(encoding="utf-8")
    )
    for relative, expected in lock["frozen_files"].items():
        if sha256_file(ROOT / relative) != expected:
            raise RuntimeError(f"预注册冻结文件已变化：{relative}")
    for relative, expected in audit.get("source_sha256", {}).items():
        if sha256_file(ROOT / relative) != expected:
            raise RuntimeError(f"源码在pre-run audit后发生变化：{relative}")


def require_locked_test_gate(
    config: dict[str, Any], config_path: Path
) -> dict[str, Path]:
    audit_path = EXPERIMENT_ROOT / "pre_run_audit.json"
    authorization_path = EXPERIMENT_ROOT / "formal_authorization.json"
    if not audit_path.exists() or not authorization_path.exists():
        raise RuntimeError("缺少pre-run audit或研究者正式授权")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    if audit.get("verdict") != "PRE_RUN_AUDIT_PASS":
        raise RuntimeError("pre-run audit未通过")
    if audit.get("smoke_verdict") != "SMOKE_PASS_NO_SCIENTIFIC_CONCLUSION":
        raise RuntimeError("Smoke未通过")
    if authorization.get("authorized") is not True:
        raise RuntimeError("研究者未授权正式训练/测试")
    if authorization.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("正式授权绑定的config哈希不匹配")
    if authorization.get("pre_run_audit_sha256") != sha256_file(audit_path):
        raise RuntimeError("正式授权绑定的pre-run audit哈希不匹配")
    _verify_frozen_and_audited_sources(audit)

    checkpoints: dict[str, Path] = {}
    for cell in CELL_SPECS:
        for seed in config["training"]["formal_seeds"]:
            key = f"{cell}:{int(seed)}"
            path = (
                EXPERIMENT_ROOT
                / "run_001/train"
                / f"cell_{cell}"
                / f"seed_{int(seed)}"
                / "best_validation.pt"
            )
            if not path.exists():
                raise RuntimeError(f"缺少正式checkpoint：{key}")
            checkpoints[key] = path
    if len(checkpoints) != 12:
        raise RuntimeError("正式checkpoint数量不是12")

    lock_path = EXPERIMENT_ROOT / "run_001/checkpoint_lock.json"
    current = {key: sha256_file(path) for key, path in sorted(checkpoints.items())}
    if lock_path.exists():
        frozen = json.loads(lock_path.read_text(encoding="utf-8"))
        if frozen.get("checkpoints") != current:
            raise RuntimeError("checkpoint哈希与既有锁不一致")
    else:
        write_json(
            lock_path,
            {
                "experiment_id": "E06",
                "count": len(current),
                "selection_source": "validation_only",
                "test_opened_before_lock": False,
                "checkpoints": current,
            },
        )
    return checkpoints


def matrix_to_angles_deg(rotation: np.ndarray) -> np.ndarray:
    """Invert the E05 frame convention for component-level diagnostics only."""
    yt = rotation[:, :, 1]
    xt = rotation[:, :, 0]
    alpha = np.arctan2(yt[:, 1], yt[:, 0])
    beta = np.arccos(np.clip(yt[:, 2], -1.0, 1.0))
    xt0 = np.stack(
        (
            np.cos(alpha) * np.cos(beta),
            np.sin(alpha) * np.cos(beta),
            -np.sin(beta),
        ),
        axis=1,
    )
    basis = np.cross(yt, xt0)
    gamma = np.arctan2(np.sum(basis * xt, axis=1), np.sum(xt0 * xt, axis=1))
    return np.rad2deg(np.stack((alpha, beta, gamma), axis=1)) % 360.0


def circular_error_deg(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.abs((first - second + 180.0) % 360.0 - 180.0)


def evaluate_checkpoint(
    config_path: Path,
    config: dict[str, Any],
    cell: str,
    seed: int,
    checkpoint_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    dataset = E06AlignedDataset(config_path, "test", cell)
    loader = build_dataloader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        seed=seed,
        device=device,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("cell") != cell or int(checkpoint.get("seed")) != seed:
        raise RuntimeError("checkpoint身份与请求不一致")
    if checkpoint.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("checkpoint使用的config哈希不匹配")
    if checkpoint.get("dataset_root_digest_sha256") != config["dataset"][
        "dataset_root_digest_sha256"
    ]:
        raise RuntimeError("checkpoint使用的数据集摘要不匹配")
    model = E06PoseNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    arrays: dict[str, list[Any]] = {
        "position_pred_m": [],
        "position_true_m": [],
        "rotation_pred": [],
        "rotation_true": [],
        "rotation_c2": [],
        "angles_true_deg": [],
        "episode_id": [],
        "family": [],
        "evaluation_subset": [],
        "target_frame": [],
    }
    center = np.asarray(config["position_target"]["center_m"], dtype=np.float32)
    half_range = np.asarray(
        config["position_target"]["half_range_m"], dtype=np.float32
    )
    with torch.no_grad():
        latency_input: torch.Tensor | None = None
        for batch in loader:
            field_device = batch["field"].to(device, non_blocking=True)
            if latency_input is None:
                latency_input = field_device[0:1].clone()
            output = model(field_device)
            position_norm = output["position_norm"].cpu().numpy()
            arrays["position_pred_m"].append(position_norm * half_range + center)
            arrays["position_true_m"].append(batch["position_m"].numpy())
            arrays["rotation_pred"].append(output["rotation_matrix"].cpu().numpy())
            arrays["rotation_true"].append(batch["rotation_matrix"].numpy())
            arrays["rotation_c2"].append(batch["rotation_matrix_c2"].numpy())
            arrays["angles_true_deg"].append(batch["angles_deg"].numpy())
            arrays["episode_id"].extend(batch["episode_id"])
            arrays["family"].extend(batch["family"])
            arrays["evaluation_subset"].extend(batch["evaluation_subset"])
            arrays["target_frame"].extend(batch["target_frame"].numpy().tolist())

    numeric_keys = (
        "position_pred_m",
        "position_true_m",
        "rotation_pred",
        "rotation_true",
        "rotation_c2",
        "angles_true_deg",
    )
    merged = {key: np.concatenate(arrays[key], axis=0) for key in numeric_keys}
    merged.update(
        {
            "episode_id": np.asarray(arrays["episode_id"]),
            "family": np.asarray(arrays["family"]),
            "evaluation_subset": np.asarray(arrays["evaluation_subset"]),
            "target_frame": np.asarray(arrays["target_frame"], dtype=np.int32),
        }
    )
    tensor_pred = torch.from_numpy(merged["rotation_pred"])
    tensor_true = torch.from_numpy(merged["rotation_true"])
    tensor_c2 = torch.from_numpy(merged["rotation_c2"])
    raw_rad = so3_geodesic_rad(tensor_pred, tensor_true).numpy()
    c2_rad, branch, margin = c2_geodesic_rad(tensor_pred, tensor_true, tensor_c2)
    merged["position_error_mm"] = (
        np.linalg.norm(merged["position_pred_m"] - merged["position_true_m"], axis=1)
        * 1000.0
    )
    merged["raw_so3_error_deg"] = np.rad2deg(raw_rad)
    merged["c2_error_deg"] = np.rad2deg(c2_rad.numpy())
    merged["branch_id"] = branch.numpy()
    merged["branch_margin_deg"] = np.rad2deg(margin.numpy())
    predicted_angles = matrix_to_angles_deg(merged["rotation_pred"])
    merged["euler_circular_error_deg"] = circular_error_deg(
        predicted_angles, merged["angles_true_deg"]
    )
    if latency_input is None:
        raise RuntimeError("test loader没有样本")
    latency_ms = benchmark_batch1_latency(model, latency_input, device)

    output_dir = EXPERIMENT_ROOT / "run_001/test" / f"cell_{cell}" / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.npz"
    if predictions_path.exists():
        raise FileExistsError(f"拒绝覆盖已有test预测：{predictions_path}")
    np.savez_compressed(predictions_path, **merged)
    episode_metrics = aggregate_episodes(merged)
    write_json(output_dir / "episode_metrics.json", episode_metrics)
    return {
        "cell": cell,
        "seed": seed,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "predictions": predictions_path.relative_to(ROOT).as_posix(),
        "predictions_sha256": sha256_file(predictions_path),
        "episode_metrics": episode_metrics,
        "stratified_metrics": aggregate_strata(merged),
        "engineering": {
            "batch1_latency_ms": latency_ms,
            "peak_cuda_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else None
            ),
            "device": str(device),
        },
    }


def benchmark_batch1_latency(
    model: E06PoseNet,
    field: torch.Tensor,
    device: torch.device,
    *,
    warmup: int = 20,
    repeats: int = 100,
) -> dict[str, float | int]:
    timings = np.empty(repeats, dtype=np.float64)
    with torch.no_grad():
        for _ in range(warmup):
            model(field)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for index in range(repeats):
            start = time.perf_counter()
            model(field)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings[index] = (time.perf_counter() - start) * 1000.0
    return {
        "warmup": warmup,
        "repeats": repeats,
        "mean_ms": float(np.mean(timings)),
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
    }


def _distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def aggregate_episodes(arrays: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode_id in dict.fromkeys(arrays["episode_id"].tolist()):
        indices = np.flatnonzero(arrays["episode_id"] == episode_id)
        order = indices[np.argsort(arrays["target_frame"][indices])]
        branches = arrays["branch_id"][order]
        switch_count = int(np.count_nonzero(np.diff(branches)))
        transitions = max(len(order) - 1, 1)
        rows.append(
            {
                "episode_id": str(episode_id),
                "family": str(arrays["family"][order[0]]),
                "evaluation_subset": str(arrays["evaluation_subset"][order[0]]),
                "target_count": int(len(order)),
                "position": _distribution(arrays["position_error_mm"][order]),
                "raw_so3": _distribution(arrays["raw_so3_error_deg"][order]),
                "c2": _distribution(arrays["c2_error_deg"][order]),
                "alpha_circular_mean_deg": float(
                    np.mean(arrays["euler_circular_error_deg"][order, 0])
                ),
                "beta_circular_mean_deg": float(
                    np.mean(arrays["euler_circular_error_deg"][order, 1])
                ),
                "gamma_circular_mean_deg": float(
                    np.mean(arrays["euler_circular_error_deg"][order, 2])
                ),
                "branch_switch_count": switch_count,
                "branch_switches_per_1000": switch_count / transitions * 1000.0,
                "branch_margin_median_deg": float(
                    np.median(arrays["branch_margin_deg"][order])
                ),
            }
        )
    return rows


def aggregate_strata(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compute frozen auxiliary strata without excluding any sample."""
    position = arrays["position_error_mm"]
    raw_so3 = arrays["raw_so3_error_deg"]
    c2 = arrays["c2_error_deg"]

    def summarize(mask: np.ndarray) -> dict[str, Any]:
        indices = np.flatnonzero(mask)
        if len(indices) == 0:
            return {"frame_count": 0, "episode_count": 0}
        return {
            "frame_count": int(len(indices)),
            "episode_count": int(len(np.unique(arrays["episode_id"][indices]))),
            "position_mm": _distribution(position[indices]),
            "raw_so3_deg": _distribution(raw_so3[indices]),
            "c2_deg": _distribution(c2[indices]),
        }

    result: dict[str, Any] = {"all": summarize(np.ones(len(position), dtype=bool))}
    result["evaluation_subset"] = {
        str(value): summarize(arrays["evaluation_subset"] == value)
        for value in sorted(np.unique(arrays["evaluation_subset"]))
    }
    result["family"] = {
        str(value): summarize(arrays["family"] == value)
        for value in sorted(np.unique(arrays["family"]))
    }

    z_values = arrays["position_true_m"][:, 2]
    z_edges = np.linspace(0.05, 0.15, 4)
    result["z_equal_width_3"] = {}
    for index in range(3):
        lower, upper = z_edges[index], z_edges[index + 1]
        mask = (z_values >= lower) & (
            (z_values <= upper) if index == 2 else (z_values < upper)
        )
        label = f"{lower:.6f}_to_{upper:.6f}_m"
        result["z_equal_width_3"][label] = summarize(mask)

    beta_values = arrays["angles_true_deg"][:, 1]
    beta_edges = np.linspace(10.0, 170.0, 4)
    result["beta_equal_width_3"] = {}
    for index in range(3):
        lower, upper = beta_edges[index], beta_edges[index + 1]
        mask = (beta_values >= lower) & (
            (beta_values <= upper) if index == 2 else (beta_values < upper)
        )
        label = f"{lower:.6f}_to_{upper:.6f}_deg"
        result["beta_equal_width_3"][label] = summarize(mask)
    return result


def hierarchical_bootstrap(
    baseline: dict[int, dict[str, float]],
    treatment: dict[int, dict[str, float]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    seeds = sorted(baseline)
    point_baseline = np.mean([np.mean(list(baseline[s].values())) for s in seeds])
    point_treatment = np.mean([np.mean(list(treatment[s].values())) for s in seeds])
    point = (point_baseline - point_treatment) / max(point_baseline, np.finfo(float).tiny)
    samples = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        base_values: list[float] = []
        treat_values: list[float] = []
        for sampled_seed in sampled_seeds:
            episode_ids = sorted(baseline[int(sampled_seed)])
            chosen = rng.choice(episode_ids, size=len(episode_ids), replace=True)
            base_values.extend(baseline[int(sampled_seed)][episode] for episode in chosen)
            treat_values.extend(treatment[int(sampled_seed)][episode] for episode in chosen)
        base_mean = float(np.mean(base_values))
        treatment_mean = float(np.mean(treat_values))
        samples[index] = (base_mean - treatment_mean) / max(
            base_mean, np.finfo(float).tiny
        )
    return {
        "relative_reduction": float(point),
        "ci95_lower": float(np.percentile(samples, 2.5)),
        "ci95_upper": float(np.percentile(samples, 97.5)),
    }


def hierarchical_interaction_bootstrap(
    cells: dict[str, dict[int, dict[str, float]]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, float]:
    """Estimate (C-D) - (A-B): extra temporal benefit in the pair condition."""
    rng = np.random.default_rng(seed)
    seeds = sorted(cells["A"])

    def interaction_for(training_seeds: list[int], resample: bool) -> float:
        values: list[float] = []
        for training_seed in training_seeds:
            episode_ids = sorted(cells["A"][training_seed])
            chosen = (
                rng.choice(episode_ids, size=len(episode_ids), replace=True)
                if resample
                else episode_ids
            )
            for episode in chosen:
                single_time_gain = (
                    cells["A"][training_seed][episode]
                    - cells["B"][training_seed][episode]
                )
                pair_time_gain = (
                    cells["C"][training_seed][episode]
                    - cells["D"][training_seed][episode]
                )
                values.append(pair_time_gain - single_time_gain)
        return float(np.mean(values))

    point = interaction_for(seeds, resample=False)
    samples = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sampled = [int(value) for value in rng.choice(seeds, size=len(seeds), replace=True)]
        samples[index] = interaction_for(sampled, resample=True)
    return {
        "difference_in_differences": point,
        "ci95_lower": float(np.percentile(samples, 2.5)),
        "ci95_upper": float(np.percentile(samples, 97.5)),
        "positive_means_temporal_context_helps_pair_more": True,
    }


def build_contrasts(config: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    by_cell_seed: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    for result in results:
        orientation = {
            row["episode_id"]: float(row["c2"]["rmse"])
            for row in result["episode_metrics"]
        }
        position = {
            row["episode_id"]: float(row["position"]["rmse"])
            for row in result["episode_metrics"]
        }
        by_cell_seed.setdefault(result["cell"], {})[int(result["seed"])] = {
            "orientation_c2_rmse_deg": orientation,
            "position_rmse_mm": position,
        }
    pairs = {
        "structure_single_frame": ("A", "C"),
        "structure_temporal": ("B", "D"),
        "time_single_magnet": ("A", "B"),
        "time_opposing_pair": ("C", "D"),
    }
    output: dict[str, Any] = {}
    bootstrap_cfg = config["evaluation"]["bootstrap"]
    for offset, (name, (baseline_cell, treatment_cell)) in enumerate(pairs.items()):
        output[name] = {}
        for metric in ("orientation_c2_rmse_deg", "position_rmse_mm"):
            baseline = {
                seed: values[metric]
                for seed, values in by_cell_seed[baseline_cell].items()
            }
            treatment = {
                seed: values[metric]
                for seed, values in by_cell_seed[treatment_cell].items()
            }
            estimate = hierarchical_bootstrap(
                baseline,
                treatment,
                replicates=int(bootstrap_cfg["replicates"]),
                seed=int(bootstrap_cfg["bootstrap_seed"]) + offset,
            )
            seed_directions = []
            for training_seed in sorted(baseline):
                base_mean = np.mean(list(baseline[training_seed].values()))
                treatment_mean = np.mean(list(treatment[training_seed].values()))
                seed_directions.append(bool(treatment_mean < base_mean))
            estimate["all_seed_directions_positive"] = all(seed_directions)
            estimate["supported"] = bool(
                estimate["relative_reduction"]
                >= float(config["decision"]["minimum_practical_relative_reduction"])
                and estimate["ci95_lower"] > 0.0
                and all(seed_directions)
            )
            output[name][metric] = estimate
    interaction: dict[str, Any] = {}
    for metric_offset, metric in enumerate(
        ("orientation_c2_rmse_deg", "position_rmse_mm")
    ):
        cells = {
            cell: {
                seed: values[metric]
                for seed, values in by_cell_seed[cell].items()
            }
            for cell in CELL_SPECS
        }
        interaction[metric] = hierarchical_interaction_bootstrap(
            cells,
            replicates=int(bootstrap_cfg["replicates"]),
            seed=int(bootstrap_cfg["bootstrap_seed"]) + 100 + metric_offset,
        )

    threshold = float(config["decision"]["minimum_practical_relative_reduction"])

    def factor_verdict(first: str, second: str) -> str:
        effects = [
            output[first]["orientation_c2_rmse_deg"],
            output[second]["orientation_c2_rmse_deg"],
        ]
        supported = [bool(effect["supported"]) for effect in effects]
        if all(supported):
            return "SUPPORTED"
        if any(supported):
            return "CONTEXT_DEPENDENT"
        if all(float(effect["ci95_upper"]) < threshold for effect in effects):
            return "NO_PRACTICALLY_RELEVANT_EFFECT_AT_5_PERCENT"
        return "INCONCLUSIVE"

    return {
        "pre_registered_contrasts": output,
        "interaction_auxiliary": interaction,
        "factor_verdicts": {
            "structure": factor_verdict(
                "structure_single_frame", "structure_temporal"
            ),
            "time": factor_verdict("time_single_magnet", "time_opposing_pair"),
        },
    }


def write_failures(results: list[dict[str, Any]], path: Path) -> None:
    """Save all episodes ordered by C2 error; no post-hoc failure threshold is invented."""
    rows: list[dict[str, Any]] = []
    for result in results:
        for episode in result["episode_metrics"]:
            rows.append(
                {
                    "cell": result["cell"],
                    "seed": result["seed"],
                    "episode_id": episode["episode_id"],
                    "family": episode["family"],
                    "evaluation_subset": episode["evaluation_subset"],
                    "position_rmse_mm": episode["position"]["rmse"],
                    "c2_rmse_deg": episode["c2"]["rmse"],
                    "raw_so3_rmse_deg": episode["raw_so3"]["rmse"],
                    "branch_switches_per_1000": episode["branch_switches_per_1000"],
                }
            )
    rows.sort(key=lambda row: float(row["c2_rmse_deg"]), reverse=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    checkpoints = require_locked_test_gate(config, config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: list[dict[str, Any]] = []
    for cell in CELL_SPECS:
        for seed_value in config["training"]["formal_seeds"]:
            seed = int(seed_value)
            results.append(
                evaluate_checkpoint(
                    config_path,
                    config,
                    cell,
                    seed,
                    checkpoints[f"{cell}:{seed}"],
                    device,
                )
            )
    run_root = EXPERIMENT_ROOT / "run_001"
    contrasts = build_contrasts(config, results)
    write_json(run_root / "metrics.json", {"cells": results})
    write_json(run_root / "contrast_metrics.json", contrasts)
    write_failures(results, run_root / "failures.csv")
    print("E06 locked test评价完成；请先审计机器可读主指标，再查看辅助图。")


if __name__ == "__main__":
    main()
