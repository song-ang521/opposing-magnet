"""E04 全局二义性搜索：单磁体连续等价与对置磁体非 C2 碰撞审计。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.stats import qmc

from magnet_model import MagnetModel, OpposingMagnetPair
from symmetry_audit import SENSOR_POSITIONS, c2_equivalent_pose, frame_from_pose


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FieldFunction = Callable[[np.ndarray], np.ndarray]
C2_MATRIX = np.diag([-1.0, -1.0, 1.0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/E04_global_ambiguity/config.yaml"),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="只运行工程冒烟测试。")
    mode.add_argument("--formal", action="store_true", help="显式运行正式实验。")
    parser.add_argument("--output-dir", type=Path, default=None)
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
    if finite.size:
        result.update(
            {
                "min": float(np.min(finite)),
                "p01": float(np.percentile(finite, 1)),
                "p05": float(np.percentile(finite, 5)),
                "median": float(np.median(finite)),
                "mean": float(np.mean(finite)),
                "p95": float(np.percentile(finite, 95)),
                "p99": float(np.percentile(finite, 99)),
                "max": float(np.max(finite)),
            }
        )
    return result


def build_systems(config: dict) -> tuple[MagnetModel, OpposingMagnetPair]:
    magnet = config["magnet"]
    kwargs = {
        "radius": float(magnet["radius_m"]),
        "height": float(magnet["height_m"]),
        "M": float(magnet["magnetization_a_per_m"]),
        "mu_r": float(magnet["relative_permeability"]),
    }
    single = MagnetModel(**kwargs)
    pair = OpposingMagnetPair(MagnetModel(**kwargs), MagnetModel(**kwargs))
    expected_separation = float(config["opposing_pair"]["center_separation_m"])
    if not np.isclose(pair.D, expected_separation, rtol=0.0, atol=1e-15):
        raise ValueError("对置磁体中心间距与冻结配置不一致")
    return single, pair


def single_field(single: MagnetModel, pose: np.ndarray) -> np.ndarray:
    frame = frame_from_pose(pose)
    return single.compute_field_vectorized(
        pose[:3], frame[:, 1], SENSOR_POSITIONS
    ).reshape(-1)


def pair_field(pair: OpposingMagnetPair, pose: np.ndarray) -> np.ndarray:
    return pair.compute_total_field(pose, SENSOR_POSITIONS).reshape(-1)


def sample_sobol(config: dict, count: int, seed: int) -> np.ndarray:
    if count <= 0 or count & (count - 1):
        raise ValueError("Sobol 样本数必须是正的 2 的整数次幂")
    workspace = config["workspace"]
    lower = np.array(
        [
            workspace["x_m"][0],
            workspace["y_m"][0],
            workspace["z_m"][0],
            workspace["alpha_deg"][0],
            workspace["beta_deg"][0],
            workspace["gamma_deg"][0],
        ],
        dtype=np.float64,
    )
    upper = np.array(
        [
            workspace["x_m"][1],
            workspace["y_m"][1],
            workspace["z_m"][1],
            workspace["alpha_deg"][1],
            workspace["beta_deg"][1],
            workspace["gamma_deg"][1],
        ],
        dtype=np.float64,
    )
    sampler = qmc.Sobol(d=6, scramble=True, seed=seed)
    unit = sampler.random_base2(int(np.log2(count)))
    return qmc.scale(unit, lower, upper).astype(np.float64)


def evaluate_fields(
    poses: np.ndarray, field_function: FieldFunction, label: str
) -> np.ndarray:
    fields = np.empty((len(poses), SENSOR_POSITIONS.shape[0] * 3), dtype=np.float64)
    interval = max(1, len(poses) // 8)
    for index, pose in enumerate(poses):
        fields[index] = field_function(pose)
        if len(poses) >= 2048 and (index + 1) % interval == 0:
            print(f"{label}：{index + 1}/{len(poses)}")
    if not np.isfinite(fields).all():
        raise RuntimeError(f"{label} 出现非有限磁场")
    return fields


def d_plus(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) + np.linalg.norm(second))
    denominator = max(denominator, np.finfo(np.float64).tiny)
    return float(2.0 * np.linalg.norm(first - second) / denominator)


def d_minus(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) + np.linalg.norm(second))
    denominator = max(denominator, np.finfo(np.float64).tiny)
    return float(2.0 * np.linalg.norm(first + second) / denominator)


def rms_difference(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(first - second))))


def rotation_geodesic_rad(first: np.ndarray, second: np.ndarray) -> float:
    cosine = (float(np.trace(first.T @ second)) - 1.0) / 2.0
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def vector_angle_rad(first: np.ndarray, second: np.ndarray) -> float:
    cosine = float(np.dot(first, second)) / max(
        float(np.linalg.norm(first) * np.linalg.norm(second)),
        np.finfo(np.float64).tiny,
    )
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def pose_relation(
    first: np.ndarray, second: np.ndarray, condition: str, config: dict
) -> dict[str, float | bool]:
    position_distance = float(np.linalg.norm(first[:3] - second[:3]))
    if condition == "single":
        first_y = frame_from_pose(first)[:, 1]
        second_y = frame_from_pose(second)[:, 1]
        orientation_distance = vector_angle_rad(first_y, second_y)
        direct_distance = orientation_distance
        c2_distance = orientation_distance
    else:
        first_frame = frame_from_pose(first)
        second_frame = frame_from_pose(second)
        direct_distance = rotation_geodesic_rad(first_frame, second_frame)
        c2_distance = rotation_geodesic_rad(
            first_frame, second_frame @ C2_MATRIX
        )
        orientation_distance = min(direct_distance, c2_distance)

    pose_cfg = config["pose_equivalence"]
    local = bool(
        position_distance <= float(pose_cfg["local_position_threshold_m"])
        and orientation_distance
        <= np.deg2rad(float(pose_cfg["local_rotation_threshold_deg"]))
    )
    return {
        "position_distance_m": position_distance,
        "orientation_quotient_distance_rad": orientation_distance,
        "direct_rotation_distance_rad": direct_distance,
        "c2_rotation_distance_rad": c2_distance,
        "known_or_local_equivalent": local,
    }


def make_controls(
    config: dict, count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = sample_sobol(config, count, int(config["seeds"]["controls"]))
    rng = np.random.default_rng(int(config["seeds"]["controls"]) + 1)
    shift_range = config["controls"]["single_gamma_shift_deg_range"]
    single_counterpart = base.copy()
    single_counterpart[:, 5] = (
        single_counterpart[:, 5]
        + rng.uniform(float(shift_range[0]), float(shift_range[1]), count)
    ) % 360.0
    c2_counterpart = np.vstack([c2_equivalent_pose(pose) for pose in base])
    gamma180_counterpart = base.copy()
    gamma180_counterpart[:, 5] = (gamma180_counterpart[:, 5] + 180.0) % 360.0
    return base, single_counterpart, c2_counterpart, gamma180_counterpart


def retrieval_recall(
    query_fields: np.ndarray,
    counterpart_fields: np.ndarray,
    natural_reference_fields: np.ndarray,
    scale: float,
    neighbors: int,
    opposite: bool = False,
) -> tuple[float, np.ndarray]:
    augmented = np.vstack((natural_reference_fields, counterpart_fields)) / scale
    if opposite:
        augmented = -augmented
    tree = cKDTree(augmented)
    k = min(neighbors, len(augmented))
    _, indices = tree.query(query_fields / scale, k=k, eps=0.0, workers=-1)
    if indices.ndim == 1:
        indices = indices[:, None]
    offset = len(natural_reference_fields)
    recovered = np.array(
        [offset + index in indices[index] for index in range(len(query_fields))],
        dtype=bool,
    )
    return float(np.mean(recovered)), recovered


def control_audit(
    config: dict,
    base: np.ndarray,
    single_counterpart: np.ndarray,
    c2_counterpart: np.ndarray,
    gamma180_counterpart: np.ndarray,
    single_fn: FieldFunction,
    pair_fn: FieldFunction,
    single_reference_fields: np.ndarray,
    pair_reference_fields: np.ndarray,
    single_scale: float,
    pair_scale: float,
) -> tuple[list[dict], dict]:
    base_single = evaluate_fields(base, single_fn, "单磁体控制查询")
    counterpart_single = evaluate_fields(
        single_counterpart, single_fn, "单磁体 Gamma 控制参考"
    )
    base_pair = evaluate_fields(base, pair_fn, "对置磁体控制查询")
    counterpart_c2 = evaluate_fields(c2_counterpart, pair_fn, "对置磁体 C2 控制参考")
    counterpart_gamma180 = evaluate_fields(
        gamma180_counterpart, pair_fn, "对置磁体 Gamma+180°控制参考"
    )
    neighbors = int(config["nearest_neighbor_search"]["neighbors_per_query"])
    single_recall, single_recovered = retrieval_recall(
        base_single,
        counterpart_single,
        single_reference_fields,
        single_scale,
        neighbors,
    )
    c2_recall, c2_recovered = retrieval_recall(
        base_pair,
        counterpart_c2,
        pair_reference_fields,
        pair_scale,
        neighbors,
    )
    anti_recall, anti_recovered = retrieval_recall(
        base_pair,
        counterpart_gamma180,
        pair_reference_fields,
        pair_scale,
        neighbors,
        opposite=True,
    )

    rows: list[dict] = []
    single_residuals = []
    c2_residuals = []
    anti_residuals = []
    anti_same_residuals = []
    for index in range(len(base)):
        single_value = d_plus(base_single[index], counterpart_single[index])
        c2_value = d_plus(base_pair[index], counterpart_c2[index])
        anti_value = d_minus(base_pair[index], counterpart_gamma180[index])
        anti_same = d_plus(base_pair[index], counterpart_gamma180[index])
        single_residuals.append(single_value)
        c2_residuals.append(c2_value)
        anti_residuals.append(anti_value)
        anti_same_residuals.append(anti_same)
        for control_type, value_plus, value_minus, recovered in (
            ("single_gamma_equivalent", single_value, None, single_recovered[index]),
            ("pair_c2_same_field", c2_value, None, c2_recovered[index]),
            ("pair_gamma180_opposite", anti_same, anti_value, anti_recovered[index]),
        ):
            rows.append(
                {
                    "control_type": control_type,
                    "control_index": index,
                    "d_plus": value_plus,
                    "d_minus": "" if value_minus is None else value_minus,
                    "retrieved": bool(recovered),
                }
            )

    threshold = float(config["controls"]["required_physical_residual_max"])
    required_recall = float(config["controls"]["required_retrieval_recall"])
    metrics = {
        "single_gamma_d_plus": summary(np.asarray(single_residuals)),
        "pair_c2_d_plus": summary(np.asarray(c2_residuals)),
        "pair_gamma180_d_minus": summary(np.asarray(anti_residuals)),
        "pair_gamma180_d_plus": summary(np.asarray(anti_same_residuals)),
        "single_gamma_retrieval_recall": single_recall,
        "pair_c2_retrieval_recall": c2_recall,
        "pair_gamma180_opposite_retrieval_recall": anti_recall,
        "checks": {
            "single_gamma_residual": bool(max(single_residuals) <= threshold),
            "pair_c2_residual": bool(max(c2_residuals) <= threshold),
            "pair_gamma180_opposite_residual": bool(max(anti_residuals) <= threshold),
            "pair_gamma180_not_same_field": bool(min(anti_same_residuals) > threshold),
            "single_gamma_retrieval": bool(single_recall >= required_recall),
            "pair_c2_retrieval": bool(c2_recall >= required_recall),
            "pair_gamma180_opposite_retrieval": bool(anti_recall >= required_recall),
        },
    }
    return rows, metrics


def search_natural(
    condition: str,
    query_poses: np.ndarray,
    query_fields: np.ndarray,
    reference_poses: np.ndarray,
    reference_fields: np.ndarray,
    scale: float,
    config: dict,
    amplitude_multiplier: float,
) -> tuple[list[dict], int]:
    search_cfg = config["nearest_neighbor_search"]
    neighbors = min(int(search_cfg["neighbors_per_query"]), len(reference_poses))
    tree = cKDTree(reference_fields / scale)
    distances, indices = tree.query(
        query_fields / scale,
        k=neighbors,
        eps=float(search_cfg["approximation_epsilon"]),
        workers=int(search_cfg["workers"]),
    )
    if indices.ndim == 1:
        indices = indices[:, None]
        distances = distances[:, None]

    rows: list[dict] = []
    missing = 0
    for query_index in range(len(query_poses)):
        best: dict | None = None
        for neighbor_position, reference_index in enumerate(indices[query_index]):
            relation = pose_relation(
                query_poses[query_index],
                reference_poses[int(reference_index)],
                condition,
                config,
            )
            if relation["known_or_local_equivalent"]:
                continue
            value = d_plus(query_fields[query_index], reference_fields[reference_index])
            if best is None or value < best["d_plus"]:
                best = {
                    "condition": condition,
                    "query_index": query_index,
                    "reference_index": int(reference_index),
                    "retrieval_scaled_l2": float(distances[query_index, neighbor_position]),
                    "d_plus": value,
                    "raw_rms_difference_T": rms_difference(
                        query_fields[query_index], reference_fields[reference_index]
                    ),
                    "amplitude_matched_rms_difference_T": rms_difference(
                        query_fields[query_index] * amplitude_multiplier,
                        reference_fields[reference_index] * amplitude_multiplier,
                    ),
                    **relation,
                }
        if best is None:
            missing += 1
            continue
        for prefix, pose in (
            ("query", query_poses[query_index]),
            ("reference", reference_poses[best["reference_index"]]),
        ):
            for name, value in zip(
                ("x_m", "y_m", "z_m", "alpha_deg", "beta_deg", "gamma_deg"),
                pose,
            ):
                best[f"{prefix}_{name}"] = float(value)
        best["query_xy_radius_m"] = float(
            np.hypot(best["query_x_m"], best["query_y_m"])
        )
        rows.append(best)
    return rows, missing


def row_pose(row: dict, prefix: str) -> np.ndarray:
    return np.array(
        [
            row[f"{prefix}_x_m"],
            row[f"{prefix}_y_m"],
            row[f"{prefix}_z_m"],
            row[f"{prefix}_alpha_deg"],
            row[f"{prefix}_beta_deg"],
            row[f"{prefix}_gamma_deg"],
        ],
        dtype=np.float64,
    )


def refine_candidates(
    condition: str,
    rows: list[dict],
    field_function: FieldFunction,
    scale: float,
    config: dict,
    count: int,
) -> list[dict]:
    selected = sorted(rows, key=lambda row: row["d_plus"])[:count]
    workspace = config["workspace"]
    lower = np.array(
        [
            workspace["x_m"][0],
            workspace["y_m"][0],
            workspace["z_m"][0],
            workspace["alpha_deg"][0],
            workspace["beta_deg"][0],
            workspace["gamma_deg"][0],
        ],
        dtype=np.float64,
    )
    upper = np.array(
        [
            workspace["x_m"][1],
            workspace["y_m"][1],
            workspace["z_m"][1],
            workspace["alpha_deg"][1],
            workspace["beta_deg"][1],
            workspace["gamma_deg"][1],
        ],
        dtype=np.float64,
    )
    output = []
    for rank, row in enumerate(selected):
        query_pose = row_pose(row, "query")
        initial_pose = row_pose(row, "reference")
        target = field_function(query_pose)

        def residual(candidate: np.ndarray) -> np.ndarray:
            return (field_function(candidate) - target) / scale

        result = least_squares(
            residual,
            initial_pose,
            bounds=(lower, upper),
            x_scale=np.array([0.001, 0.001, 0.001, 1.0, 1.0, 1.0]),
            max_nfev=int(config["refinement"]["max_function_evaluations"]),
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        final_pose = result.x.astype(np.float64)
        final_field = field_function(final_pose)
        relation = pose_relation(query_pose, final_pose, condition, config)
        refined = {
            "condition": condition,
            "candidate_rank": rank,
            "query_index": row["query_index"],
            "initial_reference_index": row["reference_index"],
            "initial_d_plus": row["d_plus"],
            "final_d_plus": d_plus(target, final_field),
            "final_raw_rms_difference_T": rms_difference(target, final_field),
            "optimizer_success": bool(result.success),
            "optimizer_status": int(result.status),
            "optimizer_nfev": int(result.nfev),
            "optimizer_cost": float(result.cost),
            "all_finite": bool(
                np.isfinite(final_pose).all()
                and np.isfinite(final_field).all()
                and np.isfinite(result.cost)
            ),
            **relation,
        }
        for prefix, pose in (("query", query_pose), ("final", final_pose)):
            for name, value in zip(
                ("x_m", "y_m", "z_m", "alpha_deg", "beta_deg", "gamma_deg"),
                pose,
            ):
                refined[f"{prefix}_{name}"] = float(value)
        output.append(refined)
        print(
            f"{condition} 候选复核：{rank + 1}/{len(selected)}，"
            f"d_plus={refined['final_d_plus']:.3e}"
        )
    return output


def condition_metrics(
    rows: list[dict], refined: list[dict], config: dict
) -> dict:
    d_values = np.asarray([row["d_plus"] for row in rows], dtype=np.float64)
    raw_values = np.asarray(
        [row["raw_rms_difference_T"] for row in rows], dtype=np.float64
    )
    matched_values = np.asarray(
        [row["amplitude_matched_rms_difference_T"] for row in rows],
        dtype=np.float64,
    )
    strict = float(config["observation_distance"]["strict_same_field_threshold"])
    exploratory = [
        float(value)
        for value in config["observation_distance"]["exploratory_relative_thresholds"]
    ]
    refined_non_equivalent = [
        row for row in refined if not row["known_or_local_equivalent"]
    ]
    refined_exact = [
        row for row in refined_non_equivalent if row["final_d_plus"] <= strict
    ]
    return {
        "natural_candidate_count": len(rows),
        "d_plus": summary(d_values),
        "raw_rms_difference_T": summary(raw_values),
        "amplitude_matched_rms_difference_T": summary(matched_values),
        "strict_exact_collision_count": int(np.count_nonzero(d_values <= strict)),
        "strict_exact_collision_fraction": float(np.mean(d_values <= strict)),
        "exploratory_threshold_counts": {
            f"{threshold:.0e}": int(np.count_nonzero(d_values <= threshold))
            for threshold in exploratory
        },
        "exploratory_threshold_fractions": {
            f"{threshold:.0e}": float(np.mean(d_values <= threshold))
            for threshold in exploratory
        },
        "refined_candidate_count": len(refined),
        "refined_finite_fraction": float(
            np.mean([row["all_finite"] for row in refined]) if refined else 0.0
        ),
        "refined_optimizer_success_fraction": float(
            np.mean([row["optimizer_success"] for row in refined]) if refined else 0.0
        ),
        "refined_non_equivalent_count": len(refined_non_equivalent),
        "refined_non_equivalent_exact_collision_count": len(refined_exact),
        "refined_final_d_plus": summary(
            np.asarray([row["final_d_plus"] for row in refined], dtype=np.float64)
        ),
    }


def binned_metrics(
    rows: list[dict], edges: list[float], key: str, multiplier: float = 1.0
) -> list[dict]:
    values = np.asarray([row[key] * multiplier for row in rows], dtype=np.float64)
    distances = np.asarray([row["d_plus"] for row in rows], dtype=np.float64)
    result = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (values >= low) & (values < high)
        if high == edges[-1]:
            mask = (values >= low) & (values <= high)
        result.append(
            {
                "low": float(low),
                "high": float(high),
                "count": int(np.count_nonzero(mask)),
                "d_plus": summary(distances[mask]),
            }
        )
    return result


def stratified_metrics(rows: list[dict], config: dict) -> dict:
    strata = config["strata"]
    gamma_step = float(strata["gamma_deg_step"])
    gamma_edges = list(np.arange(0.0, 360.0 + gamma_step, gamma_step))
    for row in rows:
        row["query_xy_radius_m"] = float(
            np.hypot(row["query_x_m"], row["query_y_m"])
        )
    return {
        "z_mm": binned_metrics(rows, strata["z_mm_edges"], "query_z_m", 1000.0),
        "beta_deg": binned_metrics(rows, strata["beta_deg_edges"], "query_beta_deg"),
        "gamma_deg": binned_metrics(rows, gamma_edges, "query_gamma_deg"),
        "xy_radius_mm": binned_metrics(
            rows, strata["xy_radius_mm_edges"], "query_xy_radius_m", 1000.0
        ),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_figures(
    figure_dir: Path,
    single_rows: list[dict],
    pair_rows: list[dict],
    controls: dict,
    numerical_floor: float,
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    floor = max(numerical_floor, np.finfo(np.float64).tiny)
    single = np.asarray([row["d_plus"] for row in single_rows])
    pair = np.asarray([row["d_plus"] for row in pair_rows])

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(np.log10(np.maximum(single, floor)), bins=40, alpha=0.65, label="单磁体")
    axis.hist(np.log10(np.maximum(pair, floor)), bins=40, alpha=0.65, label="对置双磁体")
    axis.set_xlabel(r"最近非等价候选的 $\log_{10}(d_+)$")
    axis.set_ylabel("查询位姿数量")
    axis.set_title("E04 全局观测近碰撞距离分布")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "nearest_distance_distribution.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    scatter = axis.scatter(
        [row["query_z_m"] * 1000.0 for row in pair_rows],
        [row["query_beta_deg"] for row in pair_rows],
        c=np.log10(np.maximum(pair, floor)),
        s=14,
        alpha=0.75,
        cmap="viridis",
    )
    axis.set_xlabel("Z（mm）")
    axis.set_ylabel("Beta（度）")
    axis.set_title("对置双磁体最近非 C2 候选距离")
    colorbar = fig.colorbar(scatter, ax=axis)
    colorbar.set_label(r"$\log_{10}(d_+)$")
    fig.tight_layout()
    fig.savefig(figure_dir / "pair_nearest_z_beta.png", dpi=180)
    plt.close(fig)

    labels = ["单磁体\nGamma等价", "对置磁体\nC2同场", "对置磁体\nGamma+180°反号"]
    values = [
        controls["single_gamma_d_plus"]["max"],
        controls["pair_c2_d_plus"]["max"],
        controls["pair_gamma180_d_minus"]["max"],
    ]
    control_display_floor = min(numerical_floor * 1e-6, 1e-16)
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.bar(labels, np.maximum(values, control_display_floor))
    axis.axhline(
        numerical_floor,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label="严格控制阈值",
    )
    axis.set_yscale("log")
    axis.set_ylabel("最大相对残差")
    axis.set_title("E04 搜索链路物理控制")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "control_residuals.png", dpi=180)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    config = load_json(args.config)
    mode = "smoke" if args.smoke else "formal"
    mode_zh = "冒烟测试" if args.smoke else "正式实验"
    sampling = config["sampling"]
    if args.smoke:
        reference_count = int(sampling["smoke_reference_count"])
        query_count = int(sampling["smoke_query_count"])
        control_count = int(sampling["smoke_control_count_per_type"])
        refinement_count = 8
        output_dir = args.output_dir or Path("experiments/E04_global_ambiguity/smoke")
    else:
        reference_count = int(sampling["formal_reference_count"])
        query_count = int(sampling["formal_query_count"])
        control_count = int(sampling["formal_control_count_per_type"])
        refinement_count = int(
            config["refinement"]["top_unique_candidates_per_condition"]
        )
        output_dir = args.output_dir or Path(
            f"experiments/E04_global_ambiguity/{config['run_id']}"
        )

    protected = ["metrics.json", "nearest_candidates.csv", "notes.md"]
    if output_dir.exists() and any((output_dir / name).exists() for name in protected):
        raise FileExistsError(f"拒绝覆盖已有 E04 结果目录：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    source = config["source"]
    runtime_hashes = {
        "forward_model_sha256": sha256_file(Path(source["forward_model_path"])),
        "sensor_layout_source_sha256": sha256_file(
            Path(source["sensor_layout_source"])
        ),
        "symmetry_reference_sha256": sha256_file(
            Path(source["symmetry_reference_path"])
        ),
        "script_sha256": sha256_file(Path(__file__)),
        "config_sha256": sha256_file(args.config),
    }
    hash_checks = {
        key: runtime_hashes[key].lower() == str(source[key]).lower()
        for key in (
            "forward_model_sha256",
            "sensor_layout_source_sha256",
            "symmetry_reference_sha256",
        )
    }
    if not all(hash_checks.values()):
        raise RuntimeError(f"冻结来源哈希不匹配：{hash_checks}")

    reference_poses = sample_sobol(
        config, reference_count, int(config["seeds"]["reference"])
    )
    query_poses = sample_sobol(
        config, query_count, int(config["seeds"]["query"])
    )
    single, pair = build_systems(config)
    single_fn = lambda pose: single_field(single, pose)
    pair_fn = lambda pose: pair_field(pair, pose)

    single_reference_fields = evaluate_fields(
        reference_poses, single_fn, "单磁体自然参考库"
    )
    pair_reference_fields = evaluate_fields(
        reference_poses, pair_fn, "对置磁体自然参考库"
    )
    single_query_fields = evaluate_fields(query_poses, single_fn, "单磁体自然查询集")
    pair_query_fields = evaluate_fields(query_poses, pair_fn, "对置磁体自然查询集")

    single_norm = np.linalg.norm(single_reference_fields, axis=1)
    pair_norm = np.linalg.norm(pair_reference_fields, axis=1)
    single_scale = max(float(np.median(single_norm)), np.finfo(np.float64).tiny)
    pair_scale = max(float(np.median(pair_norm)), np.finfo(np.float64).tiny)
    amplitude_factor = pair_scale / single_scale
    single_low_signal = int(np.count_nonzero(single_norm < 1e-6 * single_scale))
    pair_low_signal = int(np.count_nonzero(pair_norm < 1e-6 * pair_scale))

    controls = make_controls(config, control_count)
    control_rows, control_metrics = control_audit(
        config,
        *controls,
        single_fn,
        pair_fn,
        single_reference_fields,
        pair_reference_fields,
        single_scale,
        pair_scale,
    )

    single_rows, single_missing = search_natural(
        "single",
        query_poses,
        single_query_fields,
        reference_poses,
        single_reference_fields,
        single_scale,
        config,
        amplitude_factor,
    )
    pair_rows, pair_missing = search_natural(
        "pair",
        query_poses,
        pair_query_fields,
        reference_poses,
        pair_reference_fields,
        pair_scale,
        config,
        1.0,
    )
    if single_missing or pair_missing:
        print(f"警告：缺少非等价候选，单磁体={single_missing}，对置磁体={pair_missing}")

    single_refined = refine_candidates(
        "single", single_rows, single_fn, single_scale, config, refinement_count
    )
    pair_refined = refine_candidates(
        "pair", pair_rows, pair_fn, pair_scale, config, refinement_count
    )
    refined_rows = single_refined + pair_refined

    single_metrics = condition_metrics(single_rows, single_refined, config)
    pair_metrics = condition_metrics(pair_rows, pair_refined, config)
    finite_minimum = float(config["refinement"]["finite_return_fraction_min"])
    integrity_checks = {
        "source_hashes": bool(all(hash_checks.values())),
        "all_control_checks": bool(all(control_metrics["checks"].values())),
        "all_reference_and_query_fields_finite": bool(
            np.isfinite(single_reference_fields).all()
            and np.isfinite(pair_reference_fields).all()
            and np.isfinite(single_query_fields).all()
            and np.isfinite(pair_query_fields).all()
        ),
        "every_single_query_has_candidate": single_missing == 0,
        "every_pair_query_has_candidate": pair_missing == 0,
        "single_refinement_finite_fraction": bool(
            single_metrics["refined_finite_fraction"] >= finite_minimum
        ),
        "pair_refinement_finite_fraction": bool(
            pair_metrics["refined_finite_fraction"] >= finite_minimum
        ),
    }
    if not all(integrity_checks.values()):
        formal_verdict = "INCONCLUSIVE"
    elif pair_metrics["strict_exact_collision_count"] > 0 or pair_metrics[
        "refined_non_equivalent_exact_collision_count"
    ] > 0:
        formal_verdict = "NON_C2_EXACT_COLLISION_FOUND"
    else:
        formal_verdict = "NO_NON_C2_EXACT_COLLISION_FOUND_WITHIN_BUDGET"
    reported_verdict = (
        "SMOKE_ONLY_NO_SCIENTIFIC_CONCLUSION" if args.smoke else formal_verdict
    )

    strict_threshold = float(
        config["observation_distance"]["strict_same_field_threshold"]
    )
    metrics = {
        "experiment_id": config["experiment_id"],
        "run_id": config["run_id"],
        "mode": mode,
        "scientific_conclusion_allowed": not args.smoke,
        "reported_verdict": reported_verdict,
        "formal_verdict_diagnostic_when_smoke": formal_verdict,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sampling": {
            "reference_count": reference_count,
            "query_count": query_count,
            "control_count_per_type": control_count,
            "refinement_count_per_condition": refinement_count,
            "seeds": config["seeds"],
        },
        "source": runtime_hashes,
        "source_hash_checks": hash_checks,
        "distance_definition": {
            "strict_same_field_threshold": strict_threshold,
            "exploratory_thresholds": config["observation_distance"][
                "exploratory_relative_thresholds"
            ],
            "exploratory_thresholds_are_real_noise_claims": False,
        },
        "field_scale": {
            "single_reference_median_norm_T": single_scale,
            "pair_reference_median_norm_T": pair_scale,
            "fixed_single_amplitude_multiplier": amplitude_factor,
            "single_low_signal_count": single_low_signal,
            "pair_low_signal_count": pair_low_signal,
        },
        "controls": control_metrics,
        "integrity_checks": integrity_checks,
        "single": single_metrics,
        "pair": pair_metrics,
        "pair_stratified": stratified_metrics(pair_rows, config),
        "natural_missing_candidate_count": {
            "single": single_missing,
            "pair": pair_missing,
        },
        "limitations": [
            "有限数值搜索预算不构成连续六维空间的数学穷举证明",
            "没有真实传感器噪声协方差，探索性阈值不代表工程噪声门限",
            "严格 C2 同场分支仍然保留",
            "本实验不评价神经网络或时序跟踪性能",
        ],
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2, allow_nan=False)
    write_csv(output_dir / "nearest_candidates.csv", single_rows + pair_rows)
    write_csv(output_dir / "refined_candidates.csv", refined_rows)
    write_csv(output_dir / "controls.csv", control_rows)
    save_figures(
        output_dir / "figures",
        single_rows,
        pair_rows,
        control_metrics,
        strict_threshold,
    )

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }
    with (output_dir / "environment.txt").open("w", encoding="utf-8") as handle:
        for key, value in environment.items():
            handle.write(f"{key}: {value}\n")
    with (output_dir / "source_version.txt").open("w", encoding="utf-8") as handle:
        handle.write(
            f"git_head_at_preregistration: {source['git_head_at_preregistration']}\n"
        )
        for key, value in runtime_hashes.items():
            handle.write(f"{key}: {value}\n")
    with (output_dir / "data_manifest.txt").open("w", encoding="utf-8") as handle:
        handle.write("不适用：解析前向模型实验，不使用数据集或 checkpoint。\n")
        handle.write(
            f"Sobol自然参考/查询位姿：{reference_count}/{query_count}；控制每类：{control_count}。\n"
        )
    with (output_dir / "notes.md").open("w", encoding="utf-8") as handle:
        handle.write(f"# E04 {mode_zh}记录\n\n")
        handle.write(f"- 自然参考位姿：{reference_count}\n")
        handle.write(f"- 自然查询位姿：{query_count}\n")
        handle.write(f"- 每类控制对：{control_count}\n")
        handle.write(f"- 程序判定：`{reported_verdict}`\n")
        handle.write(f"- 控制检查全部通过：{all(control_metrics['checks'].values())}\n")
        handle.write(f"- 完整性检查全部通过：{all(integrity_checks.values())}\n")
        if args.smoke:
            handle.write("- 解释：仅为工程冒烟测试，不形成任何全局可辨识性科研结论。\n")
        handle.write("- 真实噪声结论：不允许；探索性阈值仅为数值诊断。\n")

    print(f"E04 {mode_zh}结果目录：{output_dir}")
    print(f"程序判定：{reported_verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
