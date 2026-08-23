"""Audit the preregistered E05 paired magnetic dataset and freeze its identity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from e05_episode_dataset import (
    EpisodeWindowDataset,
    audit_window_boundaries,
    sensor_mapping_sentinel_passed,
)
from e05_generate_dataset import build_systems, sha256_file, verify_frozen_sources
from symmetry_audit import SENSOR_POSITIONS, c2_equivalent_pose, frame_from_pose


CORE_FAMILIES = (
    "static",
    "x_translation",
    "y_translation",
    "z_translation",
    "alpha_rotation",
    "beta_rotation",
    "gamma_rotation",
    "multi_axis_rotation",
    "decoupled_random_walk",
)
UNSEEN_FAMILIES = ("unseen_lissajous_6d", "unseen_piecewise_mixed")
C2_RIGHT = np.diag([-1.0, -1.0, 1.0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/E05_minimal_data_freeze/config.yaml"),
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--formal", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def d_plus(first: np.ndarray, second: np.ndarray) -> float:
    denominator = max(
        float(np.linalg.norm(first) + np.linalg.norm(second)),
        np.finfo(np.float64).tiny,
    )
    return float(2.0 * np.linalg.norm(first - second) / denominator)


def d_minus(first: np.ndarray, second: np.ndarray) -> float:
    denominator = max(
        float(np.linalg.norm(first) + np.linalg.norm(second)),
        np.finfo(np.float64).tiny,
    )
    return float(2.0 * np.linalg.norm(first + second) / denominator)


def circular_signed_delta(values: np.ndarray) -> np.ndarray:
    return (np.diff(values) + 180.0) % 360.0 - 180.0


def circular_change_from_first(values: np.ndarray) -> float:
    delta = (values - values[0] + 180.0) % 360.0 - 180.0
    return float(np.max(np.abs(delta)))


def rotation_range_deg(values: np.ndarray) -> float:
    unwrapped = np.rad2deg(np.unwrap(np.deg2rad(values)))
    return float(np.ptp(unwrapped))


def normalized_field_residual(expected: np.ndarray, actual: np.ndarray) -> float:
    denominator = np.linalg.norm(expected.reshape(len(expected), -1), axis=1)
    numerator = np.linalg.norm(
        (expected - actual).reshape(len(expected), -1), axis=1
    )
    denominator = np.maximum(denominator, np.finfo(np.float64).tiny)
    return float(np.max(numerator / denominator))


class Audit:
    def __init__(self, config: dict, mode: str) -> None:
        self.config = config
        self.mode = mode
        self.failures: list[dict[str, str]] = []
        self.checks: dict[str, bool] = {}
        self.logs: list[str] = []

    def log(self, message: str) -> None:
        line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
        self.logs.append(line)
        print(line, flush=True)

    def check(self, name: str, passed: bool, detail: str = "") -> None:
        passed = bool(passed)
        self.checks[name] = passed
        if not passed:
            self.failures.append(
                {"check": name, "episode_id": "", "detail": detail}
            )
            self.log(f"失败：{name}；{detail}")

    def episode_failure(self, name: str, episode_id: str, detail: str) -> None:
        self.checks[name] = False
        self.failures.append(
            {"check": name, "episode_id": episode_id, "detail": detail}
        )
        self.log(f"失败：{name}；episode={episode_id}；{detail}")


def expected_shape(shape: list[int], frames: int) -> tuple[int, ...]:
    values = list(shape)
    if values and values[0] == 256:
        values[0] = frames
    return tuple(values)


def single_field(single, pose: np.ndarray) -> np.ndarray:
    rotation = frame_from_pose(pose)
    return single.compute_field_vectorized(
        pose[:3], rotation[:, 1], SENSOR_POSITIONS
    )


def pair_field(pair, pose: np.ndarray) -> np.ndarray:
    return pair.compute_total_field(pose, SENSOR_POSITIONS)


def exact_family_expectations(config: dict) -> dict[tuple[str, str, str], int]:
    counts = config["split_counts"]
    expected: dict[tuple[str, str, str], int] = {}
    for family in CORE_FAMILIES:
        expected[("train", "train", family)] = int(
            counts["train"]["core_episodes_per_family"]
        )
        expected[("validation", "validation", family)] = int(
            counts["validation"]["core_episodes_per_family"]
        )
        expected[("test", "in_distribution", family)] = int(
            counts["test_in_distribution"]["core_episodes_per_family"]
        )
    for family in UNSEEN_FAMILIES:
        expected[("test", "unseen", family)] = int(
            counts["test_unseen"]["episodes_per_family"]
        )
    return expected


def write_failures(path: Path, failures: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["check", "episode_id", "detail"]
        )
        writer.writeheader()
        writer.writerows(failures)


def main() -> int:
    args = parse_args()
    mode = "formal" if args.formal else "smoke"
    root = Path(__file__).resolve().parent
    config_path = args.config.resolve()
    config = load_json(config_path)
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not data_dir.is_dir():
        raise FileNotFoundError(f"数据目录不存在：{data_dir}")
    if args.formal and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"正式审计目录非空，禁止覆盖：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    audit = Audit(config, mode)
    audit.log(f"E05 {mode} 审计开始")
    verify_frozen_sources(config, root)
    audit.check("frozen_source_hashes", True)

    manifest_path = data_dir / "manifest.csv"
    splits_path = data_dir / "splits.csv"
    rows = read_csv(manifest_path)
    split_rows = read_csv(splits_path)
    frames = (
        int(config["episode"]["frames"])
        if args.formal
        else int(config["smoke"]["frames_per_episode"])
    )
    expected_episodes = (
        int(config["split_counts"]["total_episode_count"])
        if args.formal
        else len(CORE_FAMILIES) + len(UNSEEN_FAMILIES)
    )
    audit.check(
        "episode_count",
        len(rows) == expected_episodes,
        f"actual={len(rows)}, expected={expected_episodes}",
    )
    audit.check(
        "split_manifest_row_count",
        len(split_rows) == len(rows),
        f"splits={len(split_rows)}, manifest={len(rows)}",
    )
    split_identity_fields = (
        "dataset_id",
        "episode_id",
        "group_id",
        "split",
        "evaluation_subset",
        "family",
        "seed",
    )
    manifest_split_identity = {
        tuple(row[field] for field in split_identity_fields) for row in rows
    }
    split_file_identity = {
        tuple(row[field] for field in split_identity_fields) for row in split_rows
    }
    audit.check(
        "split_manifest_identity",
        manifest_split_identity == split_file_identity,
        "splits.csv与manifest.csv身份字段不一致",
    )
    audit.check(
        "dataset_id_exact",
        all(row["dataset_id"] == config["dataset_id"] for row in rows),
    )
    audit.check(
        "frame_count_exact",
        all(int(row["frame_count"]) == frames for row in rows),
    )
    audit.check(
        "dt_exact",
        all(float(row["dt_s"]) == float(config["episode"]["dt_s"]) for row in rows),
    )
    actual_npz_files = list(data_dir.glob("*.npz"))
    actual_json_files = list(data_dir.glob("*.json"))
    # schema.json is dataset-level metadata, not an episode sidecar.
    episode_json_files = [path for path in actual_json_files if path.name != "schema.json"]
    audit.check(
        "episode_file_counts",
        len(actual_npz_files) == len(rows) and len(episode_json_files) == len(rows),
        f"npz={len(actual_npz_files)}, json={len(episode_json_files)}, rows={len(rows)}",
    )

    episode_ids = [row["episode_id"] for row in rows]
    group_ids = [row["group_id"] for row in rows]
    seeds = [int(row["seed"]) for row in rows]
    audit.check("unique_episode_ids", len(set(episode_ids)) == len(episode_ids))
    audit.check("unique_group_ids", len(set(group_ids)) == len(group_ids))
    audit.check("unique_episode_seeds", len(set(seeds)) == len(seeds))

    split_groups = {
        split: {row["group_id"] for row in rows if row["split"] == split}
        for split in ("train", "validation", "test")
    }
    split_seeds = {
        split: {row["seed"] for row in rows if row["split"] == split}
        for split in ("train", "validation", "test")
    }
    group_overlap = sum(
        len(split_groups[first] & split_groups[second])
        for first, second in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )
    )
    seed_overlap = sum(
        len(split_seeds[first] & split_seeds[second])
        for first, second in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )
    )
    audit.check("split_group_overlap_zero", group_overlap == 0, str(group_overlap))
    audit.check("split_seed_overlap_zero", seed_overlap == 0, str(seed_overlap))

    if args.formal:
        actual_family = Counter(
            (row["split"], row["evaluation_subset"], row["family"]) for row in rows
        )
        expected_family = Counter(exact_family_expectations(config))
        audit.check(
            "formal_family_counts",
            actual_family == expected_family,
            f"actual={dict(actual_family)}, expected={dict(expected_family)}",
        )
        unseen_development = sum(
            row["family"] in UNSEEN_FAMILIES
            and row["split"] in ("train", "validation")
            for row in rows
        )
        audit.check(
            "unseen_absent_from_development", unseen_development == 0, str(unseen_development)
        )

    hash_lines = []
    all_poses: list[np.ndarray] = []
    train_single_norms: list[np.ndarray] = []
    train_pair_norms: list[np.ndarray] = []
    random_walk_increments: dict[str, list[np.ndarray]] = defaultdict(list)
    single, pair = build_systems(config)
    schema = config["schema"]["npz_arrays"]
    expected_keys = set(schema)
    max_metrics = defaultdict(float)
    total_nonfinite = 0
    workspace_violations = 0
    verified_npz = 0
    verified_json = 0

    for row_index, row in enumerate(rows):
        episode_id = row["episode_id"]
        npz_path = data_dir / row["npz_relpath"]
        json_path = data_dir / row["json_relpath"]
        if not npz_path.is_file():
            audit.episode_failure("npz_exists", episode_id, str(npz_path))
            continue
        if not json_path.is_file():
            audit.episode_failure("json_exists", episode_id, str(json_path))
            continue

        npz_hash = sha256_file(npz_path)
        json_hash = sha256_file(json_path)
        verified_npz += int(npz_hash == row["npz_sha256"])
        verified_json += int(json_hash == row["json_sha256"])
        hash_lines.extend(
            [
                f"{npz_hash}  {row['npz_relpath']}",
                f"{json_hash}  {row['json_relpath']}",
            ]
        )
        if npz_hash != row["npz_sha256"]:
            audit.episode_failure("npz_hash", episode_id, "manifest哈希不匹配")
        if json_hash != row["json_sha256"]:
            audit.episode_failure("json_hash", episode_id, "manifest哈希不匹配")

        sidecar = load_json(json_path)
        for key in (
            "dataset_id",
            "episode_id",
            "group_id",
            "split",
            "evaluation_subset",
            "family",
        ):
            if str(sidecar[key]) != str(row[key]):
                audit.episode_failure(
                    "sidecar_identity", episode_id, f"字段{key}不匹配"
                )
        if sidecar["npz_sha256"] != npz_hash:
            audit.episode_failure("sidecar_npz_hash", episode_id, "NPZ哈希不匹配")
        if sidecar["noise_model"] != "none":
            audit.episode_failure("noise_model_none", episode_id, "噪声模型不是none")
        if sidecar["config_sha256"] != sha256_file(config_path):
            audit.episode_failure("sidecar_config_hash", episode_id, "配置哈希不匹配")
        if sidecar["source_git_head"] != config["source"]["git_head_at_preregistration"]:
            audit.episode_failure("sidecar_source_version", episode_id, "源版本不匹配")

        with np.load(npz_path, allow_pickle=False) as archive:
            actual_keys = set(archive.files)
            if actual_keys != expected_keys:
                audit.episode_failure(
                    "schema_keys",
                    episode_id,
                    f"actual={sorted(actual_keys)}, expected={sorted(expected_keys)}",
                )
                continue
            arrays = {key: archive[key] for key in archive.files}

        schema_ok = True
        for key, definition in schema.items():
            wanted_shape = expected_shape(definition["shape"], frames)
            wanted_dtype = np.dtype(definition["dtype"])
            if arrays[key].shape != wanted_shape or arrays[key].dtype != wanted_dtype:
                schema_ok = False
                audit.episode_failure(
                    "schema_shape_dtype",
                    episode_id,
                    f"{key}: actual={arrays[key].shape}/{arrays[key].dtype}, "
                    f"expected={wanted_shape}/{wanted_dtype}",
                )
        if not schema_ok:
            continue

        nonfinite = sum(
            int(np.count_nonzero(~np.isfinite(value)))
            for value in arrays.values()
            if np.issubdtype(value.dtype, np.floating)
        )
        total_nonfinite += nonfinite
        if nonfinite:
            audit.episode_failure("finite_arrays", episode_id, str(nonfinite))

        positions = arrays["position_m"]
        angles = arrays["angles_deg"]
        rotations = arrays["rotation_matrix"]
        rotations_c2 = arrays["rotation_matrix_c2"]
        all_poses.append(np.column_stack((positions, angles)))

        workspace = config["workspace"]
        keys = ("x_m", "y_m", "z_m", "alpha_deg", "beta_deg", "gamma_deg")
        pose_columns = np.column_stack((positions, angles))
        for column, key in enumerate(keys):
            low, high = map(float, workspace[key])
            values = pose_columns[:, column]
            if key in ("alpha_deg", "gamma_deg"):
                violations = np.count_nonzero((values < low) | (values >= high))
            else:
                violations = np.count_nonzero((values < low) | (values > high))
            workspace_violations += int(violations)

        identity = np.eye(3)
        orth_error = np.linalg.norm(
            np.matmul(np.transpose(rotations, (0, 2, 1)), rotations) - identity,
            axis=(1, 2),
        )
        det_error = np.abs(np.linalg.det(rotations) - 1.0)
        reconstructed = np.stack(
            [frame_from_pose(pose) for pose in pose_columns], axis=0
        )
        reconstruction_error = np.linalg.norm(
            reconstructed - rotations, axis=(1, 2)
        )
        c2_error = np.linalg.norm(
            rotations_c2 - np.matmul(rotations, C2_RIGHT), axis=(1, 2)
        )
        max_metrics["rotation_orthogonality"] = max(
            max_metrics["rotation_orthogonality"], float(np.max(orth_error))
        )
        max_metrics["rotation_determinant_error"] = max(
            max_metrics["rotation_determinant_error"], float(np.max(det_error))
        )
        max_metrics["angle_reconstruction"] = max(
            max_metrics["angle_reconstruction"], float(np.max(reconstruction_error))
        )
        max_metrics["c2_rotation"] = max(
            max_metrics["c2_rotation"], float(np.max(c2_error))
        )

        if not np.array_equal(arrays["sensor_positions_m"], SENSOR_POSITIONS):
            audit.episode_failure(
                "sensor_positions_exact", episode_id, "传感器位置或顺序不一致"
            )

        recomputed_single = np.empty_like(arrays["B_single_T"])
        recomputed_pair = np.empty_like(arrays["B_pair_T"])
        for frame_index, pose in enumerate(pose_columns):
            recomputed_single[frame_index] = single_field(single, pose)
            recomputed_pair[frame_index] = pair_field(pair, pose)
        single_residual = normalized_field_residual(
            recomputed_single, arrays["B_single_T"]
        )
        pair_residual = normalized_field_residual(
            recomputed_pair, arrays["B_pair_T"]
        )
        max_metrics["single_forward_residual"] = max(
            max_metrics["single_forward_residual"], single_residual
        )
        max_metrics["pair_forward_residual"] = max(
            max_metrics["pair_forward_residual"], pair_residual
        )

        if row["split"] == "train":
            train_single_norms.append(
                np.linalg.norm(arrays["B_single_T"].reshape(frames, -1), axis=1)
            )
            train_pair_norms.append(
                np.linalg.norm(arrays["B_pair_T"].reshape(frames, -1), axis=1)
            )

        family = row["family"]
        if family == "static":
            position_change = float(np.max(np.abs(positions - positions[0])))
            angle_change = max(
                circular_change_from_first(angles[:, 0]),
                float(np.max(np.abs(angles[:, 1] - angles[0, 1]))),
                circular_change_from_first(angles[:, 2]),
            )
            max_metrics["static_change"] = max(
                max_metrics["static_change"], position_change, angle_change
            )
        elif family in (
            "x_translation",
            "y_translation",
            "z_translation",
            "alpha_rotation",
            "beta_rotation",
            "gamma_rotation",
        ):
            active = {
                "x_translation": 0,
                "y_translation": 1,
                "z_translation": 2,
                "alpha_rotation": 3,
                "beta_rotation": 4,
                "gamma_rotation": 5,
            }[family]
            changes = []
            for column in range(6):
                if column in (3, 5):
                    change = circular_change_from_first(pose_columns[:, column])
                else:
                    change = float(
                        np.max(
                            np.abs(
                                pose_columns[:, column] - pose_columns[0, column]
                            )
                        )
                    )
                if column != active:
                    changes.append(change)
            max_metrics["single_axis_inactive_change"] = max(
                max_metrics["single_axis_inactive_change"], max(changes)
            )
            if active < 3:
                active_range = float(np.ptp(pose_columns[:, active]))
                min_required = float(config["families"]["minimum_translation_range_m"])
            else:
                active_range = rotation_range_deg(pose_columns[:, active])
                min_required = float(config["families"]["minimum_rotation_range_deg"])
            if active_range < min_required:
                audit.episode_failure(
                    "single_axis_active_range",
                    episode_id,
                    f"range={active_range}, required={min_required}",
                )
        elif family == "decoupled_random_walk":
            increments = np.column_stack(
                (
                    np.diff(positions, axis=0),
                    circular_signed_delta(angles[:, 0])[:, None],
                    np.diff(angles[:, 1])[:, None],
                    circular_signed_delta(angles[:, 2])[:, None],
                )
            )
            random_walk_increments[row["split"]].append(increments)

        if (row_index + 1) % 10 == 0 or row_index + 1 == len(rows):
            audit.log(f"已审计episode {row_index + 1}/{len(rows)}")

    audit.check(
        "npz_hash_fraction",
        verified_npz == len(rows),
        f"verified={verified_npz}/{len(rows)}",
    )
    audit.check(
        "json_hash_fraction",
        verified_json == len(rows),
        f"verified={verified_json}/{len(rows)}",
    )
    audit.check("nonfinite_count_zero", total_nonfinite == 0, str(total_nonfinite))
    audit.check(
        "workspace_violation_count_zero",
        workspace_violations == 0,
        str(workspace_violations),
    )

    thresholds = config["audit"]
    audit.check(
        "rotation_orthogonality",
        max_metrics["rotation_orthogonality"]
        <= float(thresholds["rotation_orthogonality_max"]),
        str(max_metrics["rotation_orthogonality"]),
    )
    audit.check(
        "rotation_determinant",
        max_metrics["rotation_determinant_error"]
        <= float(thresholds["rotation_determinant_error_max"]),
        str(max_metrics["rotation_determinant_error"]),
    )
    audit.check(
        "angle_reconstruction",
        max_metrics["angle_reconstruction"]
        <= float(thresholds["angle_reconstruction_frobenius_max"]),
        str(max_metrics["angle_reconstruction"]),
    )
    audit.check(
        "c2_rotation",
        max_metrics["c2_rotation"] <= float(thresholds["c2_rotation_frobenius_max"]),
        str(max_metrics["c2_rotation"]),
    )
    audit.check(
        "single_forward_recheck",
        max_metrics["single_forward_residual"]
        <= float(thresholds["forward_relative_residual_max"]),
        str(max_metrics["single_forward_residual"]),
    )
    audit.check(
        "pair_forward_recheck",
        max_metrics["pair_forward_residual"]
        <= float(thresholds["forward_relative_residual_max"]),
        str(max_metrics["pair_forward_residual"]),
    )
    audit.check(
        "static_exact",
        max_metrics["static_change"]
        <= float(config["families"]["static_change_tolerance"]),
        str(max_metrics["static_change"]),
    )
    audit.check(
        "single_axis_inactive_exact",
        max_metrics["single_axis_inactive_change"]
        <= float(config["families"]["single_axis_inactive_dof_tolerance"]),
        str(max_metrics["single_axis_inactive_change"]),
    )

    random_walk_corr_by_split = {}
    for split, chunks in random_walk_increments.items():
        combined = np.concatenate(chunks, axis=0)
        correlation = np.corrcoef(combined, rowvar=False)
        off_diagonal = correlation - np.eye(6)
        max_corr = float(np.max(np.abs(off_diagonal)))
        random_walk_corr_by_split[split] = max_corr
        if args.formal:
            audit.check(
                f"random_walk_decoupled_{split}",
                max_corr
                <= float(
                    config["families"]["random_walk_innovation_max_abs_correlation"]
                ),
                str(max_corr),
            )

    normalized_hash_text = "\n".join(
        sorted(
            hash_lines,
            key=lambda line: line.split("  ", maxsplit=1)[1],
        )
    ) + "\n"
    # The generator orders by NPZ name and writes NPZ then JSON for each episode.
    manifest_ordered_lines = []
    for row in sorted(rows, key=lambda item: item["npz_relpath"]):
        manifest_ordered_lines.extend(
            [
                f"{row['npz_sha256']}  {row['npz_relpath']}",
                f"{row['json_sha256']}  {row['json_relpath']}",
            ]
        )
    expected_hash_text = "\n".join(manifest_ordered_lines) + "\n"
    stored_hash_text = (data_dir / "hashes.sha256").read_text(encoding="utf-8")
    audit.check(
        "hash_manifest_exact",
        stored_hash_text == expected_hash_text,
        "hashes.sha256与manifest不一致",
    )
    audit.check(
        "recomputed_hash_manifest_exact",
        set(normalized_hash_text.splitlines()) == set(expected_hash_text.splitlines()),
        "重新计算哈希集合与manifest不一致",
    )
    root_digest = hashlib.sha256(stored_hash_text.encode("utf-8")).hexdigest()

    sensor_pass = sensor_mapping_sentinel_passed()
    audit.check("sensor_mapping_sentinel", sensor_pass)
    window_metrics = {}
    for sequence_length in config["loader"]["sequence_lengths_to_audit"]:
        for split in ("train", "validation", "test"):
            if not any(row["split"] == split for row in rows):
                continue
            dataset = EpisodeWindowDataset(
                manifest_path, split, "single", int(sequence_length)
            )
            result = audit_window_boundaries(dataset)
            key = f"seq{sequence_length}_{split}"
            window_metrics[key] = result
            audit.check(f"window_boundary_{key}", bool(result["passed"]), str(result))

    poses = np.concatenate(all_poses, axis=0)
    control_count = min(int(thresholds["physics_control_sample_count"]), len(poses))
    control_rng = np.random.default_rng(int(config["seeds"]["physics_audit"]))
    control_indices = control_rng.choice(len(poses), size=control_count, replace=False)
    single_gamma_residuals = []
    pair_c2_residuals = []
    pair_gamma180_opposite = []
    pair_gamma180_same = []
    for index in control_indices:
        pose = poses[int(index)].copy()
        single_reference = single_field(single, pose)
        shifted = pose.copy()
        shifted[5] = (shifted[5] + control_rng.uniform(30.0, 330.0)) % 360.0
        single_gamma_residuals.append(
            d_plus(single_reference, single_field(single, shifted))
        )
        pair_reference = pair_field(pair, pose)
        c2_pose = c2_equivalent_pose(pose)
        pair_c2_residuals.append(d_plus(pair_reference, pair_field(pair, c2_pose)))
        gamma180 = pose.copy()
        gamma180[5] = (gamma180[5] + 180.0) % 360.0
        gamma180_field = pair_field(pair, gamma180)
        pair_gamma180_opposite.append(d_minus(pair_reference, gamma180_field))
        pair_gamma180_same.append(d_plus(pair_reference, gamma180_field))

    control_threshold = float(thresholds["physics_control_residual_max"])
    controls = {
        "sample_count": control_count,
        "single_gamma_d_plus_max": float(max(single_gamma_residuals)),
        "pair_c2_d_plus_max": float(max(pair_c2_residuals)),
        "pair_gamma180_d_minus_max": float(max(pair_gamma180_opposite)),
        "pair_gamma180_d_plus_min": float(min(pair_gamma180_same)),
    }
    audit.check(
        "control_single_gamma",
        controls["single_gamma_d_plus_max"] <= control_threshold,
        str(controls["single_gamma_d_plus_max"]),
    )
    audit.check(
        "control_pair_c2",
        controls["pair_c2_d_plus_max"] <= control_threshold,
        str(controls["pair_c2_d_plus_max"]),
    )
    audit.check(
        "control_pair_gamma180_opposite",
        controls["pair_gamma180_d_minus_max"] <= control_threshold,
        str(controls["pair_gamma180_d_minus_max"]),
    )
    audit.check(
        "control_pair_gamma180_not_same",
        controls["pair_gamma180_d_plus_min"]
        > float(thresholds["gamma180_same_field_distance_min"]),
        str(controls["pair_gamma180_d_plus_min"]),
    )

    single_train = np.concatenate(train_single_norms)
    pair_train = np.concatenate(train_pair_norms)
    amplitude_factor = float(np.median(pair_train) / np.median(single_train))
    audit.check(
        "train_only_amplitude_factor_finite_positive",
        np.isfinite(amplitude_factor) and amplitude_factor > 0.0,
        str(amplitude_factor),
    )
    derived_constants = {
        "dataset_id": config["dataset_id"],
        "amplitude_matching_factor": amplitude_factor,
        "definition": "median_train_norm_pair / median_train_norm_single",
        "train_frame_count": int(len(single_train)),
        "validation_contribution_frame_count": 0,
        "test_contribution_frame_count": 0,
        "pose_dependent_scaling": False,
    }

    if args.smoke:
        verdict = (
            config["smoke"]["verdict"]
            if not audit.failures
            else "SMOKE_ENGINEERING_CHECK_FAILED"
        )
        conclusion_allowed = False
    else:
        verdict = "DATASET_FREEZE_PASS" if not audit.failures else "DATASET_FREEZE_FAIL"
        conclusion_allowed = not audit.failures

    metrics = {
        "experiment_id": "E05",
        "run_id": "run_001" if args.formal else "smoke",
        "dataset_id": config["dataset_id"],
        "mode": mode,
        "verdict": verdict,
        "dataset_freeze_conclusion_allowed": conclusion_allowed,
        "episode_count": len(rows),
        "frame_count": sum(int(row["frame_count"]) for row in rows),
        "split_episode_counts": dict(Counter(row["split"] for row in rows)),
        "checks": audit.checks,
        "failure_count": len(audit.failures),
        "max_metrics": dict(max_metrics),
        "random_walk_max_abs_correlation_by_split": random_walk_corr_by_split,
        "controls": controls,
        "window_metrics": window_metrics,
        "derived_constants": derived_constants,
        "dataset_root_digest": root_digest,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "理想偶极子零噪声数据",
            "不支持真实噪声、真机精度或Sim-to-Real结论",
            "严格C2等价分支仍存在",
        ],
    }

    for name in (
        "manifest.csv",
        "splits.csv",
        "schema.json",
        "dataset_card.md",
        "hashes.sha256",
    ):
        destination = output_dir / name
        if destination.resolve() != (data_dir / name).resolve():
            shutil.copy2(data_dir / name, destination)
    write_json(output_dir / "derived_constants.json", derived_constants)
    write_json(output_dir / "audit_metrics.json", metrics)
    write_failures(output_dir / "failures.csv", audit.failures)

    source_version = (
        (data_dir / "source_version.txt").read_text(encoding="utf-8")
        + f"auditor_sha256={sha256_file(Path(__file__).resolve())}\n"
        + f"loader_sha256={sha256_file(root / 'e05_episode_dataset.py')}\n"
        + f"audit_completed_at_utc={datetime.now(timezone.utc).isoformat()}\n"
    )
    (output_dir / "source_version.txt").write_text(source_version, encoding="utf-8")
    environment = (
        f"python={sys.version.replace(os.linesep, ' ')}\n"
        f"platform={platform.platform()}\n"
        f"numpy={np.__version__}\n"
        f"mode={mode}\n"
    )
    (output_dir / "environment.txt").write_text(environment, encoding="utf-8")

    note = f"""# E05 {mode} 数据审计记录

- 数据集：`{config['dataset_id']}`
- 判定：`{verdict}`
- episode：{len(rows)}
- 总帧数：{metrics['frame_count']}
- 失败检查数：{len(audit.failures)}
- 数据集根摘要：`{root_digest}`
- 单磁体全量复算最大残差：`{max_metrics['single_forward_residual']:.3e}`
- 对置磁体全量复算最大残差：`{max_metrics['pair_forward_residual']:.3e}`
- 单磁体Gamma控制最大残差：`{controls['single_gamma_d_plus_max']:.3e}`
- 对置磁体C2控制最大残差：`{controls['pair_c2_d_plus_max']:.3e}`
- Gamma+180°反号控制最大残差：`{controls['pair_gamma180_d_minus_max']:.3e}`
- train-only固定幅值因子：`{amplitude_factor:.9g}`

## 结论边界

{('本次只是工程冒烟，不形成数据冻结结论。' if args.smoke else '全部冻结检查通过时，本数据只获准用于E06/E07理想仿真公平对照。')}
无论是否通过，都不能据此宣称真实噪声鲁棒性、真机精度、Sim-to-Real性能或消除严格C2分支。
"""
    (output_dir / "notes.md").write_text(note, encoding="utf-8")
    audit.log(f"E05 {mode} 审计完成，判定={verdict}")
    (output_dir / "run.log").write_text("\n".join(audit.logs) + "\n", encoding="utf-8")
    return 0 if not audit.failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
