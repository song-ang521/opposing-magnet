"""Generate the preregistered E05 paired ideal magnetic dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from magnet_model import MagnetModel, OpposingMagnetPair
from symmetry_audit import SENSOR_POSITIONS, frame_from_pose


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


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    group_id: str
    split: str
    evaluation_subset: str
    family: str
    seed: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/E05_minimal_data_freeze/config.yaml"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--formal", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def verify_frozen_sources(config: dict, root: Path) -> None:
    source = config["source"]
    checks = {
        source["forward_model_path"]: source["forward_model_sha256"],
        source["sensor_layout_source"]: source["sensor_layout_source_sha256"],
        source["symmetry_reference_path"]: source["symmetry_reference_sha256"],
        source["single_pair_reference_path"]: source[
            "single_pair_reference_sha256"
        ],
        source["legacy_loader_reference_path"]: source["legacy_loader_sha256"],
    }
    failures = []
    for relative, expected in checks.items():
        actual = sha256_file(root / relative)
        if actual != expected:
            failures.append(f"{relative}: expected {expected}, actual {actual}")
    if failures:
        raise RuntimeError("冻结来源哈希不匹配：\n" + "\n".join(failures))


def derive_seed(namespace: int, stable_index: int) -> int:
    return int(namespace) * 1000 + int(stable_index)


def build_formal_specs(config: dict) -> list[EpisodeSpec]:
    seeds = config["seeds"]
    counts = config["split_counts"]
    raw: list[tuple[str, str, str, int]] = []
    within_split = {"train": 0, "validation": 0, "test": 0}

    def append_group(
        split: str,
        subset: str,
        families: tuple[str, ...],
        per_family: int,
        namespace: int,
    ) -> None:
        for family in families:
            for _ in range(per_family):
                index = within_split[split]
                raw.append((split, subset, family, derive_seed(namespace, index)))
                within_split[split] += 1

    append_group(
        "train",
        "train",
        CORE_FAMILIES,
        int(counts["train"]["core_episodes_per_family"]),
        int(seeds["train_namespace"]),
    )
    append_group(
        "validation",
        "validation",
        CORE_FAMILIES,
        int(counts["validation"]["core_episodes_per_family"]),
        int(seeds["validation_namespace"]),
    )
    append_group(
        "test",
        "in_distribution",
        CORE_FAMILIES,
        int(counts["test_in_distribution"]["core_episodes_per_family"]),
        int(seeds["test_namespace"]),
    )
    append_group(
        "test",
        "unseen",
        UNSEEN_FAMILIES,
        int(counts["test_unseen"]["episodes_per_family"]),
        int(seeds["test_namespace"]),
    )

    rng = np.random.default_rng(int(seeds["split_manifest"]))
    order = rng.permutation(len(raw))
    specs: list[EpisodeSpec] = []
    for global_index, raw_index in enumerate(order):
        split, subset, family, seed = raw[int(raw_index)]
        episode_id = f"ep{global_index:04d}"
        specs.append(
            EpisodeSpec(
                episode_id=episode_id,
                group_id=f"g{global_index:04d}",
                split=split,
                evaluation_subset=subset,
                family=family,
                seed=seed,
            )
        )
    return specs


def build_smoke_specs(config: dict) -> list[EpisodeSpec]:
    seeds = config["seeds"]
    assignments = []
    for index, family in enumerate(CORE_FAMILIES):
        split = ("train", "validation", "test")[index % 3]
        subset = split if split != "test" else "in_distribution"
        namespace = int(seeds[f"{split}_namespace"])
        assignments.append((split, subset, family, derive_seed(namespace, index)))
    for index, family in enumerate(UNSEEN_FAMILIES, start=len(CORE_FAMILIES)):
        assignments.append(
            (
                "test",
                "unseen",
                family,
                derive_seed(int(seeds["test_namespace"]), index),
            )
        )
    return [
        EpisodeSpec(
            episode_id=f"smoke_ep{index:03d}",
            group_id=f"smoke_g{index:03d}",
            split=split,
            evaluation_subset=subset,
            family=family,
            seed=seed,
        )
        for index, (split, subset, family, seed) in enumerate(assignments)
    ]


def sample_base_pose(rng: np.random.Generator, workspace: dict) -> np.ndarray:
    keys = ("x_m", "y_m", "z_m", "alpha_deg", "beta_deg", "gamma_deg")
    return np.array(
        [rng.uniform(*map(float, workspace[key])) for key in keys], dtype=np.float64
    )


def bounded_sine(
    rng: np.random.Generator,
    tau: np.ndarray,
    low: float,
    high: float,
    min_amplitude: float,
    max_amplitude_fraction: float = 0.4,
) -> np.ndarray:
    max_amplitude = max(min_amplitude, (high - low) * max_amplitude_fraction)
    amplitude = rng.uniform(min_amplitude, max_amplitude)
    center = rng.uniform(low + amplitude, high - amplitude)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    cycles = rng.uniform(0.75, 1.5)
    return center + amplitude * np.sin(2.0 * np.pi * cycles * tau + phase)


def periodic_sine(
    rng: np.random.Generator, tau: np.ndarray, min_amplitude_deg: float = 20.0
) -> np.ndarray:
    center = rng.uniform(0.0, 360.0)
    amplitude = rng.uniform(min_amplitude_deg, 150.0)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    cycles = rng.uniform(0.75, 1.5)
    return (center + amplitude * np.sin(2.0 * np.pi * cycles * tau + phase)) % 360.0


def reflect_scalar(value: float, low: float, high: float) -> float:
    while value < low or value > high:
        if value < low:
            value = low + (low - value)
        if value > high:
            value = high - (value - high)
    return value


def generate_random_walk(
    rng: np.random.Generator, frames: int, workspace: dict
) -> np.ndarray:
    poses = np.empty((frames, 6), dtype=np.float64)
    poses[0] = sample_base_pose(rng, workspace)
    scales = np.array([0.0012, 0.0012, 0.0009, 2.0, 1.2, 2.5])
    innovations = rng.normal(size=(frames - 1, 6)) * scales
    keys = ("x_m", "y_m", "z_m", "alpha_deg", "beta_deg", "gamma_deg")
    for frame_index in range(1, frames):
        current = poses[frame_index - 1] + innovations[frame_index - 1]
        for column, key in enumerate(keys[:3]):
            low, high = map(float, workspace[key])
            current[column] = reflect_scalar(current[column], low, high)
        current[3] %= 360.0
        beta_low, beta_high = map(float, workspace["beta_deg"])
        current[4] = reflect_scalar(current[4], beta_low, beta_high)
        current[5] %= 360.0
        poses[frame_index] = current
    return poses


def generate_piecewise_mixed(
    rng: np.random.Generator, frames: int, workspace: dict
) -> np.ndarray:
    poses = np.empty((frames, 6), dtype=np.float64)
    poses[0] = sample_base_pose(rng, workspace)
    keys = ("x_m", "y_m", "z_m", "alpha_deg", "beta_deg", "gamma_deg")
    segment = max(8, frames // 4)
    velocity = np.zeros(6, dtype=np.float64)
    for frame_index in range(1, frames):
        if frame_index % segment == 1:
            active_count = int(rng.integers(1, 5))
            active = rng.choice(6, size=active_count, replace=False)
            velocity[:] = 0.0
            scale = np.array([0.0015, 0.0015, 0.0010, 2.5, 1.5, 3.0])
            velocity[active] = rng.uniform(-1.0, 1.0, size=active_count) * scale[active]
        current = poses[frame_index - 1] + velocity
        for column, key in enumerate(keys[:3]):
            low, high = map(float, workspace[key])
            before = current[column]
            current[column] = reflect_scalar(before, low, high)
            if current[column] != before:
                velocity[column] *= -1.0
        current[3] %= 360.0
        beta_low, beta_high = map(float, workspace["beta_deg"])
        before_beta = current[4]
        current[4] = reflect_scalar(before_beta, beta_low, beta_high)
        if current[4] != before_beta:
            velocity[4] *= -1.0
        current[5] %= 360.0
        poses[frame_index] = current
    return poses


def generate_trajectory(
    family: str, frames: int, rng: np.random.Generator, workspace: dict
) -> np.ndarray:
    tau = np.arange(frames, dtype=np.float64) / float(frames)
    base = sample_base_pose(rng, workspace)
    poses = np.tile(base, (frames, 1))
    position_keys = ("x_m", "y_m", "z_m")

    if family == "static":
        return poses
    if family in ("x_translation", "y_translation", "z_translation"):
        column = {"x_translation": 0, "y_translation": 1, "z_translation": 2}[family]
        low, high = map(float, workspace[position_keys[column]])
        poses[:, column] = bounded_sine(rng, tau, low, high, min_amplitude=0.005)
        return poses
    if family in ("alpha_rotation", "beta_rotation", "gamma_rotation"):
        column = {"alpha_rotation": 3, "beta_rotation": 4, "gamma_rotation": 5}[family]
        if column == 4:
            low, high = map(float, workspace["beta_deg"])
            poses[:, column] = bounded_sine(
                rng, tau, low, high, min_amplitude=10.0
            )
        else:
            poses[:, column] = periodic_sine(rng, tau)
        return poses
    if family == "multi_axis_rotation":
        poses[:, 3] = periodic_sine(rng, tau)
        beta_low, beta_high = map(float, workspace["beta_deg"])
        poses[:, 4] = bounded_sine(
            rng, tau, beta_low, beta_high, min_amplitude=10.0
        )
        poses[:, 5] = periodic_sine(rng, tau)
        return poses
    if family == "decoupled_random_walk":
        return generate_random_walk(rng, frames, workspace)
    if family == "unseen_lissajous_6d":
        for column, key in enumerate(position_keys):
            low, high = map(float, workspace[key])
            poses[:, column] = bounded_sine(
                rng,
                tau * (1.0 + 0.37 * column),
                low,
                high,
                min_amplitude=0.005,
                max_amplitude_fraction=0.35,
            )
        poses[:, 3] = periodic_sine(rng, tau * 1.17)
        beta_low, beta_high = map(float, workspace["beta_deg"])
        poses[:, 4] = bounded_sine(
            rng, tau * 1.43, beta_low, beta_high, min_amplitude=10.0
        )
        poses[:, 5] = periodic_sine(rng, tau * 1.79)
        return poses
    if family == "unseen_piecewise_mixed":
        return generate_piecewise_mixed(rng, frames, workspace)
    raise ValueError(f"未知轨迹族：{family}")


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
    expected = float(config["opposing_pair"]["center_separation_m"])
    if not np.isclose(pair.D, expected, rtol=0.0, atol=1e-15):
        raise ValueError("对置磁体中心间距与配置不一致")
    return single, pair


def evaluate_episode(
    poses: np.ndarray,
    single: MagnetModel,
    pair: OpposingMagnetPair,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frames = len(poses)
    rotations = np.empty((frames, 3, 3), dtype=np.float64)
    rotations_c2 = np.empty_like(rotations)
    single_fields = np.empty((frames, 25, 3), dtype=np.float64)
    pair_fields = np.empty_like(single_fields)
    for index, pose in enumerate(poses):
        rotation = frame_from_pose(pose)
        rotations[index] = rotation
        rotations_c2[index] = rotation @ C2_RIGHT
        single_fields[index] = single.compute_field_vectorized(
            pose[:3], rotation[:, 1], SENSOR_POSITIONS
        )
        pair_fields[index] = pair.compute_total_field(pose, SENSOR_POSITIONS)
    return rotations, rotations_c2, single_fields, pair_fields


def manifest_fieldnames() -> list[str]:
    return [
        "dataset_id",
        "episode_id",
        "group_id",
        "split",
        "evaluation_subset",
        "family",
        "seed",
        "frame_count",
        "dt_s",
        "npz_relpath",
        "json_relpath",
        "npz_sha256",
        "json_sha256",
        "source_git_head",
        "config_sha256",
    ]


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_dataset_card(
    output_dir: Path, config: dict, mode: str, specs: list[EpisodeSpec], frames: int
) -> None:
    split_counts = {
        split: sum(spec.split == split for spec in specs)
        for split in ("train", "validation", "test")
    }
    text = f"""# {config['dataset_id']} 数据卡

- 模式：`{mode}`
- episode：{len(specs)}
- 每个episode帧数：{frames}
- train/validation/test：{split_counts['train']}/{split_counts['validation']}/{split_counts['test']}
- 物理模型：理想磁偶极子
- 噪声模型：无
- 磁源条件：同一pose下的单磁体与对置双磁体成对保存
- 姿态权威标签：完整旋转矩阵；同时保存严格C2等价旋转
- 限制：本数据不支持真实噪声、真机精度或Sim-to-Real结论
"""
    (output_dir / "dataset_card.md").write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    config_path = args.config.resolve()
    config = load_config(config_path)
    verify_frozen_sources(config, root)

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"输出目录非空，禁止覆盖：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    mode = "formal" if args.formal else "smoke"
    specs = build_formal_specs(config) if args.formal else build_smoke_specs(config)
    frames = (
        int(config["episode"]["frames"])
        if args.formal
        else int(config["smoke"]["frames_per_episode"])
    )
    expected_formal = int(config["split_counts"]["total_episode_count"])
    if args.formal and len(specs) != expected_formal:
        raise RuntimeError(f"正式episode数{len(specs)}不等于冻结值{expected_formal}")

    print(f"E05 {mode} 数据生成开始：episodes={len(specs)}, frames={frames}")
    config_hash = sha256_file(config_path)
    generator_hash = sha256_file(Path(__file__).resolve())
    single, pair = build_systems(config)
    workspace = config["workspace"]
    dt_s = float(config["episode"]["dt_s"])
    manifest_rows: list[dict] = []

    for index, spec in enumerate(specs):
        rng = np.random.default_rng(spec.seed)
        poses = generate_trajectory(spec.family, frames, rng, workspace)
        rotations, rotations_c2, single_fields, pair_fields = evaluate_episode(
            poses, single, pair
        )
        stem = (
            f"{config['dataset_id']}__{spec.split}__{spec.family}__{spec.episode_id}"
        )
        npz_path = output_dir / f"{stem}.npz"
        json_path = output_dir / f"{stem}.json"
        np.savez_compressed(
            npz_path,
            frame_index=np.arange(frames, dtype=np.int32),
            timestamp_s=np.arange(frames, dtype=np.float64) * dt_s,
            position_m=poses[:, :3].astype(np.float64),
            angles_deg=poses[:, 3:6].astype(np.float64),
            rotation_matrix=rotations,
            rotation_matrix_c2=rotations_c2,
            B_single_T=single_fields,
            B_pair_T=pair_fields,
            sensor_positions_m=SENSOR_POSITIONS.astype(np.float64),
        )
        npz_hash = sha256_file(npz_path)
        sidecar = {
            "dataset_id": config["dataset_id"],
            "episode_id": spec.episode_id,
            "group_id": spec.group_id,
            "split": spec.split,
            "evaluation_subset": spec.evaluation_subset,
            "family": spec.family,
            "seed": spec.seed,
            "frame_count": frames,
            "dt_s": dt_s,
            "units": {"field": "T", "position": "m", "angles": "deg", "time": "s"},
            "physics_model": "ideal magnetic dipole",
            "noise_model": "none",
            "source_git_head": config["source"]["git_head_at_preregistration"],
            "config_sha256": config_hash,
            "generator_sha256": generator_hash,
            "forward_model_sha256": config["source"]["forward_model_sha256"],
            "sensor_layout_sha256": config["source"][
                "sensor_layout_source_sha256"
            ],
            "c2_definition": "R_c2 = R @ diag(-1,-1,1)",
            "npz_relpath": npz_path.name,
            "npz_sha256": npz_hash,
        }
        write_json(json_path, sidecar)
        json_hash = sha256_file(json_path)
        manifest_rows.append(
            {
                "dataset_id": config["dataset_id"],
                "episode_id": spec.episode_id,
                "group_id": spec.group_id,
                "split": spec.split,
                "evaluation_subset": spec.evaluation_subset,
                "family": spec.family,
                "seed": spec.seed,
                "frame_count": frames,
                "dt_s": dt_s,
                "npz_relpath": npz_path.name,
                "json_relpath": json_path.name,
                "npz_sha256": npz_hash,
                "json_sha256": json_hash,
                "source_git_head": config["source"]["git_head_at_preregistration"],
                "config_sha256": config_hash,
            }
        )
        print(
            f"[{index + 1:03d}/{len(specs):03d}] {spec.split:10s} "
            f"{spec.family:26s} {spec.episode_id}"
        )

    write_csv(output_dir / "manifest.csv", manifest_rows, manifest_fieldnames())
    split_rows = [
        {
            key: row[key]
            for key in (
                "dataset_id",
                "episode_id",
                "group_id",
                "split",
                "evaluation_subset",
                "family",
                "seed",
            )
        }
        for row in manifest_rows
    ]
    write_csv(
        output_dir / "splits.csv",
        split_rows,
        [
            "dataset_id",
            "episode_id",
            "group_id",
            "split",
            "evaluation_subset",
            "family",
            "seed",
        ],
    )
    write_json(output_dir / "schema.json", config["schema"])
    write_dataset_card(output_dir, config, mode, specs, frames)

    hash_lines = []
    for row in sorted(manifest_rows, key=lambda item: item["npz_relpath"]):
        hash_lines.append(f"{row['npz_sha256']}  {row['npz_relpath']}")
        hash_lines.append(f"{row['json_sha256']}  {row['json_relpath']}")
    hash_text = "\n".join(hash_lines) + "\n"
    (output_dir / "hashes.sha256").write_text(hash_text, encoding="utf-8")
    root_digest = hashlib.sha256(hash_text.encode("utf-8")).hexdigest()
    source_text = (
        f"mode={mode}\n"
        f"generated_at_utc={datetime.now(timezone.utc).isoformat()}\n"
        f"python={sys.version.replace(os.linesep, ' ')}\n"
        f"platform={platform.platform()}\n"
        f"config_sha256={config_hash}\n"
        f"generator_sha256={generator_hash}\n"
        f"git_head_at_preregistration={config['source']['git_head_at_preregistration']}\n"
        f"dataset_root_digest={root_digest}\n"
    )
    (output_dir / "source_version.txt").write_text(source_text, encoding="utf-8")
    print(f"E05 {mode} 数据生成完成，根摘要={root_digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
