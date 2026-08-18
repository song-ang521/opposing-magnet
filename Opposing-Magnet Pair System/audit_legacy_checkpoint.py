"""Safely audit the legacy E00 checkpoint without importing PyTorch.

PyTorch ``.pt`` files saved with the zip serializer contain a pickle metadata
stream plus raw tensor storages.  This script uses a restricted unpickler that
accepts only the four globals present in this checkpoint and replaces tensors
with shape/dtype descriptors.  It never executes arbitrary checkpoint code and
never materializes tensor values.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import io
import json
import math
import pickle
import platform
import re
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class StorageType:
    name: str
    dtype: str


@dataclasses.dataclass(frozen=True)
class StorageRef:
    dtype: str
    key: str
    location: str
    element_count: int


@dataclasses.dataclass(frozen=True)
class TensorRef:
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_key: str
    storage_offset: int
    requires_grad: bool

    @property
    def element_count(self) -> int:
        return math.prod(self.shape) if self.shape else 1


def rebuild_tensor_v2(
    storage: StorageRef,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    _backward_hooks: Any,
    *_metadata: Any,
) -> TensorRef:
    return TensorRef(
        dtype=storage.dtype,
        shape=tuple(int(value) for value in size),
        stride=tuple(int(value) for value in stride),
        storage_key=storage.key,
        storage_offset=int(storage_offset),
        requires_grad=bool(requires_grad),
    )


class RestrictedTorchUnpickler(pickle.Unpickler):
    """Metadata-only unpickler for the known legacy checkpoint format."""

    ALLOWED_GLOBALS = {
        ("collections", "OrderedDict"): collections.OrderedDict,
        ("torch._utils", "_rebuild_tensor_v2"): rebuild_tensor_v2,
        ("torch", "FloatStorage"): StorageType("FloatStorage", "float32"),
        ("torch", "LongStorage"): StorageType("LongStorage", "int64"),
    }

    def find_class(self, module: str, name: str) -> Any:
        try:
            return self.ALLOWED_GLOBALS[(module, name)]
        except KeyError as exc:
            raise pickle.UnpicklingError(
                f"Blocked unsupported checkpoint global: {module}.{name}"
            ) from exc

    def persistent_load(self, persistent_id: Any) -> StorageRef:
        if not isinstance(persistent_id, tuple) or len(persistent_id) < 5:
            raise pickle.UnpicklingError(f"Unsupported persistent id: {persistent_id!r}")
        kind, storage_type, key, location, element_count = persistent_id[:5]
        if kind != "storage" or not isinstance(storage_type, StorageType):
            raise pickle.UnpicklingError(f"Unsupported storage id: {persistent_id!r}")
        return StorageRef(
            dtype=storage_type.dtype,
            key=str(key),
            location=str(location),
            element_count=int(element_count),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/E00_legacy_local_audit/config.yaml"),
        help="JSON-compatible YAML configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/E00_legacy_local_audit"),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def git_file_bytes(commit: str, path: str) -> bytes:
    result = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        check=True,
        capture_output=True,
    )
    return result.stdout


def safe_checkpoint_metadata(path: Path) -> tuple[dict, dict]:
    with zipfile.ZipFile(path, "r") as archive:
        bad_entry = archive.testzip()
        names = archive.namelist()
        pickle_names = [name for name in names if name.endswith("/data.pkl")]
        if len(pickle_names) != 1:
            raise ValueError(f"Expected one data.pkl entry, found {pickle_names}")
        pickle_name = pickle_names[0]
        metadata_bytes = archive.read(pickle_name)
        checkpoint = RestrictedTorchUnpickler(io.BytesIO(metadata_bytes)).load()

        prefix = pickle_name[: -len("data.pkl")]
        optional_text = {}
        for relative_name in (".format_version", ".storage_alignment", "byteorder"):
            archive_name = prefix + relative_name
            if archive_name in names:
                optional_text[relative_name] = archive.read(archive_name).decode(
                    "ascii", errors="replace"
                ).strip()

        archive_info = {
            "zip_entry_count": len(names),
            "tensor_storage_entry_count": sum(
                bool(re.fullmatch(re.escape(prefix) + r"data/\d+", name)) for name in names
            ),
            "pickle_entry": pickle_name,
            "pickle_size_bytes": len(metadata_bytes),
            "pickle_sha256": sha256_bytes(metadata_bytes),
            "zip_crc_check": "PASS" if bad_entry is None else f"FAIL:{bad_entry}",
            **optional_text,
        }
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint root must be a dict, got {type(checkpoint).__name__}")
    return checkpoint, archive_info


def add_batch_norm(manifest: dict[str, tuple[str, tuple[int, ...]]], prefix: str, width: int) -> None:
    for name in ("weight", "bias", "running_mean", "running_var"):
        manifest[f"{prefix}.{name}"] = ("float32", (width,))
    manifest[f"{prefix}.num_batches_tracked"] = ("int64", ())


def add_basic_block(
    manifest: dict[str, tuple[str, tuple[int, ...]]],
    prefix: str,
    in_planes: int,
    planes: int,
    shortcut: bool,
) -> None:
    manifest[f"{prefix}.conv1.weight"] = ("float32", (planes, in_planes, 3, 3))
    add_batch_norm(manifest, f"{prefix}.bn1", planes)
    manifest[f"{prefix}.conv2.weight"] = ("float32", (planes, planes, 3, 3))
    add_batch_norm(manifest, f"{prefix}.bn2", planes)
    if shortcut:
        manifest[f"{prefix}.shortcut.0.weight"] = ("float32", (planes, in_planes, 1, 1))
        add_batch_norm(manifest, f"{prefix}.shortcut.1", planes)


def expected_legacy_state_manifest() -> dict[str, tuple[str, tuple[int, ...]]]:
    """State layout implied by MagneticLSTMTracker in commit 8d54b2e."""
    manifest: dict[str, tuple[str, tuple[int, ...]]] = {
        "dae.0.weight": ("float32", (32, 3, 3, 3)),
        "dae.2.weight": ("float32", (64, 32, 3, 3)),
        "dae.4.weight": ("float32", (32, 64, 3, 3)),
        "dae.6.weight": ("float32", (3, 32, 3, 3)),
        "conv1.weight": ("float32", (64, 3, 1, 1)),
    }
    add_batch_norm(manifest, "bn1", 64)
    add_basic_block(manifest, "layer1.0", 64, 64, shortcut=False)
    add_basic_block(manifest, "layer1.1", 64, 64, shortcut=False)
    add_basic_block(manifest, "layer2.0", 64, 128, shortcut=True)
    add_basic_block(manifest, "layer2.1", 128, 128, shortcut=False)
    add_basic_block(manifest, "layer3.0", 128, 256, shortcut=True)
    add_basic_block(manifest, "layer3.1", 256, 256, shortcut=False)

    for layer, input_width in ((0, 256), (1, 128)):
        manifest[f"lstm.weight_ih_l{layer}"] = ("float32", (512, input_width))
        manifest[f"lstm.weight_hh_l{layer}"] = ("float32", (512, 128))
        manifest[f"lstm.bias_ih_l{layer}"] = ("float32", (512,))
        manifest[f"lstm.bias_hh_l{layer}"] = ("float32", (512,))

    for name, output_width in (
        ("fc_pos", 3),
        ("fc_ori1", 2),
        ("fc_ori2", 2),
        ("fc_ori3", 2),
        ("fc_bt", 1),
    ):
        manifest[f"{name}.weight"] = ("float32", (output_width, 128))
        manifest[f"{name}.bias"] = ("float32", (output_width,))
    return manifest


def tensor_manifest(state_dict: dict) -> dict[str, dict]:
    manifest = {}
    for name, value in state_dict.items():
        if not isinstance(value, TensorRef):
            raise TypeError(f"State entry {name!r} is {type(value).__name__}, not TensorRef")
        manifest[name] = {
            "dtype": value.dtype,
            "shape": list(value.shape),
            "element_count": value.element_count,
            "storage_key": value.storage_key,
        }
    return manifest


def compare_manifests(actual: dict[str, dict], expected: dict) -> dict:
    actual_keys = set(actual)
    expected_keys = set(expected)
    shape_mismatches = []
    dtype_mismatches = []
    for name in sorted(actual_keys & expected_keys):
        expected_dtype, expected_shape = expected[name]
        if tuple(actual[name]["shape"]) != tuple(expected_shape):
            shape_mismatches.append(
                {
                    "name": name,
                    "expected": list(expected_shape),
                    "actual": actual[name]["shape"],
                }
            )
        if actual[name]["dtype"] != expected_dtype:
            dtype_mismatches.append(
                {
                    "name": name,
                    "expected": expected_dtype,
                    "actual": actual[name]["dtype"],
                }
            )
    result = {
        "missing_keys": sorted(expected_keys - actual_keys),
        "unexpected_keys": sorted(actual_keys - expected_keys),
        "shape_mismatches": shape_mismatches,
        "dtype_mismatches": dtype_mismatches,
    }
    result["structurally_compatible"] = not any(result.values())
    return result


def extract_training_contract(source: str) -> dict:
    def first(pattern: str, cast: Any = str) -> Any:
        match = re.search(pattern, source)
        return cast(match.group(1)) if match else None

    batch_sizes = sorted(set(int(value) for value in re.findall(r"batch_size\s*=\s*(\d+)", source)))
    worker_counts = sorted(set(int(value) for value in re.findall(r"num_workers\s*=\s*(\d+)", source)))
    return {
        "sequence_length": first(r"seq_length\s*=\s*(\d+)", int),
        "dataset_dir": first(r'dataset_dir\s*=\s*"([^"]+)"'),
        "batch_sizes": batch_sizes,
        "num_workers": worker_counts,
        "num_epochs": first(r"num_epochs\s*=\s*(\d+)", int),
        "optimizer": "Adam" if "optim.Adam" in source else None,
        "learning_rate": first(r"optim\.Adam[\s\S]*?lr\s*=\s*([0-9.eE+-]+)", float),
        "weight_decay": first(r"weight_decay\s*=\s*([0-9.eE+-]+)", float),
        "input_divisor": first(r"data_sensor\s*=\s*data_sensor\s*/\s*([0-9.]+)", float),
        "orientation_encoding": "sin/cos for alpha, beta, gamma",
        "gamma_double_angle_enabled": False,
        "test_selection_score": "median(position_error) + mean(alpha,beta,gamma errors)",
    }


def extract_generator_contract(source: str) -> dict:
    episode_counts = [int(value) for value in re.findall(r"num_episodes\s*=\s*(\d+)", source)]
    frames_match = re.search(r"frames_per_episode\s*=\s*(\d+)", source)
    return {
        "train_episode_count": episode_counts[0] if len(episode_counts) >= 1 else None,
        "test_episode_count": episode_counts[1] if len(episode_counts) >= 2 else None,
        "frames_per_episode": int(frames_match.group(1)) if frames_match else None,
        "has_explicit_numpy_seed": bool(
            re.search(r"np\.random\.seed|default_rng", source)
        ),
    }


def audit_loader_boundaries(
    loader_source: str, sequence_length: int, generator_contract: dict
) -> dict:
    concatenates_before_windowing = (
        "np.concatenate(data_list, axis=0)" in loader_source
        and "self.data_sensor[index: index + self.seq_len]" in loader_source
    )
    estimates = {}
    frames_per_episode = generator_contract["frames_per_episode"]
    if concatenates_before_windowing and frames_per_episode:
        for split in ("train", "test"):
            file_count = generator_contract[f"{split}_episode_count"]
            if file_count:
                total_frames = file_count * frames_per_episode
                total_windows = total_frames - sequence_length + 1
                crossing_windows = (file_count - 1) * (sequence_length - 1)
                estimates[split] = {
                    "assumed_episode_files": file_count,
                    "assumed_frames_per_file": frames_per_episode,
                    "total_windows": total_windows,
                    "cross_episode_windows": crossing_windows,
                    "cross_episode_fraction": crossing_windows / total_windows,
                }
    return {
        "concatenates_files_before_windowing": concatenates_before_windowing,
        "estimated_from_generator_defaults": estimates,
        "interpretation": (
            "Some windows cross episode/file boundaries and are not physical sequences."
            if concatenates_before_windowing
            else "No cross-file window pattern detected by this static audit."
        ),
    }


def cosine_lr(base_lr: float, eta_min: float, step: int, total_steps: int) -> float:
    return eta_min + (base_lr - eta_min) * (
        1.0 + math.cos(math.pi * step / total_steps)
    ) / 2.0


def optimizer_summary(optimizer_state: Any) -> dict:
    if not isinstance(optimizer_state, dict):
        return {"present": False}
    state = optimizer_state.get("state", {})
    groups = optimizer_state.get("param_groups", [])
    safe_groups = []
    for group in groups:
        safe_group = {
            key: value
            for key, value in group.items()
            if key != "params" and isinstance(value, (str, int, float, bool, type(None)))
        }
        safe_group["parameter_id_count"] = len(group.get("params", []))
        safe_groups.append(safe_group)
    tensor_count = 0
    for entry in state.values():
        if isinstance(entry, dict):
            tensor_count += sum(isinstance(value, TensorRef) for value in entry.values())
    return {
        "present": True,
        "state_entry_count": len(state),
        "tensor_descriptor_count": tensor_count,
        "parameter_groups": safe_groups,
    }


def main() -> int:
    args = parse_args()
    config = load_json(args.config)
    checkpoint_path = Path(config["checkpoint_path"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint, archive_info = safe_checkpoint_metadata(checkpoint_path)
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise TypeError("Checkpoint does not contain a model_state_dict mapping")

    actual_manifest = tensor_manifest(state_dict)
    expected_manifest = expected_legacy_state_manifest()
    compatibility = compare_manifests(actual_manifest, expected_manifest)

    legacy_commit = config["legacy_commit"]
    prefix = config["legacy_project_prefix"]
    audited_files = {}
    for relative_path in (
        "model.py",
        "data_loader.py",
        "losses6D.py",
        "train_6D.py",
        "lstm_data_generation.py",
    ):
        git_path = f"{prefix}/{relative_path}"
        legacy_bytes = git_file_bytes(legacy_commit, git_path)
        current_path = Path(relative_path)
        audited_files[relative_path] = {
            "legacy_git_blob": run_git("rev-parse", f"{legacy_commit}:{git_path}"),
            "legacy_sha256": sha256_bytes(legacy_bytes),
            "current_exists": current_path.exists(),
            "current_git_blob": run_git("hash-object", str(current_path))
            if current_path.exists()
            else None,
        }
        audited_files[relative_path]["current_matches_legacy"] = (
            audited_files[relative_path]["legacy_git_blob"]
            == audited_files[relative_path]["current_git_blob"]
        )

    old_train_source = git_file_bytes(
        legacy_commit, f"{prefix}/train_6D.py"
    ).decode("utf-8")
    old_generator_source = git_file_bytes(
        legacy_commit, f"{prefix}/lstm_data_generation.py"
    ).decode("utf-8")
    old_loader_source = git_file_bytes(
        legacy_commit, f"{prefix}/data_loader.py"
    ).decode("utf-8")

    training_contract = extract_training_contract(old_train_source)
    generator_contract = extract_generator_contract(old_generator_source)
    loader_boundary_audit = audit_loader_boundaries(
        old_loader_source, training_contract["sequence_length"], generator_contract
    )
    optimizer = optimizer_summary(checkpoint.get("optimizer_state_dict"))
    observed_lr = (
        optimizer["parameter_groups"][0].get("lr")
        if optimizer.get("parameter_groups")
        else None
    )
    checkpoint_epoch = checkpoint.get("epoch")
    expected_lr = (
        cosine_lr(
            training_contract["learning_rate"],
            1e-7,
            int(checkpoint_epoch),
            training_contract["num_epochs"],
        )
        if observed_lr is not None and checkpoint_epoch is not None
        else None
    )
    scheduler_consistency = {
        "scheduler": "CosineAnnealingLR",
        "checkpoint_epoch_zero_based": checkpoint_epoch,
        "scheduler_steps_before_checkpoint_save": checkpoint_epoch,
        "observed_optimizer_lr": observed_lr,
        "expected_optimizer_lr": expected_lr,
        "absolute_difference": abs(observed_lr - expected_lr)
        if observed_lr is not None and expected_lr is not None
        else None,
        "matches_legacy_schedule": math.isclose(
            observed_lr, expected_lr, rel_tol=1e-12, abs_tol=1e-15
        )
        if observed_lr is not None and expected_lr is not None
        else False,
    }

    legacy_result_assets = {}
    for relative_path in config["legacy_result_paths"]:
        current_path = Path(relative_path)
        git_path = f"{prefix}/{relative_path}"
        exists = current_path.exists()
        legacy_blob = run_git("rev-parse", f"{legacy_commit}:{git_path}")
        current_blob = run_git("hash-object", str(current_path)) if exists else None
        legacy_result_assets[relative_path] = {
            "exists": exists,
            "size_bytes": current_path.stat().st_size if exists else None,
            "sha256": sha256_file(current_path) if exists else None,
            "legacy_git_blob": legacy_blob,
            "current_git_blob": current_blob,
            "matches_legacy_commit": legacy_blob == current_blob,
        }

    checkpoint_stat = checkpoint_path.stat()
    report = {
        "experiment_id": "E00-A",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch_available": False,
            "inspection_method": "restricted metadata-only unpickler",
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "size_bytes": checkpoint_stat.st_size,
            "sha256": sha256_file(checkpoint_path),
            "filesystem_creation_time": datetime.fromtimestamp(
                checkpoint_stat.st_ctime
            ).isoformat(),
            "filesystem_last_write_time": datetime.fromtimestamp(
                checkpoint_stat.st_mtime
            ).isoformat(),
            "top_level_keys": list(checkpoint.keys()),
            "epoch_zero_based": checkpoint_epoch,
            "archive": archive_info,
            "model_state": {
                "tensor_count": len(actual_manifest),
                "element_count_including_buffers": sum(
                    item["element_count"] for item in actual_manifest.values()
                ),
                "manifest": actual_manifest,
            },
            "optimizer_state": optimizer,
            "scheduler_consistency": scheduler_consistency,
        },
        "legacy_commit": legacy_commit,
        "source_comparison": audited_files,
        "legacy_training_contract": training_contract,
        "legacy_generator": {
            **generator_contract,
            "source_sha256": sha256_bytes(old_generator_source.encode("utf-8")),
        },
        "legacy_loader_boundary_audit": loader_boundary_audit,
        "legacy_result_assets": legacy_result_assets,
        "checkpoint_vs_legacy_model": compatibility,
        "checks": {
            "checkpoint_zip_crc_pass": archive_info["zip_crc_check"] == "PASS",
            "checkpoint_has_expected_top_level_keys": {
                "model_state_dict",
                "epoch",
                "optimizer_state_dict",
            }.issubset(checkpoint),
            "checkpoint_structurally_matches_legacy_model": compatibility[
                "structurally_compatible"
            ],
            "current_model_source_matches_legacy_commit": audited_files["model.py"][
                "current_matches_legacy"
            ],
            "current_loader_source_matches_legacy_commit": audited_files[
                "data_loader.py"
            ]["current_matches_legacy"],
            "optimizer_lr_matches_legacy_scheduler": scheduler_consistency[
                "matches_legacy_schedule"
            ],
            "legacy_result_assets_match_initial_commit": all(
                asset["matches_legacy_commit"] for asset in legacy_result_assets.values()
            ),
        },
    }
    report["local_audit_status"] = (
        "PASS" if all(report["checks"].values()) else "FAIL"
    )
    report["full_e00_status"] = (
        "WAITING_FOR_ORIGINAL_DATASET"
        if report["local_audit_status"] == "PASS"
        else "LOCAL_AUDIT_FAILED"
    )
    report["limitations"] = [
        "PyTorch is not installed in the available local Python runtimes, so no numeric forward pass was run.",
        "The restricted audit verifies archive integrity and exact key/dtype/shape compatibility, not prediction accuracy.",
        "The original dataset directory is absent locally; full E00 evaluation cannot run.",
        "The legacy generator has no explicit NumPy random seed, so regenerating data would not reproduce the original samples.",
        "The legacy loader concatenates episode files before windowing, creating about 1% cross-episode windows under generator defaults.",
        "Filesystem timestamps do not prove which code or dataset produced the checkpoint.",
    ]

    output_path = args.output_dir / "checkpoint_audit.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["local_audit_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
