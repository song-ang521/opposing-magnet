"""Static and pre-run audits for the preregistered E06 experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from e06_dataset import (
    CELL_SPECS,
    E06AlignedDataset,
    load_config,
    record_identity_digest,
    sensor_mapping_sentinel_passed,
)
from e06_model import E06C2Loss, E06PoseNet, parameter_signature


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "experiments/E06_magnet_time_2x2/config.yaml"
EXPERIMENT_ROOT = ROOT / "experiments/E06_magnet_time_2x2"
SOURCE_ENTRIES = (
    "e06_dataset.py",
    "e06_model.py",
    "e06_train.py",
    "e06_evaluate.py",
    "e06_audit.py",
    "e06_preflight_tests.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--stage", choices=("static_preflight", "pre_run"), default="static_preflight"
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def verify_preregistration_lock(lock_path: Path) -> dict[str, Any]:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    mismatches: list[dict[str, str]] = []
    for relative, expected in lock["frozen_files"].items():
        actual = sha256_file(ROOT / relative)
        if actual != expected:
            mismatches.append({"path": relative, "expected": expected, "actual": actual})
    return {
        "passed": not mismatches,
        "mismatches": mismatches,
        "frozen_file_count": len(lock["frozen_files"]),
        "lock": lock,
    }


def dataset_root_digest(dataset_root: Path) -> str:
    text = (dataset_root / "hashes.sha256").read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rotation_checks(rotation: torch.Tensor) -> tuple[float, float]:
    identity = torch.eye(3, dtype=rotation.dtype, device=rotation.device).expand_as(rotation)
    orthogonality = torch.linalg.matrix_norm(
        rotation.transpose(-1, -2) @ rotation - identity, ord="fro", dim=(-2, -1)
    ).max()
    determinant = torch.abs(torch.linalg.det(rotation) - 1.0).max()
    return float(orthogonality.cpu()), float(determinant.cpu())


def run_static_preflight(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    lock_result = verify_preregistration_lock(EXPERIMENT_ROOT / "preregistration.lock.json")
    actual_root_digest = dataset_root_digest(ROOT / config["dataset"]["root"])

    identity: dict[str, dict[str, Any]] = {}
    expected_counts = config["alignment"]["window_counts"]
    for split in ("train", "validation", "test"):
        digest, count, episodes = record_identity_digest(
            ROOT / config["dataset"]["manifest"], split
        )
        identity[split] = {"digest": digest, "count": count, "episodes": episodes}
        if count != int(expected_counts[split]):
            raise AssertionError(f"{split}目标帧数{count}与冻结值不一致")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = E06PoseNet().to(device)
    parameter_count, parameter_shapes = parameter_signature(model)
    criterion = E06C2Loss(position_beta=float(config["loss"]["position"]["beta"]))
    cell_checks: dict[str, Any] = {}
    reference_identity: str | None = None
    all_finite = True
    max_orthogonality = 0.0
    max_determinant_error = 0.0

    model.eval()
    with torch.no_grad():
        for cell in CELL_SPECS:
            dataset = E06AlignedDataset(config_path, "train", cell, max_episodes=1)
            indices = [0, len(dataset) // 2, len(dataset) - 1]
            samples = [dataset[index] for index in indices]
            field = torch.stack([sample["field"] for sample in samples]).to(device)
            position = torch.stack([sample["position_norm"] for sample in samples]).to(device)
            rotation = torch.stack([sample["rotation_matrix"] for sample in samples]).to(device)
            rotation_c2 = torch.stack(
                [sample["rotation_matrix_c2"] for sample in samples]
            ).to(device)
            output = model(field)
            losses = criterion(output, position, rotation, rotation_c2)
            finite = all(torch.isfinite(value).all().item() for value in output.values()) and all(
                torch.isfinite(value).all().item() for value in losses.values()
            )
            orthogonality, determinant_error = _rotation_checks(output["rotation_matrix"])
            digest = dataset.identity_digest()
            if reference_identity is None:
                reference_identity = digest
            identity_match = digest == reference_identity
            all_finite = all_finite and finite
            max_orthogonality = max(max_orthogonality, orthogonality)
            max_determinant_error = max(max_determinant_error, determinant_error)
            cell_checks[cell] = {
                "condition": config["cells"][cell]["condition"],
                "sequence_length": int(config["cells"][cell]["sequence_length"]),
                "input_shape": list(field.shape),
                "sample_identity_digest": digest,
                "identity_matches_other_cells": identity_match,
                "finite_forward_and_loss": finite,
                "rotation_orthogonality_max": orthogonality,
                "rotation_determinant_error_max": determinant_error,
                "loss": {key: float(value.cpu()) for key, value in losses.items()},
            }

    checks = {
        "preregistration_lock": lock_result["passed"],
        "config_status": config.get("status") == "PRE_REGISTERED",
        "dataset_root_digest": actual_root_digest
        == config["dataset"]["dataset_root_digest_sha256"],
        "sensor_mapping_sentinel": sensor_mapping_sentinel_passed(),
        "all_cell_identity_match": all(
            item["identity_matches_other_cells"] for item in cell_checks.values()
        ),
        "all_finite_forward_and_loss": all_finite,
        "rotation_orthogonality": max_orthogonality <= 1e-5,
        "rotation_determinant": max_determinant_error <= 1e-5,
        "formal_authorization_absent": not (
            EXPERIMENT_ROOT / "formal_authorization.json"
        ).exists(),
    }
    verdict = (
        "STATIC_PREFLIGHT_PASS_NO_PARAMETER_UPDATE"
        if all(checks.values())
        else "STATIC_PREFLIGHT_FAIL_NO_PARAMETER_UPDATE"
    )
    return {
        "experiment_id": "E06",
        "stage": "static_preflight",
        "verdict": verdict,
        "parameter_update_performed": False,
        "test_split_array_opened": False,
        "checks": checks,
        "lock_mismatches": lock_result["mismatches"],
        "dataset_root_digest_actual": actual_root_digest,
        "record_identity": identity,
        "parameter_count": parameter_count,
        "parameter_shapes": [[name, list(shape)] for name, shape in parameter_shapes],
        "cell_checks": cell_checks,
        "device": str(device),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    result = run_static_preflight(config_path)
    source_hashes = {
        entry: sha256_file(ROOT / entry) for entry in SOURCE_ENTRIES if (ROOT / entry).exists()
    }
    result["source_sha256"] = source_hashes

    if args.stage == "pre_run":
        smoke_path = EXPERIMENT_ROOT / "smoke/run_001/smoke_summary.json"
        metric_tests_path = EXPERIMENT_ROOT / "metric_unit_tests.json"
        smoke_verdict = None
        metric_tests_verdict = None
        if smoke_path.exists():
            smoke_verdict = json.loads(smoke_path.read_text(encoding="utf-8")).get(
                "verdict"
            )
        if metric_tests_path.exists():
            metric_tests = json.loads(metric_tests_path.read_text(encoding="utf-8"))
            metric_tests_verdict = metric_tests.get("verdict")
            if metric_tests.get("parameter_update_performed") is not False:
                metric_tests_verdict = "METRIC_UNIT_TESTS_INVALID_PARAMETER_UPDATE"
            if metric_tests.get("test_split_array_opened") is not False:
                metric_tests_verdict = "METRIC_UNIT_TESTS_INVALID_TEST_ACCESS"
            if metric_tests.get("tested_source_sha256") != source_hashes:
                metric_tests_verdict = "METRIC_UNIT_TESTS_STALE_SOURCE_HASH"
        result["stage"] = "pre_run"
        result["smoke_verdict"] = smoke_verdict
        result["metric_unit_tests_verdict"] = metric_tests_verdict
        if (
            result["verdict"] == "STATIC_PREFLIGHT_PASS_NO_PARAMETER_UPDATE"
            and smoke_verdict == "SMOKE_PASS_NO_SCIENTIFIC_CONCLUSION"
            and metric_tests_verdict == "METRIC_UNIT_TESTS_PASS"
        ):
            result["verdict"] = "PRE_RUN_AUDIT_PASS"
        else:
            result["verdict"] = "PRE_RUN_AUDIT_INCOMPLETE_WAITING_SMOKE"
        output = EXPERIMENT_ROOT / "pre_run_audit.json"
    else:
        output = EXPERIMENT_ROOT / "static_preflight.json"
    write_json(output, result)
    print(json.dumps({"verdict": result["verdict"], "output": str(output)}, ensure_ascii=False))
    if result["verdict"].endswith("FAIL_NO_PARAMETER_UPDATE"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
