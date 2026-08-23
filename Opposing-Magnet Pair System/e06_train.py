"""Frozen E06 training entry.

Smoke updates parameters for two epochs and formal mode updates them for the
preregistered budget.  Neither mode runs unless explicitly selected.  Formal
mode additionally requires a post-audit researcher authorization file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from e06_dataset import CELL_SPECS, E06AlignedDataset, build_dataloader, load_config
from e06_model import E06C2Loss, E06PoseNet, parameter_signature


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "experiments/E06_magnet_time_2x2/config.yaml"
EXPERIMENT_ROOT = ROOT / "experiments/E06_magnet_time_2x2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--formal", action="store_true")
    parser.add_argument("--cell", choices=tuple(CELL_SPECS))
    parser.add_argument("--seed", type=int)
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


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def model_state_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _verify_frozen_and_audited_sources(audit: dict[str, Any]) -> None:
    lock_path = EXPERIMENT_ROOT / "preregistration.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for relative, expected in lock["frozen_files"].items():
        actual = sha256_file(ROOT / relative)
        if actual != expected:
            raise RuntimeError(f"预注册冻结文件已变化：{relative}")
    source_hashes = audit.get("source_sha256", {})
    if not source_hashes:
        raise RuntimeError("pre-run audit未记录实现源码哈希")
    for relative, expected in source_hashes.items():
        actual = sha256_file(ROOT / relative)
        if actual != expected:
            raise RuntimeError(f"源码在pre-run audit后发生变化：{relative}")


def verify_formal_authorization(config: dict[str, Any], config_path: Path) -> None:
    authorization_path = EXPERIMENT_ROOT / "formal_authorization.json"
    audit_path = EXPERIMENT_ROOT / "pre_run_audit.json"
    if not authorization_path.exists():
        raise RuntimeError("缺少formal_authorization.json；研究者尚未授权正式训练")
    if not audit_path.exists():
        raise RuntimeError("缺少pre_run_audit.json；不得开始正式训练")
    authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if authorization.get("authorized") is not True:
        raise RuntimeError("正式训练授权文件未设置authorized=true")
    if authorization.get("experiment_id") != "E06":
        raise RuntimeError("正式训练授权实验ID不匹配")
    if audit.get("verdict") != "PRE_RUN_AUDIT_PASS":
        raise RuntimeError("pre-run audit尚未通过")
    if audit.get("smoke_verdict") != "SMOKE_PASS_NO_SCIENTIFIC_CONCLUSION":
        raise RuntimeError("Smoke尚未通过")
    if config.get("status") != "PRE_REGISTERED":
        raise RuntimeError("E06配置不处于PRE_REGISTERED")
    if authorization.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("正式授权绑定的config哈希不匹配")
    if authorization.get("pre_run_audit_sha256") != sha256_file(audit_path):
        raise RuntimeError("正式授权绑定的pre-run audit哈希不匹配")
    _verify_frozen_and_audited_sources(audit)


def _run_epoch(
    model: E06PoseNet,
    loader: torch.utils.data.DataLoader,
    criterion: E06C2Loss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    gradient_clip_norm: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"total": 0.0, "position": 0.0, "orientation_c2": 0.0}
    sample_count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            field = batch["field"].to(device, non_blocking=True)
            position = batch["position_norm"].to(device, non_blocking=True)
            rotation = batch["rotation_matrix"].to(device, non_blocking=True)
            rotation_c2 = batch["rotation_matrix_c2"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(field)
            losses = criterion(prediction, position, rotation, rotation_c2)
            if not torch.isfinite(losses["total"]):
                raise FloatingPointError("训练/验证损失出现NaN或Inf")
            if training:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
            batch_size = int(field.shape[0])
            sample_count += batch_size
            for key in totals:
                totals[key] += float(losses[key].detach().cpu()) * batch_size
    return {key: value / sample_count for key, value in totals.items()}


def train_one_cell(
    config_path: Path,
    cell: str,
    seed: int,
    *,
    smoke: bool,
) -> dict[str, Any]:
    config = load_config(config_path)
    set_determinism(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(config["training"]["batch_size"])
    epochs = int(config["smoke"]["epochs"] if smoke else config["training"]["epochs"])
    max_train_episodes = 4 if smoke else None
    max_validation_episodes = 2 if smoke else None

    train_dataset = E06AlignedDataset(
        config_path, "train", cell, max_episodes=max_train_episodes
    )
    validation_dataset = E06AlignedDataset(
        config_path, "validation", cell, max_episodes=max_validation_episodes
    )
    train_loader = build_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        device=device,
    )
    validation_loader = build_dataloader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
        device=device,
    )

    model = E06PoseNet().to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    initial_state_sha256 = model_state_digest(model)
    parameter_count, parameter_shapes = parameter_signature(model)
    criterion = E06C2Loss(position_beta=float(config["loss"]["position"]["beta"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )

    if smoke:
        output_dir = EXPERIMENT_ROOT / "smoke/run_001" / f"cell_{cell}"
    else:
        output_dir = EXPERIMENT_ROOT / "run_001/train" / f"cell_{cell}" / f"seed_{seed}"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"输出目录非空，拒绝覆盖：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_validation = float("inf")
    best_epoch = -1
    checkpoint_path = output_dir / "best_validation.pt"
    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            float(config["training"]["gradient_clip_norm"]),
        )
        validation_metrics = _run_epoch(
            model,
            validation_loader,
            criterion,
            device,
            None,
            float(config["training"]["gradient_clip_norm"]),
        )
        history.append(
            {"epoch": epoch, "train": train_metrics, "validation": validation_metrics}
        )
        selection = validation_metrics["total"]
        if selection < best_validation:
            best_validation = selection
            best_epoch = epoch
            torch.save(
                {
                    "experiment_id": "E06",
                    "cell": cell,
                    "seed": seed,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_total_loss": selection,
                    "parameter_count": parameter_count,
                    "config_sha256": sha256_file(config_path),
                    "dataset_root_digest_sha256": config["dataset"][
                        "dataset_root_digest_sha256"
                    ],
                },
                checkpoint_path,
            )

    elapsed = time.perf_counter() - start_time
    summary = {
        "mode": "smoke" if smoke else "formal_train",
        "cell": cell,
        "seed": seed,
        "device": str(device),
        "parameter_count": parameter_count,
        "parameter_shapes": [[name, list(shape)] for name, shape in parameter_shapes],
        "initial_state_sha256": initial_state_sha256,
        "train_identity_digest": train_dataset.identity_digest(),
        "validation_identity_digest": validation_dataset.identity_digest(),
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_validation_total_loss": best_validation,
        "checkpoint": checkpoint_path.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "elapsed_seconds": elapsed,
        "peak_cuda_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
        "history": history,
    }
    write_json(output_dir / "history.json", summary)
    return summary


def run_smoke(config_path: Path) -> None:
    config = load_config(config_path)
    seed = int(config["training"]["smoke_seed"])
    smoke_root = EXPERIMENT_ROOT / "smoke/run_001"
    if smoke_root.exists() and any(smoke_root.iterdir()):
        raise FileExistsError(f"Smoke目录非空，拒绝覆盖：{smoke_root}")
    summaries = [
        train_one_cell(config_path, cell, seed, smoke=True) for cell in CELL_SPECS
    ]
    parameter_counts = {item["parameter_count"] for item in summaries}
    initial_hashes = {item["initial_state_sha256"] for item in summaries}
    train_identities = {item["train_identity_digest"] for item in summaries}
    validation_identities = {item["validation_identity_digest"] for item in summaries}
    passed = all(
        (
            len(parameter_counts) == 1,
            len(initial_hashes) == 1,
            len(train_identities) == 1,
            len(validation_identities) == 1,
            all(np.isfinite(item["best_validation_total_loss"]) for item in summaries),
        )
    )
    payload = {
        "experiment_id": "E06",
        "run_id": "smoke/run_001",
        "verdict": (
            "SMOKE_PASS_NO_SCIENTIFIC_CONCLUSION"
            if passed
            else "SMOKE_FAIL_NO_SCIENTIFIC_CONCLUSION"
        ),
        "scientific_conclusion_allowed": False,
        "cells": summaries,
    }
    write_json(smoke_root / "smoke_summary.json", payload)
    if not passed:
        raise RuntimeError("E06 Smoke未通过")


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    if args.smoke:
        if args.cell is not None or args.seed is not None:
            raise ValueError("Smoke固定运行四个单元，不接受--cell或--seed")
        run_smoke(config_path)
        return

    if args.cell is None or args.seed is None:
        raise ValueError("正式训练必须同时提供--cell与--seed")
    formal_seeds = {int(value) for value in config["training"]["formal_seeds"]}
    if args.seed not in formal_seeds:
        raise ValueError("seed不在预注册正式seed集合中")
    verify_formal_authorization(config, config_path)
    train_one_cell(config_path, args.cell, args.seed, smoke=False)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"E06训练入口停止：{error}", file=sys.stderr)
        raise
