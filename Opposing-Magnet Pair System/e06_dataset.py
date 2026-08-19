"""Episode-safe, target-aligned data interface for E06.

The four E06 cells share the same episode identities and target frames.  Only
the magnetic source condition and available temporal context may differ.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


CELL_SPECS = {
    "A": {"condition": "single", "sequence_length": 1},
    "B": {"condition": "single", "sequence_length": 5},
    "C": {"condition": "opposing_pair", "sequence_length": 1},
    "D": {"condition": "opposing_pair", "sequence_length": 5},
}


@dataclass(frozen=True)
class TargetRecord:
    episode_index: int
    episode_id: str
    group_id: str
    family: str
    evaluation_subset: str
    target_frame: int


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sensor_to_cnn(field: np.ndarray) -> np.ndarray:
    """Map [...,25,3] sensor-major data to [...,3,5,5]."""
    values = np.asarray(field)
    if values.shape[-2:] != (25, 3):
        raise ValueError(f"磁场末两维必须为[25,3]，实际为{values.shape}")
    reshaped = values.reshape(*values.shape[:-2], 5, 5, 3)
    axes = list(range(reshaped.ndim))
    axes = axes[:-3] + [axes[-1], axes[-3], axes[-2]]
    return reshaped.transpose(axes)


def sensor_mapping_sentinel_passed() -> bool:
    sentinel = np.arange(75, dtype=np.int64).reshape(25, 3)
    mapped = sensor_to_cnn(sentinel)
    for sensor in range(25):
        row, column = divmod(sensor, 5)
        for component in range(3):
            if mapped[component, row, column] != sentinel[sensor, component]:
                return False
    return True


def _manifest_rows(
    manifest_path: Path,
    split: str,
    max_episodes: int | None = None,
) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    if max_episodes is not None:
        rows = rows[: int(max_episodes)]
    if not rows:
        raise ValueError(f"manifest中没有split={split}的episode")
    return rows


def record_identity_digest(
    manifest_path: str | Path,
    split: str,
    target_frame_start: int = 4,
    max_episodes: int | None = None,
) -> tuple[str, int, int]:
    """Return a content digest without opening any NPZ field arrays."""
    rows = _manifest_rows(Path(manifest_path), split, max_episodes)
    digest = hashlib.sha256()
    count = 0
    for row in rows:
        frame_count = int(row["frame_count"])
        for target_frame in range(target_frame_start, frame_count):
            digest.update(
                f"{row['episode_id']}|{row['group_id']}|{target_frame}\n".encode("utf-8")
            )
            count += 1
    return digest.hexdigest(), count, len(rows)


class E06AlignedDataset(Dataset):
    """Preloaded E06 dataset with identical targets across all four cells."""

    def __init__(
        self,
        config_path: str | Path,
        split: str,
        cell: str,
        *,
        max_episodes: int | None = None,
    ) -> None:
        super().__init__()
        self.config_path = Path(config_path).resolve()
        self.root = self.config_path.parents[2]
        self.config = load_config(self.config_path)
        self.split = split
        self.cell = cell
        if cell not in CELL_SPECS:
            raise ValueError(f"未知E06单元：{cell}")

        cell_cfg = self.config["cells"][cell]
        frozen = CELL_SPECS[cell]
        if cell_cfg["condition"] != frozen["condition"]:
            raise ValueError(f"单元{cell}磁源条件偏离冻结方案")
        if int(cell_cfg["sequence_length"]) != frozen["sequence_length"]:
            raise ValueError(f"单元{cell}序列长度偏离冻结方案")

        self.condition = str(cell_cfg["condition"])
        self.sequence_length = int(cell_cfg["sequence_length"])
        self.target_frame_start = int(self.config["alignment"]["target_frame_start"])
        self.position_center = np.asarray(
            self.config["position_target"]["center_m"], dtype=np.float32
        )
        self.position_half_range = np.asarray(
            self.config["position_target"]["half_range_m"], dtype=np.float32
        )

        manifest_path = self.root / self.config["dataset"]["manifest"]
        self.manifest_path = manifest_path.resolve()
        self.rows = _manifest_rows(self.manifest_path, split, max_episodes)
        self.episodes: list[dict[str, Any]] = []
        self.records: list[TargetRecord] = []
        self._preload_episodes()

    def _preload_episodes(self) -> None:
        input_cfg = self.config["input_view"]
        field_key = "B_single_T" if self.condition == "single" else "B_pair_T"
        condition_factor = (
            float(input_cfg["single_global_amplitude_factor"])
            if self.condition == "single"
            else float(input_cfg["pair_factor"])
        )
        unit_factor = float(input_cfg["unit_conversion_after_factor"])
        total_factor = condition_factor * unit_factor
        data_root = self.manifest_path.parent

        for episode_index, row in enumerate(self.rows):
            path = (data_root / row["npz_relpath"]).resolve()
            with np.load(path, allow_pickle=False) as archive:
                required = {
                    field_key,
                    "position_m",
                    "rotation_matrix",
                    "rotation_matrix_c2",
                    "angles_deg",
                }
                missing = required.difference(archive.files)
                if missing:
                    raise ValueError(f"{path.name}缺少数组：{sorted(missing)}")
                field = np.asarray(archive[field_key], dtype=np.float32) * total_factor
                field = np.ascontiguousarray(sensor_to_cnn(field), dtype=np.float32)
                position_m = np.asarray(archive["position_m"], dtype=np.float32)
                rotation = np.asarray(archive["rotation_matrix"], dtype=np.float32)
                rotation_c2 = np.asarray(
                    archive["rotation_matrix_c2"], dtype=np.float32
                )
                angles_deg = np.asarray(archive["angles_deg"], dtype=np.float32)

            frame_count = int(row["frame_count"])
            expected = (frame_count, 3, 5, 5)
            if field.shape != expected:
                raise ValueError(f"{path.name}磁场shape={field.shape}，预期{expected}")
            if not all(
                np.isfinite(array).all()
                for array in (field, position_m, rotation, rotation_c2, angles_deg)
            ):
                raise ValueError(f"{path.name}含NaN或Inf")

            self.episodes.append(
                {
                    "field": field,
                    "position_m": position_m,
                    "rotation_matrix": rotation,
                    "rotation_matrix_c2": rotation_c2,
                    "angles_deg": angles_deg,
                }
            )
            for target_frame in range(self.target_frame_start, frame_count):
                self.records.append(
                    TargetRecord(
                        episode_index=episode_index,
                        episode_id=row["episode_id"],
                        group_id=row["group_id"],
                        family=row["family"],
                        evaluation_subset=row["evaluation_subset"],
                        target_frame=target_frame,
                    )
                )

    def identity_digest(self) -> str:
        digest = hashlib.sha256()
        for record in self.records:
            digest.update(
                f"{record.episode_id}|{record.group_id}|{record.target_frame}\n".encode(
                    "utf-8"
                )
            )
        return digest.hexdigest()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        episode = self.episodes[record.episode_index]
        start = record.target_frame - self.sequence_length + 1
        if start < 0:
            raise RuntimeError("窗口越过episode起点")
        field = episode["field"][start : record.target_frame + 1]
        if field.shape[0] != self.sequence_length:
            raise RuntimeError("窗口长度与冻结配置不一致")

        position_m = episode["position_m"][record.target_frame]
        position_norm = (position_m - self.position_center) / self.position_half_range
        return {
            "field": torch.from_numpy(np.ascontiguousarray(field)),
            "position_norm": torch.from_numpy(np.ascontiguousarray(position_norm)),
            "position_m": torch.from_numpy(np.ascontiguousarray(position_m)),
            "rotation_matrix": torch.from_numpy(
                np.ascontiguousarray(episode["rotation_matrix"][record.target_frame])
            ),
            "rotation_matrix_c2": torch.from_numpy(
                np.ascontiguousarray(episode["rotation_matrix_c2"][record.target_frame])
            ),
            "angles_deg": torch.from_numpy(
                np.ascontiguousarray(episode["angles_deg"][record.target_frame])
            ),
            "episode_id": record.episode_id,
            "group_id": record.group_id,
            "family": record.family,
            "evaluation_subset": record.evaluation_subset,
            "target_frame": record.target_frame,
        }


def build_dataloader(
    dataset: E06AlignedDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
        generator=generator,
    )


if __name__ == "__main__":
    raise SystemExit("请通过e06_audit.py审计数据接口，不要直接执行本模块。")
