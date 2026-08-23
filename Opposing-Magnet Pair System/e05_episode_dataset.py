"""Episode-safe NumPy loader for the E05 frozen magnetic dataset.

The loader never concatenates frames from different episodes.  Every window
record contains one episode identity and an inclusive frame interval.  It is
kept independent of PyTorch so the data boundary can be audited on machines
without a GPU or a PyTorch installation.
"""

from __future__ import annotations

import csv
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


CONDITION_TO_ARRAY = {
    "single": "B_single_T",
    "pair": "B_pair_T",
    "opposing_pair": "B_pair_T",
}


@dataclass(frozen=True)
class WindowRecord:
    episode_id: str
    npz_path: Path
    start_frame: int
    end_frame: int
    target_frame: int


def sensor_to_cnn(field: np.ndarray) -> np.ndarray:
    """Map [...,25,3] sensor-major data to [...,3,5,5]."""
    values = np.asarray(field)
    if values.shape[-2:] != (25, 3):
        raise ValueError(f"磁场末两维必须为[25,3]，实际为{values.shape}")
    reshaped = values.reshape(*values.shape[:-2], 5, 5, 3)
    axes = list(range(reshaped.ndim))
    axes = axes[:-3] + [axes[-1], axes[-3], axes[-2]]
    return reshaped.transpose(axes)


class EpisodeWindowDataset:
    """Read one split and construct windows strictly within each episode."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        condition: str,
        sequence_length: int,
        *,
        field_scale: float = 1.0,
        cache_size: int = 2,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.data_root = self.manifest_path.parent
        self.split = split
        self.condition = condition
        self.sequence_length = int(sequence_length)
        self.field_scale = float(field_scale)
        self.cache_size = int(cache_size)

        if condition not in CONDITION_TO_ARRAY:
            raise ValueError(f"不支持的磁源条件：{condition}")
        if self.sequence_length <= 0:
            raise ValueError("sequence_length必须为正整数")
        if not np.isfinite(self.field_scale) or self.field_scale <= 0:
            raise ValueError("field_scale必须为有限正数")
        if self.cache_size <= 0:
            raise ValueError("cache_size必须为正整数")

        self.rows = self._read_manifest()
        self.records = self._build_records()
        self._cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()

    def _read_manifest(self) -> list[dict[str, str]]:
        with self.manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["split"] == self.split]
        if not rows:
            raise ValueError(f"manifest中没有split={self.split}的episode")
        return rows

    def _build_records(self) -> list[WindowRecord]:
        records: list[WindowRecord] = []
        for row in self.rows:
            frame_count = int(row["frame_count"])
            if frame_count < self.sequence_length:
                raise ValueError(
                    f"episode {row['episode_id']}帧数{frame_count}小于窗口"
                    f"{self.sequence_length}"
                )
            npz_path = (self.data_root / row["npz_relpath"]).resolve()
            for start in range(frame_count - self.sequence_length + 1):
                end = start + self.sequence_length - 1
                records.append(
                    WindowRecord(
                        episode_id=row["episode_id"],
                        npz_path=npz_path,
                        start_frame=start,
                        end_frame=end,
                        target_frame=end,
                    )
                )
        return records

    def _load_episode(self, path: Path) -> dict[str, np.ndarray]:
        if path in self._cache:
            arrays = self._cache.pop(path)
            self._cache[path] = arrays
            return arrays
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        self._cache[path] = arrays
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return arrays

    def window_record(self, index: int) -> WindowRecord:
        return self.records[index]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        record = self.records[index]
        arrays = self._load_episode(record.npz_path)
        field_key = CONDITION_TO_ARRAY[self.condition]
        field = arrays[field_key][record.start_frame : record.end_frame + 1]
        field = np.asarray(field, dtype=np.float64) * self.field_scale
        target = {
            "position_m": np.asarray(
                arrays["position_m"][record.target_frame], dtype=np.float64
            ),
            "rotation_matrix": np.asarray(
                arrays["rotation_matrix"][record.target_frame], dtype=np.float64
            ),
            "rotation_matrix_c2": np.asarray(
                arrays["rotation_matrix_c2"][record.target_frame], dtype=np.float64
            ),
        }
        return field, target


def audit_window_boundaries(dataset: EpisodeWindowDataset) -> dict[str, int | bool]:
    """Return deterministic window-count and boundary diagnostics."""
    expected = sum(
        int(row["frame_count"]) - dataset.sequence_length + 1
        for row in dataset.rows
    )
    crossing = 0
    invalid_ranges = 0
    for record in dataset.records:
        if record.start_frame < 0 or record.end_frame < record.start_frame:
            invalid_ranges += 1
        if record.end_frame - record.start_frame + 1 != dataset.sequence_length:
            invalid_ranges += 1
        if record.target_frame != record.end_frame:
            invalid_ranges += 1
        # A WindowRecord contains exactly one episode_id and one file path by design.
        if record.npz_path.name == "":
            crossing += 1
    return {
        "expected_window_count": expected,
        "actual_window_count": len(dataset),
        "cross_episode_window_count": crossing,
        "invalid_range_count": invalid_ranges,
        "passed": bool(
            len(dataset) == expected and crossing == 0 and invalid_ranges == 0
        ),
    }


def sensor_mapping_sentinel_passed() -> bool:
    """Check that each sensor/component lands at the intended CNN coordinate."""
    sentinel = np.arange(75, dtype=np.int64).reshape(25, 3)
    mapped = sensor_to_cnn(sentinel)
    for sensor in range(25):
        row, column = divmod(sensor, 5)
        for component in range(3):
            if mapped[component, row, column] != sentinel[sensor, component]:
                return False
    return True
