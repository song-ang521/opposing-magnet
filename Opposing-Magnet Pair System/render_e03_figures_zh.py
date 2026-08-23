"""从 E03 已保存样本重新生成中文图表，不重新运行实验。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from e03_local_observability import save_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="包含 samples.csv 的 E03 结果目录")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/E03_local_observability/config.yaml"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    with (args.run_dir / "samples.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    poses = np.asarray(
        [
            [
                row["x_m"],
                row["y_m"],
                row["z_m"],
                row["alpha_deg"],
                row["beta_deg"],
                row["gamma_deg"],
            ]
            for row in rows
        ],
        dtype=np.float64,
    )
    thresholds = [
        float(value) for value in config["effective_rank"]["sensitivity_thresholds"]
    ]
    with (args.run_dir / "metrics.json").open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    primary = metrics["step_sizes"][1]
    single = {
        "gamma_relative": np.asarray(
            [row["single_gamma_relative_per_rad"] for row in rows], dtype=np.float64
        )
    }
    pair = {
        "gamma_relative": np.asarray(
            [row["pair_gamma_relative_per_rad"] for row in rows], dtype=np.float64
        )
    }
    for threshold in thresholds:
        key = f"rank_at_{threshold:.0e}"
        if threshold == 1e-6:
            single[key] = np.asarray(
                [row["single_rank_at_1e-6"] for row in rows], dtype=np.int8
            )
            pair[key] = np.asarray(
                [row["pair_rank_at_1e-6"] for row in rows], dtype=np.int8
            )
        else:
            # 非主阈值从 metrics.json 的比例重建绘图所需的秩6指示数组。
            single_rank6 = primary["single"]["effective_rank"][f"{threshold:.0e}"][
                "rank6_fraction"
            ]
            pair_rank6 = primary["pair"]["effective_rank"][f"{threshold:.0e}"][
                "rank6_fraction"
            ]
            single[key] = np.full(len(rows), 5, dtype=np.int8)
            pair[key] = np.full(len(rows), 5, dtype=np.int8)
            single[key][: round(single_rank6 * len(rows))] = 6
            pair[key][: round(pair_rank6 * len(rows))] = 6

    save_figures(
        args.run_dir / "figures",
        poses,
        single,
        pair,
        float(config["preregistered_thresholds"]["absolute_numerical_floor"]),
        thresholds,
    )
    print(f"中文图表已生成：{args.run_dir / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
