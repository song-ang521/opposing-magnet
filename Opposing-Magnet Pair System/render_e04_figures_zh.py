"""从 E04 已保存结果重新生成中文图表，不重新运行搜索。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from e04_global_ambiguity import save_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("d_plus", "query_z_m", "query_beta_deg"):
            row[key] = float(row[key])
    return rows


def main() -> int:
    args = parse_args()
    rows = read_rows(args.result_dir / "nearest_candidates.csv")
    single_rows = [row for row in rows if row["condition"] == "single"]
    pair_rows = [row for row in rows if row["condition"] == "pair"]
    with (args.result_dir / "metrics.json").open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    save_figures(
        args.result_dir / "figures",
        single_rows,
        pair_rows,
        metrics["controls"],
        float(metrics["distance_definition"]["strict_same_field_threshold"]),
    )
    print(f"中文图表已生成：{args.result_dir / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
