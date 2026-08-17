# -*- coding: utf-8 -*-
"""
plot_gamma.py

把实时推理 CSV 画成一张简单的 Gamma 角曲线：
横轴 = Frame
纵轴 = Gamma(deg)

运行：
    python plot_gamma.py "你的CSV路径"

例如：
    python plot_gamma.py "results\online_logs\live_track_audit_20260816_155242.csv"
"""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt


def main():
    if len(sys.argv) < 2:
        print("用法：python plot_gamma.py \"CSV文件路径\"")
        return

    csv_path = sys.argv[1]

    if not os.path.isfile(csv_path):
        print("找不到 CSV：", csv_path)
        return

    df = pd.read_csv(csv_path)

    # 兼容新旧两种CSV列名
    if "Gamma_deg" in df.columns:
        gamma_col = "Gamma_deg"
    elif "Gamma(deg)" in df.columns:
        gamma_col = "Gamma(deg)"
    else:
        raise ValueError(
            "CSV中没有找到 Gamma_deg 或 Gamma(deg) 列"
        )

    if "Frame" not in df.columns:
        raise ValueError("CSV中没有找到 Frame 列")

    frame = df["Frame"]
    gamma = df[gamma_col]

    plt.figure(figsize=(14, 5.5))
    plt.plot(frame, gamma, linewidth=1.5, label="Gamma (Yaw)")

    plt.title(
        f"Gamma Angle Over Time ({os.path.basename(csv_path)})"
    )
    plt.xlabel("Frame")
    plt.ylabel("Degrees")

    plt.ylim(-190, 190)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    save_path = os.path.splitext(csv_path)[0] + "_gamma.png"
    plt.savefig(save_path, dpi=180)
    print("图片已保存：", save_path)

    plt.show()


if __name__ == "__main__":
    main()
