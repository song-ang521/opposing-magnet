"""E01/E02 physical symmetry audit for the opposing-magnet pair model.

The script deliberately uses only the analytical forward model.  It does not
load a neural-network checkpoint or a generated dataset, so the result tests
the physical/model symmetry rather than learned trajectory priors.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from magnet_model import MagnetModel, OpposingMagnetPair


# Exact 5 x 5 sensor coordinates used by lstm_data_generation.py (metres).
SENSOR_POSITIONS = np.array(
    [
        [0.1005, 0.0996, 0.0017],
        [0.0507, 0.1000, 0.0011],
        [0.0014, 0.0995, 0.0008],
        [-0.0489, 0.0997, 0.0006],
        [-0.0990, 0.0991, 0.0008],
        [0.1005, 0.0504, 0.0012],
        [0.0509, 0.0498, 0.0011],
        [0.0012, 0.0497, 0.0008],
        [-0.0489, 0.0494, 0.0007],
        [-0.0990, 0.0490, 0.0010],
        [0.1007, 0.0005, 0.0011],
        [0.0509, -0.0000, 0.0010],
        [0.0012, -0.0001, 0.0009],
        [-0.0488, -0.0006, 0.0008],
        [-0.0990, -0.0009, 0.0011],
        [0.1009, -0.0497, 0.0010],
        [0.0510, -0.0500, 0.0011],
        [0.0012, -0.0500, 0.0010],
        [-0.0488, -0.0505, 0.0009],
        [-0.0987, -0.0508, 0.0014],
        [0.1010, -0.0999, 0.0012],
        [0.0511, -0.0999, 0.0014],
        [0.0012, -0.1001, 0.0011],
        [-0.0488, -0.1004, 0.0013],
        [-0.0985, -0.1006, 0.0019],
    ],
    dtype=np.float64,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/E01_E02_symmetry_audit/config.yaml"),
        help="JSON-compatible YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/E01_E02_symmetry_audit"),
    )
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


def wrap_360(angle_deg: float) -> float:
    return float(angle_deg % 360.0)


def circular_abs_difference_deg(a_deg: float, b_deg: float) -> float:
    return float(abs((a_deg - b_deg + 180.0) % 360.0 - 180.0))


def frame_from_pose(pose: np.ndarray) -> np.ndarray:
    """Return the local frame [Xt, Yt, Zt] used by magnet_model.py."""
    alpha, beta, gamma = np.deg2rad(pose[3:6])
    yt = np.array(
        [np.sin(beta) * np.cos(alpha), np.sin(beta) * np.sin(alpha), np.cos(beta)]
    )
    yt /= np.linalg.norm(yt)
    xt0 = np.array(
        [np.cos(alpha) * np.cos(beta), np.sin(alpha) * np.cos(beta), -np.sin(beta)]
    )
    xt0 /= np.linalg.norm(xt0)
    xt = (
        xt0 * np.cos(gamma)
        + np.cross(yt, xt0) * np.sin(gamma)
        + yt * np.dot(yt, xt0) * (1.0 - np.cos(gamma))
    )
    xt /= np.linalg.norm(xt)
    zt = np.cross(xt, yt)
    zt /= np.linalg.norm(zt)
    return np.column_stack((xt, yt, zt))


def c2_equivalent_pose(pose: np.ndarray) -> np.ndarray:
    """Map to the same-field C2 branch for the current angle convention."""
    transformed = np.asarray(pose, dtype=np.float64).copy()
    transformed[3] = wrap_360(pose[3] + 180.0)
    transformed[4] = 180.0 - pose[4]
    transformed[5] = wrap_360(180.0 - pose[5])
    return transformed


def sample_poses(rng: np.random.Generator, count: int, workspace: dict) -> np.ndarray:
    poses = np.empty((count, 6), dtype=np.float64)
    keys = ("x_m", "y_m", "z_m", "alpha_deg", "beta_deg", "gamma_deg")
    for column, key in enumerate(keys):
        low, high = workspace[key]
        poses[:, column] = rng.uniform(float(low), float(high), size=count)
    return poses


def relative_distances(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    denominator = max(float(np.linalg.norm(reference)), np.finfo(np.float64).tiny)
    same = float(np.linalg.norm(reference - candidate) / denominator)
    opposite = float(np.linalg.norm(reference + candidate) / denominator)
    return same, opposite


def summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def build_pair(config: dict) -> OpposingMagnetPair:
    magnet = config["magnet"]
    first = MagnetModel(
        radius=float(magnet["radius_m"]),
        height=float(magnet["height_m"]),
        M=float(magnet["magnetization_a_per_m"]),
        mu_r=float(magnet["relative_permeability"]),
    )
    second = MagnetModel(
        radius=float(magnet["radius_m"]),
        height=float(magnet["height_m"]),
        M=float(magnet["magnetization_a_per_m"]),
        mu_r=float(magnet["relative_permeability"]),
    )
    return OpposingMagnetPair(first, second)


def run_gamma_scan(
    pair: OpposingMagnetPair,
    poses: np.ndarray,
    step_deg: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    deltas = np.arange(0.0, 360.0 + step_deg * 0.5, step_deg, dtype=np.float64)
    same = np.empty((len(poses), len(deltas)), dtype=np.float64)
    opposite = np.empty_like(same)

    for pose_index, pose in enumerate(poses):
        reference = pair.compute_total_field(pose, SENSOR_POSITIONS)
        for delta_index, delta in enumerate(deltas):
            shifted = pose.copy()
            shifted[5] = wrap_360(pose[5] + delta)
            candidate = pair.compute_total_field(shifted, SENSOR_POSITIONS)
            same[pose_index, delta_index], opposite[pose_index, delta_index] = (
                relative_distances(reference, candidate)
            )

    curves = {
        "same_median": np.median(same, axis=0),
        "same_p95": np.percentile(same, 95, axis=0),
        "same_max": np.max(same, axis=0),
        "opposite_median": np.median(opposite, axis=0),
        "opposite_p95": np.percentile(opposite, 95, axis=0),
        "opposite_max": np.max(opposite, axis=0),
    }
    return deltas, curves


def save_gamma_scan_csv(output_path: Path, deltas: np.ndarray, curves: dict) -> None:
    fieldnames = ["delta_gamma_deg", *curves.keys()]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, delta in enumerate(deltas):
            row = {"delta_gamma_deg": float(delta)}
            row.update({name: float(values[index]) for name, values in curves.items()})
            writer.writerow(row)


def save_gamma_scan_plot(output_path: Path, deltas: np.ndarray, curves: dict) -> None:
    floor = 1e-16
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    plots = (
        (axes[0], "same", r"$d_+=\|B(q)-B(q_\Delta)\|/\|B(q)\|$"),
        (axes[1], "opposite", r"$d_-=\|B(q)+B(q_\Delta)\|/\|B(q)\|$"),
    )
    for axis, prefix, ylabel in plots:
        median = np.maximum(curves[f"{prefix}_median"], floor)
        p95 = np.maximum(curves[f"{prefix}_p95"], floor)
        maximum = np.maximum(curves[f"{prefix}_max"], floor)
        axis.semilogy(deltas, median, label="median", linewidth=2)
        axis.semilogy(deltas, p95, label="95th percentile", linestyle="--")
        axis.semilogy(deltas, maximum, label="maximum", alpha=0.75)
        axis.axvline(90.0, color="tab:orange", linestyle=":", label="90 deg")
        axis.axvline(180.0, color="tab:red", linestyle=":", label="180 deg")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(ncol=3, fontsize=8)
    axes[0].set_title("E01 Gamma-only symmetry scan (identical opposing magnets)")
    axes[1].set_xlabel(r"$\Delta\gamma$ (degrees)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run_c2_audit(
    pair: OpposingMagnetPair,
    poses: np.ndarray,
    output_path: Path,
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    c2_same = np.empty(len(poses), dtype=np.float64)
    gamma180_same = np.empty(len(poses), dtype=np.float64)
    gamma180_opposite = np.empty(len(poses), dtype=np.float64)
    frame_map_error = np.empty(len(poses), dtype=np.float64)
    c2_gamma_delta = np.empty(len(poses), dtype=np.float64)
    field_norm = np.empty(len(poses), dtype=np.float64)

    fieldnames = [
        "x_m",
        "y_m",
        "z_m",
        "alpha_deg",
        "beta_deg",
        "gamma_deg",
        "c2_alpha_deg",
        "c2_beta_deg",
        "c2_gamma_deg",
        "c2_gamma_circular_delta_deg",
        "field_norm_tesla",
        "gamma180_same_residual",
        "gamma180_opposite_residual",
        "c2_same_residual",
        "c2_frame_map_frobenius_error",
    ]

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, pose in enumerate(poses):
            reference = pair.compute_total_field(pose, SENSOR_POSITIONS)
            field_norm[index] = np.linalg.norm(reference)

            gamma180_pose = pose.copy()
            gamma180_pose[5] = wrap_360(pose[5] + 180.0)
            gamma180_field = pair.compute_total_field(gamma180_pose, SENSOR_POSITIONS)
            gamma180_same[index], gamma180_opposite[index] = relative_distances(
                reference, gamma180_field
            )

            c2_pose = c2_equivalent_pose(pose)
            c2_field = pair.compute_total_field(c2_pose, SENSOR_POSITIONS)
            c2_same[index], _ = relative_distances(reference, c2_field)

            frame = frame_from_pose(pose)
            expected_frame = frame @ np.diag([-1.0, -1.0, 1.0])
            frame_map_error[index] = np.linalg.norm(
                frame_from_pose(c2_pose) - expected_frame, ord="fro"
            )
            c2_gamma_delta[index] = circular_abs_difference_deg(c2_pose[5], pose[5])

            writer.writerow(
                {
                    "x_m": pose[0],
                    "y_m": pose[1],
                    "z_m": pose[2],
                    "alpha_deg": pose[3],
                    "beta_deg": pose[4],
                    "gamma_deg": pose[5],
                    "c2_alpha_deg": c2_pose[3],
                    "c2_beta_deg": c2_pose[4],
                    "c2_gamma_deg": c2_pose[5],
                    "c2_gamma_circular_delta_deg": c2_gamma_delta[index],
                    "field_norm_tesla": field_norm[index],
                    "gamma180_same_residual": gamma180_same[index],
                    "gamma180_opposite_residual": gamma180_opposite[index],
                    "c2_same_residual": c2_same[index],
                    "c2_frame_map_frobenius_error": frame_map_error[index],
                }
            )

    metrics = {
        "field_norm_tesla": summary(field_norm),
        "gamma_plus_180_same_residual": summary(gamma180_same),
        "gamma_plus_180_opposite_residual": summary(gamma180_opposite),
        "c2_same_residual": summary(c2_same),
        "c2_frame_map_frobenius_error": summary(frame_map_error),
        "c2_gamma_circular_delta_deg": {
            **summary(c2_gamma_delta),
            "min": float(np.min(c2_gamma_delta)),
        },
    }
    arrays = {
        "gamma180_opposite": gamma180_opposite,
        "c2_same": c2_same,
        "frame_map_error": frame_map_error,
        "c2_gamma_delta": c2_gamma_delta,
    }
    return metrics, arrays


def save_c2_plot(output_path: Path, arrays: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    floor = 1e-18
    for name, label in (
        ("gamma180_opposite", "Gamma+180 opposite-field residual"),
        ("c2_same", "Full C2 same-field residual"),
        ("frame_map_error", "C2 frame-map error"),
    ):
        values = np.sort(np.maximum(arrays[name], floor))
        cumulative = np.arange(1, len(values) + 1) / len(values)
        axes[0].semilogx(values, cumulative, label=label)
    axes[0].axvline(1e-10, color="black", linestyle=":", label="pre-registered limit")
    axes[0].set_xlabel("Relative/numerical residual")
    axes[0].set_ylabel("Empirical cumulative probability")
    axes[0].set_title("E02 numerical residuals")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].hist(
        arrays["c2_gamma_delta"],
        bins=np.linspace(0.0, 180.0, 37),
        color="tab:purple",
        alpha=0.8,
        edgecolor="white",
    )
    axes[1].axvline(90.0, color="tab:orange", linestyle=":", label="90 deg")
    axes[1].axvline(180.0, color="tab:red", linestyle=":", label="180 deg")
    axes[1].set_xlim(0.0, 180.0)
    axes[1].set_xlabel("Circular |Gamma(C2(q)) - Gamma(q)| (degrees)")
    axes[1].set_ylabel("Pose count")
    axes[1].set_title("Gamma difference is not a fixed branch offset")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def value_at_delta(deltas: np.ndarray, values: np.ndarray, target: float) -> float:
    index = int(np.argmin(np.abs(deltas - target)))
    if not np.isclose(deltas[index], target, atol=1e-9):
        raise ValueError(f"Gamma scan grid does not contain {target} degrees")
    return float(values[index])


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(config["seed"]))
    pair = build_pair(config)
    gamma_poses = sample_poses(rng, int(config["gamma_scan_pose_count"]), config["workspace"])
    c2_poses = sample_poses(rng, int(config["monte_carlo_samples"]), config["workspace"])

    deltas, curves = run_gamma_scan(pair, gamma_poses, float(config["gamma_step_deg"]))
    save_gamma_scan_csv(args.output_dir / "gamma_scan.csv", deltas, curves)
    save_gamma_scan_plot(args.output_dir / "gamma_scan.png", deltas, curves)
    c2_metrics, c2_arrays = run_c2_audit(
        pair, c2_poses, args.output_dir / "c2_samples.csv"
    )
    save_c2_plot(args.output_dir / "c2_residuals.png", c2_arrays)

    thresholds = config["thresholds"]
    checks = {
        "gamma_plus_180_is_opposite_field": (
            c2_metrics["gamma_plus_180_opposite_residual"]["max"]
            <= float(thresholds["gamma180_opposite_max"])
        ),
        "full_c2_is_same_field": (
            c2_metrics["c2_same_residual"]["max"] <= float(thresholds["c2_same_max"])
        ),
        "c2_parameter_map_matches_frame_definition": (
            c2_metrics["c2_frame_map_frobenius_error"]["max"]
            <= float(thresholds["frame_map_max"])
        ),
    }

    metrics = {
        "experiment_ids": ["E01", "E02"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "provenance": {
            "config_path": str(args.config),
            "config_sha256": sha256_file(args.config),
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "forward_model_path": str(Path("magnet_model.py").resolve()),
            "forward_model_sha256": sha256_file(Path("magnet_model.py")),
            "sensor_layout_source": "lstm_data_generation.py",
        },
        "sample_counts": {
            "gamma_scan_poses": len(gamma_poses),
            "gamma_scan_deltas": len(deltas),
            "c2_monte_carlo_poses": len(c2_poses),
        },
        "e01_gamma_scan": {
            "delta_90_deg": {
                name: value_at_delta(deltas, values, 90.0) for name, values in curves.items()
            },
            "delta_180_deg": {
                name: value_at_delta(deltas, values, 180.0) for name, values in curves.items()
            },
        },
        "e02_c2_audit": c2_metrics,
        "checks": checks,
        "overall_status": "PASS" if all(checks.values()) else "FAIL",
    }

    metrics_path = args.output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0 if metrics["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
