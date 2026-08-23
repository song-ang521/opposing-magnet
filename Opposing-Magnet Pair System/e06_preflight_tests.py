"""No-training unit tests for E06 metrics, symmetry, data alignment, and gates."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

from e06_audit import verify_preregistration_lock
from e06_dataset import CELL_SPECS, E06AlignedDataset, load_config, sensor_to_cnn
from e06_evaluate import (
    aggregate_episodes,
    aggregate_strata,
    build_contrasts,
    circular_error_deg,
    matrix_to_angles_deg,
    require_locked_test_gate,
)
from e06_model import (
    E06C2Loss,
    E06PoseNet,
    c2_geodesic_rad,
    rotation_6d_to_matrix,
    so3_geodesic_rad,
)
from e06_train import verify_formal_authorization
from symmetry_audit import frame_from_pose


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "experiments/E06_magnet_time_2x2/config.yaml"
EXPERIMENT_ROOT = ROOT / "experiments/E06_magnet_time_2x2"
REPORT_PATH = EXPERIMENT_ROOT / "metric_unit_tests.json"
C2_RIGHT = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
TESTED_SOURCES = (
    "e06_dataset.py",
    "e06_model.py",
    "e06_train.py",
    "e06_evaluate.py",
    "e06_audit.py",
    "e06_preflight_tests.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class E06PreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(CONFIG_PATH)

    def test_preregistration_lock_is_unchanged(self) -> None:
        result = verify_preregistration_lock(
            EXPERIMENT_ROOT / "preregistration.lock.json"
        )
        self.assertTrue(result["passed"], result["mismatches"])

    def test_rotation_6d_is_proper_even_for_degenerate_inputs(self) -> None:
        values = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
                [1e-12, 0.0, 0.0, 0.0, 1e-12, 0.0],
            ],
            dtype=torch.float32,
        )
        rotation = rotation_6d_to_matrix(values)
        identity = torch.eye(3).expand_as(rotation)
        self.assertTrue(torch.isfinite(rotation).all())
        self.assertLess(
            float(torch.linalg.matrix_norm(rotation.transpose(-1, -2) @ rotation - identity).max()),
            1e-5,
        )
        self.assertLess(float(torch.abs(torch.linalg.det(rotation) - 1.0).max()), 1e-5)

    def test_c2_loss_accepts_both_equivalent_rotations(self) -> None:
        true_rotation = torch.eye(3).reshape(1, 3, 3)
        c2_rotation = torch.from_numpy(C2_RIGHT).reshape(1, 3, 3)
        position = torch.zeros((1, 3))
        criterion = E06C2Loss(position_beta=0.05)
        for prediction_rotation in (true_rotation, c2_rotation):
            losses = criterion(
                {
                    "position_norm": position.clone(),
                    "rotation_matrix": prediction_rotation.clone(),
                },
                position,
                true_rotation,
                c2_rotation,
            )
            self.assertAlmostEqual(float(losses["position"]), 0.0, places=7)
            self.assertAlmostEqual(float(losses["orientation_c2"]), 0.0, places=7)
            self.assertAlmostEqual(float(losses["total"]), 0.0, places=7)

    def test_raw_so3_and_c2_metrics_are_not_confused(self) -> None:
        true_rotation = torch.eye(3).reshape(1, 3, 3)
        c2_rotation = torch.from_numpy(C2_RIGHT).reshape(1, 3, 3)
        raw_error = so3_geodesic_rad(c2_rotation, true_rotation)
        c2_error, branch, margin = c2_geodesic_rad(
            c2_rotation, true_rotation, c2_rotation
        )
        self.assertAlmostEqual(float(raw_error), np.pi, places=5)
        self.assertAlmostEqual(float(c2_error), 0.0, places=6)
        self.assertEqual(int(branch), 1)
        self.assertGreater(float(margin), 3.0)

    def test_matrix_to_angles_matches_e05_frame_convention(self) -> None:
        poses = np.asarray(
            [
                [0, 0, 0.10, 10, 20, 30],
                [0, 0, 0.10, 145, 70, 220],
                [0, 0, 0.10, 300, 150, 359],
            ],
            dtype=np.float64,
        )
        rotations = np.stack([frame_from_pose(pose) for pose in poses])
        recovered = matrix_to_angles_deg(rotations)
        error = circular_error_deg(recovered, poses[:, 3:6])
        self.assertLess(float(np.max(error)), 1e-8)

    def test_four_cells_share_targets_but_not_temporal_length(self) -> None:
        datasets = {
            cell: E06AlignedDataset(CONFIG_PATH, "train", cell, max_episodes=1)
            for cell in CELL_SPECS
        }
        digests = {dataset.identity_digest() for dataset in datasets.values()}
        self.assertEqual(len(digests), 1)
        lengths = {
            cell: int(datasets[cell][0]["field"].shape[0]) for cell in CELL_SPECS
        }
        self.assertEqual(lengths, {"A": 1, "B": 5, "C": 1, "D": 5})
        for cell, dataset in datasets.items():
            first = dataset[0]
            self.assertEqual(int(first["target_frame"]), 4)
            self.assertTrue(torch.equal(first["position_m"], datasets["A"][0]["position_m"]))
            self.assertTrue(
                torch.equal(first["rotation_matrix"], datasets["A"][0]["rotation_matrix"])
            )

    def test_input_scaling_matches_frozen_e05_view(self) -> None:
        single = E06AlignedDataset(CONFIG_PATH, "train", "A", max_episodes=1)
        pair = E06AlignedDataset(CONFIG_PATH, "train", "C", max_episodes=1)
        row = single.rows[0]
        npz_path = single.manifest_path.parent / row["npz_relpath"]
        with np.load(npz_path, allow_pickle=False) as archive:
            expected_single = sensor_to_cnn(archive["B_single_T"][4:5]).astype(
                np.float32
            )
            expected_pair = sensor_to_cnn(archive["B_pair_T"][4:5]).astype(np.float32)
        expected_single *= float(
            self.config["input_view"]["single_global_amplitude_factor"]
        ) * float(self.config["input_view"]["unit_conversion_after_factor"])
        expected_pair *= float(self.config["input_view"]["unit_conversion_after_factor"])
        np.testing.assert_allclose(single[0]["field"].numpy(), expected_single, rtol=1e-6)
        np.testing.assert_allclose(pair[0]["field"].numpy(), expected_pair, rtol=1e-6)

    def test_model_accepts_only_magnetic_field_argument(self) -> None:
        parameters = list(inspect.signature(E06PoseNet.forward).parameters)
        self.assertEqual(parameters, ["self", "field"])
        for forbidden in self.config["input_view"]["forbidden_features"]:
            self.assertNotIn(forbidden, parameters)

    def test_branch_switches_never_cross_episode_boundary(self) -> None:
        arrays = {
            "episode_id": np.asarray(["ep1", "ep1", "ep2", "ep2"]),
            "family": np.asarray(["f", "f", "f", "f"]),
            "evaluation_subset": np.asarray(["in", "in", "in", "in"]),
            "target_frame": np.asarray([4, 5, 4, 5]),
            "branch_id": np.asarray([0, 1, 1, 1]),
            "position_error_mm": np.asarray([1.0, 1.0, 1.0, 1.0]),
            "raw_so3_error_deg": np.asarray([2.0, 2.0, 2.0, 2.0]),
            "c2_error_deg": np.asarray([0.5, 0.5, 0.5, 0.5]),
            "euler_circular_error_deg": np.ones((4, 3)),
            "branch_margin_deg": np.asarray([90.0, 90.0, 90.0, 90.0]),
        }
        rows = {row["episode_id"]: row for row in aggregate_episodes(arrays)}
        self.assertEqual(rows["ep1"]["branch_switch_count"], 1)
        self.assertEqual(rows["ep2"]["branch_switch_count"], 0)

    def test_strata_preserve_every_frame(self) -> None:
        arrays = {
            "episode_id": np.asarray(["e1", "e1", "e2", "e2", "e3", "e3"]),
            "family": np.asarray(["a", "a", "b", "b", "c", "c"]),
            "evaluation_subset": np.asarray(
                ["in_distribution", "in_distribution", "in_distribution", "in_distribution", "unseen", "unseen"]
            ),
            "position_true_m": np.asarray(
                [[0, 0, 0.05], [0, 0, 0.08], [0, 0, 0.09], [0, 0, 0.12], [0, 0, 0.14], [0, 0, 0.15]]
            ),
            "angles_true_deg": np.asarray(
                [[0, 10, 0], [0, 50, 0], [0, 70, 0], [0, 110, 0], [0, 140, 0], [0, 170, 0]]
            ),
            "position_error_mm": np.arange(1, 7, dtype=float),
            "raw_so3_error_deg": np.arange(2, 8, dtype=float),
            "c2_error_deg": np.arange(0.5, 6.5, dtype=float),
        }
        result = aggregate_strata(arrays)
        self.assertEqual(result["all"]["frame_count"], 6)
        self.assertEqual(
            sum(item["frame_count"] for item in result["z_equal_width_3"].values()),
            6,
        )
        self.assertEqual(
            sum(item["frame_count"] for item in result["beta_equal_width_3"].values()),
            6,
        )

    def test_contrast_direction_and_factor_verdicts(self) -> None:
        config = copy.deepcopy(self.config)
        config["evaluation"]["bootstrap"]["replicates"] = 500
        results: list[dict[str, Any]] = []
        errors = {
            "A": (10.0, 4.0),
            "B": (8.0, 3.6),
            "C": (5.0, 3.0),
            "D": (4.0, 2.7),
        }
        for cell, (orientation_error, position_error) in errors.items():
            for seed in config["training"]["formal_seeds"]:
                episode_metrics = []
                for episode_index in range(8):
                    scale = 1.0 + 0.01 * episode_index
                    episode_metrics.append(
                        {
                            "episode_id": f"ep{episode_index:02d}",
                            "c2": {"rmse": orientation_error * scale},
                            "position": {"rmse": position_error * scale},
                        }
                    )
                results.append(
                    {"cell": cell, "seed": int(seed), "episode_metrics": episode_metrics}
                )
        contrasts = build_contrasts(config, results)
        self.assertEqual(contrasts["factor_verdicts"]["structure"], "SUPPORTED")
        self.assertEqual(contrasts["factor_verdicts"]["time"], "SUPPORTED")
        for effect in contrasts["pre_registered_contrasts"].values():
            self.assertGreater(
                effect["orientation_c2_rmse_deg"]["relative_reduction"], 0.0
            )
            self.assertTrue(effect["orientation_c2_rmse_deg"]["supported"])

    def test_no_improvement_is_not_mislabeled_as_supported(self) -> None:
        config = copy.deepcopy(self.config)
        config["evaluation"]["bootstrap"]["replicates"] = 200
        results: list[dict[str, Any]] = []
        for cell in CELL_SPECS:
            for seed in config["training"]["formal_seeds"]:
                episode_metrics = [
                    {
                        "episode_id": f"ep{episode_index:02d}",
                        "c2": {"rmse": 10.0},
                        "position": {"rmse": 5.0},
                    }
                    for episode_index in range(6)
                ]
                results.append(
                    {"cell": cell, "seed": int(seed), "episode_metrics": episode_metrics}
                )
        contrasts = build_contrasts(config, results)
        self.assertEqual(
            contrasts["factor_verdicts"]["structure"],
            "NO_PRACTICALLY_RELEVANT_EFFECT_AT_5_PERCENT",
        )
        self.assertEqual(
            contrasts["factor_verdicts"]["time"],
            "NO_PRACTICALLY_RELEVANT_EFFECT_AT_5_PERCENT",
        )
        for effect in contrasts["pre_registered_contrasts"].values():
            self.assertFalse(effect["orientation_c2_rmse_deg"]["supported"])

    def test_unapproved_formal_and_test_gates_reject(self) -> None:
        self.assertFalse((EXPERIMENT_ROOT / "formal_authorization.json").exists())
        with self.assertRaises(RuntimeError):
            verify_formal_authorization(self.config, CONFIG_PATH)
        with self.assertRaises(RuntimeError):
            require_locked_test_gate(self.config, CONFIG_PATH)
        self.assertFalse((EXPERIMENT_ROOT / "run_001/checkpoint_lock.json").exists())


class RecordingResult(unittest.TextTestResult):
    pass


def main() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(E06PreflightTests)
    runner = unittest.TextTestRunner(verbosity=2, resultclass=RecordingResult)
    result = runner.run(suite)
    payload = {
        "experiment_id": "E06",
        "verdict": "METRIC_UNIT_TESTS_PASS" if result.wasSuccessful() else "METRIC_UNIT_TESTS_FAIL",
        "parameter_update_performed": False,
        "backward_called": False,
        "optimizer_created": False,
        "test_split_array_opened": False,
        "tests_run": result.testsRun,
        "failure_count": len(result.failures),
        "error_count": len(result.errors),
        "failures": [
            {"test": str(test), "traceback": traceback}
            for test, traceback in result.failures
        ],
        "errors": [
            {"test": str(test), "traceback": traceback}
            for test, traceback in result.errors
        ],
        "tested_source_sha256": {
            relative: sha256_file(ROOT / relative) for relative in TESTED_SOURCES
        },
    }
    REPORT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
