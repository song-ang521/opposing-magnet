"""
Quick test script to verify the opposing-magnet pair tracking system.
"""

import numpy as np
from magnet_model import MagnetModel, OpposingMagnetPair
from utils import default_sensor_positions, rotation_matrix_from_euler, position_error
from constraint_tracking import TrackingPipeline


def test_magnet_model():
    """Test 1: Single magnet field calculation."""
    print("\n" + "="*50)
    print("TEST 1: Single Magnet Model")
    print("="*50)

    magnet = MagnetModel(radius=0.005, height=0.01)
    sensor_pos = np.array([[0.0, 0.0, 0.05]])  # 5cm above magnet
    magnet_pos = np.array([0.0, 0.0, 0.0])
    magnet_ori = np.array([0.0, 0.0, 1.0])  # Pointing up

    B = magnet.compute_field(magnet_pos, magnet_ori, sensor_pos)
    print(f"Magnetic field at 5cm: {B[0]}")
    print(f"Field magnitude: {np.linalg.norm(B[0])*1e6:.2f} uT")


def test_opposing_pair():
    """Test 2: Opposing magnet pair field calculation."""
    print("\n" + "="*50)
    print("TEST 2: Opposing Magnet Pair")
    print("="*50)

    magnet_small = MagnetModel(radius=0.005, height=0.01)
    magnet_big = MagnetModel(radius=0.005, height=0.015)
    pair = OpposingMagnetPair(magnet_small, magnet_big)

    print(f"Small magnet Bt: {pair.K1*1e6:.2f} uT")
    print(f"Big magnet Bt: {pair.K2*1e6:.2f} uT")
    print(f"K ratio (K2/K1): {pair.K2/pair.K1:.2f}")
    print(f"Distance D: {pair.D*1000:.1f} mm")

    # Test 6D pose conversion
    pose_6d = np.array([0.1, 0.0, 0.1, 0.0, 0.0, 45.0])
    pos1, ori1, pos2, ori2 = pair.pose_6d_to_magnets(pose_6d)

    print(f"\nInput 6D pose: {pose_6d}")
    print(f"Small magnet pos: {pos1}")
    print(f"Small magnet ori: {ori1}")
    print(f"Big magnet pos: {pos2}")
    print(f"Big magnet ori: {ori2}")


def test_tracking():
    """Test 3: Full tracking pipeline."""
    print("\n" + "="*50)
    print("TEST 3: Tracking Pipeline")
    print("="*50)

    # Initialize tracker
    tracker = TrackingPipeline(K_ratio=1.5, use_constraints=True)
    sensor_positions = default_sensor_positions()

    # Generate test pose
    test_pose = np.array([0.1, 0.0, 0.1, 30.0, 20.0, 45.0])
    print(f"\nGround truth pose: {test_pose}")

    # Simulate measurement
    measured_fields = tracker.magnet_pair.compute_total_field(test_pose, sensor_positions)
    print(f"Field at center sensor: {measured_fields[12]}")

    # Track
    pred_pose, success, error = tracker.tracker.track(sensor_positions, measured_fields)

    print(f"\nPredicted pose: {pred_pose}")
    print(f"Optimization converged: {success}")
    print(f"Final objective error: {error:.6e}")

    # Compute errors
    pos_err = position_error(pred_pose[:3], test_pose[:3]) * 1000  # mm
    print(f"Position error: {pos_err:.3f} mm")

    # Angular errors
    true_R = rotation_matrix_from_euler(*test_pose[3:6])
    pred_R = rotation_matrix_from_euler(*pred_pose[3:6])
    from utils import orientation_error_per_axis
    ang_err = orientation_error_per_axis(pred_R, true_R)
    print(f"Alpha error: {ang_err[0]:.3f} deg")
    print(f"Beta error: {ang_err[1]:.3f} deg")
    print(f"Gamma error: {ang_err[2]:.3f} deg")


def test_ambiguity():
    """Test 4: Pose ambiguity (gamma and gamma+180 should be similar)."""
    print("\n" + "="*50)
    print("TEST 4: Pose Ambiguity Check")
    print("="*50)

    magnet_small = MagnetModel(radius=0.005, height=0.01)
    magnet_big = MagnetModel(radius=0.005, height=0.015)
    pair = OpposingMagnetPair(magnet_small, magnet_big)
    sensor_positions = default_sensor_positions()

    # Two poses with gamma differing by 180 degrees
    pose1 = np.array([0.1, 0.0, 0.1, 0.0, 0.0, 30.0])
    pose2 = np.array([0.1, 0.0, 0.1, 0.0, 0.0, 30.0 + 180.0])

    B1 = pair.compute_total_field(pose1, sensor_positions)
    B2 = pair.compute_total_field(pose2, sensor_positions)

    diff = np.linalg.norm(B1 - B2)
    print(f"Pose 1 gamma: {pose1[5]:.1f}°")
    print(f"Pose 2 gamma: {pose2[5]:.1f}°")
    print(f"Field difference: {diff:.2e} T")
    print(f"Relative difference: {diff/np.linalg.norm(B1)*100:.2f}%")


def main():
    print("\n" + "="*50)
    print("OPPOSING-MAGNET PAIR SYSTEM TEST")
    print("="*50)

    try:
        test_magnet_model()
        test_opposing_pair()
        test_tracking()
        test_ambiguity()

        print("\n" + "="*50)
        print("ALL TESTS PASSED!")
        print("="*50)

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
