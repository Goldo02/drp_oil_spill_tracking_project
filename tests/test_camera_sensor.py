import numpy as np

from drone import Drone
from environment import SimulationMap
from sensors import CameraSensor
from simulation_engine import SimulationEngine


def test_camera_sensor_returns_noisy_centered_crop(monkeypatch):
    field = np.arange(36, dtype=float).reshape(6, 6)
    sim_map = SimulationMap(grid_size=(6, 6), xlim=(0.0, 6.0), ylim=(0.0, 6.0))
    drone = Drone(1, real_pos=(2.0, 3.0), oil_spill_map=field,
                  sim_map=sim_map, camera_n=1)
    monkeypatch.setattr(np.random, "normal", lambda loc, scale, size: np.ones(size))

    result = drone.camera_sensor.sense()

    np.testing.assert_array_equal(result, field[1:4, 2:5] + 1.0)
    assert drone.camera_sensor.last_bounds == (1, 4, 2, 5)
    assert drone.camera_sensor.last_center == (2, 3)


def test_camera_sensor_clips_crop_at_map_edges(monkeypatch):
    field = np.arange(9, dtype=float).reshape(3, 3)
    sim_map = SimulationMap(grid_size=(3, 3), xlim=(0.0, 3.0), ylim=(0.0, 3.0))
    drone = Drone(1, real_pos=(0.0, 0.0), oil_spill_map=field,
                  sim_map=sim_map, camera_n=1)
    monkeypatch.setattr(np.random, "normal", lambda loc, scale, size: np.zeros(size))

    np.testing.assert_array_equal(drone.camera_sensor.sense(), field[:2, :2])
    assert drone.camera_sensor.last_bounds == (0, 2, 0, 2)
    assert drone.camera_sensor.last_center == (0, 0)


def test_real_position_selects_crop_and_gps_estimate_places_it(monkeypatch):
    field = np.zeros((500, 500), dtype=float)
    field[249:252, 249:252] = np.arange(1, 10).reshape(3, 3)
    sim_map = SimulationMap(grid_size=(500, 500))
    drone = Drone(1, real_pos=(0.0, 0.0), oil_spill_map=field,
                  sim_map=sim_map, camera_n=1)
    monkeypatch.setattr(np.random, "normal", lambda loc, scale, size: np.zeros(size))
    drone.update_estimated_pos = lambda: setattr(drone, "estimated_pos", (0.14, -0.07))

    result = drone.update_grid_map()

    assert result is drone.grid_map
    assert drone.camera_sensor.last_center == (250, 250)
    assert drone.camera_sensor.last_bounds == (249, 252, 249, 252)

    # The real position selects source cells; the GPS estimate anchors their
    # offsets in the local map. Multiple source cells can average into a cell.
    expected_sums = np.zeros_like(drone.grid_map)
    expected_counts = np.zeros_like(drone.grid_map, dtype=np.int32)
    for i_global in range(249, 252):
        for j_global in range(249, 252):
            x = 0.14 + (i_global - 250) * sim_map.dx
            y = -0.07 + (j_global - 250) * sim_map.dy
            i_local, j_local = SimulationEngine.continuous_to_discrete(
                drone.sim_map, x, y
            )
            expected_sums[i_local, j_local] += field[i_global, j_global]
            expected_counts[i_local, j_local] += 1
    expected = np.zeros_like(drone.grid_map)
    occupied = expected_counts > 0
    expected[occupied] = expected_sums[occupied] / expected_counts[occupied]
    np.testing.assert_array_equal(result, expected)


def test_out_of_bounds_gps_does_not_wrap_or_clip_camera_data(monkeypatch):
    field = np.ones((500, 500), dtype=float)
    sim_map = SimulationMap(grid_size=(500, 500))
    drone = Drone(1, real_pos=(0.0, 0.0), oil_spill_map=field,
                  sim_map=sim_map, camera_n=0)
    monkeypatch.setattr(np.random, "normal", lambda loc, scale, size: np.zeros(size))
    drone.update_estimated_pos = lambda: setattr(drone, "estimated_pos", (8.0, 8.0))

    result = drone.update_grid_map()

    assert drone.camera_sensor.last_center == (250, 250)
    assert drone.camera_sensor.last_bounds == (250, 251, 250, 251)
    assert np.count_nonzero(result) == 0


def test_drone_update_grid_image_replaces_previous_image():
    field = np.arange(36, dtype=float).reshape(6, 6)
    sim_map = SimulationMap(grid_size=(6, 6), xlim=(0.0, 6.0), ylim=(0.0, 6.0))
    drone = Drone(1, real_pos=(2.0, 3.0), oil_spill_map=field,
                  sim_map=sim_map, camera_n=1)
    expected = np.full((3, 3), 0.25)
    drone.camera_sensor.sense = lambda: expected

    result = drone.update_grid_image()

    assert result is drone.grid_image
    np.testing.assert_array_equal(result, expected)


def test_camera_sensor_validates_required_arguments():
    try:
        CameraSensor(None, np.zeros((2, 2)), n=1)
    except ValueError as exc:
        assert "drone" in str(exc)
    else:
        raise AssertionError("None drone should be rejected")
