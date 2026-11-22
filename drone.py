import operator
from enum import Enum

import numpy as np
from scipy.ndimage import binary_dilation

from environment import SimulationMap
from sensors import CameraSensor, GPSSensor
from simulation_engine import SimulationEngine
from controller import DroneController


class DronePhase(str, Enum):
    MAPPING = "Mapping"
    COVERAGE = "Coverage"
    PATROL = "Patrol"


class Drone:
    """Represent a drone in the oil-spill tracking simulation."""

    max_speed = 0.18
    Phase = DronePhase

    def __init__(
        self,
        drone_id,
        real_pos=(0.0, 0.0),
        pos_vec=(0.0, 0.0),
        oil_spill_map=None,
        sim_map=None,
        camera_n=60,
        phase=DronePhase.MAPPING,
    ):
        self.drone_id = operator.index(drone_id)
        self.real_pos = real_pos
        self.estimated_pos = (0.0, 0.0)
        initial_direction = np.asarray(pos_vec, dtype=float)
        initial_norm = float(np.linalg.norm(initial_direction))

        if initial_norm > 1e-12:
            initial_direction = initial_direction / initial_norm
            
        self.initial_direction = initial_direction.copy()
        self.pos_vec = initial_direction.copy()
        self.phase = DronePhase(phase)
        self.grid_map = np.zeros((200, 200), dtype=float)
        self._map_sum = np.zeros_like(self.grid_map, dtype=float)
        self._map_count = np.zeros_like(self.grid_map, dtype=float)
        domain = (-7.0, 7.0)
        self.sim_map = SimulationMap(
            xlim=domain, ylim=domain, grid_size=self.grid_map.shape
        )
        self.source_dx = sim_map.dx if sim_map is not None else None
        self.source_dy = sim_map.dy if sim_map is not None else None
        self.gps_sensor = GPSSensor(drone=self)
        self.camera_sensor = CameraSensor(
            self,
            oil_spill_map,
            n=camera_n,
            sim_map=sim_map,
        )
        self.drone_controller = DroneController(drone=self)

    def apply_dynamic(self, control_action, time_step):
        """Saturate the displacement command and apply one dynamic step."""
        action = np.asarray(control_action, dtype=float)
        if action.shape != (2,) or not np.all(np.isfinite(action)):
            raise ValueError("control_action must contain two finite values")
        time_step = float(time_step)
        if not np.isfinite(time_step) or time_step < 0:
            raise ValueError("time_step must be a finite non-negative number")

        speed = float(np.linalg.norm(action))
        if speed > self.max_speed:
            action = action * (self.max_speed / speed)
        self.pos_vec = action.copy()
        next_pos = np.asarray(self.real_pos, dtype=float) + action * time_step
        self.real_pos = (float(next_pos[0]), float(next_pos[1]))
        return self.real_pos

    def update_estimated_pos(self):
        """Update and return ``estimated_pos`` from a new GPS reading."""
        measurement = self.gps_sensor.sense()
        self.estimated_pos = (float(measurement[0]), float(measurement[1]))
        return self.estimated_pos

    def update_grid_image(self):
        """Update the drone's camera image from a new camera reading."""
        self.grid_image = self.camera_sensor.sense()
        return self.grid_image

    def refresh_grid_map(self, unknown_value: float = 0.0, eps: float = 1e-12):
        """Recompute ``grid_map`` from ``_map_sum`` and ``_map_count``."""
        observed = self._map_count > eps
        updated = np.full_like(self.grid_map, unknown_value, dtype=float)
        updated[observed] = self._map_sum[observed] / self._map_count[observed]
        self.grid_map = updated
        return self.grid_map

    def uniform_consensus_step_from_neighbors(
        self,
        neighbor_states,
        own_sum=None,
        own_count=None,
        refresh_map: bool = False,
        unknown_value: float = 0.0,
    ):
        """Perform one local consensus update using own state and neighbor states.

        ``neighbor_states`` is an iterable of ``(map_sum, map_count)`` pairs
        from neighboring drones. Passing ``own_sum`` and ``own_count`` allows
        synchronous rounds using pre-round snapshots.
        """
        base_sum = self._map_sum.copy() if own_sum is None else np.asarray(own_sum, dtype=float).copy()
        base_count = (
            self._map_count.copy()
            if own_count is None
            else np.asarray(own_count, dtype=float).copy()
        )

        acc_sum = base_sum
        acc_count = base_count
        num_neighbors = 0

        for nb_sum, nb_count in neighbor_states:
            acc_sum = acc_sum + np.asarray(nb_sum, dtype=float)
            acc_count = acc_count + np.asarray(nb_count, dtype=float)
            num_neighbors += 1

        denom = num_neighbors + 1
        self._map_sum = acc_sum / denom
        self._map_count = acc_count / denom

        if refresh_map:
            self.refresh_grid_map(unknown_value=unknown_value)

        return self._map_sum, self._map_count

    def metropolis_consensus_step_from_neighbors(
        self,
        neighbor_states,
        own_degree: int,
        own_sum=None,
        own_count=None,
        refresh_map: bool = False,
        unknown_value: float = 0.0,
    ):
        """Perform one local Metropolis consensus update using own state and neighbor states.

        ``neighbor_states`` is an iterable of ``(map_sum, map_count, neighbor_degree)``
        tuples from neighboring drones. Passing ``own_sum`` and ``own_count`` allows
        synchronous rounds using pre-round snapshots.
        """
        base_sum = (
            self._map_sum.copy()
            if own_sum is None
            else np.asarray(own_sum, dtype=float).copy()
        )
        base_count = (
            self._map_count.copy()
            if own_count is None
            else np.asarray(own_count, dtype=float).copy()
        )
        d_i = int(own_degree)

        acc_sum = np.zeros_like(base_sum, dtype=float)
        acc_count = np.zeros_like(base_count, dtype=float)
        neighbor_weight_sum = 0.0

        for nb_sum, nb_count, nb_degree in neighbor_states:
            d_j = int(nb_degree)
            w_ij = 1.0 / (1.0 + max(d_i, d_j))
            neighbor_weight_sum += w_ij

            acc_sum = acc_sum + w_ij * np.asarray(nb_sum, dtype=float)
            acc_count = acc_count + w_ij * np.asarray(nb_count, dtype=float)

        w_ii = 1.0 - neighbor_weight_sum
        self._map_sum = w_ii * base_sum + acc_sum
        self._map_count = w_ii * base_count + acc_count

        if refresh_map:
            self.refresh_grid_map(unknown_value=unknown_value)

        return self._map_sum, self._map_count

    def update_grid_map(self):
        """Refresh GPS, then map a real-position camera crop around that estimate.

        Accumulates observations across calls so cells observed multiple times
        store the mean across all measurements.
        """
        self.update_estimated_pos()
        image = np.asarray(self.update_grid_image(), dtype=float)
        bounds = self.camera_sensor.last_bounds
        center = self.camera_sensor.last_center
        if bounds is None:
            raise RuntimeError("camera crop bounds are unavailable")
        if center is None:
            raise RuntimeError("camera center is unavailable")
        if self.source_dx is None or self.source_dy is None:
            raise ValueError("sim_map is required for camera grid projection")

        i_start, i_stop, j_start, j_stop = bounds
        if image.shape != (i_stop - i_start, j_stop - j_start):
            raise ValueError("camera image shape does not match its crop bounds")
        i_center, j_center = center
        x_est, y_est = self.estimated_pos

        for i_global in range(i_start, i_stop):
            for j_global in range(j_start, j_stop):
                di = i_global - i_center
                dj = j_global - j_center
                x_c = x_est + di * self.source_dx
                y_c = y_est + dj * self.source_dy
                if not (
                    self.sim_map.xlim[0] <= x_c <= self.sim_map.xlim[1]
                    and self.sim_map.ylim[0] <= y_c <= self.sim_map.ylim[1]
                ):
                    continue
                i_drone, j_drone = SimulationEngine.continuous_to_discrete(
                    self.sim_map, x_c, y_c
                )
                self._map_sum[i_drone, j_drone] += image[
                    i_global - i_start, j_global - j_start
                ]
                self._map_count[i_drone, j_drone] += 1

        return self.refresh_grid_map()

    def get_border_mask(self):
        """Return a boolean mask containing the oil-border grid cells."""
        grid_map = np.asarray(self.grid_map, dtype=float)
        if grid_map.shape != (200, 200):
            raise ValueError("grid_map must have shape (200, 200)")

        # Unknown cells are stored as zero in grid_map, so they must not be
        # treated as observed water. Otherwise every partial camera crop makes
        # an artificial closed edge around the oil that happened to be seen.
        observed = self._map_count > 1e-12
        oil = observed & (grid_map > 0.6)
        observed_water = observed & ~oil
        cross = np.array(
            [[False, True, False],
             [True, True, True],
             [False, True, False]],
            dtype=bool,
        )
        water_neighbors = binary_dilation(observed_water, structure=cross)
        return oil & water_neighbors

    def get_border_dfs_debug(self, border_mask=None):
        """Return masks used to decide whether the oil border encloses cells.

        The DFS floods the non-border cells from the grid perimeter. Only
        non-border cells strictly inside the grid perimeter are counted.
        """
        if border_mask is None:
            border_mask = self.get_border_mask()
        else:
            border_mask = np.asarray(border_mask, dtype=bool)

        if border_mask.shape != (200, 200):
            raise ValueError("border_mask must have shape (200, 200)")

        rows, cols = border_mask.shape
        interior = np.zeros_like(border_mask, dtype=bool)
        interior[1:-1, 1:-1] = True
        visited = np.zeros_like(border_mask, dtype=bool)
        stack = [(i, j) for i in (0, rows - 1) for j in range(cols)]
        stack.extend((i, j) for i in range(rows) for j in (0, cols - 1))

        while stack:
            i, j = stack.pop()
            if (
                i < 0
                or i >= border_mask.shape[0]
                or j < 0
                or j >= border_mask.shape[1]
                or visited[i, j]
                or border_mask[i, j]
            ):
                continue

            visited[i, j] = True
            stack.append((i - 1, j))
            stack.append((i + 1, j))
            stack.append((i, j - 1))
            stack.append((i, j + 1))

        counted = interior & ~border_mask & ~visited
        observed = self._map_count > 1e-12
        oil = observed & (np.asarray(self.grid_map, dtype=float) > 0.6)
        return {
            "oil": oil,
            "observed": observed,
            "border": border_mask,
            "visited": visited,
            "interior": interior,
            "counted": counted,
            "count": int(np.count_nonzero(counted)),
        }

    def is_border_close(self, border_mask=None):
        """Return whether at least 50 internal non-border cells are enclosed."""
        debug = self.get_border_dfs_debug(border_mask)
        return debug["count"] >= 50
