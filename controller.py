import numpy as np


class DroneController:
    def __init__(self, drone, border_threshold: float = 0.6, k_neighbors: int = 30):
        if drone is None:
            raise ValueError("drone cannot be None")
        self.drone = drone
        self.border_threshold = float(border_threshold)
        self.k_neighbors = int(k_neighbors)

    def control_law(self):
        from drone import DronePhase

        phase = DronePhase(self.drone.phase)
        if phase == DronePhase.MAPPING:
            return self._mapping_control_law()
        if phase == DronePhase.COVERAGE:
            return self._coverage_control_law()
        if phase == DronePhase.PATROL:
            return self._patrol_control_law()
        raise ValueError(f"Unsupported drone phase: {phase}")

    def _mapping_control_law(self):
        """Search until oil is mapped, then follow the nearest mapped boundary."""
        pos_est = np.asarray(self.drone.estimated_pos, dtype=float)
        if pos_est.shape != (2,) or not np.all(np.isfinite(pos_est)):
            return self._safe_pos_vec()

        # Use the local/consensus map as the stable geometric source. Camera
        # speckles and partial crops must not override an already mapped edge.
        grid_map = np.asarray(self.drone.grid_map, dtype=float)
        if grid_map.ndim == 2 and grid_map.size:
            oil = np.isfinite(grid_map) & (grid_map > self.border_threshold)
            if np.any(oil):
                try:
                    from scipy.ndimage import binary_erosion
                    structure = np.array(
                        [[False, True, False], [True, True, True], [False, True, False]],
                        dtype=bool,
                    )
                    edge = oil ^ binary_erosion(oil, structure=structure, border_value=0)
                except ImportError:
                    edge = oil
                indices = np.argwhere(edge)
                if len(indices) >= 2:
                    map_grid = self.drone.sim_map
                    x_min, _ = map_grid.xlim
                    y_min, _ = map_grid.ylim
                    border_points = np.column_stack((
                        x_min + (indices[:, 0] + 0.5) * map_grid.dx,
                        y_min + (indices[:, 1] + 0.5) * map_grid.dy,
                    ))
                    distances = np.linalg.norm(border_points - pos_est, axis=1)
                    nearest_index = int(np.argmin(distances))
                    nearest = border_points[nearest_index]

                    # If the shared-map boundary is still outside camera
                    # tracking range, seek it directly. This makes a drone
                    # act on consensus information instead of retaining its
                    # random search heading.
                    tracking_distance = max(
                        2.0 * min(map_grid.dx, map_grid.dy),
                        0.75 * float(getattr(self.drone.camera_sensor, "n", 0))
                        * max(float(self.drone.source_dx or map_grid.dx),
                              float(self.drone.source_dy or map_grid.dy)),
                    )
                    if distances[nearest_index] > tracking_distance:
                        direction = nearest - pos_est
                        norm = float(np.linalg.norm(direction))
                        if norm > 1e-12:
                            return direction / norm

                    k = min(max(2, self.k_neighbors), len(border_points))
                    local = border_points[
                        np.argsort(np.linalg.norm(border_points - nearest, axis=1))[:k]
                    ]
                    centered = local - local.mean(axis=0)
                    _, eigenvectors = np.linalg.eigh(centered.T @ centered)
                    tangent = eigenvectors[:, -1]

                    # PCA's sign is arbitrary and its eigenvector can flip
                    # between frames. Orient it against the previous applied
                    # velocity every frame, instead of storing a sign tied to
                    # an arbitrary PCA eigenvector sign.
                    previous = self._safe_pos_vec()
                    if np.linalg.norm(previous) > 1e-12 and np.dot(tangent, previous) < 0:
                        tangent = -tangent

                    # Blend boundary following with a bounded attraction to
                    # the edge, avoiding the strong inward jumps of raw error.
                    error = nearest - pos_est
                    distance = float(np.linalg.norm(error))
                    correction = (
                        error / distance * min(0.35, distance / 0.5)
                        if distance > 1e-12 else np.zeros(2)
                    )
                    action = tangent + correction
                    norm = float(np.linalg.norm(action))
                    return action / norm if norm > 1e-12 else tangent

        # No edge has been detected yet: continue along the initialized
        # heading, which is preserved separately from the current command.
        initial = np.asarray(
            getattr(self.drone, "initial_direction", self.drone.pos_vec),
            dtype=float,
        )
        if initial.shape == (2,) and np.all(np.isfinite(initial)):
            norm = float(np.linalg.norm(initial))
            if norm > 1e-12:
                return initial / norm
        return self._safe_pos_vec()

    def _safe_pos_vec(self):
        """Return a finite two-dimensional copy of the drone heading."""
        pos_vec = np.asarray(self.drone.pos_vec, dtype=float)
        if pos_vec.shape != (2,) or not np.all(np.isfinite(pos_vec)):
            return np.zeros(2, dtype=float)
        return pos_vec.copy()
