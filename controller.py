import numpy as np
from simulation_engine import SimulationEngine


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
            return self._mapping_control_law_border_frontier_exploration()
        if phase == DronePhase.COVERAGE:
            return self._coverage_control_law()
        if phase == DronePhase.PATROL:
            return self._patrol_control_law()
        raise ValueError(f"Unsupported drone phase: {phase}")

    def _mapping_control_law_move_tangentially(self):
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

        # No edge is mapped yet: keep the current heading. The simulation
        # engine reverses pos_vec at the map limits, so using the immutable
        # initial direction here would immediately undo that bounce.
        return self._safe_pos_vec()

    def _mapping_control_law_border_frontier_exploration(self):
        """Move from a mapped border endpoint toward an unknown cell."""
        pos_est = np.asarray(self.drone.estimated_pos, dtype=float)
        if pos_est.shape != (2,) or not np.all(np.isfinite(pos_est)):
            return self._safe_pos_vec()

        try:
            border = np.asarray(self.drone.get_border_mask(), dtype=bool)
        except (AttributeError, TypeError, ValueError):
            return self._safe_pos_vec()
        if border.ndim != 2:
            return self._safe_pos_vec()
        if not np.any(border):
            return self._safe_pos_vec()

        # Count all eight surrounding cells so diagonal segments of the
        # rasterized border remain connected.
        padded = np.pad(border, 1, mode="constant", constant_values=False)
        neighbor_count = np.zeros(border.shape, dtype=np.uint8)
        for di in range(3):
            for dj in range(3):
                if di == 1 and dj == 1:
                    continue
                neighbor_count += padded[di:di + border.shape[0], dj:dj + border.shape[1]]
        candidates = np.argwhere(border & (neighbor_count == 1))
        if not len(candidates):
            if self.drone.is_border_close(border):
                from drone import DronePhase

                self.drone.phase = DronePhase.COVERAGE
                self.initialize_coverage_phase()
                return np.zeros(2, dtype=float)
            return self._safe_pos_vec()

        observed = np.asarray(self.drone._map_count, dtype=float) > 1e-12
        map_grid = self.drone.sim_map
        targets = []
        for i, j in candidates:
            # A frontier target is an unknown cell directly adjacent to this
            # border endpoint, in any of the eight directions.
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    ti, tj = int(i + di), int(j + dj)
                    if (
                        0 <= ti < border.shape[0]
                        and 0 <= tj < border.shape[1]
                        and not observed[ti, tj]
                    ):
                        targets.append(
                            SimulationEngine.discrete_to_continuous(
                                map_grid, ti, tj
                            )
                        )

        if self.drone.is_border_close(border):
            from drone import DronePhase

            self.drone.phase = DronePhase.COVERAGE
            self.initialize_coverage_phase()
            # La visualizzazione del contorno estratto per ogni drone è
            # disattivata; il contorno resta disponibile per coverage/patrol.
            # contour = getattr(self.drone, "coverage_contour", np.empty((0, 2)))
            # if not getattr(self.drone, "_coverage_contour_shown", False):
            #     self._plot_ordered_contour(contour)
            #     self.drone._coverage_contour_shown = True
            return np.zeros(2, dtype=float)
        # A border endpoint can have no unknown neighboring cells (for
        # example, when its neighborhood has already been observed). In that
        # case keep the current heading instead of computing a nearest target
        # from an empty array.
        if not targets:
            return self._safe_pos_vec()

        target_points = np.asarray(targets, dtype=float)
        distances = np.linalg.norm(target_points - pos_est, axis=1)
        target = target_points[int(np.argmin(distances))]
        return target - pos_est

    def initialize_coverage_phase(self):
        """Cache segment lengths and cumulative arc length for the contour."""
        border_mask = np.asarray(self.drone.get_border_mask(), dtype=bool)
        debug = self.drone.get_border_dfs_debug(border_mask=border_mask)
        contour = np.empty((0, 2), dtype=float)

        if debug["count"] >= 50:
            candidate = np.asarray(
                self.drone.get_ordered_contour(border_mask=border_mask), dtype=float
            )
            if candidate.ndim == 2 and candidate.shape[1] == 2 and len(candidate) >= 3:
                self.drone.last_valid_border_mask = border_mask.copy()
                contour = candidate

        if len(contour) == 0:
            saved_mask = getattr(self.drone, "last_valid_border_mask", None)
            if saved_mask is not None:
                contour = np.asarray(
                    self.drone.get_ordered_contour(border_mask=saved_mask), dtype=float
                )

        if contour.ndim != 2 or contour.shape[1] != 2:
            contour = np.empty((0, 2), dtype=float)

        if len(contour) == 0:
            segment_lengths = np.empty(0, dtype=float)
            cumulative = np.empty(0, dtype=float)
            total_length = 0.0
        else:
            following = np.roll(contour, -1, axis=0)
            segment_lengths = np.linalg.norm(following - contour, axis=1)
            cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths[:-1])))
            total_length = float(np.sum(segment_lengths))

        self.drone.coverage_contour = contour.copy()
        self.drone.coverage_segment_lengths = segment_lengths
        self.drone.coverage_cumulative_arclength = cumulative
        self.drone.coverage_total_length = total_length

    def _safe_pos_vec(self):
        """Return a finite two-dimensional copy of the drone heading."""
        pos_vec = np.asarray(self.drone.pos_vec, dtype=float)
        if pos_vec.shape != (2,) or not np.all(np.isfinite(pos_vec)):
            return np.zeros(2, dtype=float)
        return pos_vec.copy()

    def _project_known_drone_positions(self, contour, s_nodes, length):
        """Project communicated GPS points onto this drone's own contour."""
        known_positions = dict(
            getattr(self.drone, "known_drone_positions", {}) or {}
        )
        arc_positions = {}
        for drone_id, position in known_positions.items():
            point = np.asarray(position, dtype=float)
            if point.shape != (2,) or not np.all(np.isfinite(point)):
                continue
            s_val, _ = self.drone.point_to_arc_length(point, contour, s_nodes)
            arc_positions[drone_id] = float(s_val) % length
        return arc_positions

    @staticmethod
    def _project_onto_contour(position, contour, s_nodes, length):
        """Return the closest point on a closed contour and its arc coordinate."""
        point = np.asarray(position, dtype=float)
        points = np.asarray(contour, dtype=float)
        arc_nodes = np.asarray(s_nodes, dtype=float)
        if (point.shape != (2,) or not np.all(np.isfinite(point))
                or points.ndim != 2 or points.shape[1] != 2 or len(points) == 0
                or arc_nodes.shape != (len(points),) or length <= 0.0):
            return None, None, float("inf")

        best_point = None
        best_s = None
        best_distance = float("inf")
        for index, start in enumerate(points):
            end = points[(index + 1) % len(points)]
            segment = end - start
            segment_length = float(np.linalg.norm(segment))
            if segment_length <= 1e-12:
                candidate = start
                fraction = 0.0
            else:
                fraction = float(np.clip(np.dot(point - start, segment)
                                         / (segment_length ** 2), 0.0, 1.0))
                candidate = start + fraction * segment
            distance = float(np.linalg.norm(point - candidate))
            if distance < best_distance:
                best_point = candidate.copy()
                best_s = float((arc_nodes[index] + fraction * segment_length) % length)
                best_distance = distance
        return best_point, best_s, best_distance

    def _coverage_control_law(self, show_contour: bool = True):
        """Refine the 1D Voronoi cells and move toward this drone's Lloyd target."""
        length = float(getattr(self.drone, "coverage_total_length", 0.0))
        contour = np.asarray(
            getattr(self.drone, "coverage_contour", np.empty((0, 2))), dtype=float
        )
        s_nodes = np.asarray(
            getattr(self.drone, "coverage_cumulative_arclength", np.empty(0)),
            dtype=float,
        )
        if (length > 0.0 and contour.ndim == 2 and contour.shape[1] == 2
                and len(contour) and s_nodes.shape == (len(contour),)):
            position = np.asarray(self.drone.estimated_pos, dtype=float)
            if position.shape == (2,) and np.all(np.isfinite(position)):
                if int(getattr(self.drone, "_fleet_size", 1)) == 1:
                    target_pos, own_s, distance = self._project_onto_contour(
                        position, contour, s_nodes, length
                    )
                    if target_pos is None:
                        return np.zeros(2, dtype=float)
                    map_grid = self.drone.sim_map
                    tolerance = 0.5 * float(np.hypot(map_grid.dx, map_grid.dy))
                    action = target_pos - position
                    if distance <= tolerance:
                        from drone import DronePhase

                        # Make the single-drone patrol direction clockwise,
                        # independent of the contour extractor's point order.
                        following = np.roll(contour, -1, axis=0)
                        signed_area_twice = float(np.sum(
                            contour[:, 0] * following[:, 1]
                            - following[:, 0] * contour[:, 1]
                        ))
                        self.drone.patrol_direction = (
                            -1.0 if signed_area_twice > 0.0 else 1.0
                        )
                        self.drone.phase = DronePhase.PATROL
                        self.drone.coverage_voronoi_positions = {
                            self.drone.drone_id: own_s
                        }
                        return np.zeros(2, dtype=float)
                    return action

                own_s, _ = self.drone.point_to_arc_length(position, contour, s_nodes)
                known = self._project_known_drone_positions(
                    contour, s_nodes, length
                )
                known[self.drone.drone_id] = own_s % length
                cells = self.drone.compute_voronoi_1d_cells(known, length)
                self.drone.coverage_voronoi_cells = cells
                self.drone.coverage_voronoi_positions = known
                self.drone.coverage_drone_arc_positions = dict(known)
                own_cell = cells.get(self.drone.drone_id)
                if own_cell is not None:
                    target_s = float(own_cell["s_target"]) % length
                    target_pos = np.asarray(
                        self.drone.arc_length_to_point(
                            target_s, contour, s_nodes, length
                        ),
                        dtype=float,
                    )
                    gain = float(getattr(self.drone, "coverage_gain", 1.0))
                    action = gain * (target_pos - position)
                    if self.drone.is_coverage_stable():
                        from drone import DronePhase

                        self.drone.phase = DronePhase.PATROL
                    return action
        return np.zeros(2, dtype=float)

    def _patrol_control_law(self):
        """Advance on the contour while correcting spacing between neighbors."""
        length = float(getattr(self.drone, "coverage_total_length", 0.0))
        contour = np.asarray(
            getattr(self.drone, "coverage_contour", np.empty((0, 2))), dtype=float
        )
        s_nodes = np.asarray(
            getattr(self.drone, "coverage_cumulative_arclength", np.empty(0)),
            dtype=float,
        )
        position = np.asarray(self.drone.estimated_pos, dtype=float)
        if (length <= 0.0 or contour.ndim != 2 or contour.shape[1] != 2
                or len(contour) == 0 or s_nodes.shape != (len(contour),)
                or position.shape != (2,) or not np.all(np.isfinite(position))):
            return np.zeros(2, dtype=float)

        own_s, _ = self.drone.point_to_arc_length(position, contour, s_nodes)
        direction = -1.0 if float(getattr(self.drone, "patrol_direction", 1.0)) < 0 else 1.0
        arc_positions = self._project_known_drone_positions(
            contour, s_nodes, length
        )
        arc_positions[self.drone.drone_id] = float(own_s) % length
        self.drone.coverage_drone_arc_positions = dict(arc_positions)
        ordered = sorted(
            ((direction * float(s)) % length, drone_id)
            for drone_id, s in arc_positions.items()
        )
        own_oriented_s = (direction * own_s) % length
        own_index = next(
            i for i, (_, drone_id) in enumerate(ordered)
            if drone_id == self.drone.drone_id
        )
        if len(ordered) > 1:
            previous_s = ordered[(own_index - 1) % len(ordered)][0]
            next_s = ordered[(own_index + 1) % len(ordered)][0]
            gap_behind = (own_oriented_s - previous_s) % length
            gap_ahead = (next_s - own_oriented_s) % length
            spacing_correction = float(
                getattr(self.drone, "patrol_spacing_gain", 0.1)
            ) * (gap_ahead - gap_behind)
        else:
            spacing_correction = 0.0

        cruise_step = float(getattr(self.drone, "patrol_speed", 0.15))
        step_s = max(0.0, cruise_step + spacing_correction)
        target_s = (direction * (own_oriented_s + step_s)) % length
        target_pos = np.asarray(
            self.drone.arc_length_to_point(target_s, contour, s_nodes, length),
            dtype=float,
        )
        gain = float(getattr(self.drone, "patrol_gain", 1.0))
        return gain * (target_pos - position)

    def _plot_ordered_contour(self, contour):
        """Plot ordered contour points, connecting and labeling each point."""
        import matplotlib.pyplot as plt

        points = np.asarray(contour, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
            return None

        figure_state = getattr(self, "_coverage_contour_figure", None)
        if figure_state is None or not plt.fignum_exists(figure_state[0].number):
            fig, ax = plt.subplots(num=f"Drone {self.drone.drone_id}: ordered border")
            self._coverage_contour_figure = (fig, ax)
        else:
            fig, ax = figure_state
            ax.clear()

        is_closed = len(points) > 2 and np.linalg.norm(points[0] - points[-1]) > 1e-9
        plotted = np.vstack((points, points[0])) if is_closed else points
        ax.plot(plotted[:, 0], plotted[:, 1], "-o", markersize=3)

        ax.set_title(f"Drone {self.drone.drone_id}: ordered border contour")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(-7.0, 7.0)
        ax.set_ylim(-7.0, 7.0)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        fig.savefig(
            f"tmp_output/ordered_border_contour_drone_{self.drone.drone_id}.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.show(block=False)
        fig.canvas.draw_idle()
        return fig, ax
