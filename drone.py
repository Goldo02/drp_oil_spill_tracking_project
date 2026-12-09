import operator
from enum import Enum

import numpy as np
from scipy.ndimage import binary_dilation

try:
    import contourpy
except ImportError:  # pragma: no cover - optional contour extraction dependency
    contourpy = None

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
        gps_std_noise=0.03,
        camera_std_noise=0.03,
        phase=DronePhase.MAPPING,
        rng=None,
        grid_size=(200, 200),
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

        if np.isscalar(grid_size):
            grid_shape = (int(grid_size), int(grid_size))
        else:
            if len(grid_size) != 2:
                raise ValueError("grid_size must be an integer or an (Nx, Ny) pair")
            grid_shape = tuple(int(size) for size in grid_size)
        if any(size < 2 for size in grid_shape):
            raise ValueError("each grid dimension must be at least 2")

        self.grid_map = np.zeros(grid_shape, dtype=float)
        self._map_sum = np.zeros_like(self.grid_map, dtype=float)
        self._map_count = np.zeros_like(self.grid_map, dtype=float)
        self.last_valid_border_mask = None
        self.known_drone_positions = {}
        self.map_decay_mapping = 1.0
        self.map_decay_coverage = 1.0
        self.map_decay_patrol = 0.90

        if sim_map is not None:
            internal_xlim = sim_map.xlim
            internal_ylim = sim_map.ylim
        else:
            internal_xlim = (-7.0, 7.0)
            internal_ylim = (-7.0, 7.0)
        self.sim_map = SimulationMap(
            xlim=internal_xlim,
            ylim=internal_ylim,
            grid_size=grid_shape,
        )

        self.source_dx = sim_map.dx if sim_map is not None else None
        self.source_dy = sim_map.dy if sim_map is not None else None
        self.gps_sensor = GPSSensor(drone=self, noise=gps_std_noise, rng=rng)
        self.camera_sensor = CameraSensor(
            self,
            oil_spill_map,
            n=camera_n,
            sim_map=sim_map,
            noise=camera_std_noise,
            rng=rng,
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

    def decay_map_memory(self, retention: float):
        """Reduce the weight of past camera observations by a retention factor."""
        retention = float(retention)
        if not np.isfinite(retention) or not 0.0 <= retention <= 1.0:
            raise ValueError("retention must be finite and between 0 and 1")
        self._map_sum *= retention
        self._map_count *= retention
        return self.refresh_grid_map()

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

    def get_ordered_contour(self, border_mask=None):
        """Return the longest ordered contour enclosed by the detected border.

        The returned array has shape ``(N, 2)`` and contains continuous
        ``(x, y)`` coordinates in simulation-map units. Points are ordered
        sequentially along the contour. The contour is extracted from the
        interior enclosed by the detected border, rather than from the thin
        border mask itself. An empty ``(0, 2)`` array is returned when the
        border encloses no cells or no contour can be extracted.
        """
        if contourpy is None:
            return np.empty((0, 2), dtype=float)

        debug = self.get_border_dfs_debug(border_mask=border_mask)
        enclosed = np.asarray(debug["counted"], dtype=float)
        if enclosed.ndim != 2 or not np.any(enclosed):
            return np.empty((0, 2), dtype=float)

        nx, ny = enclosed.shape
        x_min, _ = self.sim_map.xlim
        y_min, _ = self.sim_map.ylim
        x_coords = x_min + (np.arange(nx) + 0.5) * self.sim_map.dx
        y_coords = y_min + (np.arange(ny) + 0.5) * self.sim_map.dy

        generator = contourpy.contour_generator(
            x=x_coords,
            y=y_coords,
            z=enclosed.T,
            name="serial",
        )
        lines = generator.lines(0.5)
        lines = [np.asarray(line, dtype=float) for line in lines if len(line) >= 3]
        if not lines:
            return np.empty((0, 2), dtype=float)

        def path_length(line):
            if len(line) < 2:
                return 0.0
            return float(np.sum(np.linalg.norm(np.diff(line, axis=0), axis=1)))

        contour = max(lines, key=path_length)
        if contour.ndim != 2 or contour.shape[1] != 2:
            return np.empty((0, 2), dtype=float)
        if np.linalg.norm(contour[0] - contour[-1]) < 1e-9:
            contour = contour[:-1]
        return contour.copy()

    def get_border_dfs_debug(self, border_mask=None):
        """Return masks used to decide whether the oil border encloses cells.

        The DFS floods the non-border cells from the grid perimeter. Only
        non-border cells strictly inside the grid perimeter are counted.
        """
        if border_mask is None:
            border_mask = self.get_border_mask()
        else:
            border_mask = np.asarray(border_mask, dtype=bool)

        if border_mask.shape != self.grid_map.shape:
            raise ValueError("border_mask must match the drone grid shape")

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

    def point_to_arc_length(self, p, points, s_nodes):
        # p: array shape (2,) -> [x, y]
        # points: array shape (N, 2)
        # s_nodes: array shape (N,)
        dists = np.linalg.norm(points - p, axis=1)
        idx = int(np.argmin(dists))
        return float(s_nodes[idx]), idx

    def arc_length_to_point(self, s, points, s_nodes, total_length):
        """Converte una coordinata d'arco scalare s nel punto 2D corrispondente sul bordo chiuso."""
        pts = np.asarray(points, dtype=float)
        s_arr = np.asarray(s_nodes, dtype=float)
        L = float(total_length)

        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
            raise ValueError("points deve essere un array di forma (N, 2) con N >= 1.")
        if len(s_arr) != len(pts):
            raise ValueError("s_nodes deve avere la stessa lunghezza di points.")
        if L <= 0.0:
            raise ValueError("total_length deve essere maggiore di 0.")

        n = len(pts)
        if n == 1:
            return pts[0].copy()

        # Riporta s nell'intervallo circolare [0, L)
        s_mod = float(s) % L

        # Costruisce i limiti superiori dei segmenti: [s_0, s_1], ..., [s_{n-1}, L]
        seg_starts = s_arr
        seg_ends = np.append(s_arr[1:], L)
        seg_lengths = seg_ends - seg_starts

        # Trova il segmento in cui cade s_mod
        idx = int(np.searchsorted(seg_ends, s_mod, side="right"))
        idx = min(idx, n - 1)

        # Gestisce eventuali segmenti degenere (lunghezza nulla)
        if seg_lengths[idx] <= 1e-12:
            return pts[idx].copy()

        alpha = (s_mod - seg_starts[idx]) / seg_lengths[idx]
        alpha = float(np.clip(alpha, 0.0, 1.0))

        p_start = pts[idx]
        p_end = pts[(idx + 1) % n]
        return p_start + alpha * (p_end - p_start)
    

    def compute_voronoi_1d_cells(self, s_by_drone, total_length):
        """Partiziona un anello chiuso di lunghezza total_length tra i droni in 1D.

        Restituisce per ciascun drone la coordinata d'arco target (centro di Lloyd),
        le frontiere della cella (b_left, b_right) e la lunghezza della cella (width).
        """
        L = float(total_length)
        if L <= 0.0:
            raise ValueError("total_length deve essere maggiore di 0.")
        if not s_by_drone:
            raise ValueError("s_by_drone non può essere vuoto.")

        # Normalizza ogni ascissa sull'intervallo [0, L)
        normalized = [
            (drone_id, float(s_val) % L) for drone_id, s_val in s_by_drone.items()
        ]

        m = len(normalized)
        if m == 1:
            only_id, s_single = normalized[0]
            b_left = s_single
            b_right = s_single
            s_target = (s_single + 0.5 * L) % L
            return {
                only_id: {
                    "s": s_single,
                    "s_target": s_target,
                    "bounds": (b_left, b_right),
                    "width": L,
                }
            }

        # Ordina i droni lungo l'anello per ascissa curvilinea crescente
        ordered = sorted(normalized, key=lambda item: item[1])
        s_sorted = [item[1] for item in ordered]

        cells = {}
        for r, (drone_id, s_r) in enumerate(ordered):
            s_prev = s_sorted[(r - 1) % m]
            s_next = s_sorted[(r + 1) % m]

            # Distanze circolari verso il drone precedente e verso il successivo
            delta_prev = (s_r - s_prev) % L
            delta_next = (s_next - s_r) % L

            # Frontiere a metà arco tra droni consecutivi
            b_left = (s_r - 0.5 * delta_prev) % L
            b_right = (s_r + 0.5 * delta_next) % L

            # Lunghezza della cella e punto medio (target di Lloyd)
            width = 0.5 * (delta_prev + delta_next)
            s_target = (b_left + 0.5 * width) % L

            cells[drone_id] = {
                "s": s_r,
                "s_target": s_target,
                "bounds": (b_left, b_right),
                "width": width,
            }

        return cells

    def is_coverage_stable(self, tolerance_ratio=0.25):
        """Return whether all known 1D Voronoi cells have nearly equal widths."""
        cells = getattr(self, "coverage_voronoi_cells", None)
        if not isinstance(cells, dict) or len(cells) < 2:
            return False
        try:
            widths = np.asarray(
                [float(cell["width"]) for cell in cells.values()], dtype=float
            )
            tolerance_ratio = float(tolerance_ratio)
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        if (not np.all(np.isfinite(widths)) or np.any(widths < 0.0)
                or not np.isfinite(tolerance_ratio) or tolerance_ratio < 0.0):
            return False
        mean_width = float(np.mean(widths))
        if mean_width <= 1e-12:
            return False
        spread = float(np.max(widths) - np.min(widths))
        #print(f"spread: {spread:.4f} (ratio: {spread / mean_width:.4f})")
        return spread <= tolerance_ratio * mean_width

