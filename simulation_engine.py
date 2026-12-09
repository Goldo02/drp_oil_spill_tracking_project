"""Time stepping for the oil-spill environment only."""

import math
import operator

import numpy as np


class SimulationEngine:
    """Advance the spill model and expose its current concentration field."""

    def __init__(
        self,
        sim_map,
        oil_spill,
        dt=1.0,
        num_drones=5,
        comm_radius=5.0,
        std_gps_noise=0.03,
        std_camera_noise=0.03,
        camera_size=121,
        map_decay_patrol=0.90,
        consensus_rounds=10,
        consensus_method="metropolis",
        drone_grid_size=(200, 200),
        seed=None,
    ):
        self.sim_map = sim_map
        self.oil_spill = oil_spill
        self.dt = float(dt)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be a finite positive number")
        self.frame = 0
        self.time = 0.0
        self.rng = np.random.default_rng(seed)
        self.world_field = self._sample_field()
        comm_radius = float(comm_radius)
        if not np.isfinite(comm_radius) or comm_radius < 0:
            raise ValueError("comm_radius must be a finite non-negative number")
        std_gps_noise = float(std_gps_noise)
        if not np.isfinite(std_gps_noise) or std_gps_noise < 0:
            raise ValueError("std_gps_noise must be a finite non-negative number")
        std_camera_noise = float(std_camera_noise)
        if not np.isfinite(std_camera_noise) or std_camera_noise < 0:
            raise ValueError("std_camera_noise must be a finite non-negative number")
        try:
            consensus_rounds = operator.index(consensus_rounds)
        except TypeError as exc:
            raise TypeError("consensus_rounds must be a non-negative integer") from exc
        if isinstance(consensus_rounds, bool) or consensus_rounds < 0:
            raise ValueError("consensus_rounds must be a non-negative integer")

        self.comm_radius = comm_radius
        self.consensus_rounds = consensus_rounds
        if consensus_method not in ("uniform", "metropolis"):
            raise ValueError("consensus_method must be 'uniform' or 'metropolis'")
        self.consensus_method = consensus_method
        self.std_gps_noise = std_gps_noise
        self.std_camera_noise = std_camera_noise
        try:
            camera_size = operator.index(camera_size)
        except TypeError as exc:
            raise TypeError("camera_size must be a positive odd integer") from exc
        if isinstance(camera_size, bool) or camera_size < 1 or camera_size % 2 == 0:
            raise ValueError("camera_size must be a positive odd integer")
        map_decay_patrol = float(map_decay_patrol)
        if not np.isfinite(map_decay_patrol) or not 0.0 <= map_decay_patrol <= 1.0:
            raise ValueError("map_decay_patrol must be finite and between 0 and 1")
        self.camera_size = camera_size
        self.map_decay_patrol = map_decay_patrol
        self.drone_grid_size = drone_grid_size
        self.drones = self.initialize_drones(num_drones, drone_grid_size)

    def initialize_drones(self, num_drones=5, drone_grid_size=(200, 200)):
        """Create drones at random positions with random unit heading vectors."""
        try:
            num_drones = operator.index(num_drones)
        except TypeError as exc:
            raise TypeError("num_drones must be a non-negative integer") from exc
        if isinstance(num_drones, bool) or num_drones < 0:
            raise ValueError("num_drones must be a non-negative integer")

        # Local import avoids a module cycle: Drone uses SimulationEngine's
        # coordinate conversion helpers for its camera and grid projection.
        from drone import Drone

        x_min, x_max = self.sim_map.xlim
        y_min, y_max = self.sim_map.ylim
        drones = []
        for drone_id in range(num_drones):
            position = (
                float(self.rng.uniform(x_min, x_max)),
                float(self.rng.uniform(y_min, y_max)),
            )
            angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
            pos_vec = (float(np.cos(angle)), float(np.sin(angle)))
            drones.append(
                Drone(
                    drone_id=drone_id,
                    real_pos=position,
                    pos_vec=pos_vec,
                    oil_spill_map=self.world_field,
                    sim_map=self.sim_map,
                    gps_std_noise=self.std_gps_noise,
                    camera_std_noise=self.std_camera_noise,
                    camera_n=(self.camera_size - 1) // 2,
                    rng=self.rng,
                    grid_size=self.drone_grid_size,
                )
            )
            drones[-1].map_decay_patrol = self.map_decay_patrol
        # Controllers use this only to select the single-drone behavior;
        # the multi-drone control laws remain unchanged.
        for drone in drones:
            drone._fleet_size = len(drones)
        return drones

    def get_neighbors(
        self,
        drone,
        drones,
        comm_radius: float,
        use_estimated_pos: bool = True,
        positions=None,
    ):
        """Restituisce i droni entro comm_radius (escluso il drone stesso)."""
        attr = "estimated_pos" if use_estimated_pos else "real_pos"
        pos_i = np.asarray(
            positions[drone.drone_id] if positions is not None
            else getattr(drone, attr),
            dtype=float,
        )
        neighbors = []
        for other in drones:
            if other.drone_id == drone.drone_id:
                continue
            pos_j = np.asarray(
                positions[other.drone_id] if positions is not None
                else getattr(other, attr),
                dtype=float,
            )
            if np.linalg.norm(pos_i - pos_j) <= comm_radius:
                neighbors.append(other)
        return neighbors

    def run_consensus(
        self,
        drones=None,
        comm_radius: float = 4.0,
        num_rounds: int = 10,
        use_estimated_pos: bool = True,
        consensus_method=None,
    ):
        consensus_method = self.consensus_method if consensus_method is None else consensus_method
        if consensus_method not in ("uniform", "metropolis"):
            raise ValueError("consensus_method must be 'uniform' or 'metropolis'")
        target_drones = self.drones if drones is None else drones
        attr = "estimated_pos" if use_estimated_pos else "real_pos"
        positions = {
            d.drone_id: np.asarray(getattr(d, attr), dtype=float)
            for d in target_drones
        }

        for _ in range(num_rounds):
            snapshots = {
                d.drone_id: (d._map_sum.copy(), d._map_count.copy())
                for d in target_drones
            }

            for d in target_drones:
                own_sum, own_count = snapshots[d.drone_id]
                neighbors = self.get_neighbors(
                        d,
                        target_drones,
                        comm_radius=comm_radius,
                        use_estimated_pos=use_estimated_pos,
                        positions=positions,
                    )
                if consensus_method == "uniform":
                    neighbor_states = [snapshots[other.drone_id] for other in neighbors]
                    d.uniform_consensus_step_from_neighbors(
                        neighbor_states=neighbor_states,
                        own_sum=own_sum,
                        own_count=own_count,
                        refresh_map=False,
                    )
                else:
                    neighbor_states = [
                        (*snapshots[other.drone_id], len(self.get_neighbors(
                            other,
                            target_drones,
                            comm_radius=comm_radius,
                            use_estimated_pos=use_estimated_pos,
                            positions=positions,
                        )))
                        for other in neighbors
                    ]
                    d.metropolis_consensus_step_from_neighbors(
                        neighbor_states=neighbor_states,
                        own_degree=len(neighbors),
                        own_sum=own_sum,
                        own_count=own_count,
                        refresh_map=False,
                    )

        for d in target_drones:
            d.refresh_grid_map()


    def update_drone_positions(self, control_actions=None, time_step=None):
        """Move drones, clamp boundary overshoots, and reverse their heading."""
        dt = self.dt if time_step is None else float(time_step)
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("time_step must be a finite non-negative number")

        if control_actions is None:
            actions = [
                drone.drone_controller.control_law()
                for drone in self.drones
            ]
        elif isinstance(control_actions, dict):
            actions = [
                control_actions[drone.drone_id]
                for drone in self.drones
            ]
        else:
            actions = list(control_actions)
            if len(actions) != len(self.drones):
                raise ValueError("control_actions must provide one action per drone")

        for drone, action in zip(self.drones, actions):
            action = np.asarray(action, dtype=float)
            if action.shape != (2,) or not np.all(np.isfinite(action)):
                raise ValueError("control_action must contain two finite values")

            drone.apply_dynamic(action, dt)
            position = np.asarray(drone.real_pos, dtype=float)
            clipped = np.clip(
                position,
                (self.sim_map.xlim[0], self.sim_map.ylim[0]),
                (self.sim_map.xlim[1], self.sim_map.ylim[1]),
            )
            if not np.array_equal(position, clipped):
                drone.real_pos = (float(clipped[0]), float(clipped[1]))
                drone.pos_vec = -np.asarray(drone.pos_vec, dtype=float)

        return self.drones

    def update_drone_grid_map(self):
        """Refresh each drone's local map from its camera observation."""
        for drone in self.drones:
            drone.update_grid_map()
        return [drone.grid_map for drone in self.drones]

    def decay_drone_map_memory(self):
        """Apply phase-specific forgetting once before collecting new readings."""
        from drone import DronePhase

        retention_by_phase = {
            DronePhase.MAPPING: "map_decay_mapping",
            DronePhase.COVERAGE: "map_decay_coverage",
            DronePhase.PATROL: "map_decay_patrol",
        }
        maps = {}
        for drone in self.drones:
            phase = DronePhase(drone.phase)
            retention_attr = retention_by_phase[phase]
            retention = float(getattr(drone, retention_attr))
            maps[drone.drone_id] = drone.decay_map_memory(retention)
        return maps

    def update_drone_contours(self):
        """Refresh contours for drones currently in coverage or patrol phase."""
        from drone import DronePhase

        contours = {}
        for drone in self.drones:
            if DronePhase(drone.phase) not in (DronePhase.COVERAGE, DronePhase.PATROL):
                continue
            drone.drone_controller.initialize_coverage_phase()
            contours[drone.drone_id] = drone.coverage_contour
        return contours

    def share_patrol_message(
        self,
        drones=None,
        comm_radius=None,
        max_hops=5,
        use_estimated_pos=False,
    ):
        """Propagate patrol activation from patrol drones through nearby peers."""
        from drone import DronePhase

        target_drones = list(self.drones if drones is None else drones)
        if not target_drones:
            return []

        radius = self.comm_radius if comm_radius is None else float(comm_radius)
        if not np.isfinite(radius) or radius < 0.0:
            raise ValueError("comm_radius must be a finite non-negative number")
        try:
            max_hops = operator.index(max_hops)
        except TypeError as exc:
            raise TypeError("max_hops must be a non-negative integer") from exc
        if isinstance(max_hops, bool) or max_hops < 0:
            raise ValueError("max_hops must be a non-negative integer")

        by_id = {drone.drone_id: drone for drone in target_drones}
        attr = "estimated_pos" if use_estimated_pos else "real_pos"
        positions = {
            drone.drone_id: np.asarray(getattr(drone, attr), dtype=float)
            for drone in target_drones
        }
        neighbors = {
            drone.drone_id: [
                other.drone_id
                for other in self.get_neighbors(
                    drone,
                    target_drones,
                    comm_radius=radius,
                    use_estimated_pos=use_estimated_pos,
                    positions=positions,
                )
            ]
            for drone in target_drones
        }

        sources = {
            drone.drone_id
            for drone in target_drones
            if (
                DronePhase(drone.phase) == DronePhase.PATROL
                and float(getattr(drone, "coverage_total_length", 0.0)) > 0.0
                and len(getattr(drone, "coverage_contour", ())) > 0
            )
        }
        reached = set(sources)
        frontier = set(sources)
        for _ in range(max_hops):
            next_frontier = {
                neighbor_id
                for drone_id in frontier
                for neighbor_id in neighbors[drone_id]
                if neighbor_id not in reached
            }
            if not next_frontier:
                break
            reached.update(next_frontier)
            frontier = next_frontier

        # Each reached drone recomputes its own contour in update_drone_contours.
        for drone_id in reached:
            drone = by_id[drone_id]
            drone.phase = DronePhase.PATROL
        return [drone_id for drone_id in by_id if drone_id in reached]

    def share_drone_positions_2d_multihop(
        self,
        drones=None,
        comm_radius=None,
        max_hops=3,
    ):
        """Propagate GPS positions of Coverage/Patrol drones over real-position links."""
        from drone import DronePhase

        target_drones = list(self.drones if drones is None else drones)
        if not target_drones:
            return {}

        radius = self.comm_radius if comm_radius is None else float(comm_radius)
        real_positions = {
            d.drone_id: np.asarray(d.real_pos, dtype=float)
            for d in target_drones
        }
        tables = {}
        active_drones = []
        for d in target_drones:
            tables[d.drone_id] = {}
            if DronePhase(d.phase) not in (DronePhase.COVERAGE, DronePhase.PATROL):
                continue
            gps_position = np.asarray(d.estimated_pos, dtype=float)
            if gps_position.shape != (2,) or not np.all(np.isfinite(gps_position)):
                continue
            active_drones.append(d)
            tables[d.drone_id][d.drone_id] = (gps_position.copy(), 0)

        if not active_drones:
            return {}

        all_ids = [d.drone_id for d in target_drones]
        neighbors_by_id = {
            d.drone_id: [
                n.drone_id
                for n in self.get_neighbors(
                    d,
                    target_drones,
                    comm_radius=radius,
                    use_estimated_pos=False,
                    positions=real_positions,
                )
            ]
            for d in target_drones
        }

        for _ in range(max_hops):
            snapshots = {did: dict(table) for did, table in tables.items()}
            for did in all_ids:
                current_table = tables[did]
                for nbr_id in neighbors_by_id[did]:
                    for src_id, (gps_position, hop_dist) in snapshots[nbr_id].items():
                        next_hop = hop_dist + 1
                        if next_hop > max_hops:
                            continue
                        if src_id not in current_table or next_hop < current_table[src_id][1]:
                            current_table[src_id] = (gps_position.copy(), next_hop)

        positions_by_drone = {}
        for d in active_drones:
            known_positions = {
                src_id: gps_position.copy()
                for src_id, (gps_position, _) in tables[d.drone_id].items()
            }
            d.known_drone_positions = known_positions
            positions_by_drone[d.drone_id] = known_positions

        return positions_by_drone

    def _sample_field(self):
        field = np.asarray(
            self.oil_spill.field(self.sim_map.X, self.sim_map.Y), dtype=float
        )
        if field.shape != self.sim_map.shape:
            raise ValueError("oil field shape must match the simulation map")
        return field

    def step(self):
        """Advance the environment and every drone by one timestep."""
        self.oil_spill.update(self.dt)
        self.world_field[...] = self._sample_field()
        self.decay_drone_map_memory()
        self.update_drone_grid_map()
        self.share_drone_positions_2d_multihop(
            comm_radius=self.comm_radius, max_hops=5
        )
        self.run_consensus(comm_radius=self.comm_radius, num_rounds=self.consensus_rounds, use_estimated_pos=False,)
        self.share_patrol_message(comm_radius=self.comm_radius,max_hops=5,use_estimated_pos=False,)
        self.update_drone_contours()
        self.update_drone_positions()
        self.frame += 1
        self.time += self.dt
        return self.world_field

    @staticmethod
    def continuous_to_discrete(sim_map, x, y):
        """Map a continuous position to its containing cell index ``(i, j)``.

        This conversion does not require a running simulation, so it is
        implemented as a static utility.
        """
        try:
            x = float(x)
            y = float(y)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("position coordinates must be finite numbers") from exc

        if not np.isfinite(x) or not np.isfinite(y):
            raise ValueError("position coordinates must be finite numbers")

        x_min, x_max = sim_map.xlim
        y_min, y_max = sim_map.ylim
        if not (x_min <= x <= x_max and y_min <= y <= y_max):
            raise ValueError("position lies outside the simulation domain")

        nx, ny = sim_map.shape
        i = math.floor((x - x_min) / sim_map.dx)
        j = math.floor((y - y_min) / sim_map.dy)
        i = min(max(i, 0), nx - 1)
        j = min(max(j, 0), ny - 1)
        return i, j

    @staticmethod
    def discrete_to_continuous(sim_map, i, j):
        """Return the center ``(x_c, y_c)`` of a cell index ``(i, j)``."""
        try:
            i = operator.index(i)
            j = operator.index(j)
        except TypeError as exc:
            raise TypeError("cell indices must be integers") from exc

        nx, ny = sim_map.shape
        if not (0 <= i < nx and 0 <= j < ny):
            raise IndexError("cell index lies outside the simulation grid")

        x_min, _ = sim_map.xlim
        y_min, _ = sim_map.ylim
        x_center = x_min + (i + 0.5) * sim_map.dx
        y_center = y_min + (j + 0.5) * sim_map.dy
        return float(x_center), float(y_center)

    @property
    def drone_grid_size(self):
        """Return the size of the drone grid as a (Nx, Ny) tuple."""
        return self._drone_grid_size

    @drone_grid_size.setter
    def drone_grid_size(self, size):
        if np.isscalar(size):
            size = (int(size), int(size))
        else:
            try:
                dimensions = tuple(int(dim) for dim in size)
            except (TypeError, ValueError) as exc:
                raise ValueError("drone_grid_size must be an integer or an (Nx, Ny) pair") from exc
            if len(dimensions) == 1:
                size = (dimensions[0], dimensions[0])
            elif len(dimensions) == 2:
                size = dimensions
            else:
                raise ValueError("drone_grid_size must contain one or two dimensions")
        if any(dim < 2 for dim in size):
            raise ValueError("each drone grid dimension must be at least 2")
        self._drone_grid_size = size
