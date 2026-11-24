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
        consensus_rounds=10,
        consensus_method="metropolis",
    ):
        self.sim_map = sim_map
        self.oil_spill = oil_spill
        self.dt = float(dt)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be a finite positive number")
        self.frame = 0
        self.time = 0.0
        self.world_field = self._sample_field()
        self.drones = self.initialize_drones(num_drones)
        comm_radius = float(comm_radius)
        if not np.isfinite(comm_radius) or comm_radius < 0:
            raise ValueError("comm_radius must be a finite non-negative number")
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

    def initialize_drones(self, num_drones=5):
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
                float(np.random.uniform(x_min, x_max)),
                float(np.random.uniform(y_min, y_max)),
            )
            angle = float(np.random.uniform(0.0, 2.0 * np.pi))
            pos_vec = (float(np.cos(angle)), float(np.sin(angle)))
            drones.append(
                Drone(
                    drone_id=drone_id,
                    real_pos=position,
                    pos_vec=pos_vec,
                    oil_spill_map=self.world_field,
                    sim_map=self.sim_map,
                )
            )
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
        self.world_field = self._sample_field()
        self.update_drone_grid_map()
        self.run_consensus(
            comm_radius=self.comm_radius,
            num_rounds=self.consensus_rounds,
            use_estimated_pos=False,
        )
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
