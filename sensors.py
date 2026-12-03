import operator
from abc import ABC, abstractmethod
from simulation_engine import SimulationEngine
import numpy as np


class Sensor(ABC):
    """Base class for all sensors."""

    def __init__(self, noise: float = 0.03, rng=None) -> None:
        if noise < 0:
            raise ValueError("noise must be non-negative")
        self.noise = noise
        self.rng = rng if rng is not None else np.random.default_rng()

    @abstractmethod
    def sense(self):
        """Collect a measurement from the drone or environment."""
        raise NotImplementedError


class GPSSensor(Sensor):
    """GPS sensor that reports a noisy estimate of the real drone position."""

    def __init__(self, drone, noise: float = 0.03, rng=None) -> None:
        super().__init__(noise=noise, rng=rng)
        if drone is None:
            raise ValueError("drone cannot be None")
        self.drone = drone

    def sense(self):
        """Return the bound drone's real position with additive Gaussian noise."""
        position = np.asarray(self.drone.real_pos, dtype=float)
        noise = self.rng.normal(loc=0.0, scale=self.noise, size=position.shape)
        return position + noise


class CameraSensor(Sensor):
    """Camera sensor that returns a noisy square crop of the oil-spill map."""

    def __init__(self, drone, oil_spill_map, n: int, sim_map=None, noise: float = 0.03, rng=None) -> None:
        super().__init__(noise=noise, rng=rng)
        if drone is None:
            raise ValueError("drone cannot be None")
        if oil_spill_map is None:
            raise ValueError("oil_spill_map cannot be None")
        if isinstance(n, bool):
            raise TypeError("n must be a positive integer")
        try:
            n = operator.index(n)
        except TypeError as exc:
            raise TypeError("n must be a positive integer") from exc
        if n < 0:
            raise ValueError("n must be non-negative")

        self.drone = drone
        self.oil_spill_map = oil_spill_map
        self.n = n
        self.sim_map = sim_map
        self.last_bounds = None
        self.last_center = None

    def sense(self):
        """Return a noisy square crop centered on the drone's grid cell."""
        position = np.asarray(self.drone.real_pos, dtype=float)
        if position.shape != (2,):
            raise ValueError("drone.real_pos must contain x and y coordinates")

        if self.sim_map is None:
            raise ValueError("sim_map is required for camera position conversion")

        i_center, j_center = SimulationEngine.continuous_to_discrete(
            self.sim_map, *position
        )

        field = np.asarray(self.oil_spill_map, dtype=float)
        if field.ndim != 2:
            raise ValueError("oil_spill_map must be a two-dimensional array")
        if field.shape != self.sim_map.shape:
            raise ValueError("oil_spill_map shape must match sim_map shape")

        i_start = max(0, i_center - self.n)
        i_stop = min(field.shape[0], i_center + self.n + 1)
        j_start = max(0, j_center - self.n)
        j_stop = min(field.shape[1], j_center + self.n + 1)
        self.last_bounds = (i_start, i_stop, j_start, j_stop)
        self.last_center = (i_center, j_center)
        crop = field[i_start:i_stop, j_start:j_stop]
        noise = self.rng.normal(
            loc=0.0, scale=self.noise, size=crop.shape
        )
        return crop + noise
