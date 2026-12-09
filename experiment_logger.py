"""Utilities for recording simulation experiments and their metrics."""

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import cKDTree


class ExperimentLogger:
    """Create an experiment folder and collect time-resolved metrics."""

    def __init__(self, experiment_name, config, threshold=0.6, output_dir=None):
        if not isinstance(experiment_name, str) or not experiment_name.strip():
            raise ValueError("experiment_name must be a non-empty string")

        self.experiment_name = experiment_name.strip()
        self.output_dir = (
            Path(output_dir) if output_dir is not None
            else Path("tmp_output") / self.experiment_name
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = float(threshold)

        self.chamfer_history = []
        self.drone_chamfer_history = {}
        self.iou_history = []
        self.drone_iou_history = {}
        self.disagreement_history = []
        self.coverage_equidistance_history = []
        self.patrol_equidistance_history = []
        self.patrol_phase_history = []
        self.frames = []
        self.phase_frames = {"Mapping": 0, "Coverage": None, "Patrol": None}

        self.save_config(config)

    def save_config(self, config):
        """Save terminal arguments to config.txt."""
        config_path = self.output_dir / "config.txt"
        with config_path.open("w", encoding="utf-8") as handle:
            for key in sorted(config):
                handle.write(f"{key}={config[key]}\n")

    def record_frame(self, engine, frame=None):
        """Compute and append all frame-dependent metrics."""
        from drone import DronePhase

        frame = engine.frame if frame is None else int(frame)
        self.frames.append(frame)

        for drone in engine.drones:
            phase = DronePhase(drone.phase)
            phase_name = phase.value
            if phase_name in ("Coverage", "Patrol"):
                if self.phase_frames[phase_name] is None:
                    self.phase_frames[phase_name] = frame

        gt_field = np.asarray(engine.world_field, dtype=float)
        estimated_field = self._estimated_field(engine)

        drone_chamfers = {}
        drone_ious = {}
        for drone in engine.drones:
            drone_id = getattr(drone, "drone_id", len(drone_chamfers))
            local_map = np.asarray(drone.grid_map, dtype=float)
            drone_map = getattr(drone, "sim_map", None)
            if local_map.ndim == 2 and drone_map is not None:
                local_estimate = self._project_local_map(
                    engine, drone_map, local_map > self.threshold
                )
                drone_chamfers[drone_id] = self._chamfer_distance(
                    engine.sim_map, gt_field, local_estimate
                )
                drone_ious[drone_id] = self._iou(
                    engine.sim_map, gt_field, local_estimate
                )
        finite_drone_ious = [
            value for value in drone_ious.values() if np.isfinite(value)
        ]
        iou = (
            float(np.mean(finite_drone_ious))
            if finite_drone_ious
            else float("nan")
        )
        disagreement = self._consensus_disagreement(engine.drones)
        coverage_error, patrol_error = self._equidistance_errors(engine.drones)

        finite_drone_chamfers = [
            value for value in drone_chamfers.values() if np.isfinite(value)
        ]
        chamfer = (
            float(np.mean(finite_drone_chamfers))
            if finite_drone_chamfers else float("nan")
        )
        self.chamfer_history.append(chamfer)
        for drone_id in set(self.drone_chamfer_history) | set(drone_chamfers):
            self.drone_chamfer_history.setdefault(drone_id, [float("nan")] * (len(self.frames) - 1))
            self.drone_chamfer_history[drone_id].append(drone_chamfers.get(drone_id, float("nan")))
        for drone_id in set(self.drone_iou_history) | set(drone_ious):
            self.drone_iou_history.setdefault(drone_id, [float("nan")] * (len(self.frames) - 1))
            self.drone_iou_history[drone_id].append(drone_ious.get(drone_id, float("nan")))
        self.iou_history.append(iou)
        self.disagreement_history.append(disagreement)
        self.coverage_equidistance_history.append(coverage_error)
        self.patrol_equidistance_history.append(patrol_error)
        self.patrol_phase_history.append(
            any(getattr(getattr(drone, "phase", None), "value", getattr(drone, "phase", None)) == "Patrol"
                for drone in engine.drones)
        )

    def _estimated_field(self, engine):
        """Build an aggregate estimated concentration field on the engine grid."""
        if not engine.drones:
            return np.zeros(engine.sim_map.shape, dtype=float)

        local_maps = []
        observed_maps = []
        for drone in engine.drones:
            local_map = np.asarray(drone.grid_map, dtype=float)
            if local_map.ndim == 2:
                local_maps.append(local_map)
                counts = np.asarray(
                    getattr(drone, "_map_count", np.ones_like(local_map)), dtype=float
                )
                observed_maps.append(np.isfinite(counts) & (counts > 1e-12))

        if not local_maps:
            return np.zeros(engine.sim_map.shape, dtype=float)

        values = np.stack(local_maps, axis=0)
        observed = np.stack(observed_maps, axis=0)
        value_sum = np.sum(np.where(observed, values, 0.0), axis=0)
        observed_count = np.sum(observed, axis=0)
        mean_map = np.divide(
            value_sum, observed_count, out=np.zeros_like(value_sum), where=observed_count > 0
        )
        drone_map = getattr(engine.drones[0], "sim_map", None)
        if drone_map is None:
            return np.zeros(engine.sim_map.shape, dtype=float)
        return self._project_local_map(engine, drone_map, mean_map > self.threshold)

    @staticmethod
    def _project_local_map(engine, source_map, local_mask):
        """Project a local grid mask to the simulation grid by cell overlap."""
        local_mask = np.asarray(local_mask, dtype=bool)
        nx, ny = local_mask.shape
        sim_nx, sim_ny = engine.sim_map.shape
        result = np.zeros((sim_nx, sim_ny), dtype=float)
        sx0, sx1 = source_map.xlim
        sy0, sy1 = source_map.ylim
        tx0, tx1 = engine.sim_map.xlim
        ty0, ty1 = engine.sim_map.ylim
        sx = (sx1 - sx0) / nx
        sy = (sy1 - sy0) / ny
        tx = (tx1 - tx0) / sim_nx
        ty = (ty1 - ty0) / sim_ny

        for i, j in zip(*np.nonzero(local_mask)):
            x0, x1 = sx0 + i * sx, sx0 + (i + 1) * sx
            y0, y1 = sy0 + j * sy, sy0 + (j + 1) * sy
            i0 = max(0, int(np.floor((x0 - tx0) / tx)))
            i1 = min(sim_nx, int(np.ceil((x1 - tx0) / tx)))
            j0 = max(0, int(np.floor((y0 - ty0) / ty)))
            j1 = min(sim_ny, int(np.ceil((y1 - ty0) / ty)))
            result[i0:i1, j0:j1] = 1.0
        return result

    @staticmethod
    def _mask_boundary(mask):
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 2 or not mask.any():
            return np.zeros_like(mask, dtype=bool)
        eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
        return mask & ~eroded

    def _chamfer_distance(self, sim_map, gt_field, estimated_field):
        gt_mask = np.asarray(gt_field, dtype=float) > self.threshold
        est_mask = np.asarray(estimated_field, dtype=float) > 0.5

        gt_boundary = self._mask_boundary(gt_mask)
        est_boundary = self._mask_boundary(est_mask)
        if not gt_boundary.any() and not est_boundary.any():
            return 0.0
        if not gt_boundary.any() or not est_boundary.any():
            return float("nan")

        gt_points = self._mask_to_world_points(sim_map, gt_boundary)

        est_points = []
        nx, ny = est_boundary.shape
        for i in range(nx):
            for j in range(ny):
                if est_boundary[i, j]:
                    est_points.append(sim_map_to_point(sim_map, i, j))
        est_points = np.asarray(est_points, dtype=float)
        if len(gt_points) == 0 or len(est_points) == 0:
            return float("nan")

        gt_tree = cKDTree(gt_points)
        est_tree = cKDTree(est_points)
        est_to_gt = est_tree.query(gt_points, k=1)[0] if False else gt_tree.query(est_points, k=1)[0]
        gt_to_est = est_tree.query(gt_points, k=1)[0]
        return float((np.mean(est_to_gt) + np.mean(gt_to_est)) / 2.0)

    def _iou(self, sim_map, gt_field, estimated_field):
        gt_mask = np.asarray(gt_field, dtype=float) > self.threshold
        est_mask = np.asarray(estimated_field, dtype=bool)

        if est_mask.shape != sim_map.shape:
            est_mask = np.asarray(est_mask, dtype=bool)

        intersection = np.count_nonzero(gt_mask & est_mask)
        union = np.count_nonzero(gt_mask | est_mask)
        if union == 0:
            return 1.0
        return float(intersection / union)

    @staticmethod
    def _mask_to_world_points(sim_map, mask):
        points = []
        for i, j in zip(*np.nonzero(mask)):
            points.append(sim_map_to_point(sim_map, i, j))
        return np.asarray(points, dtype=float)

    @staticmethod
    def _consensus_disagreement(drones):
        if not drones:
            return 0.0

        maps = []
        shape = None
        for drone in drones:
            grid_map = np.asarray(drone.grid_map, dtype=float)
            if grid_map.shape != shape and shape is not None:
                continue
            shape = grid_map.shape
            maps.append(grid_map)
        if not maps:
            return 0.0

        stacked = np.stack(maps, axis=0)
        mean = np.mean(stacked, axis=0)
        return float(np.mean([
            np.linalg.norm(grid_map - mean, ord="fro")
            for grid_map in stacked
        ]))

    @staticmethod
    def _equidistance_errors(drones):
        coverage_widths = []
        patrol_gap_errors = []

        for drone in drones:
            coverage_cells = getattr(drone, "coverage_voronoi_cells", None)
            if isinstance(coverage_cells, dict):
                try:
                    coverage_widths.extend(
                        float(cell["width"])
                        for cell in coverage_cells.values()
                        if np.isfinite(float(cell["width"]))
                    )
                except (KeyError, TypeError, ValueError):
                    pass

        coverage_error = (
            float(np.std(coverage_widths)) if len(coverage_widths) >= 2 else 0.0
        )

        # Gather one valid patrol arc-position table and order it circularly.
        for drone in drones:
            arc_positions = getattr(drone, "coverage_drone_arc_positions", None)
            length = float(getattr(drone, "coverage_total_length", 0.0))
            if not isinstance(arc_positions, dict) or length <= 0 or len(arc_positions) < 2:
                continue

            positions = sorted(float(value) % length for value in arc_positions.values())
            gaps = []
            for index, position in enumerate(positions):
                previous = positions[(index - 1) % len(positions)]
                following = positions[(index + 1) % len(positions)]
                gap_behind = (position - previous) % length
                gap_ahead = (following - position) % length
                gaps.append(abs(gap_ahead - gap_behind))
            patrol_gap_errors.extend(gaps)
            break

        patrol_error = (
            float(np.mean(patrol_gap_errors)) if patrol_gap_errors else 0.0
        )
        return coverage_error, patrol_error

    def save_gifs(self, gif_paths):
        """Copy already-generated GIF files into the experiment folder."""
        saved = []
        for gif_path in gif_paths:
            if gif_path is None:
                continue
            source = Path(gif_path)
            if not source.exists():
                continue
            destination = self.output_dir / source.name
            shutil.copy2(source, destination)
            saved.append(destination)
        return saved

    def _finite_history(self, values):
        return np.asarray([
            value if np.isfinite(value) else np.nan for value in values
        ], dtype=float)

    def finalize(self, gif_paths=()):
        """Write results.txt and create the four requested metric plots."""
        self.save_gifs(gif_paths)

        chamfer = self._finite_history(self.chamfer_history)
        iou = self._finite_history(self.iou_history)
        disagreement = self._finite_history(self.disagreement_history)
        coverage = self._finite_history(self.coverage_equidistance_history)
        patrol = self._finite_history(self.patrol_equidistance_history)

        with (self.output_dir / "results.txt").open("w", encoding="utf-8") as handle:
            handle.write("Phase frames:\n")
            for phase_name in ("Mapping", "Coverage", "Patrol"):
                value = self.phase_frames[phase_name]
                handle.write(f"{phase_name}: {value if value is not None else 'not reached'}\n")
            handle.write("\nFinal metrics:\n")
            handle.write(f"Symmetric Mean Contour Distance: {self._final_value(chamfer)}\n")
            handle.write(f"Intersection over Union: {self._final_value(iou)}\n")
            handle.write(f"Consensus Disagreement: {self._final_value(disagreement)}\n")
            handle.write(f"Coverage Equidistance Std: {self._final_value(coverage)}\n")
            handle.write(f"Patrol Gap Equidistance Error: {self._final_value(patrol)}\n")
            patrol_values = patrol[np.asarray(self.patrol_phase_history, dtype=bool)]
            finite_patrol = patrol_values[np.isfinite(patrol_values)]
            patrol_mean = float(np.mean(finite_patrol)) if len(finite_patrol) else float("nan")
            handle.write(f"Patrol Gap Equidistance Error Mean During Patrol: {patrol_mean:.10g}\n")
            handle.write("\nTime histories:\n")
            for index, frame in enumerate(self.frames):
                handle.write(
                    f"frame={frame} chamfer={chamfer[index]:.10g} "
                    f"iou={iou[index]:.10g} disagreement={disagreement[index]:.10g} "
                    f"coverage_equidistance={coverage[index]:.10g} "
                    f"patrol_equidistance={patrol[index]:.10g}\n"
                )

        self._plot_chamfer()
        self._plot_iou(iou)
        self._plot_metric("Consensus Disagreement", disagreement, "disagreement.png")

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(self.frames, coverage, label="Coverage: std(Voronoi widths)")
        ax.plot(self.frames, patrol, label="Patrol: mean |gap ahead - gap behind|")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Equidistance error")
        ax.set_title("Equidistance Error")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.output_dir / "equidistance_error.png", dpi=160)
        plt.close(fig)

        return self.output_dir

    def _plot_chamfer(self):
        fig, ax = plt.subplots(figsize=(8, 5))
        for drone_id in sorted(self.drone_chamfer_history):
            values = self._finite_history(self.drone_chamfer_history[drone_id])
            ax.plot(self.frames, values, label=f"Drone {drone_id}", alpha=0.8)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Symmetric Mean Contour Distance")
        ax.set_title("Per-drone Symmetric Mean Contour Distance")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.output_dir / "chamfer_distance.png", dpi=160)
        plt.close(fig)

    def _plot_iou(self, mean_values):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(self.frames, mean_values, label="Mean", linewidth=2.5, color="black")
        for drone_id in sorted(self.drone_iou_history):
            values = self._finite_history(self.drone_iou_history[drone_id])
            ax.plot(self.frames, values, label=f"Drone {drone_id}", alpha=0.8)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Intersection over Union (IoU)")
        ax.set_title("Intersection over Union (IoU)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.output_dir / "iou.png", dpi=160)
        plt.close(fig)

    @staticmethod
    def _final_value(values):
        if len(values) == 0:
            return "nan"
        value = values[-1]
        return f"{value:.10g}" if np.isfinite(value) else "nan"

    def _plot_metric(self, title, values, filename):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(self.frames, values)
        ax.set_xlabel("Frame")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.output_dir / filename, dpi=160)
        plt.close(fig)


def sim_map_to_point(sim_map, i, j):
    """Map a grid index to its grid-cell center in continuous coordinates."""
    x_min, _ = sim_map.xlim
    y_min, _ = sim_map.ylim
    return (
        x_min + (i + 0.5) * sim_map.dx,
        y_min + (j + 0.5) * sim_map.dy,
    )
