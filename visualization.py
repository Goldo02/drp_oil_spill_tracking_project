"""Matplotlib view of the evolving oil-spill field."""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
import math
from simulation_engine import SimulationEngine


class Visualizer:
    """Display the oil field, drone positions, and camera observation areas."""

    def __init__(
        self,
        sim_map,
        initial_field,
        interactive=True,
        drones=None,
        comm_radius=4.0,
    ):
        self.sim_map = sim_map
        self.drones = list(drones or [])
        self.comm_radius = float(comm_radius)
        self.interactive = bool(interactive)
        if self.interactive:
            plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(10, 10), dpi=80)
        self.ax.set_xlim(sim_map.xlim)
        self.ax.set_ylim(sim_map.ylim)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.set_title("Oil spill evolution")
        self.image = self.ax.imshow(
            np.asarray(initial_field).T,
            extent=(*sim_map.xlim, *sim_map.ylim),
            origin="lower",
            cmap="Greys",
            vmin=0.0,
            vmax=1.0,
            interpolation="bilinear",
        )
        self.colorbar = self.fig.colorbar(self.image, ax=self.ax, fraction=0.046)
        self.colorbar.set_label("Oil concentration")
        palette = plt.get_cmap("tab10")
        self.drone_markers = []
        self.drone_arrows = []
        self.drone_labels = []
        self.sensor_boxes = []
        self.comm_circles = []
        self.border_scatters = []
        for index, _drone in enumerate(self.drones):
            color = palette(index % 10)
            marker, = self.ax.plot(
                [], [], marker="h", linestyle="None", markersize=11,
                markerfacecolor=color, markeredgecolor="black", zorder=5,
            )
            label = self.ax.text(
                0.0, 0.0, f"D{index}", fontsize=8, fontweight="bold",
                ha="left", va="bottom", color=color, zorder=6,
            )
            box = Rectangle(
                (0.0, 0.0), 0.0, 0.0, fill=False, edgecolor=color,
                linestyle="--", linewidth=1.5, zorder=4,
            )
            self.ax.add_patch(box)
            arrow = FancyArrowPatch(
                (0.0, 0.0), (0.0, 0.0), arrowstyle="-|>",
                mutation_scale=10, color=color, linewidth=1.5, zorder=8,
            )
            self.ax.add_patch(arrow)
            comm_circle = Circle(
                (0, 0),
                radius=self.comm_radius,
                fill=False,
                edgecolor=color,
                linestyle="--",
                linewidth=1.2,
                alpha=0.75,
                zorder=3,
            )
            self.ax.add_patch(comm_circle)
            border_scatter = self.ax.scatter(
                [], [],
                s=16,
                c="red",
                marker="o",
                edgecolors="darkred",
                linewidths=0.3,
                alpha=0.9,
                zorder=7,
            )
            self.drone_markers.append(marker)
            self.drone_arrows.append(arrow)
            self.drone_labels.append(label)
            self.sensor_boxes.append(box)
            self.comm_circles.append(comm_circle)
            self.border_scatters.append(border_scatter)
        self.contours = None
        self._update_contours(initial_field)
        self._update_drones()
        self.fig.tight_layout()
        self._create_drone_figure()
        if self.interactive:
            self.fig.show()
            self.drone_fig.show()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _create_drone_figure(self):
        """Create figure 2 with one phase and local-map panel per drone."""
        self.drone_fig = plt.figure(num=2, figsize=(12, 8), dpi=80)
        self.drone_fig.clear()
        self.drone_map_axes = []
        if not self.drones:
            ax = self.drone_fig.add_subplot(1, 1, 1)
            ax.axis("off")
            ax.text(0.5, 0.5, "No drones", ha="center", va="center")
            self.drone_map_images = []
        else:
            cols = int(math.ceil(math.sqrt(len(self.drones))))
            rows = int(math.ceil(len(self.drones) / cols))
            self.drone_map_images = []
            for index, drone in enumerate(self.drones):
                ax = self.drone_fig.add_subplot(rows, cols, index + 1)
                image = ax.imshow(
                    np.asarray(drone.grid_map).T,
                    extent=(*drone.sim_map.xlim, *drone.sim_map.ylim),
                    origin="lower", cmap="viridis", vmin=0.0, vmax=1.0,
                    interpolation="nearest",
                )
                ax.set_aspect("equal", adjustable="box")
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.set_title(self._drone_panel_title(drone))
                self.drone_map_axes.append(ax)
                self.drone_map_images.append(image)
            self.drone_fig.colorbar(
                self.drone_map_images[0], ax=self.drone_map_axes,
                fraction=0.025, pad=0.02, label="Mapped concentration",
            )
        self.drone_fig.suptitle("Drone status and local maps")
        self.drone_fig.tight_layout()

    @staticmethod
    def _drone_panel_title(drone):
        phase = getattr(drone.phase, "value", drone.phase)
        return f"D{drone.drone_id} — {phase}"

    def _update_drone_figure(self):
        for drone, ax, image in zip(
            self.drones, self.drone_map_axes, self.drone_map_images
        ):
            image.set_data(np.asarray(drone.grid_map).T)
            ax.set_title(self._drone_panel_title(drone))
        self.drone_fig.canvas.draw_idle()
        self.drone_fig.canvas.flush_events()

    def _update_contours(self, field):
        if self.contours is not None:
            self.contours.remove()
        levels = [level for level in (0.2, 0.5, 0.8) if np.min(field) < level < np.max(field)]
        self.contours = (
            self.ax.contour(
                self.sim_map.X,
                self.sim_map.Y,
                field,
                levels=levels,
                colors="#17324d",
                linewidths=0.8,
                alpha=0.75,
            )
            if levels
            else None
        )

    def _update_drones(self):
        arrow_length = 0.45 * min(self.sim_map.dx * self.sim_map.shape[0],
                                  self.sim_map.dy * self.sim_map.shape[1]) / 20.0
        for drone, marker, label, box, arrow in zip(
            self.drones, self.drone_markers, self.drone_labels,
            self.sensor_boxes, self.drone_arrows,
        ):
            x, y = drone.real_pos
            marker.set_data([x], [y])
            direction = np.asarray(drone.pos_vec, dtype=float)
            norm = float(np.linalg.norm(direction))
            if direction.shape == (2,) and np.all(np.isfinite(direction)) and norm > 1e-12:
                delta = direction / norm * arrow_length
                arrow.set_positions((x, y), (x + delta[0], y + delta[1]))
                arrow.set_visible(True)
            else:
                arrow.set_visible(False)
            label.set_position((x + self.sim_map.dx, y + self.sim_map.dy))
            i, j = SimulationEngine.continuous_to_discrete(self.sim_map, x, y)
            n = drone.camera_sensor.n
            bounds = (
                max(0, i - n), min(self.sim_map.shape[0], i + n + 1),
                max(0, j - n), min(self.sim_map.shape[1], j + n + 1),
            )
            i_start, i_stop, j_start, j_stop = bounds
            x0 = self.sim_map.xlim[0] + i_start * self.sim_map.dx
            y0 = self.sim_map.ylim[0] + j_start * self.sim_map.dy
            box.set_bounds(
                x0, y0,
                (i_stop - i_start) * self.sim_map.dx,
                (j_stop - j_start) * self.sim_map.dy,
            )

        for drone, comm_circle in zip(self.drones, self.comm_circles):
            comm_circle.center = drone.real_pos

        for drone, border_scatter in zip(self.drones, self.border_scatters):
            border_points = drone.get_border_points()
            if len(border_points) == 0:
                border_scatter.set_offsets(np.empty((0, 2), dtype=float))
                continue

            drone_position = np.asarray(drone.real_pos, dtype=float)
            distances = np.linalg.norm(border_points - drone_position, axis=1)
            nearest_count = min(10, len(border_points))
            nearest_indices = np.argsort(distances)[:nearest_count]
            border_scatter.set_offsets(border_points[nearest_indices])

    def update(self, field, frame, time, drones=None):
        """Refresh the image and title for the current simulation state."""
        if drones is not None and list(drones) != self.drones:
            self.drones = list(drones)
            # The engine normally keeps a fixed fleet; support replacement by
            # rebuilding the visualizer to avoid stale artist counts.
            for artist in [
                *self.drone_markers,
                *self.drone_arrows,
                *self.drone_labels,
                *self.sensor_boxes,
                *self.comm_circles,
                *self.border_scatters,
            ]:
                artist.remove()
            self.drone_markers.clear()
            self.drone_arrows.clear()
            self.drone_labels.clear()
            self.sensor_boxes.clear()
            self.comm_circles.clear()
            self.border_scatters.clear()
            palette = plt.get_cmap("tab10")
            for index, _drone in enumerate(self.drones):
                color = palette(index % 10)
                marker, = self.ax.plot([], [], marker="h", linestyle="None", markersize=11,
                                       markerfacecolor=color, markeredgecolor="black", zorder=5)
                label = self.ax.text(0, 0, f"D{index}", fontsize=8, fontweight="bold",
                                     ha="left", va="bottom", color=color, zorder=6)
                box = Rectangle((0, 0), 0, 0, fill=False, edgecolor=color,
                                linestyle="--", linewidth=1.5, zorder=4)
                self.ax.add_patch(box)
                arrow = FancyArrowPatch(
                    (0.0, 0.0), (0.0, 0.0), arrowstyle="-|>",
                    mutation_scale=10, color=color, linewidth=1.5, zorder=8,
                )
                self.ax.add_patch(arrow)
                comm_circle = Circle(
                    (0, 0),
                    radius=self.comm_radius,
                    fill=False,
                    edgecolor=color,
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.75,
                    zorder=3,
                )
                self.ax.add_patch(comm_circle)
                border_scatter = self.ax.scatter(
                    [], [],
                    s=16,
                    c="red",
                    marker="o",
                    edgecolors="darkred",
                    linewidths=0.3,
                    alpha=0.9,
                    zorder=7,
                )
                self.drone_markers.append(marker)
                self.drone_arrows.append(arrow)
                self.drone_labels.append(label)
                self.sensor_boxes.append(box)
                self.comm_circles.append(comm_circle)
                self.border_scatters.append(border_scatter)
            self._create_drone_figure()
        self._update_drones()
        self._update_drone_figure()
        self.image.set_data(np.asarray(field).T)
        self.ax.set_title(f"Oil spill evolution — frame {frame}, t={time:.2f}")
        self._update_contours(field)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        if self.interactive:
            plt.pause(0.001)

    def capture_frame(self):
        """Return the current rendered view as an RGB image."""
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()

    def capture_drone_frame(self):
        """Return the current rendered debugging figure as an RGB image."""
        self.drone_fig.canvas.draw()
        return np.asarray(self.drone_fig.canvas.buffer_rgba())[:, :, :3].copy()

    @staticmethod
    def save_gif(frames, output_path, fps=10):
        """Write captured RGB frames to an animated GIF."""
        try:
            from PIL import Image
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("GIF export requires Pillow.") from exc

        if not frames:
            raise ValueError("At least one frame is required to create a GIF")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        images = [Image.fromarray(frame) for frame in frames]
        images[0].save(
            output_path,
            save_all=True,
            append_images=images[1:],
            duration=max(1, int(round(1000.0 / float(fps)))),
            loop=0,
            optimize=False,
        )
        return output_path

    @staticmethod
    def is_open(fig):
        return plt.fignum_exists(fig.number)

    @staticmethod
    def close(interactive=True):
        if interactive:
            plt.ioff()
            plt.show()
        else:
            plt.close("all")
