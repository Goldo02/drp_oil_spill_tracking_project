"""Matplotlib view of the evolving oil-spill field."""

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
from pathlib import Path
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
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
        show_camera_border_points=True,
        show_border_comparison=False,
    ):
        self.sim_map = sim_map
        self.drones = list(drones or [])
        self.comm_radius = float(comm_radius)
        self.show_camera_border_points = bool(show_camera_border_points)
        self.show_border_comparison = bool(show_border_comparison)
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
        self._create_border_comparison_figure(initial_field >= 0.6)
        # Figure 3 diagnostics are temporarily disabled.
        # self._create_dfs_figure()
        if self.interactive:
            self.fig.show()
            self.drone_fig.show()
            if self.show_border_comparison:
                self.border_comparison_fig.show()
            # self.dfs_fig.show()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _create_drone_figure(self):
        """Create figure 2 with one phase, local-map, and status row per drone."""
        self.drone_fig = plt.figure(num=2, figsize=(18, 9), dpi=80)
        self.drone_fig.clear()
        self.drone_map_axes = []
        self.drone_contour_axes = []
        self.drone_contour_lines = []
        self.drone_coverage_axes = []
        self.drone_coverage_markers = []
        self.drone_gps_markers = []
        self.drone_camera_boxes = []
        self.drone_sensor_axes = []
        self.drone_sensor_images = []
        self.drone_status_axes = []
        self.drone_border_indicators = []
        self.drone_border_labels = []
        if not self.drones:
            ax = self.drone_fig.add_subplot(1, 1, 1)
            ax.axis("off")
            ax.text(0.5, 0.5, "No drones", ha="center", va="center")
            self.drone_map_images = []
        else:
            cols = int(math.ceil(math.sqrt(len(self.drones))))
            rows = int(math.ceil(len(self.drones) / cols))
            self.drone_map_images = []
            phases = [getattr(drone.phase, "value", drone.phase) for drone in self.drones]
            contour_rows = [
                any(
                    phases[index] in ("Coverage", "Patrol")
                    for index in range(row * cols, min((row + 1) * cols, len(phases)))
                )
                for row in range(rows)
            ]
            row_heights = [
                ratio
                for row in range(rows)
                for ratio in (10, 3 if contour_rows[row] else 0.15, 1)
            ]

            outer = GridSpec(
                1, 2, figure=self.drone_fig,
                width_ratios=[18, 1],
                left=0.05, right=0.97, bottom=0.06, top=0.91,
                wspace=0.08,
            )
            inner = GridSpecFromSubplotSpec(
                rows * 3, cols * 3 + (cols - 1),
                subplot_spec=outer[0, 0],
                height_ratios=row_heights,
                hspace=0.35,
                wspace=0.55,
            )

            for index, drone in enumerate(self.drones):
                row = (index // cols) * 3
                col = (index % cols) * 4

                contour_ax = self.drone_fig.add_subplot(inner[row, col])
                contour_ax.set_xlim(drone.sim_map.xlim)
                contour_ax.set_ylim(drone.sim_map.ylim)
                contour_ax.set_aspect("equal", adjustable="box")
                contour_ax.set_xlabel("x")
                contour_ax.set_ylabel("y")
                contour_ax.set_title(
                    f"D{drone.drone_id}: bordo estratto", fontsize=8.5, pad=8
                )
                contour_line, = contour_ax.plot([], [], "-o", markersize=2.5)

                ax = self.drone_fig.add_subplot(inner[row, col + 1])
                image = ax.imshow(
                    np.asarray(drone.grid_map).T,
                    extent=(*drone.sim_map.xlim, *drone.sim_map.ylim),
                    origin="lower", cmap="viridis", vmin=0.0, vmax=1.0,
                    interpolation="nearest",
                )
                ax.set_aspect("equal", adjustable="box")
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.set_title(self._drone_panel_title(drone), fontsize=8.5, pad=8)
                gps_marker, = ax.plot(
                    [], [], marker="x", linestyle="None", color="black",
                    markersize=5, markeredgewidth=1.2, zorder=10,
                    label="Posizione GPS stimata",
                )
                camera_box = Rectangle(
                    (0.0, 0.0), 0.0, 0.0,
                    fill=False, edgecolor="black", linestyle="--",
                    linewidth=1.0, zorder=9,
                )
                ax.add_patch(camera_box)

                sensor_ax = self.drone_fig.add_subplot(inner[row, col + 2])
                sensor_image = sensor_ax.imshow(
                    np.asarray(getattr(drone, "grid_image", np.zeros((1, 1)))).T,
                    origin="lower", cmap="viridis", vmin=0.0, vmax=1.0,
                    interpolation="nearest",
                )
                sensor_image.set_extent(
                    (-0.5, sensor_image.get_array().shape[1] - 0.5,
                     -0.5, sensor_image.get_array().shape[0] - 0.5)
                )
                sensor_ax.set_aspect("equal", adjustable="box")
                sensor_ax.set_xlabel("pixel x")
                sensor_ax.set_ylabel("pixel y")
                sensor_ax.set_title(
                    f"D{drone.drone_id}: lettura sensore", fontsize=8.5, pad=8
                )

                coverage_ax = self.drone_fig.add_subplot(
                    inner[row + 1, col:col + 3]
                )
                phase = getattr(drone.phase, "value", drone.phase)
                coverage_ax.set_visible(phase in ("Coverage", "Patrol"))
                coverage_ax.set_ylim(-0.5, 0.5)
                coverage_ax.set_yticks([])
                coverage_ax.set_xlabel("Curvilinear abscissa", fontsize=8)
                coverage_ax.set_title("Coverage position", fontsize=9, pad=2)
                coverage_ax.grid(axis="x", alpha=0.3)
                coverage_marker, = coverage_ax.plot(
                    [], [], marker="x", linestyle="None", color="red",
                    markersize=8, markeredgewidth=2,
                )

                status_ax = self.drone_fig.add_subplot(
                    inner[row + 2, col:col + 3]
                )
                status_ax.set_xlim(0, 1)
                status_ax.set_ylim(0, 1)
                status_ax.axis("off")

                indicator = Rectangle(
                    (0.34, 0.18), 0.08, 0.64,
                    transform=status_ax.transAxes,
                    facecolor="red",
                    edgecolor="darkred",
                    linewidth=1.0,
                    clip_on=False,
                )
                status_ax.add_patch(indicator)
                status_label = status_ax.text(
                    0.46, 0.50, "Border open",
                    transform=status_ax.transAxes,
                    ha="left", va="center",
                    fontsize=9,
                    clip_on=False,
                )

                self.drone_map_axes.append(ax)
                self.drone_contour_axes.append(contour_ax)
                self.drone_contour_lines.append(contour_line)
                self.drone_gps_markers.append(gps_marker)
                self.drone_camera_boxes.append(camera_box)
                self.drone_sensor_axes.append(sensor_ax)
                self.drone_sensor_images.append(sensor_image)
                self.drone_coverage_axes.append(coverage_ax)
                self.drone_coverage_markers.append(coverage_marker)
                self.drone_status_axes.append(status_ax)
                self.drone_border_indicators.append(indicator)
                self.drone_border_labels.append(status_label)
                self.drone_map_images.append(image)

            cax = self.drone_fig.add_subplot(outer[0, 1])
            self.drone_fig.colorbar(
                self.drone_map_images[0], cax=cax,
                label="Mapped concentration",
            )
        self.drone_fig.suptitle("Drone status and local maps", y=0.98)
        self.drone_fig.tight_layout()
        self._drone_layout_signature = tuple(
            getattr(drone.phase, "value", drone.phase) in ("Coverage", "Patrol")
            for drone in self.drones
        )

    def _create_border_comparison_figure(self, ground_truth_mask):
        """Show the ground-truth boundary against the fleet's merged border."""
        if self.interactive and self.show_border_comparison:
            self.border_comparison_fig, self.border_comparison_ax = plt.subplots(
                figsize=(8, 8), dpi=80
            )
        else:
            # Keep the recorded comparison out of pyplot's GUI manager. In
            # interactive mode, plt.pause() can otherwise display every
            # registered figure even when its Figure.show() was never called.
            self.border_comparison_fig = Figure(figsize=(8, 8), dpi=80)
            FigureCanvasAgg(self.border_comparison_fig)
            self.border_comparison_ax = self.border_comparison_fig.add_subplot(1, 1, 1)
        ax = self.border_comparison_ax
        ax.set_xlim(self.sim_map.xlim)
        ax.set_ylim(self.sim_map.ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Ground truth e bordo unito dei robot")
        ax.plot([], [], color="blue", linestyle="--", label="Ground truth")
        ax.plot([], [], color="blue", linestyle="-", label="Unione bordi robot")
        ax.legend(loc="upper right")
        self.ground_truth_contours = None
        self.robot_union_contours = None
        self._update_border_comparison(ground_truth_mask)
        self.border_comparison_fig.tight_layout()

    def _update_border_comparison(self, ground_truth_mask):
        """Refresh both outlines on the dedicated comparison figure."""
        if self.ground_truth_contours is not None:
            self.ground_truth_contours.remove()
        if self.robot_union_contours is not None:
            self.robot_union_contours.remove()
        truth = np.asarray(ground_truth_mask, dtype=float)
        self.ground_truth_contours = self.border_comparison_ax.contour(
            self.sim_map.X, self.sim_map.Y, truth,
            levels=[0.5], colors="blue", linestyles="--", linewidths=1.6,
        ) if np.min(truth) < 0.5 < np.max(truth) else None
        if self.drones:
            union = np.zeros(self.drones[0].get_border_mask().shape, dtype=bool)
            for drone in self.drones:
                union |= drone.get_border_mask()
            robot_map = self.drones[0].sim_map
            union = union.astype(float)
            self.robot_union_contours = self.border_comparison_ax.contour(
                robot_map.X, robot_map.Y, union,
                levels=[0.5], colors="blue", linestyles="-", linewidths=1.6,
            ) if np.min(union) < 0.5 < np.max(union) else None
        else:
            self.robot_union_contours = None

    def _create_dfs_figure(self):
        """Create figure 3 with the masks used by each drone's border DFS."""
        self.dfs_fig = plt.figure(num=3, figsize=(12, 8), dpi=80)
        self.dfs_fig.clear()
        self.dfs_axes = []
        self.dfs_oil_images = []
        self.dfs_result_images = []
        if not self.drones:
            ax = self.dfs_fig.add_subplot(1, 1, 1)
            ax.axis("off")
            ax.text(0.5, 0.5, "No drones", ha="center", va="center")
        else:
            cols = 2 * int(math.ceil(math.sqrt(len(self.drones))))
            rows = int(math.ceil(len(self.drones) / (cols // 2)))
            for index, drone in enumerate(self.drones):
                row = index // (cols // 2)
                col = (index % (cols // 2)) * 2
                debug = drone.get_border_dfs_debug()
                oil_ax = self.dfs_fig.add_subplot(rows, cols, row * cols + col + 1)
                oil_image = oil_ax.imshow(
                    self._dfs_oil_border_rgb(debug).transpose(1, 0, 2),
                    origin="lower", interpolation="nearest",
                )
                oil_ax.set_title(f"D{drone.drone_id}: oil mask + border")
                oil_ax.set_xlabel("column index j")
                oil_ax.set_ylabel("row index i")
                dfs_ax = self.dfs_fig.add_subplot(rows, cols, row * cols + col + 2)
                dfs_image = dfs_ax.imshow(
                    self._dfs_result_rgb(debug).transpose(1, 0, 2),
                    origin="lower", interpolation="nearest",
                )
                dfs_ax.set_title(f"D{drone.drone_id}: DFS result")
                dfs_ax.set_xlabel("column index j")
                dfs_ax.set_ylabel("row index i")
                self.dfs_axes.append((oil_ax, dfs_ax))
                self.dfs_oil_images.append(oil_image)
                self.dfs_result_images.append(dfs_image)
        self.dfs_fig.suptitle(
            "Figure 3 — left: dark = unknown, gray = observed water, green = oil, red = border; "
            "right: blue = DFS reachable, yellow = counted enclosed", y=0.98
        )
        self.dfs_fig.tight_layout()

    @staticmethod
    def _dfs_oil_border_rgb(debug):
        """Show observed water, oil, unknown cells, and detected border."""
        rgb = np.zeros((*debug["border"].shape, 3), dtype=float)
        rgb[debug["observed"] & ~debug["oil"]] = (0.22, 0.25, 0.29)
        rgb[debug["oil"]] = (0.12, 0.65, 0.20)
        rgb[debug["border"]] = (1.0, 0.12, 0.12)
        return rgb

    @staticmethod
    def _dfs_result_rgb(debug):
        """Show reachable and enclosed cells from the border DFS."""
        rgb = np.zeros((*debug["border"].shape, 3), dtype=float)
        rgb[debug["border"]] = (1.0, 0.12, 0.12)
        rgb[debug["visited"] & ~debug["border"]] = (0.12, 0.35, 1.0)
        rgb[debug["counted"]] = (1.0, 0.82, 0.05)
        return rgb

    @staticmethod
    def _drone_panel_title(drone):
        phase = getattr(drone.phase, "value", drone.phase)
        return f"D{drone.drone_id} — {phase}"

    def _update_drone_figure(self):
        layout_signature = tuple(
            getattr(drone.phase, "value", drone.phase) in ("Coverage", "Patrol")
            for drone in self.drones
        )
        if layout_signature != getattr(self, "_drone_layout_signature", None):
            self._create_drone_figure()

        for (drone, contour_ax, contour_line, ax, image, gps_marker, camera_box,
             sensor_ax, sensor_image,
             indicator, status_label, coverage_ax, coverage_marker) in zip(
            self.drones,
            self.drone_contour_axes,
            self.drone_contour_lines,
            self.drone_map_axes,
            self.drone_map_images,
            self.drone_gps_markers,
            self.drone_camera_boxes,
            self.drone_sensor_axes,
            self.drone_sensor_images,
            self.drone_border_indicators,
            self.drone_border_labels,
            self.drone_coverage_axes,
            self.drone_coverage_markers,
        ):
            contour = np.asarray(
                getattr(drone, "coverage_contour", np.empty((0, 2))), dtype=float
            )
            if contour.ndim == 2 and contour.shape[1] == 2 and len(contour):
                ordered = np.vstack((contour, contour[0]))
                contour_line.set_data(ordered[:, 0], ordered[:, 1])
                contour_line.set_linestyle("-")
                contour_line.set_marker("o")
            else:
                debug = drone.get_border_dfs_debug()
                border_indices = np.argwhere(debug["border"])
                if len(border_indices):
                    border_points = np.column_stack((
                        drone.sim_map.xlim[0]
                        + (border_indices[:, 0] + 0.5) * drone.sim_map.dx,
                        drone.sim_map.ylim[0]
                        + (border_indices[:, 1] + 0.5) * drone.sim_map.dy,
                    ))
                    contour_line.set_data(border_points[:, 0], border_points[:, 1])
                else:
                    contour_line.set_data([], [])
                contour_line.set_linestyle("None")
                contour_line.set_marker("o")
            contour_ax.set_title(f"D{drone.drone_id}: bordo rilevato", pad=8)

            image.set_data(np.asarray(drone.grid_map).T)
            ax.set_title(self._drone_panel_title(drone))
            estimated_pos = np.asarray(getattr(drone, "estimated_pos", ()), dtype=float)
            if estimated_pos.shape == (2,) and np.all(np.isfinite(estimated_pos)):
                gps_marker.set_data([estimated_pos[0]], [estimated_pos[1]])
                camera = drone.camera_sensor
                bounds = getattr(camera, "last_bounds", None)
                center = getattr(camera, "last_center", None)
                dx = float(getattr(drone, "source_dx", 0.0) or 0.0)
                dy = float(getattr(drone, "source_dy", 0.0) or 0.0)
                if bounds is not None and center is not None and dx > 0 and dy > 0:
                    i_start, i_stop, j_start, j_stop = bounds
                    i_center, j_center = center
                    x0 = estimated_pos[0] + (i_start - i_center - 0.5) * dx
                    y0 = estimated_pos[1] + (j_start - j_center - 0.5) * dy
                    width = (i_stop - i_start) * dx
                    height = (j_stop - j_start) * dy
                    camera_box.set_bounds(x0, y0, width, height)
                    camera_box.set_visible(width > 0 and height > 0)
                else:
                    camera_box.set_visible(False)
            else:
                gps_marker.set_data([], [])
                camera_box.set_visible(False)

            sensor_reading = np.asarray(
                getattr(drone, "grid_image", np.zeros((1, 1))), dtype=float
            )
            if sensor_reading.ndim == 2 and sensor_reading.size:
                sensor_image.set_data(sensor_reading.T)
                sensor_image.set_extent(
                    (-0.5, sensor_reading.shape[0] - 0.5,
                     -0.5, sensor_reading.shape[1] - 0.5)
                )
                sensor_ax.set_title(
                    f"D{drone.drone_id}: lettura sensore ({sensor_reading.shape[1]}×{sensor_reading.shape[0]})",
                    pad=8,
                )

            border_closed = drone.is_border_close()
            indicator.set_facecolor("green" if border_closed else "red")
            indicator.set_edgecolor("darkgreen" if border_closed else "darkred")
            status_label.set_text("Border closed" if border_closed else "Border open")

            length = float(getattr(drone, "coverage_total_length", 0.0) or 0.0)
            contour = np.asarray(
                getattr(drone, "coverage_contour", np.empty((0, 2))), dtype=float
            )
            s_nodes = np.asarray(
                getattr(drone, "coverage_cumulative_arclength", np.empty(0)),
                dtype=float,
            )
            cells = getattr(drone, "coverage_voronoi_cells", {}) or {}
            arc_positions = getattr(drone, "coverage_drone_arc_positions", {}) or {}
            phase = getattr(drone.phase, "value", drone.phase)
            show_contour_panel = phase in ("Coverage", "Patrol")
            coverage_ax.set_visible(show_contour_panel)
            coverage_ax.clear()
            coverage_ax.set_ylim(-0.5, 0.5)
            coverage_ax.set_yticks([])
            coverage_ax.set_xlabel("Curvilinear abscissa", fontsize=8)
            coverage_ax.set_title("Coverage position", fontsize=9, pad=2)
            coverage_ax.grid(axis="x", alpha=0.3)
            if show_contour_panel and length > 0:
                coverage_ax.set_xlim(0.0, length)
                palette = plt.get_cmap("tab10")
                if cells and phase == "Coverage":
                    for cell_id, cell in cells.items():
                        left, right = (float(v) % length for v in cell["bounds"])
                        color = palette(int(cell_id) % 10)
                        intervals = (
                            [(left, right)] if left <= right
                            else [(left, length), (0.0, right)]
                        )
                        for start, end in intervals:
                            if end - start > 1e-12:
                                coverage_ax.plot(
                                    [start, end], [0.0, 0.0],
                                    color=color, linewidth=5, solid_capstyle="butt",
                                )
                else:
                    coverage_ax.plot([0.0, length], [0.0, 0.0], color="black", linewidth=2)
                project = getattr(drone, "point_to_arc_length", None)
                position = np.asarray(drone.estimated_pos, dtype=float)
                if (callable(project) and contour.ndim == 2 and contour.shape[1] == 2
                        and len(contour) and s_nodes.shape == (len(contour),)
                        and position.shape == (2,) and np.all(np.isfinite(position))):
                    own_s, _ = project(position, contour, s_nodes)
                    arc_positions = dict(arc_positions)
                    arc_positions[drone.drone_id] = own_s % length
                    legend_handles = []
                    for marker_id, arc_s in arc_positions.items():
                        marker_color = palette(int(marker_id) % 10)
                        coverage_ax.plot(
                            [float(arc_s) % length], [0.0], marker="*",
                            linestyle="None", markersize=13 if marker_id == drone.drone_id else 10,
                            markerfacecolor=(marker_color if marker_id == drone.drone_id else "none"),
                            markeredgecolor=("black" if marker_id == drone.drone_id else marker_color),
                            markeredgewidth=2 if marker_id == drone.drone_id else 1.5,
                            zorder=5 if marker_id == drone.drone_id else 4,
                        )
                        legend_handles.append(
                            plt.Line2D(
                                [], [], marker="*", linestyle="None",
                                markerfacecolor=(marker_color if marker_id == drone.drone_id else "none"),
                                markeredgecolor=("black" if marker_id == drone.drone_id else marker_color),
                                markersize=9, label=f"D{marker_id}"
                                + (" (corrente)" if marker_id == drone.drone_id else ""),
                            )
                        )
                    if legend_handles:
                        coverage_ax.legend(
                            handles=legend_handles, loc="upper center",
                            bbox_to_anchor=(0.5, 0.98), ncol=min(len(legend_handles), 4),
                            fontsize=7, frameon=False, borderaxespad=0.0,
                        )
                else:
                    coverage_marker.set_data([], [])
            else:
                coverage_ax.set_xlim(0.0, max(length, 1.0))
                coverage_marker.set_data([], [])

        # Figure 3 diagnostics are temporarily disabled.
        # for drone, axes, oil_image, dfs_image in zip(
        #     self.drones, self.dfs_axes, self.dfs_oil_images, self.dfs_result_images
        # ):
        #     debug = drone.get_border_dfs_debug()
        #     oil_image.set_data(self._dfs_oil_border_rgb(debug).transpose(1, 0, 2))
        #     dfs_image.set_data(self._dfs_result_rgb(debug).transpose(1, 0, 2))
        #     axes[0].set_title(f"D{drone.drone_id}: oil mask + border")
        #     axes[1].set_title(
        #         f"D{drone.drone_id}: enclosed internal cells = {debug['count']}"
        #     )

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
            if not self.show_camera_border_points:
                border_scatter.set_offsets(np.empty((0, 2), dtype=float))
                continue
            border_mask = drone.get_border_mask()
            border_indices = np.argwhere(border_mask)
            camera = drone.camera_sensor
            bounds = getattr(camera, "last_bounds", None)
            center = getattr(camera, "last_center", None)
            estimated_pos = np.asarray(
                getattr(drone, "estimated_pos", ()), dtype=float
            )
            dx = float(getattr(drone, "source_dx", 0.0) or 0.0)
            dy = float(getattr(drone, "source_dy", 0.0) or 0.0)
            if (not len(border_indices) or bounds is None or center is None
                    or estimated_pos.shape != (2,) or not np.all(np.isfinite(estimated_pos))
                    or dx <= 0 or dy <= 0):
                border_scatter.set_offsets(np.empty((0, 2), dtype=float))
                continue

            i_start, i_stop, j_start, j_stop = bounds
            i_center, j_center = center
            camera_x_min = estimated_pos[0] + (i_start - i_center - 0.5) * dx
            camera_x_max = estimated_pos[0] + (i_stop - 1 - i_center + 0.5) * dx
            camera_y_min = estimated_pos[1] + (j_start - j_center - 0.5) * dy
            camera_y_max = estimated_pos[1] + (j_stop - 1 - j_center + 0.5) * dy

            border_points = np.column_stack((
                drone.sim_map.xlim[0] + (border_indices[:, 0] + 0.5) * drone.sim_map.dx,
                drone.sim_map.ylim[0] + (border_indices[:, 1] + 0.5) * drone.sim_map.dy,
            ))
            in_camera = (
                (border_points[:, 0] >= camera_x_min)
                & (border_points[:, 0] <= camera_x_max)
                & (border_points[:, 1] >= camera_y_min)
                & (border_points[:, 1] <= camera_y_max)
            )
            border_scatter.set_offsets(border_points[in_camera])

    def update(self, field, frame, time, drones=None, ground_truth_mask=None):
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
            # self._create_dfs_figure()
        self._update_drones()
        self._update_drone_figure()
        self.image.set_data(np.asarray(field).T)
        self.ax.set_title(f"Oil spill evolution — frame {frame}, t={time:.2f}")
        self._update_contours(field)
        if ground_truth_mask is None:
            ground_truth_mask = np.asarray(field) >= 0.5
        self._update_border_comparison(ground_truth_mask)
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

    def capture_border_comparison_frame(self):
        """Return the rendered ground-truth versus fleet-border view."""
        self.border_comparison_fig.canvas.draw()
        return np.asarray(
            self.border_comparison_fig.canvas.buffer_rgba()
        )[:, :, :3].copy()

    # Figure 3 recording is disabled together with its display.
    # def capture_dfs_frame(self):
    #     """Return the current DFS diagnostic figure as an RGB image."""
    #     self.dfs_fig.canvas.draw()
    #     return np.asarray(self.dfs_fig.canvas.buffer_rgba())[:, :, :3].copy()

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
