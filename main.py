"""Run a visual, drone-free oil-spill evolution simulation."""

import argparse
import random
from pathlib import Path

import numpy as np

from environment import CircleOilSpill, SimulationMap, SmoothedPolygonOilSpill
from simulation_engine import SimulationEngine


def build_simulation(args):
    """Create the spatial domain, spill model, and environment engine."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    domain = args.domain
    grid_shape = (args.grid_size[0], args.grid_size[0]) if len(args.grid_size) == 1 else tuple(args.grid_size)
    sim_map = SimulationMap(
        xlim=(domain[0], domain[1]),
        ylim=(domain[2], domain[3]),
        grid_size=grid_shape,
    )

    drift_velocity = (0.0, 0.0)
    if args.dynamic_move is not None:
        angle = np.random.uniform(0.0, 2.0 * np.pi)
        drift_velocity = args.dynamic_move * np.array(
            [np.cos(angle), np.sin(angle)], dtype=float
        )

    if args.oil_shape == "circle":
        spill = CircleOilSpill(
            x0=args.center_x,
            y0=args.center_y,
            radius=args.radius,
            sigma=args.sigma,
            drift_velocity=drift_velocity,
            expansion_speed=args.dynamic_expand or 0.0,
        )
    else:
        spill = SmoothedPolygonOilSpill(
            sim_map.X,
            sim_map.Y,
            n_vertices=args.polygon_vertices,
            r0=args.radius,
            smoothness=args.smoothness,
            x0=args.center_x,
            y0=args.center_y,
            seed=args.seed,
            continuous=args.polygon_continuous,
            drift_velocity=drift_velocity,
            expansion_speed=args.dynamic_expand or 0.0,
        )

    return sim_map, spill, SimulationEngine(
        sim_map,
        spill,
        dt=args.dt,
        num_drones=args.num_drones,
        comm_radius=args.comm_radius,
        consensus_rounds=args.consensus_rounds,
        consensus_method=args.consensus_method,
        std_gps_noise=args.std_gps_noise,
        std_camera_noise=args.std_camera_noise,
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Visualize the evolution of an oil spill without drones."
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Accepted for compatibility; interactive visualization is the default.",
    )
    parser.add_argument("--oil-shape", choices=("circle", "smoothed_polygon"), default="smoothed_polygon")
    parser.add_argument("--frames", type=int, default=500, help="Number of simulation steps.")
    parser.add_argument(
        "--domain",
        type=float,
        nargs=4,
        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
        default=(-7.0, 7.0, -7.0, 7.0),
        help="Continuous domain limits for x and y (default: -7 7 -7 7).",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        nargs="+",
        default=[500],
        metavar="N",
        help="Matrix size: one value for N×N, or two values NX NY.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--center-x", type=float, default=0.0)
    parser.add_argument("--center-y", type=float, default=0.0)
    parser.add_argument("--radius", type=float, default=2.5)
    parser.add_argument("--sigma", type=float, default=0.5, help="Circular spill edge softness.")
    parser.add_argument("--polygon-vertices", type=int, default=36)
    parser.add_argument("--smoothness", type=float, default=0.2)
    parser.add_argument("--polygon-continuous", action="store_true")
    parser.add_argument(
        "--dynamic-move",
        "--dynamic_move",
        dest="dynamic_move",
        type=float,
        default=None,
        help="Drift speed in world units per timestep.",
    )
    parser.add_argument(
        "--dynamic-expand",
        "--dynamic_expand",
        dest="dynamic_expand",
        type=float,
        default=0.0,
        help="Expansion speed in world units per timestep.",
    )
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument(
        "--num-drones",
        "--num_drones",
        dest="num_drones",
        type=int,
        default=5,
        help="Numero di droni nella simulazione (default: 5).",
    )
    parser.add_argument(
        "--comm-radius",
        "--comm_radius",
        dest="comm_radius",
        type=float,
        default=5.0,
        help="Raggio di comunicazione dei droni (default: 5.0).",
    )
    parser.add_argument(
        "--consensus-method",
        choices=("uniform", "metropolis"),
        default="metropolis",
        help="Consensus weighting method used by each drone (default: metropolis).",
    )
    parser.add_argument(
        "--consensus-rounds",
        "--consensus_rounds",
        dest="consensus_rounds",
        type=int,
        default=10,
        help="Numero di round di consenso per ogni step (default: 10).",
    )
    parser.add_argument("--delay", type=float, default=0.00, help="Seconds between displayed frames.")
    parser.add_argument(
        "--hide-camera-border-points",
        action="store_true",
        help="Hide per-drone camera border points in Figure 1.",
    )
    parser.add_argument("--headless", action="store_true", help="Run without a window and save the final field.")
    parser.add_argument("--output", default="oil_spill_final.png", help="Headless output image path.")
    parser.add_argument(
        "--gif-output",
        default="tmp_output/oil_spill_simulation.gif",
        help="Path of the recorded simulation GIF.",
    )
    parser.add_argument("--gif-fps", type=float, default=10.0)
    parser.add_argument("--gif-stride", type=int, default=1, help="Record every Nth simulation frame.")
    parser.add_argument(
        "--std-gps-noise",
        "--std_gps_noise",
        dest="std_gps_noise",
        type=float,
        default=0.03,
        help="Deviazione standard del rumore GPS (default: 0.03).",
    )
    parser.add_argument(
        "--std-camera-noise",
        "--std_camera_noise",
        dest="std_camera_noise",
        type=float,
        default=0.03,
        help="Deviazione standard del rumore camera (default: 0.03).",
    )
    parser.add_argument(
        "--experiment-name",
        "--experiment_name",
        dest="experiment_name",
        type=str,
        default="experiment",
        help="Nome identificativo dell'esperimento (default: experiment).",
    )
    return parser


def run(args):
    if args.frames < 0:
        raise ValueError("frames must be non-negative")
    if len(args.grid_size) not in (1, 2):
        raise ValueError("grid-size must contain one value N or two values NX NY")
    nx, ny = (args.grid_size[0],) * 2 if len(args.grid_size) == 1 else args.grid_size
    if nx < 2 or ny < 2:
        raise ValueError("each grid dimension must be at least 2")
    if args.domain[0] >= args.domain[1] or args.domain[2] >= args.domain[3]:
        raise ValueError("domain bounds must satisfy min < max on both axes")
    if args.dynamic_move is not None and args.dynamic_move < 0.0:
        raise ValueError("dynamic-move must be non-negative")
    if args.dynamic_expand < 0.0:
        raise ValueError("dynamic-expand must be non-negative")
    if args.num_drones < 0:
        raise ValueError("num-drones must be non-negative")
    if args.consensus_rounds < 0:
        raise ValueError("consensus-rounds must be non-negative")
    if args.delay < 0.0:
        raise ValueError("delay must be non-negative")
    if args.gif_fps <= 0.0:
        raise ValueError("gif-fps must be positive")
    if args.gif_stride < 1:
        raise ValueError("gif-stride must be at least 1")
    if not np.isfinite(args.comm_radius) or args.comm_radius < 0.0:
        raise ValueError("comm-radius must be a finite non-negative number")
    if not np.isfinite(args.std_gps_noise) or args.std_gps_noise < 0.0:
        raise ValueError("std-gps-noise must be a finite non-negative number")
    if not np.isfinite(args.std_camera_noise) or args.std_camera_noise < 0.0:
        raise ValueError("std-camera-noise must be a finite non-negative number")
    if not args.experiment_name.strip():
        raise ValueError("experiment-name must not be empty")

    if args.headless:
        import matplotlib

        matplotlib.use("Agg")

    sim_map, spill, engine = build_simulation(args)
    from visualization import Visualizer
    import matplotlib.pyplot as plt

    visualizer = Visualizer(
        sim_map,
        engine.world_field,
        interactive=not args.headless,
        drones=engine.drones,
        comm_radius=engine.comm_radius,
        show_camera_border_points=not args.hide_camera_border_points,
    )
    frames = [visualizer.capture_frame()]
    drone_frames = [visualizer.capture_drone_frame()]
    for _ in range(args.frames):
        if not args.headless and not visualizer.is_open(visualizer.fig):
            break
        field = engine.step()
        visualizer.update(field, engine.frame, engine.time)
        if engine.frame % args.gif_stride == 0:
            frames.append(visualizer.capture_frame())
            drone_frames.append(visualizer.capture_drone_frame())
        if args.delay:
            if not args.headless:
                plt.pause(args.delay)

    if engine.frame % args.gif_stride != 0:
        frames.append(visualizer.capture_frame())
        drone_frames.append(visualizer.capture_drone_frame())
    if args.headless:
        visualizer.fig.savefig(args.output, dpi=160, bbox_inches="tight")
        print(f"Saved final oil field to {args.output}")

    gif_path = Visualizer.save_gif(frames, args.gif_output, fps=args.gif_fps)
    print(f"Saved simulation GIF to {gif_path}")
    debug_path = Path(args.gif_output).with_name(
        f"{Path(args.gif_output).stem}_debug{Path(args.gif_output).suffix}"
    )
    debug_gif_path = Visualizer.save_gif(
        drone_frames, debug_path, fps=args.gif_fps
    )
    print(f"Saved drone debugging GIF to {debug_gif_path}")
    # Figure 3 GIF recording is temporarily disabled.
    # dfs_debug_path = Path(args.gif_output).with_name(
    #     f"{Path(args.gif_output).stem}_figure3_debug{Path(args.gif_output).suffix}"
    # )
    # dfs_debug_gif_path = Visualizer.save_gif(
    #     dfs_frames, dfs_debug_path, fps=args.gif_fps
    # )
    # print(f"Saved Figure 3 debugging GIF to {dfs_debug_gif_path}")
    visualizer.close(interactive=not args.headless)


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
