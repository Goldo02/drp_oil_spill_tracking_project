"""Run a visual, drone-free oil-spill evolution simulation."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from threading import Lock
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tqdm import tqdm

from environment import CircleOilSpill, SimulationMap, SmoothedPolygonOilSpill
from simulation_engine import SimulationEngine


_MATPLOTLIB_LOCK = Lock()


def build_simulation(args):
    """Create the spatial domain, spill model, and environment engine."""
    rng = np.random.default_rng(args.seed)
    domain = args.domain
    grid_shape = (args.grid_size[0], args.grid_size[0]) if len(args.grid_size) == 1 else tuple(args.grid_size)
    sim_map = SimulationMap(
        xlim=(domain[0], domain[1]),
        ylim=(domain[2], domain[3]),
        grid_size=grid_shape,
    )

    drift_velocity = (0.0, 0.0)
    if args.dynamic_move is not None:
        angle = rng.uniform(0.0, 2.0 * np.pi)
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
            X=sim_map.X,
            Y=sim_map.Y,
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
        drone_grid_size=args.drone_grid_size,
        std_gps_noise=args.std_gps_noise,
        std_camera_noise=args.std_camera_noise,
        camera_size=args.camera_size,
        map_decay_patrol=args.map_decay,
        seed=args.seed,
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Visualize the evolution of an oil spill without drones."
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Mostra l'interfaccia grafica interattiva (default: nessuna UI).",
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
        "--camera-size",
        type=int,
        default=51,
        help="Camera crop side length in simulation-grid cells (must be odd; default: 51).",
    )
    parser.add_argument(
        "--map-decay",
        "--decay",
        dest="map_decay",
        type=float,
        default=0.85,
        help="Map-memory retention per step during patrol, from 0 to 1 (default: 0.85).",
    )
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
        default=4.5,
        help="Raggio di comunicazione dei droni (default: 3.0).",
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
        default=3,
        help="Numero di round di consenso per ogni step (default: 10).",
    )
    parser.add_argument("--delay", type=float, default=0.00, help="Seconds between displayed frames.")
    parser.add_argument(
        "--hide-camera-border-points",
        action="store_true",
        help="Hide per-drone camera border points in Figure 1.",
    )
    parser.add_argument(
        "--show-border-comparison",
        action="store_true",
        help="Show the ground-truth versus merged robot-border window.",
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
        default=0.15,
        help="Deviazione standard del rumore GPS (default: 0.03).",
    )
    parser.add_argument(
        "--std-camera-noise",
        "--std_camera_noise",
        dest="std_camera_noise",
        type=float,
        default=0.15,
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
    parser.add_argument(
        "--multi-seed",
        action="store_true",
        help="Esegue in parallelo le simulazioni con seed da 1 a 5.",
    )
    parser.add_argument(
        "--drone-grid-size",
        "--drone_grid_size",
        dest="drone_grid_size",
        type=int,
        nargs="+",
        default=[100],
        metavar="N",
        help="Internal grid size of each drone: one value for N×N or two values NX NY (default: 200).",
    )
    return parser


def _validate_args(args):
    if args.frames < 0:
        raise ValueError("frames must be non-negative")
    if args.camera_size < 1 or args.camera_size % 2 == 0:
        raise ValueError("camera-size must be a positive odd integer")
    if not np.isfinite(args.map_decay) or not 0.0 <= args.map_decay <= 1.0:
        raise ValueError("map-decay must be a finite number between 0 and 1")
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
    if len(args.drone_grid_size) not in (1, 2):
        raise ValueError("drone-grid-size must contain one value N or two values NX NY")
    drone_nx, drone_ny = (
        (args.drone_grid_size[0],) * 2
        if len(args.drone_grid_size) == 1
        else args.drone_grid_size
    )
    if drone_nx < 2 or drone_ny < 2:
        raise ValueError("each drone grid dimension must be at least 2")


def _run_single(args, output_dir=None, render=True, collect_metrics=True):
    """Run one seed and save all artifacts to its own directory."""
    if output_dir is None:
        output_dir = Path("tmp_output") / args.experiment_name.strip() / str(args.seed)

    sim_map, spill, engine = build_simulation(args)
    from experiment_logger import ExperimentLogger

    experiment_logger = ExperimentLogger(
        args.experiment_name, vars(args), output_dir=output_dir
    )
    if collect_metrics:
        experiment_logger.record_frame(engine, frame=0)

    if not render:
        progress = tqdm(
            range(args.frames),
            desc=f"Seed {args.seed}",
            unit="frame",
            position=args.seed if args.multi_seed else 0,
            leave=not args.multi_seed,
        )
        for _ in progress:
            engine.step()
            experiment_logger.record_frame(engine)
        return experiment_logger

    from visualization import Visualizer
    import matplotlib.pyplot as plt

    with _MATPLOTLIB_LOCK:
        visualizer = Visualizer(
            sim_map,
            engine.world_field,
            interactive=not args.headless,
            drones=engine.drones,
            comm_radius=engine.comm_radius,
            show_camera_border_points=not args.hide_camera_border_points,
            show_border_comparison=args.show_border_comparison,
        )
        frames = [visualizer.capture_frame()]
        drone_frames = [visualizer.capture_drone_frame()]
        border_comparison_frames = [visualizer.capture_border_comparison_frame()]
    frame_progress = (
        tqdm(range(args.frames), desc=f"Seed {args.seed}", unit="frame")
        if collect_metrics else range(args.frames)
    )
    for _ in frame_progress:
        if not args.headless and not visualizer.is_open(visualizer.fig):
            break
        field = engine.step()
        if collect_metrics:
            experiment_logger.record_frame(engine)
        with _MATPLOTLIB_LOCK:
            visualizer.update(
                field, engine.frame, engine.time,
                ground_truth_mask=spill.get_mask(threshold=0.6),
            )
            if engine.frame % args.gif_stride == 0:
                frames.append(visualizer.capture_frame())
                drone_frames.append(visualizer.capture_drone_frame())
                border_comparison_frames.append(
                    visualizer.capture_border_comparison_frame()
                )
        if args.delay and not args.headless:
            plt.pause(args.delay)

    if engine.frame % args.gif_stride != 0:
        with _MATPLOTLIB_LOCK:
            frames.append(visualizer.capture_frame())
            drone_frames.append(visualizer.capture_drone_frame())
            border_comparison_frames.append(
                visualizer.capture_border_comparison_frame()
            )
    if args.headless:
        final_image = experiment_logger.output_dir / Path(args.output).name
        with _MATPLOTLIB_LOCK:
            visualizer.fig.savefig(final_image, dpi=160, bbox_inches="tight")
        print(f"Saved final oil field to {final_image}")

    gif_path = experiment_logger.output_dir / Path(args.gif_output).name
    with _MATPLOTLIB_LOCK:
        gif_path = Visualizer.save_gif(frames, gif_path, fps=args.gif_fps)
    print(f"Saved simulation GIF to {gif_path}")

    debug_path = experiment_logger.output_dir / (
        f"{Path(args.gif_output).stem}_debug{Path(args.gif_output).suffix}"
    )
    with _MATPLOTLIB_LOCK:
        debug_gif_path = Visualizer.save_gif(
            drone_frames, debug_path, fps=args.gif_fps
        )
    print(f"Saved drone debugging GIF to {debug_gif_path}")

    comparison_path = experiment_logger.output_dir / (
        f"{Path(args.gif_output).stem}_ground_truth_vs_robots{Path(args.gif_output).suffix}"
    )
    with _MATPLOTLIB_LOCK:
        comparison_gif = Visualizer.save_gif(
            border_comparison_frames, comparison_path, fps=args.gif_fps
        )
    print(f"Saved ground-truth and robot-border GIF to {comparison_gif}")

    # Figure 3 GIF recording is temporarily disabled.
    # dfs_debug_path = Path(args.gif_output).with_name(
    #     f"{Path(args.gif_output).stem}_figure3_debug{Path(args.gif_output).suffix}"
    # )
    # dfs_debug_gif_path = Visualizer.save_gif(
    #     dfs_frames, dfs_debug_path, fps=args.gif_fps
    # )
    # print(f"Saved Figure 3 debugging GIF to {dfs_debug_gif_path}")
    with _MATPLOTLIB_LOCK:
        if args.headless:
            plt.close(visualizer.fig)
            plt.close(visualizer.drone_fig)
            plt.close(visualizer.border_comparison_fig)
        else:
            visualizer.close(interactive=True)

    if collect_metrics:
        with _MATPLOTLIB_LOCK:
            experiment_dir = experiment_logger.finalize()
        print(f"Saved experiment results to {experiment_dir}")
    return experiment_logger


def run(args):
    _validate_args(args)
    if not args.visualize:
        args.headless = True

    if not args.multi_seed:
        _run_single(args)
        return

    experiment_dir = Path("tmp_output") / args.experiment_name.strip()
    experiment_dir.mkdir(parents=True, exist_ok=True)

    available_cpus = os.cpu_count() or 1
    max_workers = max(1, min(8, available_cpus - 2))
    max_workers = min(max_workers, 5)
    print(f"Running seeds 1-5 with up to {max_workers} worker threads")

    import matplotlib

    matplotlib.use("Agg")
    # Import pyplot before starting workers. Workers collect simulation data
    # only; all Matplotlib rendering is performed below on the main thread.
    from experiment_logger import ExperimentLogger  # noqa: F401

    failures = []
    completed = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for seed in range(1, 6):
            seed_args = SimpleNamespace(**vars(args))
            seed_args.seed = seed
            seed_args.headless = True
            seed_dir = experiment_dir / str(seed)
            seed_dir.mkdir(parents=True, exist_ok=True)
            futures[executor.submit(
                _run_single, seed_args, seed_dir, False, True
            )] = (seed, seed_args, seed_dir)

        with tqdm(total=10, desc="Simulazioni", unit="seed") as progress:
            for future in as_completed(futures):
                seed, seed_args, seed_dir = futures[future]
                try:
                    logger = future.result()
                    completed.append((seed_args, seed_dir, logger))
                except Exception as exc:
                    failures.append((seed, exc))
                    tqdm.write(f"Seed {seed} failed: {exc}")
                finally:
                    progress.update(1)

            progress.total = 5 + len(completed)
            progress.refresh()
            for seed_args, seed_dir, logger in sorted(completed, key=lambda row: row[0].seed):
                seed = seed_args.seed
                try:
                    _run_single(seed_args, seed_dir, render=True, collect_metrics=False)
                    logger.finalize()
                    tqdm.write(f"Seed {seed} results saved to {seed_dir}")
                except Exception as exc:
                    failures.append((seed, exc))
                    tqdm.write(f"Seed {seed} failed while rendering: {exc}")
                finally:
                    progress.update(1)

    if failures:
        failed_seeds = ", ".join(str(seed) for seed, _ in sorted(failures))
        raise RuntimeError(f"Simulation failed for seed(s): {failed_seeds}") from failures[0][1]


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
