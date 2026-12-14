import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from environment import CircleOilSpill, SimulationMap
from simulation_engine import SimulationEngine


def build_parser():
    parser = argparse.ArgumentParser(
        description="Mostra l'errore GPS di un drone fermo al centro."
    )
    parser.add_argument("--frames", type=int, default=225)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gps-noise", "--std-gps-noise", type=float, default=0.15)
    parser.add_argument("--delay", type=float, default=0.08)
    parser.add_argument("--dynamic-expand", type=float, default=0.008)
    parser.add_argument("--save", default="tmp_output/test_gps_error.gif", help="Save the GIF to this path (default: tmp_output/test_gps_error.gif)")
    return parser


def main():
    args = build_parser().parse_args()
    if args.frames < 1:
        raise ValueError("--frames deve essere almeno 1")
    if args.gps_noise < 0:
        raise ValueError("--gps-noise deve essere non negativo")

    rng = np.random.default_rng(args.seed)
    sim_map = SimulationMap(
        xlim=(-7.0, 7.0),
        ylim=(-7.0, 7.0),
        grid_size=(500, 500),
    )

    spill = CircleOilSpill(
        x0=0.0,
        y0=0.0,
        radius=2.5,
        sigma=0.5,
        drift_velocity=(0.0, 0.0),
        expansion_speed=args.dynamic_expand,
        X=sim_map.X,
        Y=sim_map.Y,
    )

    engine = SimulationEngine(
        sim_map,
        spill,
        dt=1.0,
        num_drones=1,
        comm_radius=0.0,
        std_gps_noise=args.gps_noise,
        std_camera_noise=0.0,
        camera_size=51,
        drone_grid_size=(200, 200),
        seed=args.seed,
    )

    drone = engine.drones[0]
    drone.real_pos = (0.0, 0.0)
    drone.estimated_pos = (0.0, 0.0)
    drone.pos_vec = np.array([0.0, 0.0], dtype=float)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
    image = ax.imshow(
        engine.world_field.T,
        origin="lower",
        extent=(-7.0, 7.0, -7.0, 7.0),
        cmap="turbo",
        vmin=0.0,
        vmax=1.0,
        interpolation="bilinear",
    )
    real_marker, = ax.plot(
        [0.0], [0.0], "o", markersize=9, markerfacecolor="blue",
        markeredgecolor="white", markeredgewidth=1.5,
        label="Posizione reale", zorder=5,
    )
    gps_marker, = ax.plot(
        [0.0], [0.0], "x", markersize=11, markeredgewidth=2.5,
        color="black", label="Posizione GPS stimata", zorder=6,
    )
    gps_trail, = ax.plot([], [], ".", markersize=3, color="black", alpha=0.55, zorder=4)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-7.0, 7.0)
    ax.set_ylim(-7.0, 7.0)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Drone fermo al centro: lettura GPS ad ogni iterazione")
    ax.legend(loc="upper right")

    gps_samples = []

    def update(frame):
        spill.update(engine.dt)
        engine.world_field[...] = engine._sample_field()

        gps_position = np.asarray(drone.update_estimated_pos(), dtype=float)
        gps_samples.append(gps_position)

        image.set_data(engine.world_field.T)
        gps_marker.set_data([gps_position[0]], [gps_position[1]])

        samples = np.asarray(gps_samples)
        gps_trail.set_data(samples[:, 0], samples[:, 1])

        errors = np.linalg.norm(samples - np.array([0.0, 0.0]), axis=1)
        ax.set_title(
            f"Frame {frame + 1}/{args.frames} | "
            f"GPS σ={args.gps_noise:.2f} | "
            f"errore medio={errors.mean():.3f} | RMS={np.sqrt(np.mean(errors ** 2)):.3f}"
        )
        return image, real_marker, gps_marker, gps_trail

    from matplotlib.animation import FuncAnimation

    animation = FuncAnimation(
        fig,
        update,
        frames=args.frames,
        interval=max(1, int(args.delay * 1000)),
        blit=False,
        repeat=False,
    )

    if args.save:
        save_path = Path(args.save)
        if not save_path.suffix:
            save_path = save_path.with_suffix(".gif")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        animation.save(str(save_path), fps=max(1, int(1.0 / args.delay)), dpi=100)
        print(f"Simulazione salvata in {save_path}")
    else:
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
