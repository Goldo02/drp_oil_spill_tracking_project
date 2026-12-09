# Oil Spill Tracking with Drone Swarms

This project simulates the expansion and movement of an oil spill and shows how a swarm of drones estimates its contour, achieves coverage, and subsequently performs patrol operations.

## Quick Example: 8 Drones

```bash
python main.py \
  --experiment-name varying_drone_8 \
  --seed 1 \
  --frames 225 \
  --num-drones 8 \
  --dynamic-expand 0.008 \
  --dynamic-move 0.008 \
  --std-gps-noise 0.15 \
  --std-camera-noise 0.15 \
  --comm-radius 4.5 \
  --consensus-rounds 3 \
  --gif-fps 10
```

<table>
  <tr>
    <td align="center"><b>Simulation</b></td>
    <td align="center"><b>Drone Debug View</b></td>
  </tr>
  <tr>
    <td><img src="tmp_output/varying_drone_8/1/oil_spill_simulation.gif" width="100%"></td>
    <td><img src="tmp_output/varying_drone_8/1/oil_spill_simulation_debug.gif" width="100%"></td>
  </tr>
</table>

## Requirements

- Python 3
- `numpy`
- `scipy`
- `matplotlib`
- `tqdm`
- `Pillow`

If the project virtual environment is already available:

```bash
source .venv/bin/activate
```

Otherwise, create a new environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib tqdm Pillow
```

## Running the Simulation

From the project's main directory:

```bash
python main.py
```

Without `--visualize`, the program automatically runs in headless mode: it does not open an interactive window and generates GIFs, the final image, and metrics.

To open the interactive graphical interface:

```bash
python main.py --visualize --frames 225 --num-drones 8 --experiment-name demo
```

To show all available arguments:

```bash
python main.py --help
```

## Main Arguments

### Swarm and Consensus

| Argument | Default | Description |
|---|---:|---|
| `--num-drones`, `--num_drones` | `5` | Number of drones. |
| `--comm-radius`, `--comm_radius` | `4.5` | Communication radius between drones. |
| `--consensus-rounds`, `--consensus_rounds` | `3` | Number of consensus rounds for each step. |
| `--consensus-method` | `metropolis` | Consensus weighting method: `uniform` or `metropolis`. |
| `--drone-grid-size`, `--drone_grid_size` | `100` | Internal map resolution for each drone. Accepts one value `N` or two values `NX NY`. |

### Duration and Execution

| Argument | Default | Description |
|---|---:|---|
| `--frames` | `500` | Number of simulation steps. |
| `--seed` | `42` | Random seed used to make the simulation reproducible. |
| `--dt` | `1.0` | Time interval between successive steps. |
| `--delay` | `0.0` | Seconds to wait between frames in the interactive visualization. |
| `--multi-seed` | disabled | Runs seeds `1` through `5` in parallel and saves the results in the experiment directory. |
| `--experiment-name`, `--experiment_name` | `experiment` | Output directory name under `tmp_output/`. |

### Oil Spill and Movement

| Argument | Default | Description |
|---|---:|---|
| `--oil-shape` | `smoothed_polygon` | Spill shape: `smoothed_polygon` or `circle`. |
| `--radius` | `2.5` | Initial spill radius. |
| `--dynamic-expand`, `--dynamic_expand` | `0.0` | Spill expansion speed per step. |
| `--dynamic-move`, `--dynamic_move` | disabled | Spill drift speed. The direction is selected randomly. |
| `--center-x` | `0.0` | Initial X coordinate of the center. |
| `--center-y` | `0.0` | Initial Y coordinate of the center. |
| `--domain` | `-7 7 -7 7` | Domain limits: `X_MIN X_MAX Y_MIN Y_MAX`. |
| `--grid-size` | `500` | Global grid size. Accepts `N` or `NX NY`. |

### Noise and Map Memory

| Argument | Default | Description |
|---|---:|---|
| `--std-gps-noise`, `--std_gps_noise` | `0.15` | Standard deviation of GPS noise. |
| `--std-camera-noise`, `--std_camera_noise` | `0.15` | Standard deviation of camera noise. |
| `--camera-size` | `51` | Camera window side length in grid cells; must be an odd number. |
| `--map-decay` | `0.85` | Map-memory retention factor from `0` to `1`. |

### Graphics and Generated Files

| Argument | Default | Description |
|---|---:|---|
| `--visualize` | disabled | Opens the interactive visualization. Without this option, headless mode is used. |
| `--headless` | automatic | Suppresses the interactive window and saves the final image. |
| `--gif-output` | `tmp_output/oil_spill_simulation.gif` | Base name of the generated GIF. |
| `--gif-fps` | `10.0` | GIF frame rate. |
| `--gif-stride` | `1` | Records one frame every `N` simulation steps. |
| `--output` | `oil_spill_final.png` | Final image name in headless mode. |
| `--show-border-comparison` | disabled | Generates a GIF comparing the real contour with the robot-estimated contour. |

## Output

For a single simulation, files are saved in:

```text
tmp_output/<experiment-name>/<seed>/
```

Each run normally produces:

- `oil_spill_simulation.gif`: main simulation view;
- `oil_spill_simulation_debug.gif`: individual drone map states;
- `oil_spill_simulation_ground_truth_vs_robots.gif`: comparison between the real and estimated robot contours;
- `oil_spill_final.png`: final image when headless mode is used;
- `config.txt`: all experiment parameters;
- `results.txt`: final metrics and the history of measured values during the simulation.

Note: GIF names depend on `--gif-output`. The `_debug` and `_ground_truth_vs_robots` variants are added automatically.

## Useful Examples

No noise, 8 drones:

```bash
python main.py --experiment-name no_noise --num-drones 8 --std-gps-noise 0 --std-camera-noise 0 --frames 225
```

Moving and expanding circular spill:

```bash
python main.py --experiment-name dynamic_circle --oil-shape circle --dynamic-move 0.008 --dynamic-expand 0.008 --frames 225
```

Running five different seeds:

```bash
python main.py --experiment-name multi_seed_test --num-drones 8 --frames 225 --multi-seed
```

Quick GPS error test:

```bash
python test_gps_error.py --frames 225 --gps-noise 0.15 --delay 0.08 --save test_gps.gif
```

Comparing or combining experiment results:

```bash
python create_conjuncted_graph.py
```
