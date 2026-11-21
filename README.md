# Oil spill evolution simulation

This project simulates and displays the oil concentration field in a bounded two-dimensional domain. The simulation contains no drones, controllers, or sensors: it creates an oil-spill model, advances its physical state over time, and renders the resulting field.

## Run

Start the interactive visualization with:

```bash
python main.py
```

The default model is a smoothed polygonal spill. Choose a circular spill with:

```bash
python main.py --oil-shape circle
```

The spill remains stationary unless dynamics are requested. For example, drift it and let it expand with:

```bash
python main.py --dynamic-move 0.01 --dynamic-expand 0.002
```

Run without opening a window and save the final field as an image:

```bash
python main.py --headless --frames 500 --output oil_spill_final.png
```

At the end of each run, the displayed simulation is also saved as
`tmp_output/oil_spill_simulation.gif`. Use `--gif-output` to change its path,
`--gif-fps` to set playback speed, or `--gif-stride` to record fewer frames.

The continuous field domain and its matrix discretization are configurable independently. For example, set the domain to `[-10, 10] × [-5, 5]` and sample it on a `600 × 300` matrix with:

```bash
python main.py --domain -10 10 -5 5 --grid-size 600 300
```

`--domain X_MIN X_MAX Y_MIN Y_MAX` sets the continuous limits. `--grid-size N` creates an `N × N` matrix, while `--grid-size NX NY` sets the matrix dimensions independently. Other useful options include `--frames`, `--dt`, `--radius`, `--center-x`, `--center-y`, `--polygon-vertices`, `--smoothness`, and `--seed`. Use `python main.py --help` to see the complete list.

## Structure

- `environment.py` defines the domain and the circular and smoothed-polygon oil fields, including drift and expansion dynamics.
- `simulation_engine.py` advances the spill and samples its field at each timestep.
- `visualization.py` displays the concentration field and its evolving contours.
- `main.py` configures and runs the simulation.
