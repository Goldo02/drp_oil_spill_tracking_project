from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "tmp_output"
EXPERIMENTS = ("varying_drone_1", "varying_drone_2", "varying_drone_3", "varying_drone_5", "varying_drone_8")

HISTORY_RE = re.compile(
    r"frame=(?P<frame>\d+)\s+chamfer=(?P<chamfer>nan|-?\d+(?:\.\d+(?:e[+-]?\d+)?)?)"
    r"\s+iou=(?P<iou>nan|-?\d+(?:\.\d+(?:e[+-]?\d+)?)?)"
    r"\s+disagreement=(?P<disagreement>nan|-?\d+(?:\.\d+(?:e[+-]?\d+)?)?)",
    re.IGNORECASE,
)
NUM_DRONES_RE = re.compile(r"^num_drones=(\d+)\s*$", re.MULTILINE)
CONSENSUS_ROUNDS_RE = re.compile(r"^consensus_rounds=(\d+)\s*$", re.MULTILINE)
DYNAMIC_EXPAND_RE = re.compile(r"^dynamic_expand=([0-9]+(?:\.[0-9]+)?|None)\s*$", re.MULTILINE)
DYNAMIC_MOVE_RE = re.compile(r"^dynamic_move=([0-9]+(?:\.[0-9]+)?|None)\s*$", re.MULTILINE)
CONSENSUS_EXPERIMENTS = (
    "consensous_round_1",
    "consensous_round_2",
    "consensous_round_5",
    "consensous_round_8",
)
DYNAMIC_EXPAND_EXPERIMENTS = (
    "varying_dynamic_expand_0004",
    "varying_dynamic_expand_0012",
    "varying_dynamic_expand_0015",
    "varying_dynamic_expand_0020",
    "varying_dynamic_expand_0025",
)
DYNAMIC_MOVE_EXPERIMENTS = (
    "varying_dynamic_move_0000",
    "varying_dynamic_move_0004",
    "varying_dynamic_move_0012",
    "varying_dynamic_move_0015",
    "varying_dynamic_move_0020",
    "varying_dynamic_move_0025",
)
FINAL_CHAMFER_RE = re.compile(
    r"^Symmetric Mean Contour Distance:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$",
    re.MULTILINE,
)
FINAL_COVERAGE_STD_RE = re.compile(
    r"^Coverage Equidistance Std:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+|nan)(?:[eE][+-]?\d+)?)\s*$",
    re.MULTILINE,
)
FINAL_PATROL_MEAN_RE = re.compile(
    r"^Patrol Gap Equidistance Error Mean During Patrol:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+|nan)(?:[eE][+-]?\d+)?)\s*$",
    re.MULTILINE,
)
GPS_NOISE_RE = re.compile(r"^std_gps_noise=([0-9]+(?:\.[0-9]+)?|None)\s*$", re.MULTILINE)
CAMERA_NOISE_RE = re.compile(r"^std_camera_noise=([0-9]+(?:\.[0-9]+)?|None)\s*$", re.MULTILINE)


def parse_results(results_path):
    text = results_path.read_text()
    frames = []
    chamfers = []
    ious = []
    disagreements = []

    for match in HISTORY_RE.finditer(text):
        frames.append(int(match.group("frame")))
        chamfers.append(float(match.group("chamfer")))
        ious.append(float(match.group("iou")))
        disagreements.append(float(match.group("disagreement")))

    return {
        "frame": np.asarray(frames),
        "chamfer": np.asarray(chamfers),
        "iou": np.asarray(ious),
        "disagreement": np.asarray(disagreements),
    }


def read_config_value(experiment_dir, run_dir, pattern, fallback_pattern=None):
    config_path = run_dir / "config.txt"
    if config_path.exists():
        match = pattern.search(config_path.read_text())
        if match:
            return int(match.group(1))

    if fallback_pattern:
        match = fallback_pattern.search(experiment_dir.name)
        if match:
            return int(match.group(1))
    return None


def read_num_drones(experiment_dir, run_dir):
    return read_config_value(experiment_dir, run_dir, NUM_DRONES_RE, re.compile(r"varying_drone_(\d+)$"))


def read_dynamic_expand(experiment_dir, run_dir):
    config_path = run_dir / "config.txt"
    if config_path.exists():
        match = DYNAMIC_EXPAND_RE.search(config_path.read_text())
        if match and match.group(1) != "None":
            return float(match.group(1))

    match = re.search(r"varying_dynamic_expand_(\d+)$", experiment_dir.name)
    if match:
        return int(match.group(1)) / 10000.0
    return None


def read_dynamic_move(experiment_dir, run_dir):
    config_path = run_dir / "config.txt"
    if config_path.exists():
        match = DYNAMIC_MOVE_RE.search(config_path.read_text())
        if match and match.group(1) != "None":
            return float(match.group(1))

    match = re.search(r"varying_dynamic_move_(\d+)$", experiment_dir.name)
    if match:
        return int(match.group(1)) / 10000.0
    return None


def read_final_chamfer(results_path):
    match = FINAL_CHAMFER_RE.search(results_path.read_text())
    if not match:
        return None
    value = float(match.group(1))
    return value if np.isfinite(value) else None


def read_final_metric(results_path, pattern):
    match = pattern.search(results_path.read_text())
    if not match:
        return None
    value = float(match.group(1))
    return value if np.isfinite(value) else None


def read_noise_value(experiment_dir, run_dir, pattern, folder_re):
    config_path = run_dir / "config.txt"
    if config_path.exists():
        match = pattern.search(config_path.read_text())
        if match and match.group(1) != "None":
            return float(match.group(1))

    match = folder_re.search(experiment_dir.name)
    if match:
        return int(match.group(1)) / 100.0
    return None


def read_gps_equidistance_series(pattern):
    series = []

    for experiment_dir in sorted(OUTPUT_DIR.glob("gps_noise_*")):
        if not experiment_dir.is_dir():
            continue

        values = []
        noise = None

        for results_path in sorted(experiment_dir.glob("*/results.txt")):
            noise = read_noise_value(
                experiment_dir,
                results_path.parent,
                GPS_NOISE_RE,
                re.compile(r"^gps_noise_(\d+)$"),
            )
            value = read_final_metric(results_path, pattern)
            if value is not None:
                values.append(value)

        if noise is not None and values:
            series.append((noise, float(np.mean(values))))

    return sorted(series, key=lambda item: item[0])


def read_camera_equidistance_series(pattern):
    series = []

    for experiment_dir in sorted(OUTPUT_DIR.glob("camera_noise_*")):
        if not experiment_dir.is_dir():
            continue

        values = []
        noise = None

        for results_path in sorted(experiment_dir.glob("*/results.txt")):
            noise = read_noise_value(
                experiment_dir,
                results_path.parent,
                CAMERA_NOISE_RE,
                re.compile(r"^camera_noise_(\d+)$"),
            )
            value = read_final_metric(results_path, pattern)
            if value is not None:
                values.append(value)

        if noise is not None and values:
            series.append((noise, float(np.mean(values))))

    return sorted(series, key=lambda item: item[0])


def read_varying_drone_8_metric(pattern):
    experiment_dir = OUTPUT_DIR / "varying_drone_8"
    values = []

    if experiment_dir.is_dir():
        for results_path in sorted(experiment_dir.glob("*/results.txt")):
            value = read_final_metric(results_path, pattern)
            if value is not None:
                values.append(value)

    return float(np.mean(values)) if values else None


def add_varying_drone_8_metric_point(series, pattern):
    point_value = read_varying_drone_8_metric(pattern)
    if point_value is None:
        return series

    updated = [item for item in series if not np.isclose(item[0], 0.15)]
    updated.append((0.15, point_value))
    return sorted(updated, key=lambda item: item[0])


def read_no_noise_metric(pattern):
    experiment_dir = OUTPUT_DIR / "no_noise"
    values = []

    if experiment_dir.is_dir():
        for results_path in sorted(experiment_dir.glob("*/results.txt")):
            value = read_final_metric(results_path, pattern)
            if value is not None:
                values.append(value)

    return float(np.mean(values)) if values else None


def aggregate_runs(runs):
    if not runs:
        return None

    all_frames = np.unique(np.concatenate([run["frame"] for run in runs]))
    metric_values = {"chamfer": [], "iou": [], "disagreement": []}

    for run in runs:
        frame_to_index = {frame: index for index, frame in enumerate(run["frame"])}
        for metric in metric_values:
            values = np.full(all_frames.shape, np.nan)
            for position, frame in enumerate(all_frames):
                index = frame_to_index.get(frame)
                if index is not None:
                    values[position] = run[metric][index]
            metric_values[metric].append(values)

    return {
        "frame": all_frames,
        "chamfer": np.asarray(metric_values["chamfer"]),
        "iou": np.asarray(metric_values["iou"]),
        "disagreement": np.asarray(metric_values["disagreement"]),
    }


def plot_metric(experiment_data, metric, ylabel, title, output_path):
    fig, ax = plt.subplots(figsize=(11, 6.5))

    for experiment_name, data in experiment_data:
        frame = data["frame"]
        values = data[metric]
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)

        num_drones = data["num_drones"]
        label = data.get("label")
        if label is None:
            label = f"{num_drones} drone" if num_drones == 1 else f"{num_drones} drones"
        line = ax.plot(frame, mean, linewidth=2, label=label)[0]

        if values.shape[0] > 1:
            ax.fill_between(
                frame,
                mean - std,
                mean + std,
                color=line.get_color(),
                alpha=0.18,
                linewidth=0,
            )

    ax.set_title(title)
    ax.set_xlabel("Frame")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Experiment", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def read_noise_series(prefix, config_pattern, folder_re):
    series = []

    for experiment_dir in sorted(OUTPUT_DIR.glob(f"{prefix}_*")):
        if not experiment_dir.is_dir():
            continue

        chamfers = []
        noise = None

        for results_path in sorted(experiment_dir.glob("*/results.txt")):
            noise = read_noise_value(experiment_dir, results_path.parent, config_pattern, folder_re)
            chamfer = read_final_chamfer(results_path)
            if chamfer is not None:
                chamfers.append(chamfer)

        if noise is not None and chamfers:
            series.append((noise, float(np.mean(chamfers))))

    return series


def plot_noise_chamfer(output_path):
    gps_series = read_noise_series("gps_noise", GPS_NOISE_RE, re.compile(r"^gps_noise_(\d+)$"))
    camera_series = read_noise_series("camera_noise", CAMERA_NOISE_RE, re.compile(r"^camera_noise_(\d+)$"))
    gps_series, camera_series = add_varying_drone_8_noise_point(gps_series, camera_series)

    baseline_dir = OUTPUT_DIR / "no_noise"
    baseline_values = []
    if baseline_dir.is_dir():
        for results_path in sorted(baseline_dir.glob("*/results.txt")):
            chamfer = read_final_chamfer(results_path)
            if chamfer is not None:
                baseline_values.append(chamfer)

    if not gps_series and not camera_series:
        raise RuntimeError("No GPS or camera noise results found")
    if not baseline_values:
        raise RuntimeError("No no_noise Chamfer results found")

    gps_series.sort(key=lambda item: item[0])
    camera_series.sort(key=lambda item: item[0])
    baseline = float(np.mean(baseline_values))

    fig, ax = plt.subplots(figsize=(11, 6.5))

    if gps_series:
        gps_noise, gps_chamfers = zip(*gps_series)
        ax.plot(gps_noise, gps_chamfers, marker="o", linewidth=2, label="GPS Noise")

    if camera_series:
        camera_noise, camera_chamfers = zip(*camera_series)
        ax.plot(camera_noise, camera_chamfers, marker="o", linewidth=2, label="Camera Noise")

    ax.axhline(
        baseline,
        color="tab:gray",
        linestyle="--",
        linewidth=2,
        label="No Noise Baseline",
    )

    ax.set_title("Chamfer Distance vs Sensor Noise")
    ax.set_xlabel("Noise Standard Deviation")
    ax.set_ylabel("Symmetric Mean Contour Distance")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def add_varying_drone_8_noise_point(gps_series, camera_series):
    experiment_dir = OUTPUT_DIR / "varying_drone_8"
    chamfers = []

    if experiment_dir.is_dir():
        for results_path in sorted(experiment_dir.glob("*/results.txt")):
            chamfer = read_final_chamfer(results_path)
            if chamfer is not None:
                chamfers.append(chamfer)

    if not chamfers:
        print("Warning: no Chamfer results found in varying_drone_8")
        return gps_series, camera_series

    point = (0.15, float(np.mean(chamfers)))

    def upsert(series):
        updated = [item for item in series if not np.isclose(item[0], point[0])]
        updated.append(point)
        updated.sort(key=lambda item: item[0])
        return updated

    return upsert(gps_series), upsert(camera_series)


def plot_gps_equidistance_metrics(output_path):
    coverage_series = read_gps_equidistance_series(FINAL_COVERAGE_STD_RE)
    patrol_series = read_gps_equidistance_series(FINAL_PATROL_MEAN_RE)
    coverage_series = add_varying_drone_8_metric_point(coverage_series, FINAL_COVERAGE_STD_RE)
    patrol_series = add_varying_drone_8_metric_point(patrol_series, FINAL_PATROL_MEAN_RE)

    coverage_baseline = read_no_noise_metric(FINAL_COVERAGE_STD_RE)
    patrol_baseline = read_no_noise_metric(FINAL_PATROL_MEAN_RE)

    if not coverage_series and not patrol_series:
        raise RuntimeError("No GPS-noise coverage or patrol results found")
    if coverage_baseline is None and patrol_baseline is None:
        raise RuntimeError("No no_noise coverage or patrol results found")

    fig, ax = plt.subplots(figsize=(11, 6.5))

    if coverage_series:
        noise, values = zip(*coverage_series)
        ax.plot(noise, values, marker="o", linewidth=2, label="Coverage Equidistance Std")

    if patrol_series:
        noise, values = zip(*patrol_series)
        ax.plot(noise, values, marker="o", linewidth=2, label="Mean Patrol Gap Equidistance Error")

    if coverage_baseline is not None:
        ax.axhline(
            coverage_baseline,
            color="tab:blue",
            linestyle="--",
            linewidth=2,
            alpha=0.75,
            label="Coverage Std — No Noise",
        )

    if patrol_baseline is not None:
        ax.axhline(
            patrol_baseline,
            color="tab:orange",
            linestyle="--",
            linewidth=2,
            alpha=0.75,
            label="Mean Patrol Error — No Noise",
        )

    ax.set_title("GPS Noise: Coverage and Patrol Equidistance Metrics")
    ax.set_xlabel("GPS Noise Standard Deviation")
    ax.set_ylabel("Equidistance Metric Value")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_camera_equidistance_metrics(output_path):
    coverage_series = read_camera_equidistance_series(FINAL_COVERAGE_STD_RE)
    patrol_series = read_camera_equidistance_series(FINAL_PATROL_MEAN_RE)
    coverage_series = add_varying_drone_8_metric_point(coverage_series, FINAL_COVERAGE_STD_RE)
    patrol_series = add_varying_drone_8_metric_point(patrol_series, FINAL_PATROL_MEAN_RE)

    coverage_baseline = read_no_noise_metric(FINAL_COVERAGE_STD_RE)
    patrol_baseline = read_no_noise_metric(FINAL_PATROL_MEAN_RE)

    if not coverage_series and not patrol_series:
        raise RuntimeError("No camera-noise coverage or patrol results found")
    if coverage_baseline is None and patrol_baseline is None:
        raise RuntimeError("No no_noise coverage or patrol results found")

    fig, ax = plt.subplots(figsize=(11, 6.5))

    if coverage_series:
        noise, values = zip(*coverage_series)
        ax.plot(noise, values, marker="o", linewidth=2, label="Coverage Equidistance Std")

    if patrol_series:
        noise, values = zip(*patrol_series)
        ax.plot(noise, values, marker="o", linewidth=2, label="Mean Patrol Gap Equidistance Error")

    if coverage_baseline is not None:
        ax.axhline(
            coverage_baseline,
            color="tab:blue",
            linestyle="--",
            linewidth=2,
            alpha=0.75,
            label="Coverage Std — No Noise",
        )

    if patrol_baseline is not None:
        ax.axhline(
            patrol_baseline,
            color="tab:orange",
            linestyle="--",
            linewidth=2,
            alpha=0.75,
            label="Mean Patrol Error — No Noise",
        )

    ax.set_title("Camera Noise: Coverage and Patrol Equidistance Metrics")
    ax.set_xlabel("Camera Noise Standard Deviation")
    ax.set_ylabel("Equidistance Metric Value")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    experiment_data = []

    for experiment_name in EXPERIMENTS:
        experiment_dir = OUTPUT_DIR / experiment_name
        if not experiment_dir.exists():
            print(f"Warning: directory not found: {experiment_dir}")
            continue

        runs = []
        num_drones = None

        for results_path in sorted(experiment_dir.glob("*/results.txt")):
            run_dir = results_path.parent
            num_drones = read_num_drones(experiment_dir, run_dir)
            runs.append(parse_results(results_path))

        if not runs:
            print(f"Warning: no results.txt found in {experiment_dir}")
            continue

        data = aggregate_runs(runs)
        data["num_drones"] = num_drones
        experiment_data.append((experiment_name, data))

    if not experiment_data:
        raise RuntimeError("No varying_drone results found")

    iou_path = OUTPUT_DIR / "varying_drone_iou.png"
    chamfer_path = OUTPUT_DIR / "varying_drone_chamfer.png"

    plot_metric(
        experiment_data,
        "iou",
        "Intersection over Union",
        "IoU over Time",
        iou_path,
    )
    plot_metric(
        experiment_data,
        "chamfer",
        "Symmetric Mean Contour Distance",
        "Chamfer Distance over Time",
        chamfer_path,
    )

    disagreement_experiment_data = []

    for experiment_name in CONSENSUS_EXPERIMENTS:
        experiment_dir = OUTPUT_DIR / experiment_name
        if not experiment_dir.exists():
            print(f"Warning: directory not found: {experiment_dir}")
            continue

        runs = []
        consensus_rounds = None

        for results_path in sorted(experiment_dir.glob("*/results.txt")):
            run_dir = results_path.parent
            consensus_rounds = read_config_value(
                experiment_dir,
                run_dir,
                CONSENSUS_ROUNDS_RE,
                re.compile(r"consensous_round_(\d+)$"),
            )
            runs.append(parse_results(results_path))

        if runs:
            data = aggregate_runs(runs)
            data["num_drones"] = 8
            data["label"] = (
                f"Consensus {consensus_rounds} round"
                if consensus_rounds == 1
                else f"Consensus {consensus_rounds} rounds"
            )
            disagreement_experiment_data.append((experiment_name, data))

    varying_drone_8_dir = OUTPUT_DIR / "varying_drone_8"
    varying_drone_8_runs = [
        parse_results(results_path)
        for results_path in sorted(varying_drone_8_dir.glob("*/results.txt"))
    ]
    if varying_drone_8_runs:
        data = aggregate_runs(varying_drone_8_runs)
        data["num_drones"] = 8
        data["label"] = "Consensus 3 rounds"
        disagreement_experiment_data.append(("varying_drone_8", data))

    if disagreement_experiment_data:
        consensus_disagreement_path = OUTPUT_DIR / "consensus_round_disagreement.png"
        plot_metric(
            disagreement_experiment_data,
            "disagreement",
            "Consensus Disagreement",
            "Consensus Disagreement over Time",
            consensus_disagreement_path,
        )
        print(f"Created {consensus_disagreement_path}")

    print(f"Created {iou_path}")
    print(f"Created {chamfer_path}")

    dynamic_expand_experiment_data = []

    for experiment_name in DYNAMIC_EXPAND_EXPERIMENTS:
        experiment_dir = OUTPUT_DIR / experiment_name
        if not experiment_dir.exists():
            print(f"Warning: directory not found: {experiment_dir}")
            continue

        runs = []
        dynamic_expand = None

        for results_path in sorted(experiment_dir.glob("*/results.txt")):
            run_dir = results_path.parent
            dynamic_expand = read_dynamic_expand(experiment_dir, run_dir)
            runs.append(parse_results(results_path))

        if not runs:
            print(f"Warning: no results.txt found in {experiment_dir}")
            continue

        data = aggregate_runs(runs)
        data["num_drones"] = 8
        data["label"] = f"Dynamic expand {dynamic_expand:g}"
        dynamic_expand_experiment_data.append((experiment_name, data))

    baseline_dir = OUTPUT_DIR / "varying_drone_8"
    baseline_runs = [
        parse_results(results_path)
        for results_path in sorted(baseline_dir.glob("*/results.txt"))
    ]
    if baseline_runs:
        baseline_data = aggregate_runs(baseline_runs)
        baseline_data["num_drones"] = 8
        baseline_data["label"] = "Dynamic expand 0.008"
        dynamic_expand_experiment_data.append(("varying_drone_8", baseline_data))

    zero_expand_dir = OUTPUT_DIR / "varying_dynamic_move_0000"
    zero_expand_runs = [
        parse_results(results_path)
        for results_path in sorted(zero_expand_dir.glob("*/results.txt"))
    ]
    if zero_expand_runs:
        zero_expand_data = aggregate_runs(zero_expand_runs)
        zero_expand_data["num_drones"] = 8
        zero_expand_data["label"] = "Dynamic expand 0.000"
        dynamic_expand_experiment_data.append(("varying_dynamic_move_0000", zero_expand_data))

    dynamic_expand_chamfer_path = OUTPUT_DIR / "varying_dynamic_expand_chamfer.png"

    if dynamic_expand_experiment_data:
        plot_metric(
            dynamic_expand_experiment_data,
            "chamfer",
            "Symmetric Mean Contour Distance",
            "Chamfer Distance over Time - Varying Dynamic Expansion",
            dynamic_expand_chamfer_path,
        )
        print(f"Created {dynamic_expand_chamfer_path}")

    dynamic_move_experiment_data = []

    for experiment_name in DYNAMIC_MOVE_EXPERIMENTS:
        experiment_dir = OUTPUT_DIR / experiment_name
        if not experiment_dir.exists():
            print(f"Warning: directory not found: {experiment_dir}")
            continue

        runs = []
        dynamic_move = None

        for results_path in sorted(experiment_dir.glob("*/results.txt")):
            run_dir = results_path.parent
            dynamic_move = read_dynamic_move(experiment_dir, run_dir)
            runs.append(parse_results(results_path))

        if not runs:
            print(f"Warning: no results.txt found in {experiment_dir}")
            continue

        data = aggregate_runs(runs)
        data["num_drones"] = 8
        data["label"] = f"Dynamic move {dynamic_move:.3f}"
        dynamic_move_experiment_data.append((experiment_name, data))

    baseline_dir = OUTPUT_DIR / "varying_drone_8"
    baseline_runs = [
        parse_results(results_path)
        for results_path in sorted(baseline_dir.glob("*/results.txt"))
    ]
    if baseline_runs:
        baseline_data = aggregate_runs(baseline_runs)
        baseline_data["num_drones"] = 8
        baseline_data["label"] = "Dynamic move 0.008"
        dynamic_move_experiment_data.append(("varying_drone_8", baseline_data))

    if dynamic_move_experiment_data:
        dynamic_move_chamfer_path = OUTPUT_DIR / "varying_dynamic_move_chamfer.png"
        plot_metric(
            dynamic_move_experiment_data,
            "chamfer",
            "Symmetric Mean Contour Distance",
            "Chamfer Distance over Time - Varying Dynamic Movement",
            dynamic_move_chamfer_path,
        )
        print(f"Created {dynamic_move_chamfer_path}")

    noise_chamfer_path = OUTPUT_DIR / "noise_chamfer.png"
    plot_noise_chamfer(noise_chamfer_path)
    print(f"Created {noise_chamfer_path}")

    gps_coverage_patrol_path = OUTPUT_DIR / "gps_coverage_patrol.png"
    plot_gps_equidistance_metrics(gps_coverage_patrol_path)
    print(f"Created {gps_coverage_patrol_path}")

    camera_coverage_patrol_path = OUTPUT_DIR / "camera_coverage_patrol.png"
    plot_camera_equidistance_metrics(camera_coverage_patrol_path)
    print(f"Created {camera_coverage_patrol_path}")


if __name__ == "__main__":
    main()
