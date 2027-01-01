# Turns a .bin recording into a PDF with distance, velocity and angle plots.

import sys
from pathlib import Path

import numpy as np
# Used without pyplot, which would open a hidden window
from matplotlib.figure import Figure

from utils.config import load_config
from utils.dsp import diagnostics, get_axes, get_cube, load, missing_data, range_doppler_time


# --- Constants ---

# Distance in metres that the velocity and angle plots look at
DOPPLER_RANGE = (0.5, 3.4)

# Where the table starts looking for the strongest still echo, in metres.
# Closer than this, the radar mostly sees its own signal leaking in.
MIN_ECHO_DISTANCE = 0.5

# Directions in degrees; the antennas see about 60 to each side
ANGLES = np.arange(-60, 61, 2)

# Capon: extra noise per antenna, as a share of the average antenna power
LOADING = 0.01

# Colour scale of both angle plots, in dB below each frame's peak
ANGLE_DB = (-20, 0)


# --- Progress bar ---

# Passes the frames through while drawing the bar
def progress(frames, width=30):
    total = len(frames)
    for done, frame in enumerate(frames, start=1):
        yield frame
        bar = "*" * (width * done // total)
        print(f"\r  [{bar:-<{width}}] {100 * done // total}%", end="", flush=True)
    print()


# --- Plot helpers ---

# Shortens long recordings to about `width` columns, keeping the peaks
def shrink(times, heat, width=2000):
    step = int(np.ceil(len(heat) / width))
    starts = np.arange(0, len(heat), step)
    return times[starts], np.maximum.reduceat(heat, starts, axis=0)


# Outer edges of evenly spaced cells centred on `values`
def edges(values):
    half = (values[1] - values[0]) / 2
    return values[0] - half, values[-1] + half


# --- Plots ---

# Signal strength over time, with `values` on the vertical axis
def heatmap(ax, times, values, heat, title, label, limits=None):
    times, heat = shrink(times, heat)
    # Percentiles keep outliers from washing out the colours
    low, high = limits or np.percentile(heat, (5, 99.5))
    image = ax.imshow(
        heat.T,
        extent=(*edges(times), *edges(values)),
        vmin=low,
        vmax=high,
        cmap="plasma",
        origin="lower",
        aspect="auto",
        interpolation="nearest",
    )
    ax.set(title=title, xlabel="Time (s)", ylabel=label)
    ax.figure.colorbar(image, ax=ax, label="dB")


# --- Report ---

# Turns one recording into reports/<name>.pdf
def report(path):
    # Read the recording
    cfg = load_config(path.with_suffix(".json"))
    cube = get_cube(cfg, load(path))
    if len(cube) < 2:
        raise ValueError("The capture has fewer than two complete frames")

    # Process it
    velocity, times, distance = get_axes(cfg, len(cube))
    ranges, dopplers, angles, capons = range_doppler_time(
        cube, cfg, DOPPLER_RANGE, ANGLES, LOADING, progress)

    # Lay out the page
    fig = Figure(figsize=(14, 23), layout="constrained")
    fig.suptitle(f"{path.name}, missing data {missing_data(cube):.3%}")
    axes = fig.subplot_mosaic([["table"], ["range"], ["doppler"], ["angle"], ["capon"]])

    # Table
    ax = axes["table"]
    ax.axis("off")
    ax.set_title("1. Settings and signal health")
    ax.table(cellText=diagnostics(cube, cfg, MIN_ECHO_DISTANCE), colLabels=["Name", "Value"],
             cellLoc="left", bbox=[0, 0, 1, 1])

    # Plots
    near, far = DOPPLER_RANGE
    heatmap(axes["range"], times, distance, ranges, "2. Range over time", "Distance (m)")
    heatmap(axes["doppler"], times, velocity, dopplers,
            f"3. Doppler over time, {near}-{far} m", "Velocity (m/s)")
    heatmap(axes["angle"], times, ANGLES, angles,
            f"4. Angle over time, delay-and-sum, {near}-{far} m", "Angle (degrees)", ANGLE_DB)
    heatmap(axes["capon"], times, ANGLES, capons,
            f"5. Angle over time, Capon, {near}-{far} m", "Angle (degrees)", ANGLE_DB)

    # Save
    out = Path("reports") / f"{path.stem}.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"{path} -> {out}")


# --- Command line ---

def main():
    if len(sys.argv) != 2 or not sys.argv[1].endswith(".bin"):
        sys.exit("Input file is missing. Example usage: python view.py filename.bin")
    report(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
