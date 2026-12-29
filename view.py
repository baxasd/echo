"""Turns a .bin recording into a PDF with distance and velocity plots."""

import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure  # used without pyplot, which would open a hidden window

from utils.config import load_config
from utils.dsp import DOPPLER_RANGE, get_axes, get_cube, load, missing_data, range_doppler_time


# --- Progress bar ---

def progress(frames, width=30):
    """Pass the frames through while drawing a progress bar."""
    total = len(frames)
    for done, frame in enumerate(frames, start=1):
        yield frame
        bar = "*" * (width * done // total)
        print(f"\r  [{bar:-<{width}}] {100 * done // total}%", end="", flush=True)
    print()


# --- Plotting ---

def shrink(times, heat, width=2000):
    """Shorten long recordings to about `width` columns, keeping the peaks."""
    step = int(np.ceil(len(heat) / width))
    starts = np.arange(0, len(heat), step)
    return times[starts], np.maximum.reduceat(heat, starts, axis=0)


def edges(values):
    """Return the outer edges of evenly spaced cells centred on `values`."""
    half = (values[1] - values[0]) / 2
    return values[0] - half, values[-1] + half


def heatmap(ax, times, values, heat, title, label):
    """Draw signal strength over time, with `values` on the vertical axis."""
    times, heat = shrink(times, heat)
    low, high = np.percentile(heat, (5, 99.5))  # keeps outliers from washing out the colours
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

def report(path):
    """Turn one recording into reports/<name>.pdf."""
    cfg = load_config(path.with_suffix(".json"))
    cube = get_cube(cfg, load(path))
    if len(cube) < 2:
        raise ValueError("The capture has fewer than two complete frames")

    velocity, times, distance = get_axes(cfg, len(cube))
    ranges, dopplers = range_doppler_time(cube, cfg, progress)

    fig = Figure(figsize=(14, 10), layout="constrained")
    fig.suptitle(f"{path.name}, missing data {missing_data(cube):.3%}")
    top, bottom = fig.subplots(2)
    near, far = DOPPLER_RANGE
    heatmap(top, times, distance, ranges, "Range", "Distance (m)")
    heatmap(bottom, times, velocity, dopplers, f"Doppler, {near}-{far} m", "Velocity (m/s)")

    out = Path("reports") / f"{path.stem}.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"{path} -> {out}")


def main():
    if len(sys.argv) != 2 or not sys.argv[1].endswith(".bin"):
        sys.exit("Input file is missing. Example usage: python view.py filename.bin")
    report(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
