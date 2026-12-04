# Author: Bakhtiyor Sohibnazarov
# Date Updated: 04.12.2026

# Imports
import numpy as np
import plotly.graph_objects as go

# Functions
def load(file_path):
    # int16 turns every 2 bytes into a whole signed number
    return np.fromfile(file_path, dtype=np.int16).astype(np.float32)

def get_cube(chirps, rx, samples, raw):
    # Keep complete frames only
    per_frame = chirps * rx * samples * 2
    raw = raw[:raw.size - raw.size % per_frame]
    groups = raw.reshape(-1, 4)                   # [Q, Q, I, I]
    z = groups[:, 2:] + 1j * groups[:, :2]
    return z.reshape(-1, chirps, rx, samples)     # (frames, chirps, RX, samples)

def range_fft(data):
    # FFT along the last axis (samples), with a Hanning window
    return np.fft.fft(data * np.hanning(data.shape[-1]), axis=-1)

def remove_clutter(spec, axis=0):
    # Subtract the average along `axis` to remove static objects
    return spec - spec.mean(axis=axis, keepdims=True)

def to_db(x):
    # Amplitude to decibels; 1e-6 avoids log of zero
    return 20 * np.log10(np.abs(x) + 1e-6)

def plot_heatmap(heat, x, y, x_title, y_title, zmin=30, zmax=80):
    fig = go.Figure(go.Heatmap(z=heat.T, x=x, y=y, zmin=zmin, zmax=zmax))
    fig.update_layout(xaxis_title=x_title, yaxis_title=y_title)
    fig.show()

def main():
    FILE_PATH = "captures/1min.bin"
    CHIRPS, RX, SAMPLES = 3 * 16, 4, 256          # 3 TX x 16 loops
    FRAME_PERIOD = 0.05                           # seconds
    BANDWIDTH = 60e12 * SAMPLES / 5e6             # slope x listening time
    RANGE_BIN = 299_792_458 / (2 * BANDWIDTH)     # metres

    raw = load(FILE_PATH)
    cube = get_cube(CHIRPS, RX, SAMPLES, raw)

    # Range-time: all frames, first chirp, first antenna
    frames = cube[:, 0, 0, :]
    spec = range_fft(frames)
    moving = remove_clutter(spec, axis=0)         # average over frames
    heat = to_db(moving)

    plot_heatmap(
        heat,
        x=np.arange(heat.shape[0]) * FRAME_PERIOD,
        y=np.arange(heat.shape[1]) * RANGE_BIN,
        x_title="Time (s)",
        y_title="Distance (m)",
    )

if __name__ == "__main__":
    main()