# Imports
import numpy as np
import pyqtgraph as pg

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

def plot_heatmap(win, heat, x, y, x_title, y_title, zmin=30, zmax=80):
    dx, dy = x[1] - x[0], y[1] - y[0]
    img = pg.ImageItem(heat)
    # Scale pixels to real units, with each cell centred on its x/y value
    img.setRect(x[0] - dx / 2, y[0] - dy / 2, dx * len(x), dy * len(y))

    plot = win.addPlot(labels={"bottom": x_title, "left": y_title})
    plot.addItem(img)
    plot.addColorBar(img, colorMap="plasma", values=(zmin, zmax), interactive=False)

def main():
    FILE_PATH = "data/test.bin"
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


    # Velocity setup (from profileCfg: 7 µs idle + 60 µs ramp, 3 TX)
    WAVELENGTH = 299_792_458 / 60e9                # metres (~5 mm)
    CHIRP_GAP = 3 * (7e-6 + 60e-6)                 # time between TX0 chirps
    N_DOP = CHIRPS // 3                            # 16
    VEL_BIN = WAVELENGTH / (2 * N_DOP * CHIRP_GAP) # m/s per bin

    frame = 100                                   # 37 s, while walking
    chirps = cube[frame, 0::3, 0, :]               # (16 chirps, 256 samples)

    spec = range_fft(chirps)                       # distance, per chirp
    spec = remove_clutter(spec, axis=0)            # average over chirps
    dop = np.fft.fft(spec * np.hanning(N_DOP)[:, None], axis=0)
    dop = np.fft.fftshift(dop, axes=0)             # put zero speed in the middle

    win = pg.GraphicsLayoutWidget(show=True, size=(1400, 600), title="Echo")

    plot_heatmap(
        win,
        to_db(dop),
        x=np.arange(-N_DOP // 2, N_DOP // 2) * VEL_BIN,
        y=np.arange(SAMPLES) * RANGE_BIN,
        x_title="Velocity (m/s)",
        y_title="Distance (m)",
    )



    plot_heatmap(
        win,
        heat,
        x=np.arange(heat.shape[0]) * FRAME_PERIOD,
        y=np.arange(heat.shape[1]) * RANGE_BIN,
        x_title="Time (s)",
        y_title="Distance (m)",
    )

    pg.exec()                                      # keep the window open

if __name__ == "__main__":
    main()