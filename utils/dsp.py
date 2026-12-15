# Imports
import numpy as np

DOPPLER_RANGE = (0.5, 5)                          # metres; doppler_time ignores everything outside

# Functions
def load(file_path):
    # int16 turns every 2 bytes into a whole signed number
    # memmap reads from disk only the parts we use
    return np.memmap(file_path, dtype=np.int16, mode="r")

def get_cube(cfg, raw):
    # Keep complete frames only; nothing is read from disk yet
    shape = (cfg["loops"], cfg["tx"], cfg["rx"], cfg["samples"] // 2, 4)  # 4 = [Q, Q, I, I]
    per_frame = np.prod(shape)
    return raw[:raw.size - raw.size % per_frame].reshape(-1, *shape)

def to_complex(groups):
    # (..., samples // 2, 4) whole numbers -> (..., samples) complex
    z = np.empty(groups.shape[:-1] + (2,), dtype=np.complex64)
    z.real, z.imag = groups[..., 2:], groups[..., :2]
    return z.reshape(*groups.shape[:-2], -1)

def range_fft(data):
    # FFT along the last axis (samples), with a Hanning window
    return np.fft.fft(data * np.hanning(data.shape[-1]), axis=-1)

def moving_spectra(cube):
    # Range FFT of each frame, without static objects (the average over the whole recording)
    static = cube.mean(axis=0)
    for frame in cube:                            # one at a time to save memory
        yield range_fft(to_complex(frame - static))  # (loops, tx, rx, samples)

def to_db(x):
    # Amplitude to decibels; 1e-6 avoids log of zero
    return 20 * np.log10(np.abs(x) + 1e-6)

def range_time(cube):
    # Distance over time, averaged over all loops and TX-RX pairs
    rows = [np.abs(spec).mean(axis=(0, 1, 2)) for spec in moving_spectra(cube)]
    return to_db(np.array(rows))                  # (frames, samples)

def doppler_time(cube, cfg):
    # Velocity over time, averaged over all TX-RX pairs and the distances in DOPPLER_RANGE
    near, far = (int(d / cfg["range_bin"]) for d in DOPPLER_RANGE)
    window = np.hanning(cfg["loops"])[:, None, None, None]
    rows = []
    for spec in moving_spectra(cube):
        dop = np.fft.fft(spec[..., near:far] * window, axis=0)
        rows.append(np.abs(dop).mean(axis=(1, 2, 3)))
    return to_db(np.fft.fftshift(rows, axes=1))   # zero speed in the middle -> (frames, loops)

def get_axes(cfg, frames):
    # Real-unit value of every velocity, time and distance bin
    loops = cfg["loops"]
    velocity = np.arange(-loops // 2, loops // 2) * cfg["vel_bin"]
    time = np.arange(frames) * cfg["frame_period"]
    distance = np.arange(cfg["samples"]) * cfg["range_bin"]
    return velocity, time, distance
