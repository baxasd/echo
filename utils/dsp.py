# Imports
import numpy as np

DOPPLER_RANGE = (0.5, 5)                          # metres; the Doppler plot ignores everything outside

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

def to_db(x):
    # Amplitude to decibels; 1e-6 avoids log of zero
    return 20 * np.log10(np.abs(x) + 1e-6)

def range_doppler_time(cube, cfg):
    # Distance over time and velocity over time, averaged over all TX-RX pairs
    near, far = (int(d / cfg["range_bin"]) for d in DOPPLER_RANGE)
    window = np.hanning(cfg["loops"])[:, None, None, None]
    static = cube.mean(axis=0)                    # walls and furniture: the average over the whole recording
    ranges, dopplers = [], []
    for frame in cube:                            # one at a time to save memory
        spec = range_fft(to_complex(frame - static))  # (loops, tx, rx, samples)
        ranges.append(np.abs(spec).mean(axis=(0, 1, 2)))
        dop = np.fft.fft(spec[..., near:far] * window, axis=0)
        dopplers.append(np.abs(dop).mean(axis=(1, 2, 3)))
    dopplers = np.fft.fftshift(dopplers, axes=1)  # put zero speed in the middle
    return to_db(np.array(ranges)), to_db(dopplers)  # (frames, samples), (frames, loops)

def get_axes(cfg, frames):
    # Real-unit value of every velocity, time and distance bin
    loops = cfg["loops"]
    velocity = np.arange(-loops // 2, loops // 2) * cfg["vel_bin"]
    time = np.arange(frames) * cfg["frame_period"]
    distance = np.arange(cfg["samples"]) * cfg["range_bin"]
    return velocity, time, distance
