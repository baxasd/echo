# Imports
import numpy as np

# Functions
def load(file_path):
    # int16 turns every 2 bytes into a whole signed number
    # memmap reads from disk only the parts we use
    return np.memmap(file_path, dtype=np.int16, mode="r")

def get_cube(chirps, rx, samples, raw):
    # Keep complete frames only
    per_frame = chirps * rx * samples * 2
    raw = raw[:raw.size - raw.size % per_frame]
    groups = raw.reshape(-1, chirps, rx, samples // 2, 4)  # [Q, Q, I, I]
    groups = groups[:, :, :1]                     # first antenna, the only one we plot
    z = np.empty(groups.shape[:-1] + (2,), dtype=np.complex64)
    z.real, z.imag = groups[..., 2:], groups[..., :2]
    return z.reshape(-1, chirps, 1, samples)      # (frames, chirps, 1 RX, samples)

def range_fft(data):
    # FFT along the last axis (samples), with a Hanning window
    return np.fft.fft(data * np.hanning(data.shape[-1]), axis=-1)

def remove_clutter(spec, axis=0):
    # Subtract the average along `axis` to remove static objects
    return spec - spec.mean(axis=axis, keepdims=True)

def to_db(x):
    # Amplitude to decibels; 1e-6 avoids log of zero
    return 20 * np.log10(np.abs(x) + 1e-6)

def range_time(cube):
    # All frames, first chirp, first antenna
    spec = range_fft(cube[:, 0, 0, :])
    return to_db(remove_clutter(spec))            # average over frames

def range_doppler(cube, frame, tx):
    # One frame, first TX, first antenna
    spec = range_fft(cube[frame, 0::tx, 0, :])    # (loops, samples)
    spec = remove_clutter(spec)                   # average over chirps
    dop = np.fft.fft(spec * np.hanning(len(spec))[:, None], axis=0)
    return to_db(np.fft.fftshift(dop, axes=0))    # put zero speed in the middle

def get_axes(cfg, frames):
    # Real-unit value of every velocity, time and distance bin
    loops = cfg["loops"]
    velocity = np.arange(-loops // 2, loops // 2) * cfg["vel_bin"]
    time = np.arange(frames) * cfg["frame_period"]
    distance = np.arange(cfg["samples"]) * cfg["range_bin"]
    return velocity, time, distance
