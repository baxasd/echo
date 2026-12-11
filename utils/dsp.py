# Imports
import numpy as np

ANGLE_BINS = 64                                   # angle FFT size; more bins = smoother, not sharper
AZIMUTH_FLOOR = 60                                # dB; distances whose peak is weaker hold no target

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
    z = np.empty(groups.shape[:-1] + (2,), dtype=np.complex64)
    z.real, z.imag = groups[..., 2:], groups[..., :2]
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

def micro_doppler(cube, tx):
    # All frames, first TX, first antenna: velocity over time
    spec = range_fft(cube[:, 0::tx, 0, :])        # (frames, loops, samples)
    spec = remove_clutter(spec, axis=1)           # average over chirps
    dop = np.fft.fft(spec * np.hanning(spec.shape[1])[:, None], axis=1)
    dop = np.fft.fftshift(dop, axes=1)            # put zero speed in the middle
    return to_db(np.abs(dop).mean(axis=2))        # average over distance -> (frames, loops)

def range_azimuth(cube, frame, tx):
    # One frame, first TX, all 4 RX (spaced λ/2 apart)
    spec = range_fft(cube[frame, 0::tx, :, :])    # (loops, rx, samples)
    spec = remove_clutter(spec)                   # average over chirps
    spec = spec * np.kaiser(spec.shape[1], 2)[:, None]  # side lobes -11 -> -26 dB, main lobe a bit wider
    ang = np.fft.fft(spec, n=ANGLE_BINS, axis=1)  # zero-padded FFT across antennas
    ang = np.fft.fftshift(ang, axes=1)            # put straight ahead in the middle
    db = to_db(np.abs(ang).mean(axis=0))          # average over chirps -> (angle, samples)
    # Each distance relative to its own peak, so the direction stands out; blank distances with no target
    peak = db.max(axis=0)
    db = db - peak
    db[:, peak < AZIMUTH_FLOOR] = -100
    return db

def get_axes(cfg, frames):
    # Real-unit value of every velocity, time, distance and angle bin
    loops = cfg["loops"]
    velocity = np.arange(-loops // 2, loops // 2) * cfg["vel_bin"]
    time = np.arange(frames) * cfg["frame_period"]
    distance = np.arange(cfg["samples"]) * cfg["range_bin"]
    angle = np.arange(-ANGLE_BINS // 2, ANGLE_BINS // 2) * 2 / ANGLE_BINS  # sin(angle), for λ/2 spacing
    return velocity, time, distance, angle
