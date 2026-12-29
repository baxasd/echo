"""Turns raw radar samples into distance and velocity over time."""

import numpy as np

DOPPLER_RANGE = (0.5, 5)  # metres; the velocity plot only looks at this distance


# --- Reading the recording ---

def load(path):
    """Open a recording without reading it all into memory."""
    return np.memmap(path, dtype=np.int16, mode="r")


def get_cube(cfg, raw):
    """Arrange the raw numbers as (frames, loops, tx, rx, samples // 2, 4)."""
    # Samples are stored in pairs, as four numbers: Q, Q, I, I
    shape = (cfg["loops"], cfg["tx"], cfg["rx"], cfg["samples"] // 2, 4)
    leftover = raw.size % np.prod(shape)  # from an unfinished last frame
    return raw[:raw.size - leftover].reshape(-1, *shape)


def missing_data(cube):
    """Return the share of data that was lost, from 0 to 1."""
    # capture.py fills lost data with zeros. Reading each group of four
    # 2-byte numbers as one 8-byte number makes the check much faster.
    return np.mean([(frame.view(np.int64) == 0).mean() for frame in cube])


# --- Signal processing ---

def to_complex(groups):
    """Join each Q, Q, I, I group into two complex samples."""
    pairs = np.empty(groups.shape[:-1] + (2,), dtype=np.complex64)
    pairs.real = groups[..., 2:]
    pairs.imag = groups[..., :2]
    return pairs.reshape(*groups.shape[:-2], -1)


def range_fft(samples):
    """Split the signal by distance."""
    # Fading out both ends keeps strong echoes from spilling into other distances
    return np.fft.fft(samples * np.hanning(samples.shape[-1]), axis=-1)


def to_db(strength):
    """Convert signal strength to decibels."""
    return 20 * np.log10(strength + 1e-6)  # the tiny offset avoids log of zero


def range_doppler_time(cube, cfg, progress=iter):
    """Return signal strength in dB by distance and by velocity, one row per frame.

    `progress` wraps the frames, so the caller can show how far along it is.
    """
    near, far = (int(metres / cfg["range_bin"]) for metres in DOPPLER_RANGE)
    window = np.hanning(cfg["loops"])[:, None, None, None]
    background = cube.mean(axis=0)  # things that never move, such as walls

    ranges, dopplers = [], []
    for frame in progress(cube):
        by_distance = range_fft(to_complex(frame - background))  # (loops, tx, rx, samples)
        by_velocity = np.fft.fft(by_distance[..., near:far] * window, axis=0)
        ranges.append(np.abs(by_distance).mean(axis=(0, 1, 2)))
        dopplers.append(np.abs(by_velocity).mean(axis=(1, 2, 3)))

    dopplers = np.fft.fftshift(dopplers, axes=1)  # put zero velocity in the middle
    return to_db(np.array(ranges)), to_db(dopplers)


# --- Plot axes ---

def get_axes(cfg, frames):
    """Return the velocity (m/s), time (s) and distance (m) of every bin."""
    loops = cfg["loops"]
    velocity = np.arange(-loops // 2, loops // 2) * cfg["vel_bin"]
    times = np.arange(frames) * cfg["frame_period"]
    distance = np.arange(cfg["samples"]) * cfg["range_bin"]
    return velocity, times, distance
