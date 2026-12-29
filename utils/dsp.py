"""Turns raw radar samples into distance and velocity over time."""

import numpy as np

DOPPLER_RANGE = (0.5, 5)  # metres; the velocity and angle plots only look at this distance
ANGLES = np.arange(-60, 61, 2)  # degrees; the antennas see about 60 to each side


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


def to_db(power):
    """Convert signal power to decibels."""
    return 10 * np.log10(power + 1e-12)  # the tiny offset avoids log of zero


def angle_power(by_velocity):
    """Return signal power by direction, from the velocity FFT of one frame."""
    # TX1 and TX3 with the 4 receivers act as one row of 8 antennas, half a
    # wavelength apart. TX2 sits higher on the board, so it is left out.
    loops, tx = by_velocity.shape[:2]
    # TX3 sends two chirps after TX1. Undo how far things moved in between.
    turns = np.fft.fftfreq(loops)[:, None, None] * 2 / tx
    first, last = by_velocity[:, 0], by_velocity[:, 2] * np.exp(-2j * np.pi * turns)
    row = np.concatenate([first, last], axis=1)  # (loops, 8, distance)

    # For each direction, line up the 8 antennas so echoes from there add up
    delays = np.outer(np.sin(np.radians(ANGLES)), np.arange(8))
    steering = np.exp(-1j * np.pi * delays) * np.hamming(8)
    return (np.abs(steering @ row) ** 2).mean(axis=(0, 2))


def range_doppler_time(cube, cfg, progress=iter):
    """Return signal strength in dB by distance, velocity and angle, one row per frame.

    Also returns two range profiles for the whole recording: still and moving things.
    `progress` wraps the frames, so the caller can show how far along it is.
    """
    near, far = (int(metres / cfg["range_bin"]) for metres in DOPPLER_RANGE)
    window = np.hanning(cfg["loops"])[:, None, None, None]
    received = cube.view(np.int64) != 0  # False where data was lost, see missing_data
    # Average of the received data only: things that never move, such as walls
    background = cube.sum(axis=0) / np.maximum(received.sum(axis=0), 1)

    ranges, dopplers, angles = [], [], []
    for frame, valid in zip(progress(cube), received):
        changes = (frame - background) * valid  # lost data stays zero
        by_distance = range_fft(to_complex(changes))  # (loops, tx, rx, samples)
        by_velocity = np.fft.fft(by_distance[..., near:far] * window, axis=0)
        ranges.append((np.abs(by_distance) ** 2).mean(axis=(0, 1, 2)))
        dopplers.append((np.abs(by_velocity) ** 2).mean(axis=(1, 2, 3)))
        angles.append(angle_power(by_velocity))

    still = (np.abs(range_fft(to_complex(background))) ** 2).mean(axis=(0, 1, 2))
    moving = np.mean(ranges, axis=0)
    dopplers = np.fft.fftshift(dopplers, axes=1)  # put zero velocity in the middle
    return to_db(np.array(ranges)), to_db(dopplers), to_db(np.array(angles)), to_db(still), to_db(moving)


# --- Plot axes ---

def get_axes(cfg, frames):
    """Return the velocity (m/s), time (s) and distance (m) of every bin."""
    loops = cfg["loops"]
    velocity = np.arange(-loops // 2, loops // 2) * cfg["vel_bin"]
    times = np.arange(frames) * cfg["frame_period"]
    distance = np.arange(cfg["samples"]) * cfg["range_bin"]
    return velocity, times, distance
