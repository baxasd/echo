"""Turns raw radar samples into distance and velocity over time."""

import numpy as np

DOPPLER_RANGE = (0.5, 3.4)  # metres; the velocity and angle plots only look at this distance
ANGLES = np.arange(-60, 61, 2)  # degrees; the antennas see about 60 to each side
LOADING = 0.01  # Capon: extra noise per antenna, as a share of the average antenna power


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


def to_peak_db(power):
    """Convert each row to decibels below its own peak. Empty rows end up at the bottom."""
    return to_db(power / np.maximum(power.max(axis=1, keepdims=True), 1e-12))


def virtual_array(by_velocity):
    """Return one frame as a row of 8 antennas: (loops, 8, distance)."""
    # TX1 and TX3 with the 4 receivers act as one row of 8 antennas, half a
    # wavelength apart. TX2 sits higher on the board, so it is left out.
    loops, tx = by_velocity.shape[:2]
    # TX3 sends two chirps after TX1. Undo how far things moved in between.
    turns = np.fft.fftfreq(loops)[:, None, None] * 2 / tx
    first, last = by_velocity[:, 0], by_velocity[:, 2] * np.exp(-2j * np.pi * turns)
    return np.concatenate([first, last], axis=1)


def angle_power(by_velocity):
    """Return signal power by direction, from the velocity FFT of one frame."""
    row = virtual_array(by_velocity)
    # For each direction, line up the 8 antennas so echoes from there add up
    delays = np.outer(np.sin(np.radians(ANGLES)), np.arange(8))
    steering = np.exp(-1j * np.pi * delays) * np.hamming(8)
    return (np.abs(steering @ row) ** 2).mean(axis=(0, 2))


def capon_power(by_velocity):
    """Like angle_power, but with Capon (MVDR) weights that adapt to the data."""
    snapshots = virtual_array(by_velocity).transpose(2, 1, 0)  # X: (distance, 8, loops)
    # How each pair of antennas varies together, for every distance: R = X X^H / N
    covariance = snapshots @ snapshots.conj().swapaxes(1, 2) / snapshots.shape[2]
    antenna_power = np.trace(covariance, axis1=1, axis2=2).real / 8
    valid = antenna_power > 0  # lost data is all zeros and can't be solved
    # A little extra power on the diagonal keeps R safe to solve
    loaded = covariance + LOADING * antenna_power[:, None, None] * np.eye(8)

    # What the antennas see for an echo from each direction. angle_power multiplies
    # by the opposite phase to cancel this, hence the plus sign here.
    steering = np.exp(1j * np.pi * np.outer(np.arange(8), np.sin(np.radians(ANGLES))))
    solved = np.linalg.solve(loaded[valid], steering)  # R^-1 a

    power = np.zeros((len(valid), len(ANGLES)))
    power[valid] = 1 / (steering.conj() * solved).sum(axis=1).real  # 1 / (a^H R^-1 a)
    return power.mean(axis=0)


def range_doppler_time(cube, cfg, progress=iter):
    """Return signal strength in dB by distance, velocity and angle, one row per frame.

    Angles come twice, from delay-and-sum and from Capon, in dB below each frame's peak.
    Also returns two range profiles for the whole recording: still and moving things.
    `progress` wraps the frames, so the caller can show how far along it is.
    """
    near, far = (int(metres / cfg["range_bin"]) for metres in DOPPLER_RANGE)
    window = np.hanning(cfg["loops"])[:, None, None, None]
    received = cube.view(np.int64) != 0  # False where data was lost, see missing_data
    # Average of the received data only: things that never move, such as walls
    background = cube.sum(axis=0) / np.maximum(received.sum(axis=0), 1)

    ranges, dopplers, angles, capons = [], [], [], []
    for frame, valid in zip(progress(cube), received):
        changes = (frame - background) * valid  # lost data stays zero
        by_distance = range_fft(to_complex(changes))  # (loops, tx, rx, samples)
        by_velocity = np.fft.fft(by_distance[..., near:far] * window, axis=0)
        ranges.append((np.abs(by_distance) ** 2).mean(axis=(0, 1, 2)))
        dopplers.append((np.abs(by_velocity) ** 2).mean(axis=(1, 2, 3)))
        angles.append(angle_power(by_velocity))
        capons.append(capon_power(by_velocity))

    still = (np.abs(range_fft(to_complex(background))) ** 2).mean(axis=(0, 1, 2))
    moving = np.mean(ranges, axis=0)
    dopplers = np.fft.fftshift(dopplers, axes=1)  # put zero velocity in the middle
    return (to_db(np.array(ranges)), to_db(dopplers), to_peak_db(np.array(angles)),
            to_peak_db(np.array(capons)), to_db(still), to_db(moving))


# --- Plot axes ---

def get_axes(cfg, frames):
    """Return the velocity (m/s), time (s) and distance (m) of every bin."""
    loops = cfg["loops"]
    velocity = np.arange(-loops // 2, loops // 2) * cfg["vel_bin"]
    times = np.arange(frames) * cfg["frame_period"]
    distance = np.arange(cfg["samples"]) * cfg["range_bin"]
    return velocity, times, distance
