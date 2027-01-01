# Turns raw radar samples into distance, velocity and angle over time.

import numpy as np


# --- Reading the recording ---

# Opens the file without reading it all into memory
def load(path):
    return np.memmap(path, dtype=np.int16, mode="r")


# Arranges the raw numbers as (frames, loops, tx, rx, samples // 2, 4).
# Samples are stored in pairs, as four numbers: Q, Q, I, I.
def get_cube(cfg, raw):
    shape = (cfg["loops"], cfg["tx"], cfg["rx"], cfg["samples"] // 2, 4)
    # Drop an unfinished last frame
    leftover = raw.size % np.prod(shape)
    return raw[:raw.size - leftover].reshape(-1, *shape)


# Joins each Q, Q, I, I group into two complex samples
def to_complex(groups):
    pairs = np.empty(groups.shape[:-1] + (2,), dtype=np.complex64)
    pairs.real = groups[..., 2:]
    pairs.imag = groups[..., :2]
    return pairs.reshape(*groups.shape[:-2], -1)


# --- Power and decibels ---

def to_power(signal):
    return np.abs(signal) ** 2


# The tiny offset avoids log of zero
def to_db(power):
    return 10 * np.log10(power + 1e-12)


# Decibels below each row's own peak. Empty rows end up at the bottom.
def to_peak_db(power):
    return to_db(power / np.maximum(power.max(axis=1, keepdims=True), 1e-12))


# --- Distance ---

# Fading out both ends keeps strong echoes from spilling into other distances
def range_fft(samples):
    return np.fft.fft(samples * np.hanning(samples.shape[-1]), axis=-1)


# --- Angle ---

# Returns one frame as a row of 8 antennas: (loops, 8, distance).
# TX1 and TX3 with the 4 receivers act as one row of 8 antennas, half a
# wavelength apart. TX2 sits higher on the board, so it is left out.
def virtual_array(by_velocity):
    loops, tx = by_velocity.shape[:2]
    # TX3 sends two chirps after TX1. Undo how far things moved in between.
    turns = np.fft.fftfreq(loops)[:, None, None] * 2 / tx
    first, last = by_velocity[:, 0], by_velocity[:, 2] * np.exp(-2j * np.pi * turns)
    return np.concatenate([first, last], axis=1)


# What the 8 antennas of virtual_array see for an echo from each direction
# in degrees: (8, directions)
def steering_matrix(directions):
    return np.exp(1j * np.pi * np.outer(np.arange(8), np.sin(np.radians(directions))))


# Delay-and-sum: for each direction, line up the 8 antennas so echoes from there add up.
# Returns (distance, directions).
def angle_power(row, steering):
    weights = steering.conj().T * np.hamming(8)
    return to_power(weights @ row).mean(axis=0).T


# Capon (MVDR): like angle_power, but the weights adapt to the data.
# `loading` is extra noise per antenna, as a share of the average antenna power.
def capon_power(row, steering, loading):
    # X: (distance, 8, loops)
    snapshots = row.transpose(2, 1, 0)

    # How each pair of antennas varies together, for every distance: R = X X^H / N
    covariance = snapshots @ snapshots.conj().swapaxes(1, 2) / snapshots.shape[2]
    antenna_power = np.trace(covariance, axis1=1, axis2=2).real / 8

    # Lost data is all zeros and can't be solved
    valid = antenna_power > 0

    # A little extra power on the diagonal keeps R safe to solve
    loaded = covariance + loading * antenna_power[:, None, None] * np.eye(8)

    # Power = 1 / (a^H R^-1 a), where a is the steering vector of a direction
    solved = np.linalg.solve(loaded[valid], steering)
    power = np.zeros((len(valid), steering.shape[1]))
    power[valid] = 1 / (steering.conj() * solved).sum(axis=1).real
    return power


# --- Full recording ---

# Returns distance, velocity, delay-and-sum angle and Capon angle in dB, one row per frame.
# Velocity and angle only look at `distance_range`, in metres.
# `progress` wraps the frames, so the caller can show how far along it is.
def range_doppler_time(cube, cfg, distance_range, directions, loading, progress=iter):
    near, far = (int(metres / cfg["range_bin"]) for metres in distance_range)
    window = np.hanning(cfg["loops"])[:, None, None, None]
    steering = steering_matrix(directions)

    # False where data was lost, see missing_data
    received = cube.view(np.int64) != 0

    # Average of the received data only: things that never move, such as walls
    background = cube.sum(axis=0) / np.maximum(received.sum(axis=0), 1)

    ranges, dopplers, angles, capons = [], [], [], []
    for frame, valid in zip(progress(cube), received):
        # Remove the background; lost data stays zero
        changes = (frame - background) * valid

        # Both are (loops, tx, rx, distance)
        by_distance = range_fft(to_complex(changes))
        by_velocity = np.fft.fft(by_distance[..., near:far] * window, axis=0)
        ranges.append(to_power(by_distance).mean(axis=(0, 1, 2)))
        dopplers.append(to_power(by_velocity).mean(axis=(1, 2, 3)))

        row = virtual_array(by_velocity)
        angles.append(angle_power(row, steering).mean(axis=0))
        capons.append(capon_power(row, steering, loading).mean(axis=0))

    # Put zero velocity in the middle
    dopplers = np.fft.fftshift(dopplers, axes=1)
    return (to_db(np.array(ranges)), to_db(dopplers),
            to_peak_db(np.array(angles)), to_peak_db(np.array(capons)))


# --- Plot axes ---

# Velocity (m/s), time (s) and distance (m) of every bin
def get_axes(cfg, frames):
    loops = cfg["loops"]
    velocity = np.arange(-loops // 2, loops // 2) * cfg["vel_bin"]
    times = np.arange(frames) * cfg["frame_period"]
    distance = np.arange(cfg["samples"]) * cfg["range_bin"]
    return velocity, times, distance


# --- Recording health ---

# Share of data that was lost, from 0 to 1. capture.py fills lost data with zeros.
# Reading each group of four 2-byte numbers as one 8-byte number makes the check much faster.
def missing_data(cube):
    return np.mean([(frame.view(np.int64) == 0).mean() for frame in cube])


# Table rows (name, value) with the radar settings and basic signal health.
# The strongest still echo is searched from `min_distance` metres onwards.
def diagnostics(cube, cfg, min_distance):
    peak = max(int(cube.max()), -int(cube.min()))

    rx_power, noise, still = [], [], []
    for frame in cube:
        # Both are (loops, tx, rx, samples or distance)
        chirps = to_complex(frame)
        by_distance = range_fft(chirps)
        rx_power.append(to_power(chirps).mean(axis=(0, 1, 3)))
        # Subtracting neighbouring chirps cancels still things and doubles the noise.
        # The median ignores moving things; dividing by ln 2 turns it into a mean.
        changes = to_power(np.diff(by_distance, axis=0)) / 2
        noise.append(np.median(changes, axis=(0, 1, 3)) / np.log(2))
        # Only TX1, as each transmitter has its own phase
        still.append(by_distance[:, 0].mean(axis=0))

    # A receiver far below the others points to a broken antenna or channel
    rx_power = np.mean(rx_power, axis=0)
    rx_levels = to_db(rx_power) - to_db(rx_power.max())

    # Strongest still echo, one complex value per receiver
    still = np.mean(still, axis=0)
    first = int(min_distance / cfg["range_bin"])
    echo_bin = first + np.argmax(to_power(still[:, first:]).mean(axis=0))
    echo = still[:, echo_bin]
    snr = to_db(to_power(echo).mean() / np.mean(noise))
    phases = np.degrees(np.angle(echo * echo[0].conj()))

    max_range = cfg["samples"] * cfg["range_bin"]
    max_velocity = cfg["loops"] / 2 * cfg["vel_bin"]

    return [
        ("Recording", f"{len(cube)} frames, {len(cube) * cfg['frame_period']:.1f} s"),
        ("Antennas", f"{cfg['tx']} TX, {cfg['rx']} RX"),
        ("Frame", f"{cfg['loops']} loops, {cfg['samples']} samples per chirp"),
        ("Centre frequency, bandwidth", f"{cfg['centre_freq'] / 1e9:.2f} GHz, {cfg['bandwidth'] / 1e9:.2f} GHz"),
        ("Range step, maximum", f"{cfg['range_bin'] * 100:.1f} cm, {max_range:.1f} m"),
        ("Velocity step, maximum", f"{cfg['vel_bin']:.2f} m/s, ±{max_velocity:.1f} m/s"),
        ("ADC peak (100% means clipping)", f"{peak / 32768:.1%} of full scale"),
        ("Receiver levels vs strongest", ", ".join(f"{level:.1f}" for level in rx_levels) + " dB"),
        ("Strongest still echo", f"{echo_bin * cfg['range_bin']:.2f} m, SNR {snr:.1f} dB"),
        ("Receiver phases vs RX1 at that echo", ", ".join(f"{phase:.0f}" for phase in phases) + " degrees"),
    ]
