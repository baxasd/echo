"""Reads the radar settings saved next to a recording."""

import json

SPEED_OF_LIGHT = 299_792_458  # m/s

# The only data format dsp.py can read; other settings would give wrong plots
DATA_LAYOUT = {"adcCfg": "2 1", "adcbufCfg": "-1 0 1 1 1", "lvdsStreamCfg": "-1 0 1 0"}


def load_config(json_path):
    """Read the radar settings from a recording's JSON file."""
    return parse_config(json.loads(json_path.read_text())["cfg"])


def parse_config(lines):
    """Turn radar.cfg commands (no blank lines) into data sizes and real-world units."""
    commands = [line.split() for line in lines]
    cfg = {name: values for name, *values in commands}

    # --- Check the format ---
    if sum(name == "profileCfg" for name, *_ in commands) != 1:
        raise ValueError("Expected exactly one profileCfg")
    for name, expected in DATA_LAYOUT.items():
        if cfg[name] != expected.split():
            raise ValueError(f"Unsupported {name}: {' '.join(cfg[name])} (expected {expected})")

    channel, profile, frame = cfg["channelCfg"], cfg["profileCfg"], cfg["frameCfg"]

    # --- Data sizes ---
    rx = int(channel[0]).bit_count()        # one bit per receiver: 15 = 0b1111 = 4
    tx = int(frame[1]) - int(frame[0]) + 1  # transmitters take turns, one chirp each
    loops = int(frame[2])
    samples = int(profile[9])

    # --- Chirp settings, converted to Hz and seconds ---
    start_freq = float(profile[1]) * 1e9
    idle_time = float(profile[2]) * 1e-6
    adc_start = float(profile[3]) * 1e-6
    ramp_time = float(profile[4]) * 1e-6
    slope = float(profile[7]) * 1e12        # Hz per second
    sample_rate = float(profile[10]) * 1e3

    # --- What one step in distance and velocity is worth ---
    bandwidth = slope * samples / sample_rate  # frequencies covered while sampling
    centre_freq = start_freq + slope * adc_start + bandwidth / 2
    wavelength = SPEED_OF_LIGHT / centre_freq
    chirp_gap = tx * (idle_time + ramp_time)   # time between chirps of the same transmitter

    return {
        "rx": rx,
        "tx": tx,
        "loops": loops,
        "samples": samples,
        "start_freq": start_freq,                         # Hz
        "frame_period": float(frame[4]) * 1e-3,           # seconds
        "range_bin": SPEED_OF_LIGHT / (2 * bandwidth),    # metres
        "vel_bin": wavelength / (2 * loops * chirp_gap),  # m/s
    }
