# Reads the radar settings saved next to a recording.

import json


# --- Constants ---

# Metres per second
SPEED_OF_LIGHT = 299_792_458

# The only data format dsp.py can read; other settings would give wrong plots
DATA_LAYOUT = {"adcCfg": "2 1", "adcbufCfg": "-1 0 1 1 1", "lvdsStreamCfg": "-1 0 1 0"}


# --- Loading ---

def load_config(json_path):
    return parse_config(json.loads(json_path.read_text())["cfg"])


# --- Parsing ---

# Turns radar.cfg commands (no blank lines) into data sizes and real-world units
def parse_config(lines):
    commands = [line.split() for line in lines]
    cfg = {name: values for name, *values in commands}

    # Check the format
    if sum(name == "profileCfg" for name, *_ in commands) != 1:
        raise ValueError("Expected exactly one profileCfg")
    for name, expected in DATA_LAYOUT.items():
        if cfg[name] != expected.split():
            raise ValueError(f"Unsupported {name}: {' '.join(cfg[name])} (expected {expected})")

    channel, profile, frame = cfg["channelCfg"], cfg["profileCfg"], cfg["frameCfg"]

    # Data sizes. The receiver mask has one bit per receiver: 15 = 0b1111 = 4.
    # Transmitters take turns, one chirp each.
    rx = int(channel[0]).bit_count()
    tx = int(frame[1]) - int(frame[0]) + 1
    loops = int(frame[2])
    samples = int(profile[9])

    # Chirp settings, converted to Hz, seconds and Hz per second
    start_freq = float(profile[1]) * 1e9
    idle_time = float(profile[2]) * 1e-6
    adc_start = float(profile[3]) * 1e-6
    ramp_time = float(profile[4]) * 1e-6
    slope = float(profile[7]) * 1e12
    sample_rate = float(profile[10]) * 1e3

    # Bandwidth and centre of the frequencies covered while sampling
    bandwidth = slope * samples / sample_rate
    centre_freq = start_freq + slope * adc_start + bandwidth / 2
    wavelength = SPEED_OF_LIGHT / centre_freq

    # Time between chirps of the same transmitter
    chirp_gap = tx * (idle_time + ramp_time)

    # Frequencies are in Hz, frame_period in seconds, range_bin in metres, vel_bin in m/s
    return {
        "rx": rx,
        "tx": tx,
        "loops": loops,
        "samples": samples,
        "centre_freq": centre_freq,
        "bandwidth": bandwidth,
        "frame_period": float(frame[4]) * 1e-3,
        "range_bin": SPEED_OF_LIGHT / (2 * bandwidth),
        "vel_bin": wavelength / (2 * loops * chirp_gap),
    }
