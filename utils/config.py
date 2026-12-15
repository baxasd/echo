"""Analysis settings, and the radar settings from a capture's JSON file."""

import json

DB_LIMITS = (30, 80)         # colour scale
SPEED_OF_LIGHT = 299_792_458  # m/s

# The only raw data layout dsp.get_cube can read: complex 16-bit, Q before I, no headers
DATA_LAYOUT = {"adcCfg": "2 1", "adcbufCfg": "-1 0 1 1 1", "lvdsStreamCfg": "-1 0 1 0"}


def parse_config(lines):
    """Return the data dimensions and the size of each bin in real units.

    `lines` are radar.cfg commands, without blank lines.
    """
    # "frameCfg 0 2 16 ..." -> {"frameCfg": ["0", "2", "16", ...]}
    cfg = {line.split()[0]: line.split()[1:] for line in lines}
    if sum(line.split()[0] == "profileCfg" for line in lines) != 1:
        raise ValueError("Expected exactly one profileCfg")
    for name, expected in DATA_LAYOUT.items():
        if cfg[name] != expected.split():
            raise ValueError(f"Unsupported {name}: {' '.join(cfg[name])} (expected {expected})")

    channel, profile, frame = cfg["channelCfg"], cfg["profileCfg"], cfg["frameCfg"]

    rx = int(channel[0]).bit_count()             # bitmask: 15 = 0b1111 = 4 RX
    tx = int(frame[1]) - int(frame[0]) + 1       # chirps per loop, one TX each
    loops = int(frame[2])
    samples = int(profile[9])

    start_freq = float(profile[1]) * 1e9         # GHz -> Hz
    idle_time = float(profile[2]) * 1e-6         # µs -> s
    adc_start = float(profile[3]) * 1e-6         # µs -> s
    ramp_time = float(profile[4]) * 1e-6         # µs -> s
    slope = float(profile[7]) * 1e12             # MHz/µs -> Hz/s
    sample_rate = float(profile[10]) * 1e3       # ksps -> samples/s

    bandwidth = slope * samples / sample_rate    # slope x listening time
    centre_freq = start_freq + slope * adc_start + bandwidth / 2  # middle of the sampled part
    wavelength = SPEED_OF_LIGHT / centre_freq
    chirp_gap = tx * (idle_time + ramp_time)     # time between chirps of the same TX

    return {
        "rx": rx,
        "tx": tx,
        "loops": loops,
        "samples": samples,
        "frame_period": float(frame[4]) * 1e-3,                # seconds
        "range_bin": SPEED_OF_LIGHT / (2 * bandwidth),         # metres
        "vel_bin": wavelength / (2 * loops * chirp_gap),       # m/s
    }


def load_config(json_path):
    """Read a capture's JSON file and parse the radar commands in it."""
    return parse_config(json.loads(json_path.read_text())["cfg"])
