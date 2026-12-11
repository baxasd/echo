"""Analysis settings, and the radar settings from a capture's JSON file."""

import json

DB_LIMITS = (30, 80)         # colour scale
AZIMUTH_LIMITS = (-20, 0)    # range-azimuth colour scale, dB below each distance's peak
SPEED_OF_LIGHT = 299_792_458  # m/s


def parse_config(lines):
    """Return the data dimensions and the size of each bin in real units.

    `lines` are radar.cfg commands, without blank lines.
    """
    # "frameCfg 0 2 16 ..." -> {"frameCfg": ["0", "2", "16", ...]}
    cfg = {line.split()[0]: line.split()[1:] for line in lines}
    channel, profile, frame = cfg["channelCfg"], cfg["profileCfg"], cfg["frameCfg"]

    rx = int(channel[0]).bit_count()             # bitmask: 15 = 0b1111 = 4 RX
    tx = int(frame[1]) - int(frame[0]) + 1       # chirps per loop, one TX each
    loops = int(frame[2])
    samples = int(profile[9])

    start_freq = float(profile[1]) * 1e9         # GHz -> Hz
    idle_time = float(profile[2]) * 1e-6         # µs -> s
    ramp_time = float(profile[4]) * 1e-6         # µs -> s
    slope = float(profile[7]) * 1e12             # MHz/µs -> Hz/s
    sample_rate = float(profile[10]) * 1e3       # ksps -> samples/s

    bandwidth = slope * samples / sample_rate    # slope x listening time
    wavelength = SPEED_OF_LIGHT / start_freq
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
