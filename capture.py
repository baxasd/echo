"""Capture raw ADC data from an IWR6843 + DCA1000EVM (Windows)."""

import json
import socket
import struct
import time
from pathlib import Path

import serial

PORT = "/dev/ttyUSB0"
SECONDS = 120
CFG_PATH = "utils/radar.cfg"
OUT_DIR = Path("captures")

PC_IP = "192.168.33.30"
DCA_ADDRESS = ("192.168.33.180", 4096)
CONFIG_PORT = 4096
DATA_PORT = 4098


def dca(sock, code, payload=b""):
    """Send a command to the DCA1000. Return True if it reports success."""
    packet = struct.pack("<HHH", 0xA55A, code, len(payload)) + payload + struct.pack("<H", 0xEEAA)
    sock.sendto(packet, DCA_ADDRESS)
    reply = sock.recv(2048)
    return reply[4:6] == b"\x00\x00"


def radar(uart, line, check=True):
    """Send a command to the radar and wait for "Done"."""
    uart.reset_input_buffer()
    uart.write((line + "\n").encode())
    reply = uart.read_until(b"Done")
    if check and b"Done" not in reply:
        raise RuntimeError(f"Radar rejected '{line}': {reply.decode(errors='ignore')}")


def setup_dca(sock):
    dca(sock, 0x06)  # stop any leftover recording
    commands = [
        (0x09, b""),                                 # connect
        (0x03, bytes([1, 2, 1, 2, 3, 30])),          # raw mode, 2-lane LVDS, Ethernet, 16-bit
        (0x0B, struct.pack("<HHH", 1472, 3125, 0)),  # packet size, packet delay
    ]
    for code, payload in commands:
        if not dca(sock, code, payload):
            raise RuntimeError(f"DCA1000 command 0x{code:02X} failed")


def record(data_socket, path):
    """Write incoming ADC data to `path` for SECONDS. Lost packets become zeros."""
    end_time = time.time() + SECONDS
    with open(path, "wb") as out:
        while time.time() < end_time:
            try:
                packet = data_socket.recv(2048)
            except socket.timeout:
                continue
            # Header: 4-byte sequence number, 6-byte position of this data in the stream.
            position = int.from_bytes(packet[4:10], "little")
            if position >= out.tell():  # ignore late or duplicate packets
                out.write(bytes(position - out.tell()))  # fill any gap
                out.write(packet[10:])


def main():
    lines = Path(CFG_PATH).read_text().splitlines()
    cfg = [l.strip() for l in lines if l.strip() and not l.startswith("%")]

    OUT_DIR.mkdir(exist_ok=True)
    name = time.strftime("%Y%m%d_%H%M%S")
    bin_path = OUT_DIR / f"{name}.bin"

    with serial.Serial(PORT, 115200, timeout=3) as uart, \
         socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as config_socket, \
         socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as data_socket:

        config_socket.bind((PC_IP, CONFIG_PORT))
        config_socket.settimeout(2)
        data_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
        data_socket.bind((PC_IP, DATA_PORT))
        data_socket.settimeout(0.2)

        print("Capture pipeline ready, starting the sensor...")

        try:
            setup_dca(config_socket)
            for line in cfg:
                if line != "sensorStart":
                    radar(uart, line)

            # DCA1000 must be listening before the radar starts.
            if not dca(config_socket, 0x05):
                raise RuntimeError("DCA1000 record start failed")
            radar(uart, "sensorStart")
            print(f"Sensor start is successful, start recording for {SECONDS} seconds")
            record(data_socket, bin_path)
        finally:
            radar(uart, "sensorStop", check=False)
            dca(config_socket, 0x06)

    size = bin_path.stat().st_size
    if size == 0:
        raise RuntimeError("No data received from the DCA1000")

    info = {"seconds": SECONDS, "cfg": cfg}
    (OUT_DIR / f"{name}.json").write_text(json.dumps(info, indent=2))
    print(f"Saved {size} bytes to {bin_path}")


if __name__ == "__main__":
    main()
