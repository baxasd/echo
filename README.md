# Echo

**Raw ADC Data Processor for mmWave Radar**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![Linux](https://img.shields.io/badge/Linux-FCC624?style=flat-square&logo=linux&logoColor=black)
![Radar](https://img.shields.io/badge/Radar-IWR6843-CC0000?style=flat-square)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE.md)


## Try it without a radar

The repo includes a 60-second recording, stored with [Git LFS](https://git-lfs.com).

```bash
sudo apt install git-lfs python3-venv
git lfs install
git clone https://github.com/baxasd/echo.git
cd echo

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python view.py data/test.bin
```

This writes `reports/test.pdf`, one page with all the plots.

To process your own recording, pass its file name: `python view.py captures/<name>.bin`.

## Initial Hardware setup

1. Flash `xwr68xx_mmw_demo.bin` from mmWave SDK 3.6 to the IWR6843 with UniFlash. Switch the board to functional mode and press reset.
2. Join the boards with the 60-pin cable. On the DCA1000, set SW2.5 to **SW CONFIG** and the lane switch to 2-lane / xWR16xx-68xx.
3. Connect the radar to your computer over USB and the DCA1000 over Ethernet.

Board manuals are in [`docs/Guide`](docs/Guide), and printable enclosure parts are in [`docs/Design Files`](docs/Design%20Files).

## Linux setup

These commands are for Ubuntu and Debian.

```bash
sudo usermod -aG dialout $USER
```

**Network.** The DCA1000 expects your computer at `192.168.33.30`. Find your Ethernet interface with `ip link` and use it in place of `enp3s0`.

```bash
sudo nmcli con add type ethernet ifname enp3s0 con-name dca1000 \
  ipv4.method manual ipv4.addresses 192.168.33.30/24
sudo nmcli con up dca1000
```

**Receive buffer.** `capture.py` asks for 16 MB, but Linux usually allows much less.

```bash
echo "net.core.rmem_max=16777216" | sudo tee /etc/sysctl.d/90-dca1000.conf
sudo sysctl --system
```

> [!WARNING]
> Don't skip the buffer step. If it overflows, packets are lost, and Echo fills the gaps with zeros. The title of the report shows the share as **missing data**.

> [!NOTE]
> If you use a firewall, allow incoming UDP on ports 4096 and 4098.

## Recording

```bash
python capture.py
```

Set these at the top of `capture.py`:

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `PORT` | `/dev/ttyUSB0` | The radar's "Enhanced" serial port. `ls -l /dev/serial/by-id/` lists both; it is usually the one with `if00`. |
| `SECONDS` | `120` | Recording length. Two minutes takes about 450 MB. |

Chirp and frame settings are in [`utils/radar.cfg`](utils/radar.cfg). The current profile records 20 frames per second, with 4.9 cm range bins and 0.75 m/s velocity bins.

> [!IMPORTANT]
> Let the recording finish. The `.json` file is written last, and the viewer can't open a `.bin` without it.

## Data format

Each recording is a pair of files in `captures/`, named by date and time:

- **`.bin`** holds little-endian `int16` samples, ordered by frame, chirp, receiver and sample. Values come in groups of four, `Q0 Q1 I0 I1`, covering two complex samples.
- **`.json`** holds the recording length and the radar commands used, so old captures still open after you change `radar.cfg`.

The file contains every antenna, and the viewer averages all transmitter-receiver pairs.

## License

[MIT](LICENSE.md)
