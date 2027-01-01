# mmwave-dsp

Raw ADC capture and signal processing for the TI IWR6843LEVM with a DCA1000EVM.

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)


## Quick Start

The repository includes a 60-second demo recording for testing. The commands are for Ubuntu and Debian.

### 1. Install the tools

Git LFS is needed to download the sample recording (about 236 MB).

```bash
sudo apt install git git-lfs python3-venv
git lfs install
```

### 2. Download the project

```bash
git clone https://github.com/baxasd/mmwave-dsp.git
cd mmwave-dsp
```

### 3. Set up Python

A virtual environment keeps the project's packages separate from your system.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4. Create the report

```bash
python view.py data/test.bin
```

Open `reports/test.pdf` to see the results.

> [!TIP]
> If `view.py` can't read `test.bin`, check its size. A file of only a few bytes means the recording wasn't downloaded. Run `git lfs pull`.

The report is written to `reports/test.pdf`.

## Hardware setup

Board manuals are in [`docs/Guide`](docs/Guide)

## Data format

Each recording is a pair of files:

- `.bin`: little-endian `int16` samples, ordered by frame, chirp, receiver and sample, in groups of `Q0 Q1 I0 I1`
- `.json`: recording length and the radar commands used

## Limitations

Angle estimates are not phase-calibrated, and accuracy has not yet been validated against ground truth.

## License

[MIT](LICENSE.md)