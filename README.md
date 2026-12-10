# Echo

Raw ADC capture from a TI **IWR6843** radar through a **DCA1000EVM**, driven from Python.
No mmWave Studio needed.

## Setup (once, can be skipped if already done)

1. Flash `xwr68xx_mmw_demo.bin` (mmWave SDK 3.6) to the IWR6843 with UniFlash, then set the board to functional mode and press reset.
2. Connect the DCA1000 with the 60-pin cable. Set DCA1000 switch SW2.5 to **SW CONFIG**, and set the lane switch to 2-lane / xWR16xx-68xx.
3. Set the PC Ethernet adapter to the static IP **192.168.33.30** with mask 255.255.255.0. Allow Python through Windows Firewall (UDP 4096 and 4098).
4. Create the Python environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Use

```
python capture.py 
```

Set `PORT` and `SECONDS` at the top of `capture.py`. For `PORT`, use the radar's "Enhanced" / User UART COM port.

Each capture writes two files:
- `captures/<name>.bin`: the raw stream, int16 little-endian, laid out as `frames x chirps x rx x samples x (I,Q)`. The I/Q order is set by `adcbufCfg` in `utils/radar.cfg` (currently Q first). Any lost packets are zero-filled, so frames stay aligned.
- `captures/<name>.json`: the capture duration and the radar config lines.

Radar settings live in `utils/radar.cfg`.