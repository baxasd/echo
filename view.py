# Imports
from pathlib import Path

import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFileDialog, QPushButton, QVBoxLayout, QWidget

from utils.config import DB_LIMITS, FRAME, load_config
from utils.dsp import get_axes, get_cube, load, range_doppler, range_time

# Functions
def create_heatmap(win, title, x_title):
    img = pg.ImageItem()
    plot = win.addPlot(title=title, labels={"bottom": x_title, "left": "Distance (m)"})
    plot.setMenuEnabled(False)
    plot.hideButtons()
    plot.addItem(img)
    plot.addColorBar(img, colorMap="plasma", values=DB_LIMITS, label="dB", interactive=False)
    return plot, img

def update_heatmap(plot, img, heat, x, y):
    dx, dy = x[1] - x[0], y[1] - y[0]
    left, bottom = x[0] - dx / 2, y[0] - dy / 2
    width, height = dx * len(x), dy * len(y)

    img.setImage(heat, autoLevels=False)          # keep the colour bar's dB limits
    # Scale pixels to real units, with each cell centred on its x/y value
    img.setRect(left, bottom, width, height)
    # Fit the axes to the heatmap, with no empty border around it
    plot.setRange(xRange=(left, left + width), yRange=(bottom, bottom + height), padding=0)

def show_capture(doppler_plot, doppler_img, time_plot, time_img, path):
    cfg = load_config(path.with_suffix(".json"))
    cube = get_cube(cfg["tx"] * cfg["loops"], cfg["rx"], cfg["samples"], load(path))
    velocity, time, distance = get_axes(cfg, len(cube))

    update_heatmap(doppler_plot, doppler_img, range_doppler(cube, FRAME, cfg["tx"]), velocity, distance)
    doppler_plot.setTitle(f"Range-Doppler at {time[FRAME]:.1f} s")
    update_heatmap(time_plot, time_img, range_time(cube), time, distance)

def main():
    pg.setConfigOptions(background="#14161a", foreground="#d0d4da")
    pg.mkQApp()
    window = QWidget(windowTitle="Echo")
    window.resize(1400, 650)

    win = pg.GraphicsLayoutWidget()
    win.ci.setContentsMargins(20, 20, 20, 20)
    win.ci.setSpacing(30)
    doppler_plot, doppler_img = create_heatmap(win, "Range-Doppler", "Velocity (m/s)")
    time_plot, time_img = create_heatmap(win, "Range-time", "Time (s)")

    def open_file():
        path, _ = QFileDialog.getOpenFileName(window, "Open capture", "captures", "Radar capture (*.bin)")
        if path:                                  # empty if cancelled
            show_capture(doppler_plot, doppler_img, time_plot, time_img, Path(path))
            window.setWindowTitle(f"Echo - {Path(path).name}")

    button = QPushButton("Open")
    button.clicked.connect(open_file)

    layout = QVBoxLayout(window)
    layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignLeft)
    layout.addWidget(win)

    window.show()
    pg.exec()                                     # keep the window open

if __name__ == "__main__":
    main()
