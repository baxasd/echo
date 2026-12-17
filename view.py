# Imports
from pathlib import Path
from PySide6.QtCore import QRectF                 # import PySide6 first, so pyqtgraph uses it
from PySide6.QtWidgets import (QApplication, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QVBoxLayout, QWidget)
import pyqtgraph as pg
import qt_themes
from utils.config import DB_LIMITS, load_config
from utils.dsp import DOPPLER_RANGE, get_axes, get_cube, load, range_doppler_time

# Settings
THEME = "catppuccin_latte"
COLORMAP = "plasma"
SIDEBAR_WIDTH = 240

# Functions
def create_heatmap(graphics, row, title, y_title):
    """ Adds an empty plot and returns it with its image """
    plot = graphics.addPlot(row=row, col=0, title=title)
    plot.setLabel("bottom", "Time (s)")
    plot.setLabel("left", y_title)
    plot.getAxis("left").setWidth(60)             # same width, so both time axes line up
    image = pg.ImageItem()
    plot.addItem(image)
    return plot, image

def show_heatmap(plot, image, heat, x, y):
    """ Replaces the image in a plot; each bin is centred on its value """
    dx, dy = x[1] - x[0], y[1] - y[0]
    image.setImage(heat, autoLevels=False)        # keep the colour bar's limits
    image.setRect(QRectF(x[0] - dx / 2, y[0] - dy / 2, len(x) * dx, len(y) * dy))
    plot.autoRange(padding=0)

def read_capture(path):
    """ Returns the settings, axes and both heatmaps of a capture """
    cfg = load_config(path.with_suffix(".json"))
    cube = get_cube(cfg, load(path))
    if len(cube) < 2:                             # the time axis needs two points
        raise ValueError("The capture has fewer than two complete frames")
    return cfg, get_axes(cfg, len(cube)), range_doppler_time(cube, cfg)

def describe(cfg, frames):
    """ Capture details for the sidebar, two per row """
    return {
        "Duration": f"{frames * cfg['frame_period']:.1f} s",
        "Frames": f"{frames}",
        "Frame period": f"{cfg['frame_period'] * 1000:.0f} ms",
        "Antennas": f"{cfg['tx']} TX, {cfg['rx']} RX",
        "Chirp loops": f"{cfg['loops']}",
        "Samples": f"{cfg['samples']}",
        "Range bin": f"{cfg['range_bin'] * 100:.1f} cm",
        "Velocity bin": f"{cfg['vel_bin']:.2f} m/s",
    }

def main():
    """ Main controller of the application """
    app = QApplication([])
    qt_themes.set_theme(THEME)
    pg.setConfigOptions(background="w", foreground="k")  # plots do not follow the Qt theme

    # ---------- Main window: sidebar | plots and colour bar ----------
    window = QMainWindow()
    window.setWindowTitle("Echo")
    window.resize(1200, 700)
    window.setCentralWidget(QWidget())
    layout = QHBoxLayout(window.centralWidget())

    # ----- Sidebar -----
    sidebar = QWidget()
    sidebar.setFixedWidth(SIDEBAR_WIDTH)
    side = QVBoxLayout(sidebar)
    layout.addWidget(sidebar)

    # Title
    side.addWidget(QLabel("Echo"))
    side.addSpacing(12)

    # Data source: open button and current file
    open_button = QPushButton("Open File")
    file_name = QLabel("No capture open")
    side.addWidget(QLabel("DATA SOURCE"))
    side.addWidget(open_button)
    side.addWidget(file_name)
    side.addSpacing(12)

    # Capture details: filled by open_file
    details = QGridLayout()
    side.addWidget(QLabel("CAPTURE DETAILS"))
    side.addLayout(details)
    side.addStretch()                             # push everything to the top

    # ----- Plots: stacked, with a shared time axis -----
    graphics = pg.GraphicsLayoutWidget()
    layout.addWidget(graphics)
    range_plot, range_image = create_heatmap(graphics, 0, "Range-time", "Distance (m)")
    doppler_plot, doppler_image = create_heatmap(
        graphics, 1, f"Doppler-time, {DOPPLER_RANGE[0]}-{DOPPLER_RANGE[1]} m", "Velocity (m/s), + is moving away")
    doppler_plot.setXLink(range_plot)

    # ----- Colour bar: shared by both plots -----
    colour_bar = pg.ColorBarItem(values=DB_LIMITS, colorMap=COLORMAP, label="dB")
    colour_bar.setImageItem([range_image, doppler_image])
    graphics.addItem(colour_bar, row=0, col=1, rowspan=2)

    # ---------- Action: open a capture ----------
    def open_file():
        name, _ = QFileDialog.getOpenFileName(window, "Open capture", "captures", "Captures (*.bin)")
        if not name:                              # cancelled
            return
        path = Path(name)
        try:
            cfg, (velocity, times, distance), (ranges, dopplers) = read_capture(path)
        except (OSError, ValueError, LookupError, MemoryError) as error:
            # Missing or invalid files; the previous capture stays open
            QMessageBox.critical(window, "Echo", f"Could not open {path.name}\n\n{type(error).__name__}: {error}")
            return
        show_heatmap(range_plot, range_image, ranges, times, distance)
        show_heatmap(doppler_plot, doppler_image, dopplers, times, velocity)

        file_name.setText(path.name)
        while details.count():                    # remove the previous capture's details
            details.takeAt(0).widget().setParent(None)
        for i, (label, value) in enumerate(describe(cfg, len(times)).items()):
            tile = QLabel(f"{label}\n{value}")
            tile.setFrameShape(QLabel.Shape.StyledPanel)
            details.addWidget(tile, i // 2, i % 2)

    open_button.clicked.connect(open_file)

    # ---------- Run until the window is closed ----------
    window.show()
    app.exec()

if __name__ == "__main__":
    main()
