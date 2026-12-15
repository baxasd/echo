# Imports
from pathlib import Path
import dearpygui.dearpygui as dpg
import numpy as np
from utils.config import DB_LIMITS, load_config
from utils.dsp import DOPPLER_RANGE, get_axes, get_cube, load, doppler_time, range_time

# DPG Settings
COLORMAP = dpg.mvPlotColormap_Plasma
SCALE = 2                     # diplay scaling; Dear PyGui does not detect it (1 = normal screen)

# Functions
def create_heatmap(tag, title, y_title):
    """ Creates heatmaps when called with correct arguments"""
    with dpg.plot(label=title, tag=tag, no_menus=True):
        dpg.add_plot_axis(dpg.mvXAxis, label="Time (s)", tag=f"{tag}_x")
        dpg.add_plot_axis(dpg.mvYAxis, label=y_title, tag=f"{tag}_y")

def to_image(heat):
    """ Turns and controls DB to Color conversion """
    colors = np.array([dpg.sample_colormap(COLORMAP, i / 255) for i in range(256)], dtype=np.float32)
    low, high = DB_LIMITS
    levels = np.clip((heat - low) / (high - low) * 255, 0, 255).astype(np.uint8)
    return colors[levels.T[::-1]]

def get_bounds(x, y):
    """ Get bounds and corners of the heatmap """
    dx, dy = x[1] - x[0], y[1] - y[0]
    return {"bounds_min": (x[0] - dx / 2, y[0] - dy / 2), "bounds_max": (x[-1] + dx / 2, y[-1] + dy / 2)}

def show_heatmap(tag, heat, x, y):
    """ Replaces the old capture's image in a plot """
    dpg.delete_item(f"{tag}_y", children_only=True)
    texture = dpg.add_static_texture(len(x), len(y), to_image(heat).ravel(), parent="textures")
    dpg.add_image_series(texture, parent=f"{tag}_y", **get_bounds(x, y))
    dpg.fit_axis_data(f"{tag}_x")
    dpg.fit_axis_data(f"{tag}_y")

def show_capture(path):
    cfg = load_config(path.with_suffix(".json"))
    cube = get_cube(cfg, load(path))
    if len(cube) < 2:                             # the time axis needs two points
        raise ValueError("The capture has fewer than two complete frames")
    velocity, times, distance = get_axes(cfg, len(cube))

    distances, velocities = range_time(cube), doppler_time(cube, cfg)

    dpg.delete_item("textures", children_only=True)
    show_heatmap("time", distances, times, distance)
    show_heatmap("doppler", velocities, times, velocity)
    return cfg, len(cube)

def describe(name, cfg, frames):
    """ Capture details for the sidebar """

    return {
        "File": name,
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
    dpg.create_context()
    dpg.configure_app(manual_callback_management=True)  # run callbacks in our loop, not another thread

    # Create window scaled window. Scale may need to be adjusted depending on the screen
    dpg.create_viewport(title="Echo", width=1200 * SCALE, height=700 * SCALE)
    with dpg.font_registry():
        dpg.bind_font(dpg.add_font(str(Path(__file__).parent / "utils" / "font.ttf"), 15 * SCALE))

    def open_file(sender, app_data):
        path = Path(app_data["file_path_name"])
        try:
            cfg, frames = show_capture(path)
        except (OSError, ValueError, LookupError, MemoryError) as error:
            # Missing or invalid files; the previous capture stays open
            dpg.set_value("error_text", f"Could not open {path.name}\n\n{type(error).__name__}: {error}")
            dpg.show_item("error")
            return
        dpg.hide_item("info")
        dpg.delete_item("info_table", children_only=True, slot=1)  # slot 1 holds the rows
        for key, value in describe(path.name, cfg, frames).items():
            with dpg.table_row(parent="info_table"):
                dpg.add_text(key)
                dpg.add_text(value)

    dpg.add_texture_registry(tag="textures")

    with dpg.file_dialog(label="Open capture", default_path="captures", callback=open_file,
                         show=False, modal=True, width=700 * SCALE, height=400 * SCALE, tag="open_dialog"):
        dpg.add_file_extension(".bin")

    with dpg.window(label="Echo", modal=True, show=False, autosize=True, tag="error"):
        dpg.add_text(tag="error_text")

    with dpg.window(tag="main"):
        with dpg.group(horizontal=True):
            with dpg.child_window(width=200 * SCALE, border=True):
                with dpg.child_window(height=-38 * SCALE, border=False):
                    dpg.add_text("Echo")
                    dpg.add_separator()
                    dpg.add_spacer(height=4 * SCALE)
                    dpg.add_text("No capture open", wrap=0, tag="info")
                    with dpg.table(header_row=False, tag="info_table"):
                        dpg.add_table_column()
                        dpg.add_table_column()
                dpg.add_button(label="Open", width=-1, height=30 * SCALE,
                               callback=lambda: dpg.show_item("open_dialog"))

            with dpg.subplots(2, 1, link_all_x=True, width=-72 * SCALE, height=-1):
                create_heatmap("time", "Range-time", "Distance (m)")
                create_heatmap("doppler", f"Doppler-time, {DOPPLER_RANGE[0]}-{DOPPLER_RANGE[1]} m",
                               "Velocity (m/s), + is moving away")

            dpg.add_colormap_scale(label="dB", colormap=COLORMAP, min_scale=DB_LIMITS[0], max_scale=DB_LIMITS[1],
                                   width=64 * SCALE, height=-1)

    dpg.set_primary_window("main", True)          # fill the whole window
    dpg.setup_dearpygui()
    dpg.show_viewport()

    while dpg.is_dearpygui_running():
        dpg.run_callbacks(dpg.get_callback_queue())
        dpg.render_dearpygui_frame()
    dpg.destroy_context()

if __name__ == "__main__":
    main()