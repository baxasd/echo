# Imports
import time
from pathlib import Path
import dearpygui.dearpygui as dpg
import numpy as np
from utils.config import AZIMUTH_LIMITS, DB_LIMITS, load_config
from utils.dsp import get_axes, get_cube, load, micro_doppler, range_azimuth, range_doppler, range_time

# DPG Settings
COLORMAP = dpg.mvPlotColormap_Plasma
SCALE = 2                     # diplay scaling; Dear PyGui does not detect it (1 = normal screen)
PLOTS = ("doppler", "azimuth", "time", "micro")

# Functions
def create_heatmap(tag, title, x_title, width, height, y_title="Distance (m)"):
    """ Creates heatmaps when called with correct arguments"""
    with dpg.plot(label=title, tag=tag, no_menus=True, width=width, height=height):
        dpg.add_plot_axis(dpg.mvXAxis, label=x_title, tag=f"{tag}_x")
        dpg.add_plot_axis(dpg.mvYAxis, label=y_title, tag=f"{tag}_y")
    dpg.bind_colormap(tag, COLORMAP)

def to_values(heat):
    """Flatten numpy array to make data compatible with DPG"""
    return heat.T[::-1].ravel().tolist()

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

def clear_plot(tag):
    """ Removes old capture data when loaded with new capture """
    dpg.delete_item(f"{tag}_y", children_only=True)
    dpg.fit_axis_data(f"{tag}_x")
    dpg.fit_axis_data(f"{tag}_y")

def show_capture(path):
    cfg = load_config(path.with_suffix(".json"))
    cube = get_cube(cfg["tx"] * cfg["loops"], cfg["rx"], cfg["samples"], load(path))
    if len(cube) < 2:                             # the time axis needs two points
        raise ValueError("The capture has fewer than two complete frames")
    velocity, times, distance, angle = get_axes(cfg, len(cube))

    doppler, image = range_doppler(cube, 0, cfg["tx"]), to_image(range_time(cube))

    clear_plot("doppler")
    dpg.add_heat_series(to_values(doppler), len(distance), len(velocity), parent="doppler_y", tag="doppler_heat",
                        format="", scale_min=DB_LIMITS[0], scale_max=DB_LIMITS[1], **get_bounds(velocity, distance))

    clear_plot("azimuth")
    dpg.add_heat_series(to_values(range_azimuth(cube, 0, cfg["tx"])), len(distance), len(angle), parent="azimuth_y",
                        tag="azimuth_heat", format="", scale_min=AZIMUTH_LIMITS[0], scale_max=AZIMUTH_LIMITS[1],
                        **get_bounds(angle, distance))

    clear_plot("time")
    dpg.delete_item("textures", children_only=True)
    texture = dpg.add_static_texture(len(times), len(distance), image.ravel(), parent="textures")
    dpg.add_image_series(texture, parent="time_y", **get_bounds(times, distance))

    clear_plot("micro")
    image = to_image(micro_doppler(cube, cfg["tx"]))
    texture = dpg.add_static_texture(len(times), len(velocity), image.ravel(), parent="textures")
    dpg.add_image_series(texture, parent="micro_y", **get_bounds(times, velocity))
    return cube, cfg

def show_frame(cube, cfg, frame):
    dpg.set_value("doppler_heat", [to_values(range_doppler(cube, frame, cfg["tx"]))])
    dpg.set_value("azimuth_heat", [to_values(range_azimuth(cube, frame, cfg["tx"]))])
    dpg.configure_item("doppler", label=f"Range-Doppler at {frame * cfg['frame_period']:.1f} s###doppler")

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

    # Empty state of an application
    cube, cfg, start, shown = None, None, 0, None  # the open capture, its start time and visible frame
    row_height = None                              # plot height, half the window
    
    def open_file(sender, app_data):
        nonlocal cube, cfg, start, shown
        path = Path(app_data["file_path_name"])
        try:
            cube, cfg = show_capture(path)
        except (OSError, ValueError, LookupError, MemoryError) as error:
            # Missing or invalid files; the previous capture keeps playing
            dpg.set_value("error_text", f"Could not open {path.name}\n\n{type(error).__name__}: {error}")
            dpg.show_item("error")
            return
        start, shown = time.perf_counter(), None
        dpg.hide_item("info")
        dpg.delete_item("info_table", children_only=True, slot=1)  # slot 1 holds the rows
        for key, value in describe(path.name, cfg, len(cube)).items():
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
            with dpg.child_window(width=200 * SCALE, border=True, tag="sidebar"):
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

            with dpg.table(header_row=False, policy=dpg.mvTable_SizingStretchSame, width=-72 * SCALE):
                dpg.add_table_column()
                dpg.add_table_column()
                with dpg.table_row():
                    create_heatmap("doppler", "Range-Doppler###doppler", "Velocity (m/s)", -1, -1)
                    create_heatmap("azimuth", "Range-azimuth (relative to peak)", "Angle", -1, -1)
                with dpg.table_row():
                    create_heatmap("time", "Range-time", "Time (s)", -1, -1)
                    create_heatmap("micro", "Micro-Doppler", "Time (s)", -1, -1, "Velocity (m/s)")
                # x axis is sin(angle), where the FFT bins are evenly spaced; label it in degrees
                dpg.set_axis_ticks("azimuth_x", tuple((f"{d}°", float(np.sin(np.radians(d))))
                                                      for d in (-60, -30, 0, 30, 60)))

            dpg.add_colormap_scale(label="dB", colormap=COLORMAP, min_scale=DB_LIMITS[0], max_scale=DB_LIMITS[1],
                                   width=64 * SCALE, height=-1)

    dpg.set_primary_window("main", True)          # fill the whole window
    dpg.setup_dearpygui()
    dpg.show_viewport()

    while dpg.is_dearpygui_running():
        dpg.run_callbacks(dpg.get_callback_queue())
        # Split the window height between the two rows of plots, also after a resize
        height = dpg.get_item_rect_size("sidebar")[1] // 2 - 4 * SCALE
        if height > 0 and height != row_height:
            for tag in PLOTS:
                dpg.configure_item(tag, height=height)
            row_height = height
        if cube is not None:
            # Real-time speed, looping back to the start
            frame = int((time.perf_counter() - start) / cfg["frame_period"]) % len(cube)
            if frame != shown:
                show_frame(cube, cfg, frame)
                shown = frame
        dpg.render_dearpygui_frame()
    dpg.destroy_context()

if __name__ == "__main__":
    main()