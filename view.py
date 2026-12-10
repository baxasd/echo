# Imports
import time
from pathlib import Path
import dearpygui.dearpygui as dpg
import numpy as np
from utils.config import DB_LIMITS, load_config
from utils.dsp import get_axes, get_cube, load, range_doppler, range_time

# DPG Settings
COLORMAP = dpg.mvPlotColormap_Plasma
SCALE = 2                     # diplay scaling; Dear PyGui does not detect it (1 = normal screen)

# Functions
def create_heatmap(tag, title, x_title):
    """ Creates heatmaps when called with correct arguments"""
    with dpg.plot(label=title, tag=tag, no_menus=True):
        dpg.add_plot_axis(dpg.mvXAxis, label=x_title, tag=f"{tag}_x")
        dpg.add_plot_axis(dpg.mvYAxis, label="Distance (m)", tag=f"{tag}_y")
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
    velocity, times, distance = get_axes(cfg, len(cube))

    doppler, image = range_doppler(cube, 0, cfg["tx"]), to_image(range_time(cube))

    clear_plot("doppler")
    dpg.add_heat_series(to_values(doppler), len(distance), len(velocity), parent="doppler_y", tag="doppler_heat",
                        format="", scale_min=DB_LIMITS[0], scale_max=DB_LIMITS[1], **get_bounds(velocity, distance))

    clear_plot("time")
    dpg.delete_item("textures", children_only=True)
    texture = dpg.add_static_texture(len(times), len(distance), image.ravel().tolist(), parent="textures")
    dpg.add_image_series(texture, parent="time_y", **get_bounds(times, distance))
    return cube, cfg

def show_frame(cube, cfg, frame):
    dpg.set_value("doppler_heat", [to_values(range_doppler(cube, frame, cfg["tx"]))])
    dpg.configure_item("doppler", label=f"Range-Doppler at {frame * cfg['frame_period']:.1f} s###doppler")

def describe(name, cfg, frames):
    """ Capture details for the sidebar """

    return "\n".join([
        name,
        "",
        f"Duration: {frames * cfg['frame_period']:.1f} s",
        f"Frames: {frames}",
        f"Frame period: {cfg['frame_period'] * 1000:.0f} ms",
        f"Antennas: {cfg['tx']} TX, {cfg['rx']} RX",
        f"Chirp loops: {cfg['loops']}",
        f"Samples: {cfg['samples']}",
        f"Range bin: {cfg['range_bin'] * 100:.1f} cm",
        f"Velocity bin: {cfg['vel_bin']:.2f} m/s",
    ])

def main():
    """ Main controller of the application """
    dpg.create_context()
    dpg.configure_app(manual_callback_management=True)  # run callbacks in our loop, not another thread

    # Create window scaled window. Scale may need to be adjusted depending on the screen
    dpg.create_viewport(title="Echo", width=1400 * SCALE, height=650 * SCALE)
    dpg.set_global_font_scale(SCALE)

    # Empty state of an application
    cube, cfg, start, shown = None, None, 0, None  # the open capture, its start time and visible frame
    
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
        dpg.set_viewport_title(f"Echo - {path.name}")
        dpg.set_value("info", describe(path.name, cfg, len(cube)))

    dpg.add_texture_registry(tag="textures")

    with dpg.file_dialog(label="Open capture", default_path="captures", callback=open_file,
                         show=False, modal=True, width=700 * SCALE, height=400 * SCALE, tag="open_dialog"):
        dpg.add_file_extension(".bin")

    with dpg.window(label="Echo", modal=True, show=False, autosize=True, tag="error"):
        dpg.add_text(tag="error_text")

    with dpg.window(tag="main"):
        with dpg.group(horizontal=True):
            with dpg.child_window(width=200 * SCALE, border=False):
                dpg.add_text("Echo")
                dpg.add_button(label="Open", width=-1, callback=lambda: dpg.show_item("open_dialog"))
                dpg.add_text("No capture open", wrap=0, tag="info")
            with dpg.subplots(1, 2, width=-80 * SCALE, height=-1, no_title=True, no_menus=True):
                create_heatmap("doppler", "Range-Doppler###doppler", "Velocity (m/s)")
                create_heatmap("time", "Range-time", "Time (s)")
            dpg.add_colormap_scale(label="dB", colormap=COLORMAP, min_scale=DB_LIMITS[0], max_scale=DB_LIMITS[1],
                                   width=70 * SCALE, height=-1)

    dpg.set_primary_window("main", True)          # fill the whole window
    dpg.setup_dearpygui()
    dpg.show_viewport()

    while dpg.is_dearpygui_running():
        dpg.run_callbacks(dpg.get_callback_queue())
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
