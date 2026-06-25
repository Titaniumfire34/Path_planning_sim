import matplotlib.pyplot as plt
import numpy as np


# defs colors used for the visuals
COLORS = {
    "path_cmap": "magma",
    "particle": "#1f77b4",
    "goal": "#2ec4b6",
    "estimate": "#22c55e",
    "lidar": "#4ecdc4",
    "legend_bg": "#1b1f2f",
    "path": "#8b5cf6",
}


# Map & Particle axes setup
def build_axes(fig):
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1.0], wspace=0.15)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_cloud = fig.add_subplot(gs[0, 1])
    return ax_map, ax_cloud


# Draws the grid
def setup_background(ax, grid_map, title, alpha=0.85):
    if ax is None:
        return
    if grid_map is not None:
        ax.imshow(grid_map.grid, cmap="gray_r", origin="lower", alpha=alpha)
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.2)


# D* path drawing
def render_path(ax, grid_map, path):
    if not path:
        return None
    centers = np.array([grid_map.cell_center(cell) for cell in path], dtype=float)
    (line,) = ax.plot(
        centers[:, 0],
        centers[:, 1],
        color=COLORS["path"],
        linewidth=2.2,
        label="D* path",
    )
    return line


# Put legend on top right of screen
def format_legend(ax, handles, loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1):
    handles = [h for h in handles if h is not None]
    if not handles:
        return
    legend = ax.legend(
        handles=handles,
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        fontsize="small",
        framealpha=0.92,
        borderpad=0.6,
        labelspacing=0.4,
        handlelength=2.2,
        ncol=ncol,
    )
    frame = legend.get_frame()
    frame.set_facecolor(COLORS["legend_bg"])
    frame.set_edgecolor("#442")
    plt.setp(legend.get_texts(), color="white")


# Scatter particle positions 
def draw_particles(ax, particles, weights=None):
    if ax is None or particles is None or len(particles) == 0:
        return None
    pts = np.asarray(particles, dtype=float)
    
    if weights is not None and len(weights) == len(pts):
        w = np.asarray(weights, dtype=float)
    else:
        w = np.linspace(0.1, 1.0, len(pts))
    w = (w - w.min()) / (np.ptp(w) + 1e-9)
    # Stops the part cloud from shrinking every now and then
    w_scaled = 0.4 + 0.6 * w
    sizes = 30 + 100 * w_scaled
    scatter = ax.scatter(
        pts[:, 0],
        pts[:, 1],
        s=sizes,
        c=COLORS["particle"],
        edgecolors="none",
        label="particles",
    )
    return scatter


# Plot a polyline for trajectory data
def plot_polyline(ax, coords, color, label, linestyle="-"):
    if ax is None or coords is None or len(coords) == 0:
        return None
    arr = np.asarray(coords, dtype=float)
    if len(arr) < 2:
        (handle,) = ax.plot(
            arr[:, 0], arr[:, 1], marker="o", color=color, linestyle="None", label=label
        )
        return handle
    (handle,) = ax.plot(
        arr[:, 0],
        arr[:, 1],
        color=color,
        linewidth=2.0,
        linestyle=linestyle,
        label=label,
    )
    return handle


# Main live view combining map, robot state, path, and optional particle panel
def draw_state(
    grid_map, robot_state, particles, path,
    est_state=None, lidar_beams=None, goal_cell=None, particle_weights=None,
):
    #Make a figure for map and side panel
    fig = plt.figure("live_view", figsize=(10, 5.2))
    fig.clf()
    fig.set_constrained_layout(True)
    ax_map, ax_particles = build_axes(fig)
    setup_background(ax_map, grid_map, "Live map")
    if grid_map is not None:
        ax_map.set_xlim(0, grid_map.width)
        ax_map.set_ylim(0, grid_map.height)

    #List for legend
    legend_handles = []
    #Draw planned path and add to legend
    path_handle = render_path(ax_map, grid_map, path)
    if path_handle is not None:
        legend_handles.append(path_handle)

    #Plot pf estimate
    if est_state is not None:
        (est_plot,) = ax_map.plot(
            est_state[0],
            est_state[1],
            marker="x",
            markersize=9,
            color=COLORS["estimate"],
            label="PF estimate",
            linestyle="None",
        )
        legend_handles.append(est_plot)

    #Plot lidar beams
    if lidar_beams:
        for (x0, y0), (x1, y1) in lidar_beams:
            ax_map.plot([x0, x1], [y0, y1], color=COLORS["lidar"], linewidth=0.5, alpha=0.5)
    # Plot robo pose
    if robot_state is not None:
        (robot_plot,) = ax_map.plot(
            robot_state[0],
            robot_state[1],
            "ro", # red circle
            label="true robot",
            linestyle="None",
        )
        legend_handles.append(robot_plot)
    #Plot the goal pose
    if goal_cell is not None:
        gx, gy = grid_map.cell_center(goal_cell)
        (goal_plot,) = ax_map.plot(
            gx,
            gy,
            marker="*",
            markersize=11,
            color=COLORS["goal"],
            label="goal",
            linestyle="None",
        )
        legend_handles.append(goal_plot)

    if ax_particles is not None:
        # Place legend above the particle cloud panel when cloudmap is shown.
        format_legend(
            ax_particles,
            legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.22),
            ncol=2,
        )
    else:
        format_legend(ax_map, legend_handles)

    #Draws the cloudmap
    if ax_particles is not None:
        setup_background(ax_particles, grid_map, "Particle cloud", alpha=0.25)
        sc = draw_particles(ax_particles, particles, particle_weights)
        if sc is not None:
            ax_particles.set_xlim(0, grid_map.width)
            ax_particles.set_ylim(0, grid_map.height)
            ax_particles.set_xlabel("x")
            ax_particles.set_ylabel("y")
            # draw robot marker on particle panel
            ax_particles.plot(
                robot_state[0],
                robot_state[1],
                marker="o",
                markersize=5,
                color="red",
                linestyle="None",
            )

    plt.pause(0.001)


# Plot true vs estimated trajectories
def plot_trajectories(true_states, est_states, grid_map=None):
    # check if there is anything to plot
    if not true_states or not est_states:
        return
    # if there is, make a figure and add it
    fig = plt.figure("trajectories", figsize=(8, 5))
    fig.clf()
    fig.set_constrained_layout(True)
    ax = fig.add_subplot(1, 1, 1)
    setup_background(ax, grid_map, "True vs Estimated Trajectory", alpha=0.2)

    #converts inputs to floats to stop math from failing
    true_arr = np.asarray(true_states, dtype=float)
    est_arr = np.asarray(est_states, dtype=float)

    # Holds the legend entries like true path and estimate
    legend_handles = []
    legend_handles.append(plot_polyline(ax, true_arr, color="tab:green", label="true path"))
    legend_handles.append(plot_polyline(ax, est_arr, color="tab:red", label="PF estimate", linestyle="--"))

    format_legend(ax, legend_handles)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.pause(0.001)
