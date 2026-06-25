import math
import numpy as np
import matplotlib.pyplot as plt
import localization.particle_filter as particle_filter
import map.gridmap as gridmap
import planning.dstar as dstar
import robot.diff_drive as diff_drive
import robot.lidar as lidar_module
import visual.plots as plots

# Each cell in the grid
Cell = tuple[int, int]


# Find the nearest obstacle distance around a pose
def closest_obstacle(grid_map, pose, max_radius):
    x = pose[0]
    y = pose[1]
    cell = grid_map.cell_index(x, y)
    if cell is None:
        return max_radius
    best = max_radius
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            cx = cell[0] + dx
            cy = cell[1] + dy
            if not grid_map.in_bounds(cx,cy):
                continue
            if grid_map.grid[cy, cx] != 1:
                continue
            center = grid_map.cell_center((cx, cy))
            dist = math.hypot(center[0] - x, center[1] - y)
            if dist < best:
                best = dist
    return best

# Check if a pose is within tolerance of a given cell center to check if it has reached the cell
def reached_cell(grid_map, pose, cell, tolerance=0.5):
    cx, cy = grid_map.cell_center(cell)
    dist = math.hypot(pose[0] - cx, pose[1] - cy)
    if dist < tolerance:
        return True
    return False

# Find the closest point on a path to a given cell and return index + distance
def closest_cell(cell, path):
    best_index = 0
    best_dist = 9999.9
    for i, p in enumerate(path):
        dist = math.hypot(cell[0] - p[0], cell[1] - p[1])
        if dist < best_dist:
            best_dist = dist
            best_index = i
    return best_index, best_dist

# Compute to get to waypoint 
def find_control(pose, waypoint, max_linear_speed, max_angular_speed, safety_margin, grid_map,):
    dx = waypoint[0] - pose[0]
    dy = waypoint[1] - pose[1]
    desired_theta = math.atan2(dy, dx)
    distance = math.hypot(dx, dy)
    theta_error = ((desired_theta - pose[2]) + math.pi) % (2 * math.pi) - math.pi
    v = min(max_linear_speed, distance)
    w = 2.5 * theta_error
    if w > max_angular_speed:
        omega = max_angular_speed
    elif w < -max_angular_speed:
        omega = -max_angular_speed
    else:
        omega = w
    clearance = closest_obstacle(grid_map, pose, safety_margin * 1.5)
    if  0 < safety_margin and  safety_margin > clearance:
        v *= max(0.0, clearance / safety_margin)
    return v, omega


# Populate the grid with border walls and a internal obstacles
def build_map(gmap):
    # Border walls
    for x in range(gmap.width):
        gmap.change_cell(x, 0, 1)
        gmap.change_cell(x, gmap.height - 1,1)
    for y in range(gmap.height):
        gmap.change_cell(0, y, 1)
        gmap.change_cell(gmap.width - 1, y, 1)

    #add in obstacles
    for x in range(2, gmap.width - 2):
        if 2 > x % 10:
            gmap.change_cell(x, (gmap.height // 2) - 2, 1)
    for y in range(2, gmap.height - 2):
        if 2 > y % 10 :
            gmap.change_cell(gmap.width // 2, y, 1)
    for x in range(4, gmap.width - 4):
        if 2 > (x + 2) % 12:
            gmap.change_cell(x, 4, 1)
    for y in range(4, gmap.height - 4):
        if 2 > (y + 3) % 12 :
            gmap.change_cell(4, y, 1)

# Check if a cell is within range of the robot cell
def near_robot(cell, robot_cell):
    if robot_cell is None or cell is None:
        return False
    if abs(cell[0] - robot_cell[0]) <= 1 and abs(cell[1] - robot_cell[1]) <= 1:
        return True
    return False


# Update the occupancy grid based on a LiDAR scan
def update_map(grid_map,pose,scan,lidar):
    changed = False
    x, y, theta = pose
    robot_cell = grid_map.cell_index(x, y)
    for rng, rel_angle in zip(scan, lidar.angles):
        if float(rng) < 0.0:
            rng = 0.0
        elif float(rng) > lidar.range:
            rng = lidar.range
        else:
            rng = float(rng)
        cells, hit_cell = grid_map.collecttrace((x, y), theta + rel_angle, rng)
        for cell in cells[:-1]:
            if near_robot(cell, robot_cell):
                continue
            if grid_map.change_cell(cell[0], cell[1], 0):
                changed = True
        if rng < lidar.range * 0.99:
            if hit_cell is not None:
                if near_robot(hit_cell, robot_cell):
                    continue
                if grid_map.change_cell(hit_cell[0], hit_cell[1], 1):
                    changed = True
        elif hit_cell is not None and not near_robot(hit_cell, robot_cell):
            if grid_map.change_cell(hit_cell[0], hit_cell[1], 0):
                changed = True
    return changed

# start of main
np.random.seed(0)  # seed to test certain runs

# Robot settings
start_pose = (2.5, 2.5, 0.0)

# Particle filter settings
pf_nparticles = 750
motion_noise_v = 0.08
motion_noise_w = 0.05
pf_sensor_noise = 0.25

# Planner settings
goal_cell = (24, 15)
max_steps = 500
goal_tolerance = 1.0

#initialized variables
planner_state = None
path = None
map_changed = True
target_index = 0
true_history = []
est_history = []
replan_count = 0

# create map and populate some known structure (borders + walls)
gmap = gridmap.GridMap()
build_map(gmap)

# create robot + sensors + PF
robot = diff_drive.DiffDrive(pose=start_pose)
lidar = lidar_module.Lidar(gmap)
pf = particle_filter.ParticleFilter(
    nparticles=pf_nparticles,
    motion_noise_v=motion_noise_v,
    motion_noise_w=motion_noise_w,
    sensor_noise=pf_sensor_noise,
    grid_map=gmap,
    lidar_model= lidar,
)
# initial particles to gaussian and uniform 50/50 split
pf.init_particles(mean=start_pose, std=(1.2, 1.2, 0.6), frac=0.50)

#control loop 500 steps
for step in range(max_steps):
    #1 Get current pose estimate from PF
    est = pf.estimate()
    est_history.append(est.copy())
    start_cell = gmap.cell_index(est[0], est[1])
    if start_cell is None:
        startx = int(min(max(est[0], 0.0), gmap.width - 1))
        starty = int(min(max(est[1], 0.0), gmap.height - 1))
        start_cell = (startx, starty)

    #2 D* planning / replanning
    if path is None or not path:
        need_replan = True
    elif map_changed:
        need_replan = True
    else:
        need_replan = False
        nearest_index, nearest_dist = closest_cell(start_cell, path)
        if nearest_dist > 2.5:
            need_replan = True
        else:
            target_index = max(target_index, min(len(path) - 1, nearest_index + 1))
            
    if need_replan:
        old_path = path
        path, planner_state = dstar.dstar(gmap, start_cell, goal_cell, planner_state)
        map_changed = False
        if path and path != old_path:
            replan_count += 1
        if not path:
            print("No path to goal")
            break
        if len(path) > 1:
            target_index = 1
        else:
            target_index = 0

    #3 Follow D* path: select next waypoint 
    target_index = min(target_index, len(path) - 1)
    waypoint_cell = path[target_index]
    if reached_cell(gmap, est, waypoint_cell) and target_index < len(path) - 1:
        target_index += 1
        waypoint_cell = path[target_index]
    waypoint = gmap.cell_center(waypoint_cell)
    v, omega = find_control(est, waypoint, 2.2, 2.2, 1.2, gmap)

    #4 Simulate true motion
    vl = v - (robot.width / 2.0) * omega
    vr = v + (robot.width / 2.0) * omega
    robot.command(vl, vr)
    robot.advance_time(0.08)
    state_true = (robot.pos_x, robot.pos_y, robot.theta)
    
    #add to history for traj.
    true_history.append(state_true)

    #5 Simulate LiDAR + update map
    scan = lidar.sense(state_true, noise=True)
    
    #update map
    if step % 8 == 0:
        map_changed = update_map(gmap, state_true, scan, lidar)

    #6 Particle filter steps
    pf.predict(v, omega, 0.08)
    pf.update(scan)

    # refresh visual for lidar beams ever 5 steps
    lidar_beams = None
    if step % 5 == 0:
        lidar_beams = lidar.build_beams(state_true, scan, 2)
    #visualize
    plots.draw_state(
        gmap,
        state_true,
        pf.particles,
        path,
        est_state=est,
        lidar_beams=lidar_beams,
        goal_cell=goal_cell,
        particle_weights=pf.weights,
    )
    # pause on the first step so the cloud map is visible
    if step == 0:
        plt.pause(2.0)
    # resample before next loop
    pf.resample()
    
    #print every 25 steps
    if step % 25 == 0:
        print(f"step {step:03d} | true pose=({float(state_true[0]):.3f}, {float(state_true[1]):.3f}, {math.degrees(float(state_true[2])):.1f} deg) | estimate pose=({float(est[0]):.3f}, {float(est[1]):.3f}, {math.degrees(float(est[2])):.1f} deg)")

    #goal check
    if reached_cell(gmap, state_true, goal_cell, goal_tolerance):
        print(f"Goal reached in {step} steps | replans={replan_count}")
        break
else:
    print(f"Max steps reached without hitting the goal | replans={replan_count}")

plots.plot_trajectories(true_history, est_history, gmap)
plt.show(block=True)
