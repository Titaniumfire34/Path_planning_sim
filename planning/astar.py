from heapq import heappush, heappop
import math

# Euclidean distance = heuristic
def heuristic(a, b):
    return math.dist(a, b)


# basic a* search
def astar(grid_map, start, goal):
    # Default Checks
    if start is None or goal is None:
        return None
    start_x, start_y = start
    goal_x, goal_y = goal
    if not grid_map.in_bounds(start_x, start_y) or not grid_map.in_bounds(goal_x, goal_y):
        return None
    if not grid_map.is_free(goal_x, goal_y):
        return None
    # start up the heap and push starting vals
    open_heap = []
    heappush(open_heap, (heuristic(start, goal), 0.0, start))
    prev = {}
    g_cost = {start: 0.0}

    while open_heap:
        _, cost, current = heappop(open_heap)
        if current == goal:
            return reconstruct_path(prev, current)

        for nxt, step_cost in iter_neighbors(grid_map, current):
            new_cost = cost + step_cost
            if nxt not in g_cost or new_cost < g_cost[nxt]:
                g_cost[nxt] = new_cost
                priority = new_cost + heuristic(nxt, goal)
                heappush(open_heap, (priority, new_cost, nxt))
                prev[nxt] = current
                
    return None


# Reconstruct path by going goal -> start
def reconstruct_path(prev, current):
    path = [current]
    while current in prev:
        current = prev[current]
        path.append(current)
    path.reverse()
    return path


# Iterate over valid neighbor cells and return a list with their movement costs.
def iter_neighbors(grid_map, cell):

    x, y = cell
    neighbors = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if not grid_map.in_bounds(nx, ny) or not grid_map.is_free(nx, ny):
                continue

            # Prevent diagonal movements when obstacles
            if dx != 0 and dy != 0:
                adj1_x, adj1_y = x + dx, y
                adj2_x, adj2_y = x, y + dy
                if not (grid_map.in_bounds(adj1_x, adj1_y) and grid_map.in_bounds(adj2_x, adj2_y)):
                    continue
                if not (grid_map.is_free(adj1_x, adj1_y) and grid_map.is_free(adj2_x, adj2_y)):
                    continue

            neighbors.append(((nx, ny), math.hypot(dx, dy)))

    return neighbors
