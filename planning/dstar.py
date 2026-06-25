from planning.astar import astar


Cell = tuple[int, int]


class DStarState:
    # Constructor
    def __init__(self, goal, flips, path):
        self.goal = goal
        self.flips = flips
        self.path = path

# Revealuates path when map change counter increments
def dstar(grid_map, start, goal, previous_state):
    flips = grid_map.flips
    path = None
    # when the 3 conds are met
    if (previous_state and previous_state.goal == goal and previous_state.flips == flips and previous_state.path):
        try:
            index = previous_state.path.index(start)
            path = previous_state.path[index:]
        except ValueError:
            path = None
    # check if path exists
    if path is None:
        path = astar(grid_map, start, goal)
    #update state and ret
    state = DStarState(goal=goal, flips=flips, path=path or [])
    return path, state
