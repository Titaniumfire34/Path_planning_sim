import math
import numpy as np


class GridMap:

    def __init__(self, width=30, height=20):
        #grid dimmensions
        self.width = width
        self.height = height
        #inital grid
        self.grid = np.zeros((height, width), dtype=int)
        #counter for amount of cell flips
        self.flips = 0

    # check if x,y in the grid
    def in_bounds(self, x, y):
        if x < 0 or x >= self.width:
            return False
        if y < 0 or y >= self.height:
            return False
        return True
    
    #get integer index of the cell (bottom left part of cell)
    def cell_index(self, x, y):
        #get bottom left of cell
        xi = int(math.floor(x))
        yi = int(math.floor(y))
        if not self.in_bounds(xi, yi): #check if it within grid
                return None
        return xi, yi

    #get center of cell
    def cell_center(self, cell):
        x, y = cell
        xi, yi = self.cell_index(x,y) #get bottom left index of grid
        return (xi + 0.5), (yi + 0.5) #go to center

    #check if cell has obstacle
    def is_free(self, x, y):
        if not self.in_bounds(x, y): #check if it within grid
            return False
        if self.grid[y, x] == 1: #not free = 1
            return False
        return True #free

    
    # edit cell and increment flips for number of edits to map
    def change_cell(self, x, y, value):
        if not self.in_bounds(x, y): #check if it within grid
            return False
        if self.grid[y, x] != value: #doesnt match so it flips
            self.grid[y, x] = value
            self.flips += 1
            return True
        else: #match so flip
            return False

    
    #grid ray cast for lidar where start is x,y at facing direction of angle and returns distance
    def raycast(self, x, y, angle, range, step=0.2):
        dist = 0.0
        #loop until reaches max range or hits obstacle
        while range > dist:
            #gets current cell
            cell = self.cell_index(x, y)
            #check if valid cell
            if cell is None:
                return range #not valid
            cx, cy = cell #get cell coordinates
            if self.grid[cy, cx] == 1: #check if cell is obstacle
                return dist # return dist if obstacle
            # step = how far the increments and cos/sin to calc at the angle its going
            x += math.cos(angle) * step
            y += math.sin(angle) * step
            dist += step #increment to distance
        return range
    
    #does ray cast but collect cells along the way instead until it reaches param distance
    def collecttrace(self, start, angle, dist, step=0.5):
        x, y = start
        tdist = 0.0
        cells = []
        last_cell = None
        #loop until travelled distance reaches param distance
        while dist > tdist:
            cell = self.cell_index(x, y)
            if cell is None:
                break
            if not cells or cell != cells[-1]:
                cells.append(cell)
            last_cell = cell
            x += math.cos(angle) * step
            y += math.sin(angle) * step
            tdist += step
        end_cell = self.cell_index(x, y)
        if end_cell is None:
            end_cell = last_cell
        return cells, end_cell
