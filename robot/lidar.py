import numpy as np
import math

class Lidar:
    def __init__(self, grid_map, nbeams=48, fov=2 * np.pi, range=20.0, noise_std=0.1):
        self.map = grid_map #grid map
        self.nbeams = nbeams #beam count
        self.fov = fov # field of view
        self.range = range # range of beams
        self.noise_std = noise_std # deviation
        # space out beams around bot
        self.angles = np.linspace(-fov / 2, fov / 2, nbeams)
        
    #sends out lidar beams for particle filter
    def sense(self, robot_state, noise=True):
        x, y, theta = robot_state # pose values
        readings = [] # all beam readings
        #loop through all angles to send a beam through each of them
        for a in self.angles:
            # send beam out in map at angle a with offset theta
            beam = self.map.raycast(x, y, theta + a, self.range)
            #check for noise and apply it to beam
            if noise:
                noisybeam = beam + np.random.randn() * self.noise_std
                readings.append(noisybeam )
            else:
                readings.append(beam)
        #return array of beams
        return np.array(readings)
    
    # Build line segments for the beams for visualization at a given stride.
    def build_beams(self, pose, scan, stride):
        beams = [] # collect beams
        x, y, theta = pose #get pose
        if stride < 1:
            stride = 1
        # loop over all beam indexs
        for i in range(0, len(scan), stride):
            # if statement to keep in range of [0, self.range]
            if float(scan[i]) < 0.0:
                rng = 0.0
            elif float(scan[i]) > self.range:
                rng = self.range
            else:
                rng = float(scan[i])
            # get beam endpoint coords
            end_x = x + rng * math.cos(theta + self.angles[i])
            end_y = y + rng * math.sin(theta + self.angles[i])
            beams.append(((x, y), (end_x, end_y)))
        return beams
