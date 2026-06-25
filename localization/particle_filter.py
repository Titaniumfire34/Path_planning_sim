import math
import numpy as np

# creates particles spread out evenly throughout map
def create_uniform_particles(x_range, y_range, hdg_range, N):
        particles = np.empty((N, 3))
        particles[:, 0] = np.random.uniform(x_range[0], x_range[1], size=N)
        particles[:, 1] = np.random.uniform(y_range[0], y_range[1], size=N)
        particles[:, 2] = np.random.uniform(hdg_range[0], hdg_range[1], size=N)
        particles[:, 2] %= 2 * np.pi
        return particles

#creates particles closer to starting robot pose
def create_gaussian_particles(mean, std, N):
    particles = np.empty((N, 3))
    particles[:, 0] = mean[0] + (np.random.randn(N) * std[0])
    particles[:, 1] = mean[1] + (np.random.randn(N) * std[1])
    particles[:, 2] = mean[2] + (np.random.randn(N) * std[2])
    particles[:, 2] = (particles[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return particles

class ParticleFilter:
    def __init__(self, nparticles, motion_noise_v, motion_noise_w, sensor_noise, grid_map, lidar_model):
        #particle count
        self.nparticles = nparticles 
        #noises
        self.motion_noise_v = motion_noise_v
        self.motion_noise_w = motion_noise_w 
        self.sensor_noise = sensor_noise 
        self.map = grid_map #live map
        self.lidar_model = lidar_model  # lidar model
        self.particles = None #list of particles
        self.weights = None #weights used to keep track of estimates


    def init_particles(self, hdg_range=(-np.pi, np.pi), mean=None, std=(1.2, 1.2, 0.6), frac=0.50):
        #get range of particles
        x_range = (0.0, float(self.map.width))
        y_range = (0.0, float(self.map.height))
        
        #possible particles and * 2 to make sure double amount of particles to oversample in case of obstacle
        candidates = create_uniform_particles(x_range, y_range, hdg_range, self.nparticles * 2)
        keep = [] #list of kept particles
        #loop checking if particle position has obstacle in it
        for p in candidates:
            cell = self.map.cell_index(p[0], p[1]) #get position
            if cell is None: #check if cell exist
                continue
            if not self.map.is_free(cell[0], cell[1]): #check if cell has obs
                continue
            #add to list
            keep.append(p)
            if len(keep) >= self.nparticles: #limit
                break
        #convert to np.array
        particles = np.array(keep, dtype=float)
        #replace particles with gaussian particles for better start
        if mean is not None and  frac > 0.0 and frac < 1.0:
            n_gauss = round(self.nparticles * frac) # get fraction of particles then round the float
            particles[:n_gauss] = create_gaussian_particles(mean, std, n_gauss) #replace particles
        #update particles
        self.particles = particles
        #create weights
        self.weights = np.ones(self.nparticles, dtype=float) / self.nparticles


    def predict(self, v, omega, dt):
        #get noises
        headnoise = np.random.randn(self.nparticles) * self.motion_noise_w
        controlnoise = np.random.randn(self.nparticles) * self.motion_noise_v

        # update heading with param noise omega
        self.particles[:, 2] = (self.particles[:, 2] + omega * dt + headnoise + np.pi) % (2 * np.pi) - np.pi

        # move in noisy commanded direction with param noise v
        dist = (v * dt) + (controlnoise * dt)
        self.particles[:, 0] += np.cos(self.particles[:, 2]) * dist
        self.particles[:, 1] += np.sin(self.particles[:, 2]) * dist

    def update(self, scan):
        if scan is None:
            return
        #sensor noise
        noise = max(self.sensor_noise, 1e-6)
        #start from prior weights     
        prior = np.array(self.weights, dtype=float)
        #loop through all particles
        for i, p in enumerate(self.particles):
            #get expected lidar scan
            expected = self.lidar_model.sense(p,noise=False)
            #check if it exist
            if expected is None:
                prior[i] = 0.0
                continue
            #create a checker where if both have a subtractable value at an index it is true
            check = np.isfinite(scan) & np.isfinite(expected)
            #check if there was any values
            if not np.any(check):
                prior[i] = 0.0
                continue
            #get difference from actual scan and expected
            error = (scan[check] - expected[check]) / noise
            #calculate likelihood from all the differences
            likelihood = math.exp(-0.5 * np.sum(error  ** 2))
            prior[i] *= likelihood
        prior += 1e-300  # avoid zero
        self.weights = prior / np.sum(prior) #normalize

    def resample(self):
        #empty array
        positions = np.empty(self.nparticles, dtype=float)
        #cumulative distribution function
        cdf = np.cumsum(self.weights)
        cdf[-1] = 1.0 
        # random offset
        randoff = np.random.rand() / self.nparticles 
        #loop length of num particles
        for i in range(self.nparticles):
            positions[i] = randoff + i / self.nparticles  # fill in with offset 1-n particles
        #get indexes for resampling
        indexes = np.searchsorted(cdf, positions) 
        # resample according to the indexes
        self.particles = self.particles[indexes]
        self.weights = np.ones(self.nparticles, dtype=float) / self.nparticles

    def estimate(self):
        #get position
        pos = self.particles[:, :2]
        # get mean position for robot pose
        mean = np.average(pos, weights=self.weights, axis=0)
        # get theta angle from avg sin y and cos x
        theta = math.atan2(np.average(np.sin(self.particles[:, 2]), weights=self.weights), np.average(np.cos(self.particles[:, 2]), weights=self.weights))
        # return estimate pose
        return np.array([mean[0], mean[1], theta])
