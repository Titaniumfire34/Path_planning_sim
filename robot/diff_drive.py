import numpy as np

class DiffDrive(object):
    def __init__(self, width=0.5, max_spin=2.5, pose=(0.0, 0.0, 0.0)):
        # coords
        self.pos_x = float(pose[0])
        self.pos_y = float(pose[1])
        #direction
        self.theta = float(pose[2])
        #wheel width
        self.width = width
        self.max_spin = max_spin
        self.vel = 0 #velocity
        #current pose
        self.states = [[self.pos_x, self.pos_y, self.theta]] 
        #wheel speeds
        self.vl = 0.0
        self.vr = 0.0
    
    # Clamp wheel speeds to max_spin and store the speeds
    def command(self, vl, vr):
        if np.abs(vl) > self.max_spin:
            vl = vl / np.abs(vl)
        if np.abs(vr) > self.max_spin:
            vr = vr / np.abs(vr)   
        self.vl = vl
        self.vr = vr
    
      
    #use wheel commands over dt to update pose (advance time from hw assignment) 
    def advance_time(self, dt):
        if np.abs(self.vr - self.vl) < 0.0001:
            # Robot moves in a straight line
            self.pos_x += self.vr * dt * np.cos(self.theta)
            self.pos_y += self.vr * dt * np.sin(self.theta)
            self.states.append([self.pos_x, self.pos_y, self.theta])
            return
        
        R = (self.width / 2.0) * (self.vl + self.vr) / (self.vr - self.vl)
        omega = (self.vr - self.vl) / self.width
        
        ICCx = self.pos_x - R * np.sin(self.theta)
        ICCy = self.pos_y + R * np.cos(self.theta)

        domega = omega * dt
        updated_state = np.array([
            [np.cos(domega), -np.sin(domega), 0],
            [np.sin(domega), np.cos(domega), 0],
            [0, 0, 1]
        ]) @ np.array([
            [self.pos_x - ICCx],
            [self.pos_y - ICCy],
            [self.theta]
        ]) + np.array([
            [ICCx],
            [ICCy],
            [domega]
        ])
        self.pos_x = updated_state[0, 0]
        self.pos_y = updated_state[1, 0]
        self.theta = updated_state[2, 0]
        self.states.append([self.pos_x, self.pos_y, self.theta])

# Simple pose controller that aims at goal, clamps v/omega, command wheels and then advances one step (simple_diff_drive_controller from hw assignment slight edits)
def controller(bot, gx, gy, K_theta, K_vel, dt=0.5):
    #linear and angular speed
    v_max = 10
    w_max = 3

    theta_rel = np.arctan2(gy - bot.pos_y, gx - bot.pos_x) - bot.theta
    theta_rel = theta_rel % (2 * np.pi)
    if theta_rel > np.pi:
        theta_rel -= 2 * np.pi

    dist = np.sqrt((gy - bot.pos_y) ** 2 + (gx - bot.pos_x) ** 2)

    w = K_theta * theta_rel #w formula
    if w < -w_max:
        w = -w_max
    elif w > w_max:
        w = w_max

    v = min(v_max, K_vel * dist) #v formula
    #wheel velocities
    vl = v - (bot.width / 2.0) * w
    vr = v + (bot.width / 2.0) * w

    max_speed = max(abs(vl), abs(vr))
    if bot.max_spin < max_speed:
        vl *= bot.max_spin / max_speed
        vr *= bot.max_spin / max_speed

    bot.command(vl, vr)
    state_true = bot.advance_time(dt)
    return state_true, v, w
