import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import gridspec

# Constants
num_dimensions = 2
num_iterations = 100
num_particles = 50
neighborhood_size = 5
limits = [-10, 10]

# Hyper parameters
w = 0.75
c1 = 1.5
c2 = 2.0

# objective function
def objective_func(position):
    x, y = position
    r = np.sqrt(x**2 + y**2)
    return np.sinc(r/np.pi)

# Generate random positions and velocities
particles_position = np.random.uniform(limits[0], limits[1], (num_particles, num_dimensions))
particles_velocities = np.random.uniform(-1, 1, (num_particles, num_dimensions))
pbest_positions = particles_position.copy()
pbest_scores = np.array([objective_func(position) for position in particles_position])

positions_history = []

# Metrics tracking
pbest_avg = []
lbest_avg = []
gbest = []

# Find the local best for each neighborhood and then the global best
for iteration in range(num_iterations):
    positions_history.append(particles_position.copy())
    lbest_scores = []
    
    for particle in range(num_particles):
        neighbor = [(particle + offset) % num_particles for offset in range(-neighborhood_size, neighborhood_size)]
        neighbor_scores = pbest_scores[neighbor]
        lbest_idx = neighbor[np.argmax(neighbor_scores)]
        lbest_pos = pbest_positions[lbest_idx]
        lbest_scores.append(pbest_scores[lbest_idx])

        r1 = np.random.rand(num_dimensions)
        r2 = np.random.rand(num_dimensions)
        congnitive_vel = c1 * r1 * (pbest_positions[particle] - particles_position[particle])
        social_vel = c2 * r2 * (lbest_pos - particles_position[particle])
        particles_velocities[particle] = w * particles_velocities[particle] + congnitive_vel + social_vel
        particles_position[particle] += particles_velocities[particle]

        score = objective_func(particles_position[particle])
        if score > pbest_scores[particle]:
            pbest_scores[particle] = score
            pbest_positions[particle] = particles_position[particle].copy()


    pbest_avg.append(np.mean(pbest_scores))
    lbest_avg.append(np.mean(lbest_scores))
    gbest.append(np.max(lbest_scores))

positions_history.append(particles_position.copy())

# Generate surface for plotting
x = np.linspace(-10, 10, 100)
y = np.linspace(-10, 10, 100)
x, y = np.meshgrid(x, y)
r = np.sqrt(x**2 + y**2)
z = np.sinc(r / np.pi)

# Combined plotting
fig = plt.figure(figsize=(14, 6))
gs = gridspec.GridSpec(1, 2, width_ratios=[2, 1])

# 3D plot
ax1 = fig.add_subplot(gs[0], projection='3d')
ax1.plot_wireframe(x, y, z, color='purple', linewidth=0.5)
scat = ax1.scatter([], [], [], color='red', s=20)

ax1.set_xlim(-10, 10)
ax1.set_ylim(-10, 10)
ax1.set_zlim(0, 4)
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_zlabel('z')
ax1.view_init(elev=30, azim=45)

ax1.xaxis.set_ticks(np.arange(-10, 11, 5))
ax1.yaxis.set_ticks(np.arange(-10, 11, 5))
ax1.zaxis.set_ticks(np.arange(-1, 5, 1))

# line chart for improvement of the various
# best values (personal, local, global) over time
ax2 = fig.add_subplot(gs[1])
line1, = ax2.plot([], [], label='Avg Personal Best', linestyle='--')
line2, = ax2.plot([], [], label='Avg Local Best', linestyle=':')
line3, = ax2.plot([], [], label='Global Best', linewidth=2)
ax2.set_xlim(0, num_iterations)
ax2.set_ylim(min(gbest) - 0.1, max(gbest) + 0.1)
ax2.set_title('Improvement of Best Values')
ax2.set_xlabel('Iterations')
ax2.set_ylabel('Objective Value')
ax2.legend()
ax2.grid(True)

def update(frame):
    # update 3D particle positions and line plot
    pos = positions_history[frame]
    z_vals = np.array([objective_func(p) for p in pos])
    scat._offsets3d = (pos[:, 0], pos[:, 1], z_vals)
    ax1.set_title(f'Iterations: {frame}/{num_iterations}')
    
    line1.set_data(np.arange(frame), pbest_avg[:frame])
    line2.set_data(np.arange(frame), lbest_avg[:frame])
    line3.set_data(np.arange(frame), gbest[:frame])
    return scat, line1, line2, line3

animation = FuncAnimation(fig, update, frames=len(positions_history), interval=200, blit=False, repeat=False)

plt.tight_layout()
plt.show()




