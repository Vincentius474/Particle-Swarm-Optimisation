import numpy as np
import matplotlib.pyplot as plt

# Constants
num_particles = 40
num_iterations = 20
num_dimensions = 2
x_max = 10
x_min = -10

# Hyper parameters
w = 0.5
c1 = 0.8
c2 = 0.9

# Objective function
def objective_func(x):
    return np.sum(x**2)

# Allocating random positions and velocities
particles_pos = np.random.uniform(x_min, x_max, (num_particles, num_dimensions))
particles_vel = np.random.rand(num_particles, num_dimensions)

# Best particles pos and global best [idx, pos, fitness]
pbest_pos = particles_pos.copy()
pbest_fitness = np.array([objective_func(p) for p in particles_pos])
gbest_idx = np.argmin(pbest_fitness)
gbest_pos = pbest_pos[gbest_idx].copy()
gbest_fitness = pbest_fitness[gbest_idx]

# For plotting purposes
fig, ax = plt.subplots(figsize=(10,6))
plt.ion()

# Find the global best, which other particles will be attracted towards it
for i in range(num_iterations):
    r1 = np.random.rand(num_particles, num_dimensions)
    r2 = np.random.rand(num_particles, num_dimensions)
    congnitive_vel = c1 * r1 * (pbest_pos - particles_pos)
    social_vel = c2 * r2 * (gbest_pos - particles_pos)

    particles_vel = w * particles_vel + congnitive_vel + social_vel
    particles_pos = particles_pos + particles_vel
    particles_pos = np.clip(particles_pos, x_min, x_max)

    current_fitness = np.array([objective_func(p) for p in particles_pos])
    improved_fitness_mask = current_fitness < pbest_fitness
    pbest_pos[improved_fitness_mask] = particles_pos[improved_fitness_mask]
    pbest_fitness[improved_fitness_mask] = pbest_fitness[improved_fitness_mask]

    if np.min(current_fitness) < gbest_fitness:
        gbest_idx = np.argmin(current_fitness)
        gbest_pos = particles_pos[gbest_idx]
        gbest_fitness = current_fitness[gbest_idx]

    # Continue with plotting
    ax.clear()
    ax.set_xlim([x_min, x_max])
    ax.set_ylim([x_min, x_max])
    ax.set_title(f"Iteration # {i+1} of {num_iterations} || Best fitness: {gbest_fitness:.4f}")
    ax.scatter(particles_pos[:, 0], particles_pos[:, 1], color='blue', alpha=0.6, label='Particles')
    ax.scatter(gbest_pos[0], gbest_pos[1], color='red', s=100, label='Global best')
    ax.legend()
    plt.draw()
    plt.pause(1.0)

plt.ioff()
print("PSO Completed.\n")
print(f"gbest_idx: {gbest_idx} | gbest_pos: {gbest_pos} | gbest_fitness: {gbest_fitness} \n")
plt.show()
