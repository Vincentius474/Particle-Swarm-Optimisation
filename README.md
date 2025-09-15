# Particle Swarm Optimization (PSO)

This repository contains a Python implementation of **Particle Swarm Optimization (PSO)** with support for both **global-best (gbest)** and **local-best (lbest)** topologies.  

PSO is a population-based stochastic optimization technique inspired by the social behavior of bird flocking and fish schooling. It is widely used for solving optimization problems in continuous and discrete domains.

---

## Features

- Implementation of **Global Best (gbest)** topology  
  - All particles share information globally.  
- Implementation of **Local Best (lbest)** topology  
  - Particles only share information with neighbors in a ring topology.  
- Works for **continuous optimization problems**.  
- Easy to extend for **custom objective functions**.  
- Visualization of convergence behavior.  

---

## Python files

- **pso_global_best.py** - implementation of PSO Global Best
- **pso_local_best.py** - implementation of PSO Local Best

## Image

![alt text](image.png)