# 2D Navier-Stokes CFD Solver

A from-scratch computational fluid dynamics solver in Python implementing the incompressible Navier-Stokes equations via the fractional step (projection) method on a 2D staggered-like grid.

Built as a learning project to understand the numerical methods behind real CFD codes — finite differences, pressure-velocity coupling, and boundary condition implementation.

---

## Results

### Lid-driven cavity — Re=100, 400, 1000
![Reynolds sweep](exp1_reynolds.png)

### Validation against Ghia et al. 1982
Centreline velocity profiles compared against the standard benchmark (L2 error = 0.039 on 81×81 grid):

![Ghia validation](validation_ghia1982.png)

### Channel flow — developing Poiseuille profile
![Channel flow](channel_flow_result.png)

### Square obstacle — flow separation and recirculation
![Obstacle](exp2_obstacle.png)

---

## Methods

**Governing equations** — incompressible Navier-Stokes:

```
∂u/∂t + (u·∇)u = -∇p/ρ + ν∇²u
∇·u = 0
```

**Time integration** — fractional step method (Chorin projection):
1. Compute tentative velocity `u*` (convection + diffusion, explicit Euler)
2. Solve Poisson equation `∇²p = (ρ/Δt)∇·u*` for pressure (Gauss-Seidel, 50 iterations)
3. Correct velocity: `u = u* - (Δt/ρ)∇p`

**Spatial discretisation** — second-order central differences for all terms except convection (first-order upwind-biased)

**Stability** — CFL condition enforced: `Δt < dx / U_max`

---

## Features

- Lid-driven cavity benchmark (Re = 100 – 1000)
- Validation against Ghia et al. (1982) centreline profiles with L2 error reporting
- Channel flow with Dirichlet inlet / Neumann outlet boundary conditions
- Arbitrary solid obstacle support via boolean mask
- Grid refinement study (41×41 vs 81×81)
- Animated GIF output of flow evolution

---

## Project structure

```
cfd_ns_solver.py        # Core solver — grid, BCs, diffusion, NS time loop
cfd_advanced.py         # Reynolds sweep, obstacle, grid refinement experiments
cfd_validation.py       # Ghia 1982 benchmark comparison
cfd_channel_flow.py     # Channel flow with inlet/outlet BCs
```

---

## Usage

```bash
pip install numpy matplotlib
python cfd_ns_solver.py        # Basic solver + Phase 1-2 plots
python cfd_advanced.py         # All three experiments
python cfd_validation.py       # Ghia benchmark
python cfd_channel_flow.py     # Channel flow
```

---

## Validation

Centreline velocities compared against Ghia, Ghia & Shin, *J. Comput. Phys.* **48**, 387–411 (1982) — the standard reference for lid-driven cavity CFD benchmarking.

| Grid | L2 error (u) | L2 error (v) |
|------|-------------|-------------|
| 41×41 | 0.063 | 0.046 |
| 81×81 | 0.039 | 0.024 |

Error decreases with grid refinement, confirming convergence of the discretisation.

---

## References

- Ghia, U., Ghia, K. N., & Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method. *Journal of Computational Physics*, 48(3), 387–411.
- Barba, L. A., & Forsyth, G. F. (2018). CFD Python: the 12 steps to Navier-Stokes. *Journal of Open Source Education*, 2(16), 21.

---

## Skills demonstrated

`Python` `NumPy` `SciPy` `Matplotlib` `Finite difference methods` `Computational fluid dynamics` `Numerical linear algebra` `Scientific computing`
