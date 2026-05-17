"""
2D Navier-Stokes Solver — Beginner CFD Project
Phase 1: Grid setup, boundary conditions, and visualisation

Reference problem: Lid-driven cavity
  - A square box filled with fluid
  - Top wall moves at u=1 (the "lid"), all others are no-slip
  - Classic CFD benchmark with known analytical structure
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ── Grid parameters ───────────────────────────────────────────────────────────
nx = 41          # grid points in x
ny = 41          # grid points in y
Lx = 1.0         # domain length in x
Ly = 1.0         # domain length in y
dx = Lx / (nx - 1)
dy = Ly / (ny - 1)

# ── Physical parameters ───────────────────────────────────────────────────────
nu = 0.01        # kinematic viscosity (higher = more diffuse, easier to solve)
rho = 1.0        # density
lid_speed = 1.0  # speed of the top wall (the "lid")

# Re = lid_speed * Lx / nu  → Reynolds number (100 here = laminar, easy)
Re = lid_speed * Lx / nu
print(f"Reynolds number: {Re:.1f}  (< 400 = laminar, safe for explicit solver)")

# ── Time stepping ─────────────────────────────────────────────────────────────
# CFL condition: dt < dx / max_velocity  (stability requirement)
# Start conservative: dt = 0.001
dt = 0.001
nt = 500         # number of time steps to run
nit = 50         # Poisson pressure iterations per time step (Phase 3)

# ── Coordinate arrays ─────────────────────────────────────────────────────────
x = np.linspace(0, Lx, nx)   # shape: (nx,)
y = np.linspace(0, Ly, ny)   # shape: (ny,)
X, Y = np.meshgrid(x, y)     # shape: (ny, nx) — note: row = y, col = x

# ── Flow field arrays ─────────────────────────────────────────────────────────
# Convention: u[j, i] = x-velocity at grid point (i, j)
#             j is the y-index (row), i is the x-index (col)
u = np.zeros((ny, nx))   # x-velocity
v = np.zeros((ny, nx))   # y-velocity
p = np.zeros((ny, nx))   # pressure

def apply_boundary_conditions(u, v):
    """
    Lid-driven cavity boundary conditions:
      Top wall (j = ny-1): u = lid_speed, v = 0  ← the moving lid
      Bottom wall (j = 0):  u = 0, v = 0
      Left wall (i = 0):    u = 0, v = 0
      Right wall (i = nx-1): u = 0, v = 0
    """
    u[-1, :] = lid_speed   # top wall moves
    u[0, :]  = 0.0         # bottom wall stationary
    u[:, 0]  = 0.0         # left wall
    u[:, -1] = 0.0         # right wall

    v[-1, :] = 0.0
    v[0, :]  = 0.0
    v[:, 0]  = 0.0
    v[:, -1] = 0.0

    return u, v

# Apply BCs to initial condition
u, v = apply_boundary_conditions(u, v)

# ── Visualise the initial state ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Velocity magnitude (all zeros at t=0, but shows the grid)
speed = np.sqrt(u**2 + v**2)
im = axes[0].contourf(X, Y, speed, 20, cmap='RdBu_r')
axes[0].quiver(X[::4, ::4], Y[::4, ::4],
               u[::4, ::4], v[::4, ::4],
               scale=5, color='k', alpha=0.5)
plt.colorbar(im, ax=axes[0])
axes[0].set_title('Velocity magnitude at t=0')
axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
axes[0].set_aspect('equal')

# Pressure field (zero at t=0)
im2 = axes[1].contourf(X, Y, p, 20, cmap='coolwarm')
plt.colorbar(im2, ax=axes[1])
axes[1].set_title('Pressure at t=0')
axes[1].set_xlabel('x'); axes[1].set_aspect('equal')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/cfd_phase1_initial.png', dpi=120, bbox_inches='tight')
plt.close()
print("Phase 1 plot saved: cfd_phase1_initial.png")

# ── Diffusion step (Phase 2 preview) ─────────────────────────────────────────
def diffuse(u, v, nu, dt, dx, dy):
    """
    Explicit (forward Euler) diffusion: u_new = u + nu * dt * Laplacian(u)
    Laplacian via central differences:
      ∂²u/∂x² ≈ (u[j,i+1] - 2u[j,i] + u[j,i-1]) / dx²
    """
    un = u.copy()
    vn = v.copy()
    u[1:-1, 1:-1] = (un[1:-1, 1:-1]
        + nu * dt / dx**2 * (un[1:-1, 2:] - 2*un[1:-1, 1:-1] + un[1:-1, :-2])
        + nu * dt / dy**2 * (un[2:, 1:-1] - 2*un[1:-1, 1:-1] + un[:-2, 1:-1]))
    v[1:-1, 1:-1] = (vn[1:-1, 1:-1]
        + nu * dt / dx**2 * (vn[1:-1, 2:] - 2*vn[1:-1, 1:-1] + vn[1:-1, :-2])
        + nu * dt / dy**2 * (vn[2:, 1:-1] - 2*vn[1:-1, 1:-1] + vn[:-2, 1:-1]))
    return u, v

# Run a few diffusion steps so the lid velocity "spreads in"
u_diff, v_diff = u.copy(), v.copy()
for _ in range(200):
    u_diff, v_diff = diffuse(u_diff, v_diff, nu, dt, dx, dy)
    u_diff, v_diff = apply_boundary_conditions(u_diff, v_diff)

# Plot diffusion result
fig, ax = plt.subplots(figsize=(5, 5))
speed = np.sqrt(u_diff**2 + v_diff**2)
cs = ax.contourf(X, Y, speed, 20, cmap='RdBu_r')
ax.quiver(X[::4, ::4], Y[::4, ::4],
          u_diff[::4, ::4], v_diff[::4, ::4],
          scale=3, color='k', alpha=0.6)
plt.colorbar(cs, ax=ax)
ax.set_title('Velocity after 200 diffusion steps\n(no pressure yet — unphysical but instructive)')
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_aspect('equal')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/cfd_phase2_diffusion.png', dpi=120, bbox_inches='tight')
plt.close()
print("Phase 2 preview saved: cfd_phase2_diffusion.png")

print("\nNext steps:")
print("  Phase 3: Add build_rhs() and pressure_poisson() functions")
print("  Phase 4: Add convection term and combine into full NS loop")
print("  Run python cfd_ns_solver.py to reproduce these plots")
