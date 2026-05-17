import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec

# ── Shared parameters ─────────────────────────────────────────────────────────
Lx, Ly   = 1.0, 1.0
lid_speed = 1.0
rho       = 1.0
dt        = 0.001
nit       = 50

def make_grid(n):
    nx = ny = n
    dx = Lx / (nx - 1)
    dy = Ly / (ny - 1)
    x  = np.linspace(0, Lx, nx)
    y  = np.linspace(0, Ly, ny)
    X, Y = np.meshgrid(x, y)
    return nx, ny, dx, dy, x, y, X, Y

def apply_bc(u, v, nx, ny, obstacle_mask=None):
    u[-1, :] = lid_speed
    u[0, :]  = u[:, 0]  = u[:, -1] = 0.0
    v[-1, :] = v[0, :]  = v[:, 0]  = v[:, -1] = 0.0
    if obstacle_mask is not None:
        u[obstacle_mask] = 0.0
        v[obstacle_mask] = 0.0
    return u, v

def build_rhs(u, v, rho, dt, dx, dy):
    b = np.zeros_like(u)
    b[1:-1, 1:-1] = rho/dt * (
        (u[1:-1, 2:] - u[1:-1, :-2]) / (2*dx) +
        (v[2:, 1:-1] - v[:-2, 1:-1]) / (2*dy))
    return b

def poisson(p, b, dx, dy, nit):
    for _ in range(nit):
        pn = p.copy()
        p[1:-1, 1:-1] = (
            ((pn[1:-1, 2:] + pn[1:-1, :-2]) * dy**2 +
             (pn[2:, 1:-1] + pn[:-2, 1:-1]) * dx**2)
            / (2*(dx**2 + dy**2))
            - dx**2*dy**2 / (2*(dx**2 + dy**2)) * b[1:-1, 1:-1])
        p[:, -1] = p[:, -2];  p[:, 0]  = p[:, 1]
        p[0,  :] = p[1,  :];  p[-1, :] = p[-2, :]
    return p

def ns_step(u, v, p, nu, dx, dy, dt, rho, nit, obstacle_mask=None):
    un, vn = u.copy(), v.copy()
    u[1:-1, 1:-1] = (un[1:-1, 1:-1]
        - un[1:-1, 1:-1]*dt/dx*(un[1:-1, 1:-1] - un[1:-1, :-2])
        - vn[1:-1, 1:-1]*dt/dy*(un[1:-1, 1:-1] - un[:-2,  1:-1])
        + nu*dt/dx**2*(un[1:-1, 2:] - 2*un[1:-1, 1:-1] + un[1:-1, :-2])
        + nu*dt/dy**2*(un[2:,  1:-1] - 2*un[1:-1, 1:-1] + un[:-2,  1:-1])
        - dt/(2*rho*dx)*(p[1:-1, 2:] - p[1:-1, :-2]))
    v[1:-1, 1:-1] = (vn[1:-1, 1:-1]
        - un[1:-1, 1:-1]*dt/dx*(vn[1:-1, 1:-1] - vn[1:-1, :-2])
        - vn[1:-1, 1:-1]*dt/dy*(vn[1:-1, 1:-1] - vn[:-2,  1:-1])
        + nu*dt/dx**2*(vn[1:-1, 2:] - 2*vn[1:-1, 1:-1] + vn[1:-1, :-2])
        + nu*dt/dy**2*(vn[2:,  1:-1] - 2*vn[1:-1, 1:-1] + vn[:-2,  1:-1])
        - dt/(2*rho*dy)*(p[2:,  1:-1] - p[:-2,  1:-1]))
    u, v = apply_bc(u, v, u.shape[1], u.shape[0], obstacle_mask)
    b = build_rhs(u, v, rho, dt, dx, dy)
    p = poisson(p, b, dx, dy, nit)
    return u, v, p

def run_sim(nu, nt, nx_n=41, obstacle_mask=None, label=""):
    nx, ny, dx, dy, x, y, X, Y = make_grid(nx_n)
    u = np.zeros((ny, nx)); v = np.zeros((ny, nx)); p = np.zeros((ny, nx))
    u, v = apply_bc(u, v, nx, ny, obstacle_mask)
    print(f"  Running {label} (Re={lid_speed*Lx/nu:.0f}, grid={nx}×{ny}, steps={nt})...")
    for step in range(nt):
        u, v, p = ns_step(u, v, p, nu, dx, dy, dt, rho, nit, obstacle_mask)
        u, v    = apply_bc(u, v, nx, ny, obstacle_mask)
    print(f"    done.")
    return u, v, p, x, y, X, Y

# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1 — Reynolds number comparison: Re=100 vs Re=400 vs Re=1000
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== Experiment 1: Reynolds number sweep ===")
cases = [
    ("Re=100",  0.01,  500),
    ("Re=400",  0.0025, 700),
    ("Re=1000", 0.001, 1000),
]
results_re = []
for label, nu, nt in cases:
    u, v, p, x, y, X, Y = run_sim(nu, nt, nx_n=41, label=label)
    results_re.append((label, u, v, p, x, y, X, Y))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Reynolds number comparison — streamlines', fontsize=13, y=1.01)
for ax, (label, u, v, p, x, y, X, Y) in zip(axes, results_re):
    speed = np.sqrt(u**2 + v**2)
    ax.contourf(X, Y, speed, 20, cmap='RdBu_r', vmin=0, vmax=1)
    ax.streamplot(x, y, u, v, color=speed, cmap='plasma',
                  density=1.8, linewidth=0.9)
    ax.set_title(label, fontsize=12)
    ax.set_xlabel('x'); ax.set_aspect('equal')
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
axes[0].set_ylabel('y')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp1_reynolds.png', dpi=130, bbox_inches='tight')
plt.close()
print("  Saved: exp1_reynolds.png")

# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2 — Obstacle in the flow (square block in lower-centre)
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== Experiment 2: Square obstacle ===")
nx_o, ny_o = 41, 41
_, _, dx_o, dy_o, x_o, y_o, X_o, Y_o = make_grid(41)[:-2] + make_grid(41)[-2:]
nx_o, ny_o, dx_o, dy_o, x_o, y_o, X_o, Y_o = make_grid(41)

# Build obstacle mask: a 6×6 block centred at (0.5, 0.35)
obs = np.zeros((ny_o, nx_o), dtype=bool)
cx, cy = int(0.50 / dx_o), int(0.35 / dy_o)
hw = 4   # half-width in grid cells
obs[cy-hw:cy+hw, cx-hw:cx+hw] = True

u_obs, v_obs, p_obs, x_o, y_o, X_o, Y_o = run_sim(
    nu=0.01, nt=700, nx_n=41, obstacle_mask=obs, label="Obstacle Re=100")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
speed_obs = np.sqrt(u_obs**2 + v_obs**2)

# Mask the obstacle region for clean plotting
speed_plot = speed_obs.copy()
speed_plot[obs] = np.nan
u_plot = u_obs.copy(); u_plot[obs] = np.nan
v_plot = v_obs.copy(); v_plot[obs] = np.nan

cs = axes[0].contourf(X_o, Y_o, speed_plot, 20, cmap='RdBu_r', vmin=0, vmax=1)
plt.colorbar(cs, ax=axes[0])
# Draw obstacle as a filled rectangle
from matplotlib.patches import Rectangle
obs_rect = Rectangle((0.5 - hw*dx_o, 0.35 - hw*dy_o),
                      2*hw*dx_o, 2*hw*dy_o,
                      linewidth=1, edgecolor='k', facecolor='gray', alpha=0.7)
axes[0].add_patch(obs_rect)
axes[0].quiver(X_o[::4, ::4], Y_o[::4, ::4],
               u_obs[::4, ::4], v_obs[::4, ::4],
               scale=5, color='k', alpha=0.4)
axes[0].set_title('Velocity field with square obstacle')
axes[0].set_xlabel('x'); axes[0].set_ylabel('y'); axes[0].set_aspect('equal')

axes[1].streamplot(x_o, y_o, u_obs, v_obs,
                   color=speed_obs, cmap='plasma', density=1.6, linewidth=0.9)
obs_rect2 = Rectangle((0.5 - hw*dx_o, 0.35 - hw*dy_o),
                       2*hw*dx_o, 2*hw*dy_o,
                       linewidth=1, edgecolor='k', facecolor='gray', alpha=0.7)
axes[1].add_patch(obs_rect2)
axes[1].set_title('Streamlines around obstacle')
axes[1].set_xlabel('x'); axes[1].set_aspect('equal')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp2_obstacle.png', dpi=130, bbox_inches='tight')
plt.close()
print("  Saved: exp2_obstacle.png")

# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3 — Grid refinement: 41×41 vs 81×81
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== Experiment 3: Grid refinement ===")
res_coarse = run_sim(nu=0.01, nt=600, nx_n=41, label="Coarse 41×41")
res_fine   = run_sim(nu=0.01, nt=600, nx_n=81, label="Fine 81×81")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
fig.suptitle('Grid refinement — Re=100 streamlines', fontsize=13)

for ax, result, title in zip(axes,
        [res_coarse, res_fine], ["Coarse  41×41", "Fine  81×81"]):
    u, v, p, x, y, X, Y = result
    speed = np.sqrt(u**2 + v**2)
    ax.contourf(X, Y, speed, 25, cmap='RdBu_r', vmin=0, vmax=1)
    ax.streamplot(x, y, u, v, color=speed, cmap='plasma',
                  density=2.0, linewidth=0.9)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel('x'); ax.set_aspect('equal')
axes[0].set_ylabel('y')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/exp3_refinement.png', dpi=130, bbox_inches='tight')
plt.close()
print("  Saved: exp3_refinement.png")

# ══════════════════════════════════════════════════════════════════════════════
# ANIMATION — Re=400 evolving (the most visually interesting)
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== Generating Re=400 animation ===")
nx_a, ny_a, dx_a, dy_a, x_a, y_a, X_a, Y_a = make_grid(41)
u_a = np.zeros((ny_a, nx_a)); v_a = np.zeros((ny_a, nx_a)); p_a = np.zeros((ny_a, nx_a))
u_a, v_a = apply_bc(u_a, v_a, nx_a, ny_a)
nu_a = 0.0025   # Re=400

snaps_u, snaps_v = [], []
save_every = 14
for step in range(700):
    u_a, v_a, p_a = ns_step(u_a, v_a, p_a, nu_a, dx_a, dy_a, dt, rho, nit)
    u_a, v_a = apply_bc(u_a, v_a, nx_a, ny_a)
    if step % save_every == 0:
        snaps_u.append(u_a.copy())
        snaps_v.append(v_a.copy())

fig, ax = plt.subplots(figsize=(5, 5))
speed0 = np.sqrt(snaps_u[0]**2 + snaps_v[0]**2)
im = ax.imshow(speed0, origin='lower', extent=[0,1,0,1],
               cmap='RdBu_r', vmin=0, vmax=lid_speed, animated=True)
Q = ax.quiver(X_a[::4,::4], Y_a[::4,::4],
              snaps_u[0][::4,::4], snaps_v[0][::4,::4],
              scale=5, color='k', alpha=0.45)
plt.colorbar(im, ax=ax, label='|velocity|')
ax.set_xlabel('x'); ax.set_ylabel('y')
ax.set_aspect('equal')

def update(frame):
    sp = np.sqrt(snaps_u[frame]**2 + snaps_v[frame]**2)
    im.set_data(sp)
    Q.set_UVC(snaps_u[frame][::4,::4], snaps_v[frame][::4,::4])
    ax.set_title(f'Re=400  t={frame*save_every*dt:.3f}')
    return im, Q

ani = animation.FuncAnimation(fig, update, frames=len(snaps_u), interval=60, blit=True)
ani.save('/mnt/user-data/outputs/cfd_re400_animation.gif', writer='pillow', fps=18, dpi=90)
plt.close()
print("  Saved: cfd_re400_animation.gif")

print("\nAll experiments complete!")
