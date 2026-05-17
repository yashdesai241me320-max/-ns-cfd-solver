"""
Path B — Channel Flow (Poiseuille flow)
New boundary conditions: pressure-driven inlet/outlet instead of lid.
Expected result: parabolic velocity profile developing downstream.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ── Grid ──────────────────────────────────────────────────────────────────────
nx, ny = 81, 41          # wider than tall — channel is long
Lx, Ly = 2.0, 1.0       # 2:1 aspect ratio
dx = Lx/(nx-1); dy = Ly/(ny-1)
nu = 0.05                # higher viscosity → faster Poiseuille development
rho = 1.0
dt = 0.001; nit = 50
U_in = 1.0               # inlet velocity (uniform plug profile)
x = np.linspace(0,Lx,nx); y = np.linspace(0,Ly,ny)
X,Y = np.meshgrid(x,y)

# ── Key difference from lid-driven cavity ─────────────────────────────────────
# OLD BCs (cavity):
#   top wall: u=lid_speed  ← drives everything
#   all other walls: u=v=0
#
# NEW BCs (channel):
#   left  (inlet,  i=0):    u = U_in (uniform plug), v = 0
#   right (outlet, i=nx-1): du/dx = 0 (flow leaves freely), p = 0
#   top/bottom walls:       u = v = 0  (no-slip, same as before)

def apply_bc_channel(u, v, p):
    # Inlet: uniform plug flow coming in from the left
    u[:, 0]  = U_in
    v[:, 0]  = 0.0

    # Outlet: zero-gradient (Neumann) — velocity just continues out
    u[:, -1] = u[:, -2]
    v[:, -1] = v[:, -2]

    # Top and bottom walls: no-slip
    u[0, :]  = 0.0;  u[-1, :] = 0.0
    v[0, :]  = 0.0;  v[-1, :] = 0.0

    return u, v, p

def build_rhs(u, v):
    b = np.zeros_like(u)
    b[1:-1,1:-1] = rho/dt*(
        (u[1:-1,2:]-u[1:-1,:-2])/(2*dx)+
        (v[2:,1:-1]-v[:-2,1:-1])/(2*dy))
    return b

def poisson_channel(p, b):
    """Same Poisson solver, but outlet BC: p=0 at right wall (Dirichlet)."""
    for _ in range(nit):
        pn = p.copy()
        p[1:-1,1:-1] = (
            ((pn[1:-1,2:]+pn[1:-1,:-2])*dy**2+
             (pn[2:,1:-1]+pn[:-2,1:-1])*dx**2)
            /(2*(dx**2+dy**2))
            -dx**2*dy**2/(2*(dx**2+dy**2))*b[1:-1,1:-1])
        # Pressure BCs — this is the KEY difference:
        p[:, -1] = 0.0        # outlet: p=0 (reference pressure)
        p[:, 0]  = p[:, 1]    # inlet:  dp/dx=0 (let pressure develop)
        p[0,  :] = p[1,  :]   # bottom: dp/dy=0
        p[-1, :] = p[-2, :]   # top:    dp/dy=0
    return p

def ns_step_channel(u, v, p):
    un, vn = u.copy(), v.copy()
    u[1:-1,1:-1] = (un[1:-1,1:-1]
        -un[1:-1,1:-1]*dt/dx*(un[1:-1,1:-1]-un[1:-1,:-2])
        -vn[1:-1,1:-1]*dt/dy*(un[1:-1,1:-1]-un[:-2,1:-1])
        +nu*dt/dx**2*(un[1:-1,2:]-2*un[1:-1,1:-1]+un[1:-1,:-2])
        +nu*dt/dy**2*(un[2:,1:-1]-2*un[1:-1,1:-1]+un[:-2,1:-1])
        -dt/(2*rho*dx)*(p[1:-1,2:]-p[1:-1,:-2]))
    v[1:-1,1:-1] = (vn[1:-1,1:-1]
        -un[1:-1,1:-1]*dt/dx*(vn[1:-1,1:-1]-vn[1:-1,:-2])
        -vn[1:-1,1:-1]*dt/dy*(vn[1:-1,1:-1]-vn[:-2,1:-1])
        +nu*dt/dx**2*(vn[1:-1,2:]-2*vn[1:-1,1:-1]+vn[1:-1,:-2])
        +nu*dt/dy**2*(vn[2:,1:-1]-2*vn[1:-1,1:-1]+vn[:-2,1:-1])
        -dt/(2*rho*dy)*(p[2:,1:-1]-p[:-2,1:-1]))
    u,v,p = apply_bc_channel(u,v,p)
    p = poisson_channel(p, build_rhs(u,v))
    return u, v, p

print("Running channel flow (2000 steps)...")
u=np.zeros((ny,nx)); v=np.zeros((ny,nx)); p=np.zeros((ny,nx))
u,v,p=apply_bc_channel(u,v,p)

snaps_u,snaps_v=[],[]
save_every=20
for step in range(2000):
    u,v,p=ns_step_channel(u,v,p)
    if step % save_every == 0:
        snaps_u.append(u.copy()); snaps_v.append(v.copy())
print("Done.\n")

# ── Analytical Poiseuille profile ─────────────────────────────────────────────
# For fully-developed flow between parallel plates:
#   u(y) = U_max * (1 - (2y/H - 1)^2)  where U_max = 1.5 * U_mean
# The mean velocity at outlet = average of u[:,-2]
U_mean = np.mean(u[1:-1, -2])
U_max  = 1.5 * U_mean
y_norm = y / Ly
u_poiseuille = U_max * (1 - (2*y_norm - 1)**2)

# Velocity profiles at three x-stations
i_near   = nx // 8           # x ≈ 0.25  (near inlet, still developing)
i_mid    = nx // 2           # x ≈ 1.0   (middle)
i_outlet = nx - 2            # x ≈ 2.0   (fully developed)

print(f"U_mean at outlet: {U_mean:.4f}  (inlet was {U_in:.4f})")
print(f"Poiseuille U_max: {U_max:.4f}")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig,axes=plt.subplots(1,3,figsize=(15,4))
fig.suptitle('Channel flow — developing Poiseuille flow  (Re≈20)',fontsize=13)

speed=np.sqrt(u**2+v**2)

# Panel 1: velocity field
cs=axes[0].contourf(X,Y,speed,25,cmap='RdBu_r',vmin=0,vmax=1.6)
axes[0].streamplot(x,y,u,v,color='k',density=1.2,linewidth=0.7,arrowsize=0.8)
plt.colorbar(cs,ax=axes[0])
# Mark the three x-stations
for ix,lbl,col in [(i_near,'x=0.25','#EF9F27'),(i_mid,'x=1.0','#1D9E75'),(i_outlet,'x=2.0','#D85A30')]:
    axes[0].axvline(x[ix],color=col,linewidth=1.2,linestyle='--',label=lbl)
axes[0].legend(fontsize=8,loc='upper right')
axes[0].set_title('Velocity field + streamlines')
axes[0].set_xlabel('x'); axes[0].set_ylabel('y')

# Panel 2: velocity profiles at three stations vs Poiseuille
ax=axes[1]
for ix,lbl,col in [(i_near,'x=0.25 (developing)','#EF9F27'),
                   (i_mid, 'x=1.0  (transitional)','#1D9E75'),
                   (i_outlet,'x=2.0  (near-developed)','#D85A30')]:
    ax.plot(u[:,ix],y,color=col,linewidth=2,label=lbl)
ax.plot(u_poiseuille,y,'k--',linewidth=1.5,label='Poiseuille (analytical)')
ax.set_xlabel('u velocity'); ax.set_ylabel('y')
ax.set_title('Velocity profiles: developing → developed')
ax.legend(fontsize=8); ax.grid(True,alpha=0.3)
ax.set_xlim(0,1.8)

# Panel 3: pressure field (should show linear drop from inlet to outlet)
cp=axes[2].contourf(X,Y,p,20,cmap='coolwarm')
plt.colorbar(cp,ax=axes[2])
axes[2].set_title('Pressure field\n(drops linearly left → right)')
axes[2].set_xlabel('x'); axes[2].set_aspect('equal')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/channel_flow_result.png',dpi=130,bbox_inches='tight')
plt.close()
print("Saved: channel_flow_result.png")

# ── Animation ─────────────────────────────────────────────────────────────────
fig,ax=plt.subplots(figsize=(8,4))
sp0=np.sqrt(snaps_u[0]**2+snaps_v[0]**2)
im=ax.imshow(sp0,origin='lower',extent=[0,Lx,0,Ly],
             cmap='RdBu_r',vmin=0,vmax=1.6,animated=True,aspect='auto')
plt.colorbar(im,ax=ax,label='|velocity|')
ax.set_xlabel('x'); ax.set_ylabel('y')

def update(f):
    sp=np.sqrt(snaps_u[f]**2+snaps_v[f]**2)
    im.set_data(sp)
    ax.set_title(f'Channel flow  t={f*save_every*dt:.3f}')
    return im,

ani=animation.FuncAnimation(fig,update,frames=len(snaps_u),interval=60,blit=True)
ani.save('/mnt/user-data/outputs/channel_flow_animation.gif',writer='pillow',fps=20,dpi=80)
plt.close()
print("Saved: channel_flow_animation.gif")
