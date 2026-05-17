import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ghia_y = np.array([0.0000,0.0547,0.0625,0.0703,0.1016,0.1719,0.2813,
                   0.4531,0.5000,0.6172,0.7344,0.8516,0.9531,0.9609,
                   0.9688,0.9766,1.0000])
ghia_u = np.array([0.0000,-0.0372,-0.0419,-0.0478,-0.0643,-0.1015,-0.1566,
                   -0.2109,-0.2058,-0.1364,0.0033,0.2315,0.6872,0.7372,
                    0.7887,0.8412,1.0000])
ghia_x = np.array([0.0000,0.0625,0.0703,0.0781,0.0938,0.1563,0.2266,
                   0.2344,0.5000,0.8047,0.8594,0.9063,0.9453,0.9531,
                   0.9609,0.9688,1.0000])
ghia_v = np.array([0.0000,0.0923,0.1009,0.1089,0.1232,0.1608,0.1751,
                   0.1781,0.0545,-0.2453,-0.2245,-0.1691,-0.1031,-0.0886,
                  -0.0739,-0.0591,0.0000])

def run_solver(nx, nt_steps, nu=0.01, dt=0.001, nit=50):
    ny = nx; Lx=Ly=1.0
    dx=Lx/(nx-1); dy=Ly/(ny-1)
    rho=1.0; lid=1.0
    x=np.linspace(0,Lx,nx); y=np.linspace(0,Ly,ny)
    X,Y=np.meshgrid(x,y)

    def apply_bc(u,v):
        u[-1,:]=lid; u[0,:]=u[:,0]=u[:,-1]=0
        v[-1,:]=v[0,:]=v[:,0]=v[:,-1]=0
        return u,v

    def build_rhs(u,v):
        b=np.zeros_like(u)
        b[1:-1,1:-1]=rho/dt*(
            (u[1:-1,2:]-u[1:-1,:-2])/(2*dx)+
            (v[2:,1:-1]-v[:-2,1:-1])/(2*dy))
        return b

    def poisson(p,b):
        for _ in range(nit):
            pn=p.copy()
            p[1:-1,1:-1]=(
                ((pn[1:-1,2:]+pn[1:-1,:-2])*dy**2+
                 (pn[2:,1:-1]+pn[:-2,1:-1])*dx**2)
                /(2*(dx**2+dy**2))
                -dx**2*dy**2/(2*(dx**2+dy**2))*b[1:-1,1:-1])
            p[:,-1]=p[:,-2]; p[:,0]=p[:,1]
            p[0,:]=p[1,:]; p[-1,:]=p[-2,:]
        return p

    def step(u,v,p):
        un,vn=u.copy(),v.copy()
        u[1:-1,1:-1]=(un[1:-1,1:-1]
            -un[1:-1,1:-1]*dt/dx*(un[1:-1,1:-1]-un[1:-1,:-2])
            -vn[1:-1,1:-1]*dt/dy*(un[1:-1,1:-1]-un[:-2,1:-1])
            +nu*dt/dx**2*(un[1:-1,2:]-2*un[1:-1,1:-1]+un[1:-1,:-2])
            +nu*dt/dy**2*(un[2:,1:-1]-2*un[1:-1,1:-1]+un[:-2,1:-1])
            -dt/(2*rho*dx)*(p[1:-1,2:]-p[1:-1,:-2]))
        v[1:-1,1:-1]=(vn[1:-1,1:-1]
            -un[1:-1,1:-1]*dt/dx*(vn[1:-1,1:-1]-vn[1:-1,:-2])
            -vn[1:-1,1:-1]*dt/dy*(vn[1:-1,1:-1]-vn[:-2,1:-1])
            +nu*dt/dx**2*(vn[1:-1,2:]-2*vn[1:-1,1:-1]+vn[1:-1,:-2])
            +nu*dt/dy**2*(vn[2:,1:-1]-2*vn[1:-1,1:-1]+vn[:-2,1:-1])
            -dt/(2*rho*dy)*(p[2:,1:-1]-p[:-2,1:-1]))
        u,v=apply_bc(u,v)
        p=poisson(p,build_rhs(u,v))
        return u,v,p

    u=np.zeros((ny,nx)); v=np.zeros((ny,nx)); p=np.zeros((ny,nx))
    u,v=apply_bc(u,v)
    for _ in range(nt_steps):
        u,v,p=step(u,v,p)
    return u,v,p,x,y,X,Y

# Run both resolutions
print("Running 41×41, 2000 steps...")
u41,v41,p41,x41,y41,X41,Y41 = run_solver(41, 2000)

print("Running 81×81, 3000 steps...")
u81,v81,p81,x81,y81,X81,Y81 = run_solver(81, 3000)
print("Done.\n")

def errors(u,v,x,y):
    mid_x=len(x)//2; mid_y=len(y)//2
    uc=u[:,mid_x]; vc=v[mid_y,:]
    ug=np.interp(y,ghia_y,ghia_u)
    vg=np.interp(x,ghia_x,ghia_v)
    return uc,vc,np.sqrt(np.mean((uc-ug)**2)),np.sqrt(np.mean((vc-vg)**2))

uc41,vc41,l2u41,l2v41 = errors(u41,v41,x41,y41)
uc81,vc81,l2u81,l2v81 = errors(u81,v81,x81,y81)
print(f"41×41  — L2 u={l2u41:.4f}  v={l2v41:.4f}")
print(f"81×81  — L2 u={l2u81:.4f}  v={l2v81:.4f}")

fig,axes=plt.subplots(1,2,figsize=(12,5))
fig.suptitle('Validation vs Ghia et al. 1982  (Re=100)',fontsize=13)

ax=axes[0]
ax.plot(uc41,y41,color='#378ADD',linewidth=2,label=f'41×41  (L2={l2u41:.4f})')
ax.plot(uc81,y81,color='#1D9E75',linewidth=2,linestyle='--',label=f'81×81  (L2={l2u81:.4f})')
ax.plot(ghia_u,ghia_y,'o',color='#D85A30',markersize=6,
        markerfacecolor='white',markeredgewidth=1.5,label='Ghia 1982')
ax.axvline(0,color='gray',linewidth=0.5,linestyle=':')
ax.set_xlabel('u velocity'); ax.set_ylabel('y')
ax.set_title('u along vertical centreline (x=0.5)')
ax.legend(fontsize=9); ax.grid(True,alpha=0.3)
ax.set_xlim(-0.6,1.1); ax.set_ylim(0,1)

ax=axes[1]
ax.plot(x41,vc41,color='#378ADD',linewidth=2,label=f'41×41  (L2={l2v41:.4f})')
ax.plot(x81,vc81,color='#1D9E75',linewidth=2,linestyle='--',label=f'81×81  (L2={l2v81:.4f})')
ax.plot(ghia_x,ghia_v,'o',color='#D85A30',markersize=6,
        markerfacecolor='white',markeredgewidth=1.5,label='Ghia 1982')
ax.axhline(0,color='gray',linewidth=0.5,linestyle=':')
ax.set_xlabel('x'); ax.set_ylabel('v velocity')
ax.set_title('v along horizontal centreline (y=0.5)')
ax.legend(fontsize=9); ax.grid(True,alpha=0.3)
ax.set_xlim(0,1)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/validation_ghia1982.png',dpi=130,bbox_inches='tight')
plt.close()
print("Saved: validation_ghia1982.png")
