"""
2D incompressible Navier-Stokes: flow past a circular cylinder.

Method
------
Fractional-step (Chorin projection) on a staggered MAC grid, with Brinkman
volume penalisation for the cylinder. Each timestep:

    1. advect + diffuse velocity, ignoring pressure     -> u*
    2. penalise: damp velocity to ~0 inside the cylinder -> u**
    3. solve one Poisson equation for pressure           -> p
    4. subtract grad(p) so velocity is divergence-free   -> u^{n+1}

Why penalisation instead of cutting the cylinder out of the mesh: the pressure
Poisson matrix then stays the *plain Laplacian*, identical for every Reynolds
number and every cylinder geometry. We factorise it once and reuse that
factorisation for the whole dataset, which is what makes 300 runs affordable.

Why a staggered grid: pressure at cell centres, u and v on cell faces. Awkward
to index, but it is the standard cure for "checkerboarding", where a collocated
grid permits a wildly oscillating pressure field that the discrete equations
cannot see.

Non-dimensionalisation: inflow speed U = 1, cylinder diameter D is the
reference length, so Re = U*D/nu  =>  nu = D/Re.

Grid layout (nx, ny cells over [0,Lx] x [0,Ly]):
    p : (ny,   nx  )  cell centres,  x=(i+.5)dx, y=(j+.5)dy
    u : (ny,   nx+1)  vertical faces, x= i   dx, y=(j+.5)dy
    v : (ny+1, nx  )  horizontal faces, x=(i+.5)dx, y= j   dy
"""

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

U_INF = 1.0          # inflow speed (defines our velocity unit)
N_PROJ = 2           # penalise/project passes per step (see the loop below)
ETA = 1.0e-6         # Brinkman penalisation parameter: smaller = more solid


# --------------------------------------------------------------------------
# case description
# --------------------------------------------------------------------------
@dataclass
class Case:
    """One simulation: a Reynolds number and a cylinder."""
    re: float           # Reynolds number, based on cylinder diameter
    diameter: float     # cylinder diameter
    y_center: float     # cylinder centre, vertical
    x_center: float = 1.0

    @property
    def nu(self) -> float:
        """Kinematic viscosity implied by Re. This is the only place Re enters."""
        return U_INF * self.diameter / self.re


# --------------------------------------------------------------------------
# grid + the one-off Poisson factorisation
# --------------------------------------------------------------------------
class Grid:
    """Holds grid metrics and the pre-factorised pressure Poisson operator.

    Build this ONCE and pass it to every simulate() call. The factorisation
    costs ~0.4 s at 128x128 and is then reused for all 300 runs.
    """

    def __init__(self, nx=128, ny=128, Lx=4.0, Ly=4.0):
        self.nx, self.ny, self.Lx, self.Ly = nx, ny, Lx, Ly
        self.dx, self.dy = Lx / nx, Ly / ny
        self.solve_poisson = spla.factorized(self._laplacian().tocsc())

    def _laplacian(self):
        """5-point Laplacian for cell-centred pressure.

        Boundary conditions on pressure, which must mirror those on velocity:
          inflow (x=0), walls (y=0, y=Ly) : Neumann,  dp/dn = 0
          outflow (x=Lx)                  : Dirichlet, p = 0

        Assembly rules per neighbour, with c = 1/dx^2 or 1/dy^2:
          real neighbour  -> off-diagonal += c, diagonal -= c
          Neumann ghost   -> p_ghost = p_i, the +c and -c cancel: contribute nothing
          Dirichlet ghost -> p_ghost = -p_i (p=0 sits on the face, not the ghost
                             centre), giving diagonal -= 2c
        The Dirichlet patch is also what makes this matrix non-singular, so a
        direct factorisation exists and the pressure has no free constant.
        """
        ny, nx = self.ny, self.nx
        ix, iy = 1.0 / self.dx ** 2, 1.0 / self.dy ** 2
        rows, cols, vals = [], [], []

        for j in range(ny):
            for i in range(nx):
                k = j * nx + i
                diag = 0.0
                for (jj, ii, c) in ((j, i - 1, ix), (j, i + 1, ix),
                                    (j - 1, i, iy), (j + 1, i, iy)):
                    if 0 <= jj < ny and 0 <= ii < nx:
                        rows.append(k); cols.append(jj * nx + ii); vals.append(c)
                        diag -= c
                    elif ii == nx:                 # outflow: Dirichlet p = 0
                        diag -= 2.0 * c
                    # else: Neumann, contributes nothing
                rows.append(k); cols.append(k); vals.append(diag)

        return sp.csc_matrix((vals, (rows, cols)), shape=(ny * nx, ny * nx))


# --------------------------------------------------------------------------
# boundary conditions, expressed as ghost-cell padding
# --------------------------------------------------------------------------
# Every stencil below reads two cells beyond the domain, so we pad by 2 and let
# the pad values encode the physics. Doing BCs this way keeps the interior
# arithmetic completely free of special cases at the edges.

def pad_u(u):
    """Pad u by 2 in each direction.

    x=0   inflow  : u = U_INF                (Dirichlet)
    x=Lx  outflow : du/dx = 0                (zero-gradient)
    y     walls   : du/dy = 0                (free-slip, not no-slip: we are
                                              approximating an open domain,
                                              not a channel)
    """
    p = np.pad(u, ((2, 2), (2, 2)), mode="edge")   # free-slip in y, zero-grad in x
    p[:, 0:2] = U_INF                              # overwrite the inflow side
    return p


def pad_v(v):
    """Pad v by 2 in each direction.

    x=0   inflow  : v = 0     -> odd reflection about the face, ghost = -v
    x=Lx  outflow : dv/dx = 0
    y     walls   : v = 0 on the wall nodes themselves; ghosts are the odd
                    reflection of the interior
    """
    p = np.pad(v, ((2, 2), (2, 2)), mode="edge")
    p[:, 1] = -p[:, 2]                    # inflow: v = 0 on the boundary face
    p[:, 0] = -p[:, 3]
    p[1, :] = -p[3, :]                    # bottom wall (v[0,:] itself is 0)
    p[0, :] = -p[4, :]
    p[-2, :] = -p[-4, :]                  # top wall
    p[-1, :] = -p[-5, :]
    return p


def _quick(LL, L, R, RR, vel):
    """QUICK: 3rd-order upwind-biased face value between nodes L and R.

    Plain central differencing would be non-dissipative but oscillates badly
    here: the cell Reynolds number U*dx/nu reaches ~50 at Re=800, far past the
    ~2 where central differencing stays clean. First-order upwind would be
    stable but adds numerical viscosity, which in a study *parameterised by
    Reynolds number* is disqualifying -- it would silently lower the effective
    Re and we would be labelling the data with a number the solver isn't using.
    QUICK is the compromise: 3rd-order accurate, mildly dissipative, stable.
    """
    pos = (6.0 * L + 3.0 * R - LL) / 8.0        # flow left-to-right
    neg = (6.0 * R + 3.0 * L - RR) / 8.0        # flow right-to-left
    return np.where(vel >= 0.0, pos, neg)


def _lap(pad, dx, dy):
    """5-point Laplacian on the interior of a 2-cell-padded array."""
    c = pad[2:-2, 2:-2]
    return ((pad[2:-2, 3:-1] - 2 * c + pad[2:-2, 1:-3]) / dx ** 2 +
            (pad[3:-1, 2:-2] - 2 * c + pad[1:-3, 2:-2]) / dy ** 2)


# --------------------------------------------------------------------------
# masks
# --------------------------------------------------------------------------
def cylinder_masks(g: Grid, case: Case):
    """Indicator of the solid, sampled at u-faces, v-faces and cell centres."""
    xu = np.arange(g.nx + 1) * g.dx
    yu = (np.arange(g.ny) + 0.5) * g.dy
    xv = (np.arange(g.nx) + 0.5) * g.dx
    yv = np.arange(g.ny + 1) * g.dy
    xc, yc = xv, yu
    r = case.diameter / 2.0

    def disc(X, Y):
        gx, gy = np.meshgrid(X, Y)
        return ((gx - case.x_center) ** 2 + (gy - case.y_center) ** 2 <= r ** 2)

    return disc(xu, yu), disc(xv, yv), disc(xc, yc)


# --------------------------------------------------------------------------
# the solver
# --------------------------------------------------------------------------
def simulate(g: Grid, case: Case, t_transient=25.0, t_average=25.0,
             probe_every=20, verbose=False):
    """Run one case and return time-averaged fields.

    The flow never reaches a steady state -- above Re~47 a cylinder sheds a von
    Karman vortex street forever. So we discard `t_transient` time units while
    the shedding establishes itself, then average over `t_average`, which at
    Strouhal ~0.2 covers roughly ten shedding cycles.
    """
    t0 = time.perf_counter()
    nx, ny, dx, dy, nu = g.nx, g.ny, g.dx, g.dy, case.nu
    mu, mv, mc = cylinder_masks(g, case)

    # timestep: advective CFL, and the diffusive limit for explicit diffusion
    dt = min(0.25 * dx / (2.0 * U_INF), 0.20 * min(dx, dy) ** 2 / nu)
    n_trans, n_avg = int(t_transient / dt), int(t_average / dt)

    u = np.full((ny, nx + 1), U_INF)
    v = np.zeros((ny + 1, nx))
    u[mu] = 0.0

    acc_u = np.zeros_like(u); acc_v = np.zeros_like(v)
    acc_p = np.zeros((ny, nx)); n_acc = 0
    probe_t, probe_v = [], []
    # wake probe, ~2 diameters behind the cylinder, for the Strouhal check
    pi = min(nx - 1, int((case.x_center + 2.0 * case.diameter) / dx))
    pj = min(ny - 1, int(case.y_center / dy))
    max_div = 0.0

    # Vortex shedding is an INSTABILITY: it grows from an asymmetry. A perfectly
    # symmetric cylinder on a symmetric grid can stay symmetric indefinitely in
    # exact arithmetic, giving a steady wake that is physically wrong for these
    # Reynolds numbers. So we kick it once, early, with a small asymmetric blob
    # of vertical velocity, then let the instability take over. The kick is
    # deterministic (no RNG) so runs are exactly reproducible, and it is applied
    # long before the averaging window opens, so it cannot bias the mean.
    kick_j = int((case.y_center + case.diameter) / dy)
    kick_i = int((case.x_center + case.diameter) / dx)

    for step in range(n_trans + n_avg):
        if 50 <= step < 150:
            v[kick_j - 2:kick_j + 2, kick_i - 2:kick_i + 2] += 0.05 * U_INF

        up, vp = pad_u(u), pad_v(v)

        # ---- u-momentum: d(uu)/dx at cell centres + d(uv)/dy at corners ----
        uc = 0.5 * (u[:, :-1] + u[:, 1:])                       # (ny, nx)
        N = nx + 1
        Fx = uc * _quick(up[2:-2, 1:N], up[2:-2, 2:N + 1],
                         up[2:-2, 3:N + 2], up[2:-2, 4:N + 3], uc)

        vcorner = 0.5 * (vp[2:-2, 1:-2] + vp[2:-2, 2:-1])       # (ny+1, nx+1)
        Gy = vcorner * _quick(up[0:ny + 1, 2:-2], up[1:ny + 2, 2:-2],
                              up[2:ny + 3, 2:-2], up[3:ny + 4, 2:-2], vcorner)

        adv_u = (Fx[:, 1:] - Fx[:, :-1]) / dx + (Gy[1:, 1:nx] - Gy[:-1, 1:nx]) / dy

        # ---- v-momentum: d(uv)/dx at corners + d(vv)/dy at cell centres ----
        ucorner = 0.5 * (up[1:-2, 2:-2] + up[2:-1, 2:-2])       # (ny+1, nx+1)
        Gx = ucorner * _quick(vp[2:-2, 0:nx + 1], vp[2:-2, 1:nx + 2],
                              vp[2:-2, 2:nx + 3], vp[2:-2, 3:nx + 4], ucorner)

        vc = 0.5 * (v[:-1, :] + v[1:, :])                       # (ny, nx)
        M = ny + 1
        Fy = vc * _quick(vp[1:M, 2:-2], vp[2:M + 1, 2:-2],
                         vp[3:M + 2, 2:-2], vp[4:M + 3, 2:-2], vc)

        adv_v = (Gx[1:ny, 1:] - Gx[1:ny, :-1]) / dx + (Fy[1:, :] - Fy[:-1, :]) / dy

        # ---- 1. advect + diffuse (explicit) ----
        us, vs = u.copy(), v.copy()
        us[:, 1:nx] += dt * (-adv_u + nu * _lap(up, dx, dy)[:, 1:nx])
        vs[1:ny, :] += dt * (-adv_v + nu * _lap(vp, dx, dy)[1:ny, :])

        # ---- 2-4. penalise, then project; repeated N_PROJ times -----------
        # One pass is not enough. Penalisation drives the velocity inside the
        # cylinder to ~0, but the projection that follows adds back dt*grad(p),
        # which is NOT damped inside the solid -- leaving ~4% of freestream
        # leaking through what is supposed to be a rigid body. That error is
        # set by dt*|grad p|, not by ETA, so tightening ETA does nothing for it.
        # Re-penalising and re-projecting shrinks it geometrically: the second
        # projection only has to remove the (much smaller) divergence created by
        # the first. Each extra pass costs one back-substitution, ~0.4 ms.
        p_total = np.zeros((ny, nx))
        for _ in range(N_PROJ):
            us /= (1.0 + dt * mu / ETA)
            vs /= (1.0 + dt * mv / ETA)

            # Zero-gradient outflow alone does not guarantee that what flows out
            # equals what flows in; rescaling keeps the Poisson RHS consistent.
            us[:, nx] = us[:, nx - 1]
            out = us[:, nx].sum()
            if abs(out) > 1e-12:
                us[:, nx] *= us[:, 0].sum() / out
            vs[0, :] = 0.0; vs[ny, :] = 0.0

            div = (us[:, 1:] - us[:, :-1]) / dx + (vs[1:, :] - vs[:-1, :]) / dy
            p = g.solve_poisson((div / dt).ravel()).reshape(ny, nx)

            us[:, 1:nx] -= dt * (p[:, 1:] - p[:, :-1]) / dx
            vs[1:ny, :] -= dt * (p[1:, :] - p[:-1, :]) / dy
            # The outflow face must be corrected too, or the Dirichlet pressure
            # there contradicts the velocity update and the last column of cells
            # is left with uncorrected divergence. p = 0 sits on the face
            # itself, so the ghost centre is -p[:, -1], gradient -2p[:, -1]/dx.
            us[:, nx] -= dt * (-2.0 * p[:, nx - 1]) / dx
            p_total += p
        u, v, p = us, vs, p_total
        # The outflow face must be corrected too, or the Dirichlet pressure
        # there contradicts the velocity update and the last column of cells is
        # left with uncorrected divergence. p = 0 sits on the face itself, so
        # the ghost centre is -p[:, -1] and the face gradient is -2p[:, -1]/dx.

        if not np.isfinite(u).all():
            raise FloatingPointError(f"diverged at step {step} (Re={case.re:.0f})")

        if step >= n_trans:
            acc_u += u; acc_v += v; acc_p += p; n_acc += 1
        if step % probe_every == 0:
            probe_t.append(step * dt); probe_v.append(float(v[pj, pi]))
            if step >= n_trans:
                d = (u[:, 1:] - u[:, :-1]) / dx + (v[1:, :] - v[:-1, :]) / dy
                max_div = max(max_div, float(np.abs(d).max()))

    # interpolate the staggered means onto cell centres, so every output field
    # shares one (ny, nx) grid -- which is what a CNN or an FNO expects
    mu_ = acc_u / n_acc
    mv_ = acc_v / n_acc
    return {
        "u": 0.5 * (mu_[:, :-1] + mu_[:, 1:]),
        "v": 0.5 * (mv_[:-1, :] + mv_[1:, :]),
        "p": acc_p / n_acc,
        "mask": mc.astype(np.float32),
        "probe_t": np.array(probe_t), "probe_v": np.array(probe_v),
        "dt": dt, "n_steps": n_trans + n_avg, "max_div": max_div,
        "leak": float(np.abs(0.5 * (mu_[:, :-1] + mu_[:, 1:])[mc]).mean()),
        "wall_time": time.perf_counter() - t0,
    }
