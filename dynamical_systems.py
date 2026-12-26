import numpy as np
from numba import njit
_njit = njit(cache=False, nogil=True)

SYSTEMS = {
    "hyperchaotic": dict(d=4, dt=1e-5, u_star=(0.0, 0.5, 0.5, 0.5),
                         params=(80.0, 45.0, 22.0, 5.0, 21.0, 8.0, 100.0),   # a, b, c, l, e, f, r
                         lyap=25.8, burn_in_steps=100_000, gap_lyapunov_times=2.0),
    "chaotic": dict(d=3, dt=1e-5, u_star=(1.0, 1.0, 1.0),
                    params=(10.0, 28.0, 8.0 / 3.0),                         # sigma, rho, beta (Lorenz)
                    lyap=0.906, burn_in_steps=2_000_000, gap_lyapunov_times=0.5),
}

@_njit
def _hc_f(x, y, z, w, p):
    return (p[0] * (y - x - w) + p[1] * y * z, p[2] * (4.0 * x + y) - x * z,
            p[3] * x - p[4] * z + x * y, p[6] * x + p[5] * (3.0 * y * z + y * y))


@_njit
def _hc_rk4(s0, n_burn, n_keep, stride, dt, p):
    """RK4 with fixed step dt; after n_burn steps one state every `stride` steps is retained."""
    x, y, z, w = s0[0], s0[1], s0[2], s0[3]
    h, q = 0.5 * dt, dt / 6.0
    out = np.empty((n_keep, 4))
    j = 0
    for i in range(n_burn + n_keep * stride):
        a1, b1, c1, d1 = _hc_f(x, y, z, w, p)
        a2, b2, c2, d2 = _hc_f(x + h * a1, y + h * b1, z + h * c1, w + h * d1, p)
        a3, b3, c3, d3 = _hc_f(x + h * a2, y + h * b2, z + h * c2, w + h * d2, p)
        a4, b4, c4, d4 = _hc_f(x + dt * a3, y + dt * b3, z + dt * c3, w + dt * d3, p)
        x += q * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        y += q * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        z += q * (c1 + 2.0 * c2 + 2.0 * c3 + c4)
        w += q * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
        if i >= n_burn and (i - n_burn + 1) % stride == 0:
            out[j, 0], out[j, 1], out[j, 2], out[j, 3] = x, y, z, w
            j += 1
    return out


@_njit
def _lz_f(x, y, z, p):
    return p[0] * (y - x), x * (p[1] - z) - y, x * y - p[2] * z


@_njit
def _lorenz_rk4(s0, n_burn, n_keep, stride, dt, p):
    x, y, z = s0[0], s0[1], s0[2]
    h, q = 0.5 * dt, dt / 6.0
    out = np.empty((n_keep, 3))
    j = 0
    for i in range(n_burn + n_keep * stride):
        a1, b1, c1 = _lz_f(x, y, z, p)
        a2, b2, c2 = _lz_f(x + h * a1, y + h * b1, z + h * c1, p)
        a3, b3, c3 = _lz_f(x + h * a2, y + h * b2, z + h * c2, p)
        a4, b4, c4 = _lz_f(x + dt * a3, y + dt * b3, z + dt * c3, p)
        x += q * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        y += q * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        z += q * (c1 + 2.0 * c2 + 2.0 * c3 + c4)
        if i >= n_burn and (i - n_burn + 1) % stride == 0:
            out[j, 0], out[j, 1], out[j, 2] = x, y, z
            j += 1
    return out


_INTEGRATOR = {"hyperchaotic": _hc_rk4, "chaotic": _lorenz_rk4}

def sampling_stride(source):
    s = SYSTEMS[source]
    return max(int(round(s["gap_lyapunov_times"] / s["lyap"] / s["dt"])), 1)
