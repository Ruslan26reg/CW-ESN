"""Chaotic benchmark systems: data generation, vector fields and their VJPs.

Every system exposes
    f(Y)        : vector field evaluated row-wise, Y has shape (T, d)
    vjp(Y, R)   : rows of Df(Y)^T R  (used by the physics-informed readout)
    simulate()  : reference trajectory sampled with step dt
    lam1        : largest Lyapunov exponent (computed by benettin_lambda1)
"""
import numpy as np


# ----------------------------------------------------------------- integrators
def rk4_step(f, y, h):
    k1 = f(y)
    k2 = f(y + 0.5 * h * k1)
    k3 = f(y + 0.5 * h * k2)
    k4 = f(y + h * k3)
    return y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


class ODESystem:
    name = "ode"
    dt = 0.01          # sampling step
    sub = 1            # RK4 substeps per sample
    d = 3

    def f(self, Y):
        raise NotImplementedError

    def vjp(self, Y, R):
        raise NotImplementedError

    def jac(self, y):
        raise NotImplementedError

    def default_ic(self, rng):
        raise NotImplementedError

    # ---- time-dt flow map (RK4 with the same substeps as the data generator) and its VJP
    def flow(self, Y):
        h = self.dt / self.sub
        for _ in range(self.sub):
            k1 = self.f(Y)
            k2 = self.f(Y + 0.5 * h * k1)
            k3 = self.f(Y + 0.5 * h * k2)
            k4 = self.f(Y + h * k3)
            Y = Y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return Y

    def flow_vjp(self, Y, G):
        h = self.dt / self.sub
        stages = []
        for _ in range(self.sub):
            k1 = self.f(Y)
            y2 = Y + 0.5 * h * k1
            k2 = self.f(y2)
            y3 = Y + 0.5 * h * k2
            k3 = self.f(y3)
            y4 = Y + h * k3
            k4 = self.f(y4)
            stages.append((Y, y2, y3, y4))
            Y = Y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        for (y1, y2, y3, y4) in reversed(stages):
            gy = G.copy()
            g4 = self.vjp(y4, h / 6.0 * G)
            gy += g4
            g3 = self.vjp(y3, h / 3.0 * G + h * g4)
            gy += g3
            g2 = self.vjp(y2, h / 3.0 * G + 0.5 * h * g3)
            gy += g2
            g1 = self.vjp(y1, h / 6.0 * G + 0.5 * h * g2)
            gy += g1
            G = gy
        return G

    def simulate(self, n, rng, transient=5000, y0=None):
        h = self.dt / self.sub
        y = self.default_ic(rng) if y0 is None else np.array(y0, float)
        out = np.empty((n, self.d))
        for i in range(transient + n):
            for _ in range(self.sub):
                y = rk4_step(lambda z: self.f(z[None])[0], y, h)
            if i >= transient:
                out[i - transient] = y
        return out


class Lorenz63(ODESystem):
    name, d, dt, sub = "Lorenz-63", 3, 0.02, 4

    def __init__(self, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
        self.s, self.r, self.b = sigma, rho, beta

    def f(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        return np.stack([self.s * (y - x), x * (self.r - z) - y, x * y - self.b * z], 1)

    def vjp(self, Y, R):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        r1, r2, r3 = R[:, 0], R[:, 1], R[:, 2]
        return np.stack([-self.s * r1 + (self.r - z) * r2 + y * r3,
                         self.s * r1 - r2 + x * r3,
                         -x * r2 - self.b * r3], 1)

    def jac(self, v):
        x, y, z = v
        return np.array([[-self.s, self.s, 0.0], [self.r - z, -1.0, -x], [y, x, -self.b]])

    def default_ic(self, rng):
        return np.array([1.0, 1.0, 1.0]) + rng.standard_normal(3)


class Rossler(ODESystem):
    name, d, dt, sub = "Rossler", 3, 0.1, 10

    def __init__(self, a=0.2, b=0.2, c=5.7):
        self.a, self.b, self.c = a, b, c

    def f(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        return np.stack([-y - z, x + self.a * y, self.b + z * (x - self.c)], 1)

    def vjp(self, Y, R):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        r1, r2, r3 = R[:, 0], R[:, 1], R[:, 2]
        return np.stack([r2 + z * r3, -r1 + self.a * r2, -r1 + (x - self.c) * r3], 1)

    def jac(self, v):
        x, y, z = v
        return np.array([[0.0, -1.0, -1.0], [1.0, self.a, 0.0], [z, 0.0, x - self.c]])

    def default_ic(self, rng):
        return np.array([1.0, 1.0, 0.0]) + 0.5 * rng.standard_normal(3)


class Lorenz96(ODESystem):
    name, dt, sub = "Lorenz-96", 0.01, 2

    def __init__(self, d=40, F=8.0):
        self.d, self.F = d, F

    def f(self, Y):
        return (np.roll(Y, -1, 1) - np.roll(Y, 2, 1)) * np.roll(Y, 1, 1) - Y + self.F

    def vjp(self, Y, R):
        return (np.roll(R, 1, 1) * np.roll(Y, 2, 1)
                - np.roll(R, -2, 1) * np.roll(Y, -1, 1)
                + np.roll(R, -1, 1) * (np.roll(Y, -2, 1) - np.roll(Y, 1, 1))
                - R)

    def jac(self, v):
        d = self.d
        J = -np.eye(d)
        for i in range(d):
            J[i, (i + 1) % d] += v[(i - 1) % d]
            J[i, (i - 2) % d] -= v[(i - 1) % d]
            J[i, (i - 1) % d] += v[(i + 1) % d] - v[(i - 2) % d]
        return J

    def default_ic(self, rng):
        y = self.F * np.ones(self.d)
        y += 0.01 * rng.standard_normal(self.d)
        return y


class KuramotoSivashinsky:
    """u_t = -u u_x - u_xx - u_xxxx on [0, L) periodic; ETDRK4 (Kassam & Trefethen 2005)."""
    name = "Kuramoto-Sivashinsky"

    def __init__(self, L=22.0, N=64, dt=0.25, h=0.05):
        self.L, self.d, self.dt, self.h = L, N, dt, h
        self.sub = int(round(dt / h))
        k = 2 * np.pi / L * np.fft.rfftfreq(N, 1.0 / N)
        self.k = k
        self.Lk = k ** 2 - k ** 4                    # linear symbol (real, symmetric)
        kd = k.copy()
        if N % 2 == 0:
            kd[-1] = 0.0                           # drop Nyquist in first derivative
        self.ik = 1j * kd
        E = np.exp(h * self.Lk)
        E2 = np.exp(h * self.Lk / 2)
        M = 32
        r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
        LR = h * self.Lk[:, None] + r[None, :]
        self.Q = h * np.real(np.mean((np.exp(LR / 2) - 1) / LR, 1))
        self.f1 = h * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, 1))
        self.f2 = h * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, 1))
        self.f3 = h * np.real(np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, 1))
        self.E, self.E2 = E, E2

    def _N(self, v):
        u = np.fft.irfft(v, self.d)
        return -0.5 * self.ik * np.fft.rfft(u * u)

    def step_spec(self, v):
        Nv = self._N(v)
        a = self.E2 * v + self.Q * Nv
        Na = self._N(a)
        b = self.E2 * v + self.Q * Na
        Nb = self._N(b)
        c = self.E2 * a + self.Q * (2 * Nb - Nv)
        Nc = self._N(c)
        return self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3

    def simulate(self, n, rng, transient=2000, y0=None):
        if y0 is None:
            x = self.L * np.arange(self.d) / self.d
            u = np.cos(2 * np.pi * x / self.L) * (1 + np.sin(2 * np.pi * x / self.L)) \
                + 0.1 * rng.standard_normal(self.d)
        else:
            u = np.array(y0, float)
        v = np.fft.rfft(u)
        out = np.empty((n, self.d))
        for i in range(transient + n):
            for _ in range(self.sub):
                v = self.step_spec(v)
            if i >= transient:
                out[i - transient] = np.fft.irfft(v, self.d)
        return out

    # ---- dense real-matrix form of the ETDRK4 map (rows are states) for the flow-map residual
    def _dense(self):
        if hasattr(self, "_mats"):
            return self._mats
        n = self.d
        I = np.eye(n)

        def circ(sym):          # real circulant matrix of a spectral multiplier, acting on row vectors
            return np.fft.irfft(sym[None, :] * np.fft.rfft(I, axis=1), n, axis=1)

        self._mats = dict(E=circ(self.E), E2=circ(self.E2), Q=circ(self.Q), f1=circ(self.f1),
                          f2=circ(self.f2), f3=circ(self.f3),
                          D=np.fft.irfft(self.ik[None, :] * np.fft.rfft(I, axis=1), n, axis=1))
        return self._mats

    def _Nr(self, U, M):
        return -0.5 * (U * U) @ M["D"]

    def _Nr_vjp(self, U, G, M):
        return -(G @ M["D"].T) * U

    def flow(self, Y):
        M = self._dense()
        U = Y
        for _ in range(self.sub):
            Nu = self._Nr(U, M)
            a = U @ M["E2"] + Nu @ M["Q"]
            Na = self._Nr(a, M)
            b = U @ M["E2"] + Na @ M["Q"]
            Nb = self._Nr(b, M)
            c = a @ M["E2"] + (2 * Nb - Nu) @ M["Q"]
            Nc = self._Nr(c, M)
            U = U @ M["E"] + Nu @ M["f1"] + 2 * (Na + Nb) @ M["f2"] + Nc @ M["f3"]
        return U

    def flow_vjp(self, Y, G):
        M = self._dense()
        U = Y
        tape = []
        for _ in range(self.sub):
            Nu = self._Nr(U, M)
            a = U @ M["E2"] + Nu @ M["Q"]
            Na = self._Nr(a, M)
            b = U @ M["E2"] + Na @ M["Q"]
            Nb = self._Nr(b, M)
            c = a @ M["E2"] + (2 * Nb - Nu) @ M["Q"]
            tape.append((U, a, b, c))
            Nc = self._Nr(c, M)
            U = U @ M["E"] + Nu @ M["f1"] + 2 * (Na + Nb) @ M["f2"] + Nc @ M["f3"]
        T = lambda A: A.T
        for (U, a, b, c) in reversed(tape):
            gU = G @ T(M["E"])
            gNu = G @ T(M["f1"])
            gNa = 2 * G @ T(M["f2"])
            gNb = 2 * G @ T(M["f2"])
            gNc = G @ T(M["f3"])
            gc = self._Nr_vjp(c, gNc, M)
            # c = a E2 + (2 Nb - Nu) Q
            ga = gc @ T(M["E2"])
            gNb = gNb + 2 * gc @ T(M["Q"])
            gNu = gNu - gc @ T(M["Q"])
            gb = self._Nr_vjp(b, gNb, M)
            # b = U E2 + Na Q
            gU = gU + gb @ T(M["E2"])
            gNa = gNa + gb @ T(M["Q"])
            ga = ga + self._Nr_vjp(a, gNa, M)
            # a = U E2 + Nu Q
            gU = gU + ga @ T(M["E2"])
            gNu = gNu + ga @ T(M["Q"])
            gU = gU + self._Nr_vjp(U, gNu, M)
            G = gU
        return G

    # spectral operators acting row-wise on (T, N)
    def _D(self, U):
        return np.fft.irfft(self.ik * np.fft.rfft(U, axis=1), self.d, axis=1)

    def _Lop(self, U):
        return np.fft.irfft(self.Lk * np.fft.rfft(U, axis=1), self.d, axis=1)

    def f(self, Y):
        return self._Lop(Y) - 0.5 * self._D(Y * Y)

    def vjp(self, Y, R):
        # L is symmetric, D is skew-symmetric: (-D diag(u))^T r = u * (D r)
        return self._Lop(R) + Y * self._D(R)

    def jac_apply(self, y, V):
        """Df(y) @ V for V of shape (N, m) (columns are tangent vectors)."""
        Vt = V.T
        return (self._Lop(Vt) - self._D(y[None, :] * Vt)).T


# ------------------------------------------------------------ Lyapunov exponent
# ===================================================================== systems of Echenausia-Monroy et al. (2024)
class BatchJacSystem(ODESystem):
    """3-d systems defined by f and a batched Jacobian J(Y) (T, d, d); vjp = J^T r row-wise."""
    d = 3

    def jac_batch(self, Y):
        raise NotImplementedError

    def vjp(self, Y, R):
        return np.einsum("tij,ti->tj", self.jac_batch(Y), R)

    def jac(self, v):
        return self.jac_batch(np.asarray(v, float)[None])[0]

    def default_ic(self, rng):
        return np.asarray(self.ic0, float) + 0.05 * rng.standard_normal(3)


class Multiscroll(BatchJacSystem):
    """Jerk multiscroll system: x' = y, y' = z, z' = -a (x + y + z - f(x)), f a three-level staircase
    (discontinuous right-hand side; f' = 0 almost everywhere)."""
    name = "Multiscroll"

    def __init__(self, a=0.45, dt=0.1, sub=20):
        self.a, self.dt, self.sub = a, dt, sub
        self.ic0 = (0.2, 0.1, -0.1)

    @staticmethod
    def stair(x):
        return np.where(x < -1.0, -2.0, np.where(x < 1.0, 0.0, 2.0))

    def f(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        return np.stack([y, z, -self.a * (x + y + z - self.stair(x))], 1)

    def jac_batch(self, Y):
        J = np.zeros((len(Y), 3, 3))
        J[:, 0, 1] = 1.0
        J[:, 1, 2] = 1.0
        J[:, 2, :] = -self.a
        return J

    # The right-hand side jumps on x = +-1.  An RK4 step that straddles a switching surface is repeated
    # with `micro` substeps, which reduces the O(h * jump) local error by that factor.
    micro = 64

    def _rk4(self, Y, h):
        k1 = self.f(Y)
        k2 = self.f(Y + 0.5 * h * k1)
        k3 = self.f(Y + 0.5 * h * k2)
        k4 = self.f(Y + h * k3)
        return Y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    def flow(self, Y):
        h = self.dt / self.sub
        for _ in range(self.sub):
            Yn = self._rk4(Y, h)
            cross = self.stair(Y[:, 0]) != self.stair(Yn[:, 0])
            if np.any(cross):
                Yc = Y[cross]
                for _ in range(self.micro):
                    Yc = self._rk4(Yc, h / self.micro)
                Yn[cross] = Yc
            Y = Yn
        return Y

    def simulate(self, n, rng, transient=5000, y0=None):
        y = (self.default_ic(rng) if y0 is None else np.array(y0, float))[None]
        out = np.empty((n, self.d))
        for i in range(transient + n):
            y = self.flow(y)
            if i >= transient:
                out[i - transient] = y[0]
        return out


class Rucklidge(BatchJacSystem):
    name = "Rucklidge"

    def __init__(self, a=2.0, b=6.7, dt=0.1, sub=10):
        self.a, self.b, self.dt, self.sub = a, b, dt, sub
        self.ic0 = (0.2, 0.1, -0.1)

    def f(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        return np.stack([-self.a * x + self.b * y - y * z, x, y * y - z], 1)

    def jac_batch(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        J = np.zeros((len(Y), 3, 3))
        J[:, 0, 0] = -self.a
        J[:, 0, 1] = self.b - z
        J[:, 0, 2] = -y
        J[:, 1, 0] = 1.0
        J[:, 2, 1] = 2 * y
        J[:, 2, 2] = -1.0
        return J


class AnishchenkoAstakhov(BatchJacSystem):
    """x' = a x + y - x z, y' = -x, z' = -b z + b H(x) x^2 (C^1 right-hand side)."""
    name = "Anishchenko-Astakhov"

    def __init__(self, a=1.2, b=0.5, dt=0.2, sub=20):
        self.a, self.b, self.dt, self.sub = a, b, dt, sub
        self.ic0 = (-0.1, 0.1, -0.1)

    def f(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        return np.stack([self.a * x + y - x * z, -x, -self.b * z + self.b * (x > 0) * x * x], 1)

    def jac_batch(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        J = np.zeros((len(Y), 3, 3))
        J[:, 0, 0] = self.a - z
        J[:, 0, 1] = 1.0
        J[:, 0, 2] = -x
        J[:, 1, 0] = -1.0
        J[:, 2, 0] = 2 * self.b * (x > 0) * x
        J[:, 2, 2] = -self.b
        return J


class AlvarezCuriel(BatchJacSystem):
    """x' = y, y' = -x - 2 a y + b z (z^2 - 1), z' = -c x."""
    name = "Alvarez-Curiel"

    def __init__(self, a=0.5, b=1.4, c=1.0, dt=0.1, sub=10):
        self.a, self.b, self.c, self.dt, self.sub = a, b, c, dt, sub
        self.ic0 = (0.1, 0.1, -0.1)

    def f(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        return np.stack([y, -x - 2 * self.a * y + self.b * z * (z * z - 1), -self.c * x], 1)

    def jac_batch(self, Y):
        z = Y[:, 2]
        J = np.zeros((len(Y), 3, 3))
        J[:, 0, 1] = 1.0
        J[:, 1, 0] = -1.0
        J[:, 1, 1] = -2 * self.a
        J[:, 1, 2] = self.b * (3 * z * z - 1)
        J[:, 2, 0] = -self.c
        return J


class Chua(BatchJacSystem):
    """x' = c (y - x - f(x)), y' = x - y + z, z' = -p y, f(x) = b x + (a - b)(|x+1| - |x-1|)/2."""
    name = "Chua"

    def __init__(self, a=-1.27, b=-0.68, c=10.0, p=14.87, dt=0.04, sub=10):
        self.a, self.b, self.c, self.p, self.dt, self.sub = a, b, c, p, dt, sub
        self.ic0 = (0.1, 0.1, -0.1)

    def g(self, x):
        return self.b * x + 0.5 * (self.a - self.b) * (np.abs(x + 1) - np.abs(x - 1))

    def f(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        return np.stack([self.c * (y - x - self.g(x)), x - y + z, -self.p * y], 1)

    def jac_batch(self, Y):
        x = Y[:, 0]
        J = np.zeros((len(Y), 3, 3))
        J[:, 0, 0] = -self.c * (1 + np.where(np.abs(x) < 1, self.a, self.b))
        J[:, 0, 1] = self.c
        J[:, 1, 0] = 1.0
        J[:, 1, 1] = -1.0
        J[:, 1, 2] = 1.0
        J[:, 2, 1] = -self.p
        return J


class LinzSprottJerk(ODESystem):
    # Linz-Sprott jerk system x3dot = -a x2dot - xdot + |x| - 1.
    name, d, dt, sub = "Linz-Sprott jerk", 3, 0.05, 4

    def __init__(self, a=0.6):
        self.a = a
        self.ic0 = (0.1, 0.0, 0.0)

    def f(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        return np.stack([y, z, -self.a * z - y + np.abs(x) - 1.0], 1)

    def vjp(self, Y, R):
        x = Y[:, 0]
        s = np.sign(x)
        r1, r2, r3 = R[:, 0], R[:, 1], R[:, 2]
        return np.stack([s * r3, r1 - r3, r2 - self.a * r3], 1)

    def jac(self, v):
        x, y, z = v
        s = 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)
        return np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [s, -1.0, -self.a]], float)

    def default_ic(self, rng):
        return np.array([0.1, 0.0, 0.0]) + 0.05 * rng.standard_normal(3)


class Aizawa(BatchJacSystem):
    name = "Aizawa"

    def __init__(self, a=0.95, b=0.7, c=0.6, p=3.5, q=0.25, r=0.1, dt=0.08, sub=8):
        self.a, self.b, self.c, self.p, self.q, self.r = a, b, c, p, q, r
        self.dt, self.sub = dt, sub
        self.ic0 = (0.1, 0.1, -0.1)

    def f(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        return np.stack([x * (z - self.b) - self.p * y, self.p * x + y * (z - self.b),
                         self.c + self.a * z - z ** 3 / 3 - (x * x + y * y) * (1 + self.q * z)
                         + self.r * z * x ** 3], 1)

    def jac_batch(self, Y):
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        J = np.zeros((len(Y), 3, 3))
        J[:, 0, 0] = z - self.b
        J[:, 0, 1] = -self.p
        J[:, 0, 2] = x
        J[:, 1, 0] = self.p
        J[:, 1, 1] = z - self.b
        J[:, 1, 2] = y
        J[:, 2, 0] = -2 * x * (1 + self.q * z) + 3 * self.r * z * x * x
        J[:, 2, 1] = -2 * y * (1 + self.q * z)
        J[:, 2, 2] = self.a - z * z - self.q * (x * x + y * y) + self.r * x ** 3
        return J


def twin_lambda1(sys, y0, n_steps, delta=1e-8, rng=None):
    """Largest Lyapunov exponent by two nearby trajectories of the exact flow map (renormalised every
    sample); used for discontinuous right-hand sides, where the tangent model needs saltation matrices."""
    rng = np.random.default_rng(0) if rng is None else rng
    a = np.array(y0, float)[None]
    w = rng.standard_normal(a.shape)
    b = a + delta * w / np.linalg.norm(w)
    s = 0.0
    for _ in range(n_steps):
        a, b = sys.flow(a), sys.flow(b)
        d = np.linalg.norm(b - a)
        s += np.log(d / delta)
        b = a + (b - a) * (delta / d)
    return s / (n_steps * sys.dt)


def benettin_lambda1(sys, y0, n_steps, renorm=1, rng=None):
    """Largest Lyapunov exponent of the true system with the tangent-linear model."""
    rng = np.random.default_rng(0) if rng is None else rng
    if isinstance(sys, KuramotoSivashinsky):
        # finite-difference tangent propagation through the ETDRK4 map
        eps = 1e-7
        u = np.array(y0, float)
        w = rng.standard_normal(sys.d)
        w /= np.linalg.norm(w)
        s = 0.0
        v = np.fft.rfft(u)
        for i in range(n_steps):
            vp = np.fft.rfft(u + eps * w)
            for _ in range(sys.sub):
                v = sys.step_spec(v)
                vp = sys.step_spec(vp)
            u = np.fft.irfft(v, sys.d)
            dw = (np.fft.irfft(vp, sys.d) - u) / eps
            nrm = np.linalg.norm(dw)
            s += np.log(nrm)
            w = dw / nrm
        return s / (n_steps * sys.dt)
    h = sys.dt / sys.sub
    y = np.array(y0, float)
    w = rng.standard_normal(sys.d)
    w /= np.linalg.norm(w)
    s = 0.0

    def g(z):
        yy, ww = z[: sys.d], z[sys.d:]
        return np.concatenate([sys.f(yy[None])[0], sys.jac(yy) @ ww])

    for i in range(n_steps):
        z = np.concatenate([y, w])
        for _ in range(sys.sub):
            z = rk4_step(g, z, h)
        y, w = z[: sys.d], z[sys.d:]
        nrm = np.linalg.norm(w)
        s += np.log(nrm)
        w /= nrm
    return s / (n_steps * sys.dt)


class HyperRossler(ODESystem):
    """Hyperchaotic Rossler system (Rossler 1979)."""
    name, d, dt, sub = "Hyperchaotic Rossler", 4, 0.1, 10

    def __init__(self, a=0.25, b=3.0, c=0.5, e=0.05):
        self.a, self.b, self.c, self.e = a, b, c, e

    def f(self, Y):
        x, y, z, w = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]
        return np.stack([-y - z, x + self.a * y + w, self.b + x * z, -self.c * z + self.e * w], 1)

    def vjp(self, Y, R):
        x, y, z, w = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]
        r1, r2, r3, r4 = R[:, 0], R[:, 1], R[:, 2], R[:, 3]
        return np.stack([r2 + z * r3, -r1 + self.a * r2, -r1 + x * r3 - self.c * r4, r2 + self.e * r4], 1)

    def jac(self, v):
        x, y, z, w = v
        return np.array([[0, -1, -1, 0], [1, self.a, 0, 1], [z, 0, x, 0], [0, 0, -self.c, self.e]], float)

    def default_ic(self, rng):
        return np.array([-10.0, -6.0, 0.0, 10.0]) + 0.1 * rng.standard_normal(4)


def make_system(name):
    return {"L63": Lorenz63, "ROS": Rossler, "L96": lambda: Lorenz96(d=10), "L96-40": Lorenz96,
            "KS": KuramotoSivashinsky, "HR": HyperRossler, "MSC": Multiscroll, "RUC": Rucklidge,
            "AA": AnishchenkoAstakhov, "AC": AlvarezCuriel, "CHUA": Chua, 
            "AIZ": Aizawa, "LSJ": LinzSprottJerk}[name]()
