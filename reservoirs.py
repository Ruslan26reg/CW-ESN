"""Reservoir models.

All reservoirs share one interface (states are column-batched, X has shape (N, B)):
    step(X, U)      one sampling step, X_{n+1} = step(X_n, U_n)
    rhs(X, U)       continuous-time right-hand side dX/dt (only for continuous-time models)
    features(X)     readout features, shape (P, B)
    dfeatures(X,Xd) time derivative of the features along dX/dt = Xd
    init(B)         zero state for B parallel trajectories

Continuous-time models are integrated with the exponential Euler (ETD1) scheme
    x_{n+1} = e^{-dt/tau} x_n + (1 - e^{-dt/tau}) tanh(a(x_n, u_n)),
which coincides with the classical leaky ESN with leak a = 1 - exp(-dt/tau) (Theorem 3.5).
"""
import numpy as np


def _tau_from_leak(leak, dt):
    leak = np.asarray(leak, float)
    return -dt / np.log(1.0 - leak)


def fourier_basis(n_nodes, R):
    """Real orthonormal Fourier basis on [0,1): psi_0 = 1, psi_{2k-1} = sqrt2 cos, psi_{2k} = sqrt2 sin."""
    s = np.arange(n_nodes) / n_nodes
    Psi = np.empty((n_nodes, R))
    Psi[:, 0] = 1.0
    freqs = np.zeros(R)
    for j in range(1, R):
        k = (j + 1) // 2
        freqs[j] = k
        Psi[:, j] = np.sqrt(2) * (np.cos(2 * np.pi * k * s) if j % 2 == 1 else np.sin(2 * np.pi * k * s))
    return Psi, freqs


# ============================================================ classical ESN
class LeakyESN:
    kind = "ESN"
    continuous = True          # interpretable as ETD1 of a CT reservoir (Theorem 3.5)

    def __init__(self, d, N=500, rho=0.9, sigma_in=0.5, sigma_b=0.2, leak=0.5, degree=6,
                 dt=0.02, seed=0):
        rng = np.random.default_rng(seed)
        self.d, self.N, self.dt = d, N, dt
        mask = rng.random((N, N)) < degree / N
        W = rng.standard_normal((N, N)) * mask
        ev = np.max(np.abs(np.linalg.eigvals(W)))
        self.W = W * (rho / ev)
        Win = np.zeros((N, d))
        idx = rng.integers(0, d, N)
        Win[np.arange(N), idx] = rng.uniform(-1, 1, N)
        self.Win = sigma_in * Win
        self.b = sigma_b * rng.uniform(-1, 1, N)
        self.leak = leak
        self.tau = _tau_from_leak(leak, dt) if leak < 1 else None
        self.P = 2 * N + 1
        self.m = 1


    def set_substeps(self, m):
        """Integrate the continuous-time model with m ETD1 substeps per sampling interval."""
        self.m = int(m)
        self.leak = 1 - np.exp(-(self.dt / self.m) / self.tau)
        return self

    def init(self, B):
        return np.zeros((self.N, B))

    def preact(self, X, U):
        return self.W @ X + self.Win @ U + self.b[:, None]

    def step(self, X, U):
        return (1 - self.leak) * X + self.leak * np.tanh(self.preact(X, U))

    def rhs(self, X, U):
        return (-X + np.tanh(self.preact(X, U))) / self.tau

    def features(self, X):
        return np.vstack([np.ones((1, X.shape[1])), X, X * X])

    def dfeatures(self, X, Xd):
        return np.vstack([np.zeros((1, X.shape[1])), Xd, 2 * X * Xd])

    # ---- pieces for the closed-loop velocity residual: a(x,u) = A0(x) + Bin u
    def input_matrix(self):
        return self.Win

    def preact0(self, X):
        return self.W @ X + self.b[:, None]

    def tau_vec(self):
        return np.full(self.N, self.tau)

    def dfeatures_T(self, X, Z):
        """(D phi(x))^T z for columns of Z (P, T)."""
        n = self.N
        return Z[1:1 + n] + 2 * X * Z[1 + n:]

    # tangent map of one step for the closed-loop Lyapunov exponent
    def step_jvp(self, X, U, V, dU):
        A = self.preact(X, U)
        s = 1 - np.tanh(A) ** 2
        return (1 - self.leak) * V + self.leak * s * (self.W @ V + self.Win @ dU)

    def step_vjp(self, X, U, G):
        """Reverse-mode derivative of one step: returns (dL/dX, dL/dU) given G = dL/dX_next."""
        A = self.preact(X, U)
        gA = self.leak * (1 - np.tanh(A) ** 2) * G
        return (1 - self.leak) * G + self.W.T @ gA, self.Win.T @ gA


class DeepESN:
    """Stacked leaky ESN (Gallicchio et al.): input into the first layer, layer l driven by layer l-1."""
    kind = "DeepESN"
    continuous = True

    def __init__(self, d, N=500, L=4, rho=0.9, sigma_in=0.5, sigma_b=0.2, sigma_inter=0.5,
                 leak_first=0.6, leak_last=0.2, degree=6, dt=0.02, seed=0):
        rng = np.random.default_rng(seed)
        self.d, self.L, self.dt = d, L, dt
        n = N // L
        self.n, self.N = n, n * L
        self.W, self.Wi, self.b = [], [], []
        for l in range(L):
            mask = rng.random((n, n)) < degree / n
            W = rng.standard_normal((n, n)) * mask
            W *= rho / np.max(np.abs(np.linalg.eigvals(W)))
            self.W.append(W)
            if l == 0:
                Win = np.zeros((n, d))
                idx = rng.integers(0, d, n)
                Win[np.arange(n), idx] = rng.uniform(-1, 1, n)
                self.Wi.append(sigma_in * Win)
            else:
                Wl = rng.uniform(-1, 1, (n, n)) * (rng.random((n, n)) < degree / n)
                Wl *= sigma_inter / max(np.linalg.norm(Wl, 2), 1e-12)
                self.Wi.append(Wl)
            self.b.append(sigma_b * rng.uniform(-1, 1, n))
        z = np.linspace(0, 1, L)
        tau0, tau1 = _tau_from_leak(leak_first, dt), _tau_from_leak(leak_last, dt)
        self.tau = tau0 * (tau1 / tau0) ** z
        self.leak = 1 - np.exp(-dt / self.tau)
        self.P = 2 * self.N + 1
        self.m = 1


    def set_substeps(self, m):
        """Integrate the continuous-time model with m ETD1 substeps per sampling interval."""
        self.m = int(m)
        self.leak = 1 - np.exp(-(self.dt / self.m) / self.tau)
        return self

    def init(self, B):
        return np.zeros((self.N, B))

    def _topo_input(self, n_nodes):
        d = self.alpha[0].shape[1]
        s = np.arange(n_nodes) / n_nodes
        Psi = fourier_basis(n_nodes, self.R)[0]
        c = (np.arange(d) + 0.5) / d
        dist = (s[:, None] - c[None, :] + 0.5) % 1.0 - 0.5
        g = np.exp(-0.5 * (dist * d / self.topo) ** 2)
        return [self.sigma_in * np.exp(-self.in_decay * self.z[l]) * (Psi @ self.alpha[l]) * g
                for l in range(self.L)]

    def _blocks(self, X):
        return [X[l * self.n:(l + 1) * self.n] for l in range(self.L)]

    def step(self, X, U):
        out, prev = [], U
        for l, x in enumerate(self._blocks(X)):
            a = self.W[l] @ x + self.Wi[l] @ prev + self.b[l][:, None]
            xn = (1 - self.leak[l]) * x + self.leak[l] * np.tanh(a)
            out.append(xn)
            prev = xn
        return np.vstack(out)

    def rhs(self, X, U):
        out, prev = [], U
        for l, x in enumerate(self._blocks(X)):
            a = self.W[l] @ x + self.Wi[l] @ prev + self.b[l][:, None]
            out.append((-x + np.tanh(a)) / self.tau[l])
            prev = x
        return np.vstack(out)

    def features(self, X):
        return np.vstack([np.ones((1, X.shape[1])), X, X * X])

    def dfeatures(self, X, Xd):
        return np.vstack([np.zeros((1, X.shape[1])), Xd, 2 * X * Xd])

    def input_matrix(self):
        Bin = np.zeros((self.N, self.d))
        Bin[:self.n] = self.Wi[0]
        return Bin

    def preact0(self, X):
        out, prev = [], None
        for l, x in enumerate(self._blocks(X)):
            a = self.W[l] @ x + self.b[l][:, None]
            if l > 0:
                a = a + self.Wi[l] @ prev
            out.append(a)
            prev = x
        return np.vstack(out)

    def tau_vec(self):
        return np.repeat(self.tau, self.n)

    def dfeatures_T(self, X, Z):
        n = self.N
        return Z[1:1 + n] + 2 * X * Z[1 + n:]

    def step_jvp(self, X, U, V, dU):
        out, prev, dprev = [], U, dU
        Vb = self._blocks(V)
        for l, x in enumerate(self._blocks(X)):
            a = self.W[l] @ x + self.Wi[l] @ prev + self.b[l][:, None]
            s = 1 - np.tanh(a) ** 2
            xn = (1 - self.leak[l]) * x + self.leak[l] * np.tanh(a)
            vn = (1 - self.leak[l]) * Vb[l] + self.leak[l] * s * (self.W[l] @ Vb[l] + self.Wi[l] @ dprev)
            out.append(vn)
            prev, dprev = xn, vn
        return np.vstack(out)


def _deep_step_vjp(self, X, U, G):
    xs = self._blocks(X)
    Gs = [g.copy() for g in self._blocks(G)]
    # forward pass storing pre-activations
    A, prev = [], U
    news = []
    for l, x in enumerate(xs):
        a = self.W[l] @ x + self.Wi[l] @ prev + self.b[l][:, None]
        xn = (1 - self.leak[l]) * x + self.leak[l] * np.tanh(a)
        A.append(a)
        news.append(xn)
        prev = xn
    gx = [None] * self.L
    gU = None
    for l in range(self.L - 1, -1, -1):
        gA = self.leak[l] * (1 - np.tanh(A[l]) ** 2) * Gs[l]
        gx[l] = (1 - self.leak[l]) * Gs[l] + self.W[l].T @ gA
        gprev = self.Wi[l].T @ gA
        if l > 0:
            Gs[l - 1] = Gs[l - 1] + gprev
        else:
            gU = gprev
    return np.vstack(gx), gU


DeepESN.step_vjp = _deep_step_vjp


# ============================================================ continuous-width ESN
class CWESN:
    """Continuous-width ESN on the circle Omega = [0,1).

    tau dx/dt = -x + tanh( int K(s,s') x(s') ds' + sum_i B_i(s) u_i + b(s) ),
    K(s,s') = sum_{k,l<R} C_kl psi_k(s) psi_l(s'),  B_i, b in span{psi_k},  R = 2M+1,
    with Gaussian coefficients C_kl ~ w_k w_l N(0,1),  w_k = (1+freq_k)^(-gamma).
    The operator is fixed at the continuum level; n_nodes is only the Nystrom resolution.
    Readout: y = int W_out(s) phi(x(s)) ds with W_out band-limited to R_out modes, i.e. the
    features are quadrature projections of phi(x) = (x, x^2) on psi_0..psi_{R_out-1}.
    """
    kind = "CW-ESN"
    continuous = True

    def __init__(self, d, n_nodes=512, M=100, M_out=None, gamma=0.0, rho=0.9, sigma_in=0.5,
                 sigma_b=0.2, leak=0.5, dt=0.02, seed=0, op_norm=None, topo=0.0, basis="fourier"):
        rng = np.random.default_rng(seed)
        self.d, self.dt = d, dt
        R = 2 * M + 1
        self.R = R
        assert n_nodes >= R, "Nystrom resolution must resolve the kernel band"
        self.N = n_nodes
        self.Psi, self.freqs = fourier_basis(n_nodes, R)
        w = (1.0 + self.freqs) ** (-gamma)
        self.w = w
        C = rng.standard_normal((R, R)) * np.outer(w, w)
        ev = np.max(np.abs(np.linalg.eigvals(C)))
        C *= rho / ev
        if op_norm is not None:
            C *= op_norm / np.linalg.norm(C, 2)
        self.C = C
        wn = w / np.sqrt(np.sum(w ** 2))
        self.Bm = sigma_in * rng.standard_normal((R, d)) * wn[:, None]   # per-node input std ~ sigma_in*|u|
        self.bm = sigma_b * rng.standard_normal(R) * wn
        # topographic input (topo > 0): input i enters a window of width topo/d around s_i = (i+1/2)/d,
        # b_i(s) = sigma_in a_i(s) g_i(s) with a band-limited random amplitude a_i (continuum analogue
        # of the one-input-per-neuron input matrix of the ESN); topo = 0: dense band-limited input.
        self.topo, self.sigma_in = topo, sigma_in
        if topo > 0:
            self.alpha = rng.standard_normal((R, d)) * wn[:, None]
            self.Bn = self._topo_input(n_nodes)
        self.leak = leak
        self.tau = _tau_from_leak(leak, dt) if leak < 1 else None
        M_out = M if M_out is None else M_out
        self.R_out = 2 * M_out + 1
        assert n_nodes >= self.R_out
        self.Psi_out = fourier_basis(n_nodes, self.R_out)[0]
        self.P = 2 * self.R_out + 1
        self.seed, self.M, self.M_out, self.gamma = seed, M, M_out, gamma
        self.rho, self.sigma_in, self.sigma_b = rho, sigma_in, sigma_b
        self.m = 1
        self.basis = basis
        if basis == "random":
            # ablation: the same coefficient matrices (C, input and bias amplitudes) in a random orthonormal
            # basis of R^N instead of the Fourier basis; W_h = Q C Q^T / N keeps rank, spectrum and norm, the
            # readout keeps its dimension, but the node index has no geometric meaning
            rq = np.random.default_rng(seed + 7919)
            Qf, _ = np.linalg.qr(rq.standard_normal((n_nodes, max(self.R_out, R))))
            Qf *= np.sqrt(n_nodes)
            self.Psi = Qf[:, :R]
            self.Psi_out = Qf[:, :self.R_out]
            if topo > 0:
                self.Bn = self._topo_input(n_nodes)

    # spectral data of the continuum operator (independent of the resolution)
    def kappa(self):
        return np.linalg.norm(self.C, 2)

    def spectral_radius(self):
        return np.max(np.abs(np.linalg.eigvals(self.C)))

    def resample(self, n_nodes):
        """Same continuum model, different Nystrom resolution (Theorem 3.4)."""
        new = object.__new__(CWESN)
        new.__dict__.update(self.__dict__)
        new.N = n_nodes
        new.Psi = fourier_basis(n_nodes, self.R)[0]
        new.Psi_out = fourier_basis(n_nodes, self.R_out)[0]
        if getattr(self, "topo", 0) > 0:
            new.Bn = new._topo_input(n_nodes)
        return new


    def set_substeps(self, m):
        """Integrate the continuous-time model with m ETD1 substeps per sampling interval."""
        self.m = int(m)
        self.leak = 1 - np.exp(-(self.dt / self.m) / self.tau)
        return self

    def init(self, B):
        return np.zeros((self.N, B))

    def _topo_input(self, n_nodes):
        d = self.alpha.shape[1]
        s = np.arange(n_nodes) / n_nodes
        Psi = self.Psi if getattr(self, "basis", "fourier") == "random" else fourier_basis(n_nodes, self.R)[0]
        A = Psi @ self.alpha                                     # band-limited random amplitudes
        c = (np.arange(d) + 0.5) / d
        dist = (s[:, None] - c[None, :] + 0.5) % 1.0 - 0.5
        g = np.exp(-0.5 * (dist * d / self.topo) ** 2)
        return self.sigma_in * A * g

    def modal(self, X):
        return self.Psi.T @ X / self.N

    def inputs(self, U):
        return self.Bn @ U if self.topo > 0 else self.Psi @ (self.Bm @ U)

    def preact(self, X, U):
        if self.topo > 0:
            return self.Psi @ (self.C @ self.modal(X) + self.bm[:, None]) + self.Bn @ U
        return self.Psi @ (self.C @ self.modal(X) + self.Bm @ U + self.bm[:, None])

    def step(self, X, U):
        return (1 - self.leak) * X + self.leak * np.tanh(self.preact(X, U))

    def rhs(self, X, U):
        return (-X + np.tanh(self.preact(X, U))) / self.tau

    def features(self, X):
        Po = self.Psi_out.T / self.N
        return np.vstack([np.ones((1, X.shape[1])), Po @ X, Po @ (X * X)])

    def dfeatures(self, X, Xd):
        Po = self.Psi_out.T / self.N
        return np.vstack([np.zeros((1, X.shape[1])), Po @ Xd, Po @ (2 * X * Xd)])

    def input_matrix(self):
        return self.Bn if self.topo > 0 else self.Psi @ self.Bm

    def preact0(self, X):
        return self.Psi @ (self.C @ self.modal(X) + self.bm[:, None])

    def tau_vec(self):
        return np.full(self.N, self.tau)

    def dfeatures_T(self, X, Z):
        R = self.R_out
        Pz = self.Psi_out / self.N
        return Pz @ Z[1:1 + R] + 2 * X * (Pz @ Z[1 + R:])

    def step_jvp(self, X, U, V, dU):
        A = self.preact(X, U)
        s = 1 - np.tanh(A) ** 2
        dA = self.Psi @ (self.C @ self.modal(V)) + self.inputs(dU)
        return (1 - self.leak) * V + self.leak * s * dA

    def step_vjp(self, X, U, G):
        A = self.preact(X, U)
        gA = self.leak * (1 - np.tanh(A) ** 2) * G
        gm = self.Psi.T @ gA
        gU = self.Bn.T @ gA if self.topo > 0 else self.Bm.T @ gm
        return (1 - self.leak) * G + self.Psi @ (self.C.T @ gm) / self.N, gU


class CWDESN:
    """Continuous width-depth ESN, recurrent-depth regime (c = 0) with causal Volterra coupling.

    tau(z) dx/dt = -x + tanh( K_z x + int_0^z V(z,z') x(z') dz' + B_z u + b_z ),
    V(z,z';s,s') = v0 exp(-(z-z')/ell_V) D(s,s'),  tau(z) geometric between tau(0) and tau(1).
    Depth is discretised by L slices z_l = (l-1)/(L-1) (quadrature weight dz = 1/L) and the
    slices are updated sequentially, so slice l sees the new states of slices l' < l.
    """
    kind = "CWD-ESN"
    continuous = True

    def __init__(self, d, n_nodes=256, L=4, M=50, M_out=None, gamma=0.0, rho=0.9, sigma_in=0.5,
                 sigma_b=0.2, v0=1.0, ell_V=0.5, leak_first=0.6, leak_last=0.2, in_decay=0.0,
                 dt=0.02, seed=0, topo=0.0):
        rng = np.random.default_rng(seed)
        self.d, self.L, self.dt, self.n = d, L, dt, n_nodes
        R = 2 * M + 1
        self.R = R
        assert n_nodes >= R
        self.Psi, self.freqs = fourier_basis(n_nodes, R)
        w = (1.0 + self.freqs) ** (-gamma)
        wn = w / np.sqrt(np.sum(w ** 2))
        self.C, self.Bm, self.bm = [], [], []
        z = np.linspace(0, 1, L) if L > 1 else np.zeros(1)
        self.z = z
        for l in range(L):
            C = rng.standard_normal((R, R)) * np.outer(w, w)
            C *= rho / np.max(np.abs(np.linalg.eigvals(C)))
            self.C.append(C)
            self.Bm.append(sigma_in * np.exp(-in_decay * z[l]) * rng.standard_normal((R, d)) * wn[:, None])
            self.bm.append(sigma_b * rng.standard_normal(R) * wn)
        D = rng.standard_normal((R, R)) * np.outer(w, w)
        self.D = D / np.linalg.norm(D, 2)
        # topographic input (see CWESN); slice l is scaled by exp(-in_decay z_l)
        self.topo, self.sigma_in, self.in_decay = topo, sigma_in, in_decay
        if topo > 0:
            self.alpha = [rng.standard_normal((R, d)) * wn[:, None] for _ in range(L)]
            self.Bn = self._topo_input(n_nodes)
        dz = 1.0 / L
        self.G = np.zeros((L, L))
        for l in range(L):
            for m in range(l):
                self.G[l, m] = dz * v0 * np.exp(-(z[l] - z[m]) / ell_V)
        tau0, tau1 = _tau_from_leak(leak_first, dt), _tau_from_leak(leak_last, dt)
        self.tau = tau0 * (tau1 / tau0) ** z
        self.leak = 1 - np.exp(-dt / self.tau)
        M_out = M if M_out is None else M_out
        self.R_out = 2 * M_out + 1
        self.Psi_out = fourier_basis(n_nodes, self.R_out)[0]
        self.N = n_nodes * L
        self.P = 2 * self.R_out * L + 1
        self.vbar = v0
        self.m = 1

    def resample(self, n_nodes):
        new = object.__new__(CWDESN)
        new.__dict__.update(self.__dict__)
        new.n = n_nodes
        new.Psi = fourier_basis(n_nodes, self.R)[0]
        new.Psi_out = fourier_basis(n_nodes, self.R_out)[0]
        new.N = n_nodes * self.L
        if getattr(self, "topo", 0) > 0:
            new.Bn = new._topo_input(n_nodes)
        return new


    def set_substeps(self, m):
        """Integrate the continuous-time model with m ETD1 substeps per sampling interval."""
        self.m = int(m)
        self.leak = 1 - np.exp(-(self.dt / self.m) / self.tau)
        return self

    def init(self, B):
        return np.zeros((self.N, B))

    def _topo_input(self, n_nodes):
        d = self.alpha[0].shape[1]
        s = np.arange(n_nodes) / n_nodes
        Psi = fourier_basis(n_nodes, self.R)[0]
        c = (np.arange(d) + 0.5) / d
        dist = (s[:, None] - c[None, :] + 0.5) % 1.0 - 0.5
        g = np.exp(-0.5 * (dist * d / self.topo) ** 2)
        return [self.sigma_in * np.exp(-self.in_decay * self.z[l]) * (Psi @ self.alpha[l]) * g
                for l in range(self.L)]

    def _blocks(self, X):
        return [X[l * self.n:(l + 1) * self.n] for l in range(self.L)]

    def _a(self, l, c_list, U):
        topo = getattr(self, "topo", 0) > 0
        m = self.C[l] @ c_list[l] + self.bm[l][:, None]
        if not topo:
            m = m + self.Bm[l] @ U
        for k in range(l):
            if self.G[l, k] != 0:
                m = m + self.G[l, k] * (self.D @ c_list[k])
        return self.Psi @ m + (self.Bn[l] @ U if topo else 0.0)

    def step(self, X, U):
        xs = self._blocks(X)
        cs = [self.Psi.T @ x / self.n for x in xs]
        out = []
        for l in range(self.L):
            a = self._a(l, cs, U)
            xn = (1 - self.leak[l]) * xs[l] + self.leak[l] * np.tanh(a)
            cs[l] = self.Psi.T @ xn / self.n       # sequential (implicit-in-depth) update
            out.append(xn)
        return np.vstack(out)

    def rhs(self, X, U):
        xs = self._blocks(X)
        cs = [self.Psi.T @ x / self.n for x in xs]
        return np.vstack([(-xs[l] + np.tanh(self._a(l, cs, U))) / self.tau[l] for l in range(self.L)])

    def features(self, X):
        Po = self.Psi_out.T / self.n
        feats = [np.ones((1, X.shape[1]))]
        for x in self._blocks(X):
            feats += [Po @ x, Po @ (x * x)]
        return np.vstack(feats)

    def dfeatures(self, X, Xd):
        Po = self.Psi_out.T / self.n
        feats = [np.zeros((1, X.shape[1]))]
        for x, xd in zip(self._blocks(X), self._blocks(Xd)):
            feats += [Po @ xd, Po @ (2 * x * xd)]
        return np.vstack(feats)

    def input_matrix(self):
        if getattr(self, "topo", 0) > 0:
            return np.vstack(self.Bn)
        return np.vstack([self.Psi @ B for B in self.Bm])

    def preact0(self, X):
        xs = self._blocks(X)
        cs = [self.Psi.T @ x / self.n for x in xs]
        Z = np.zeros((self.d, X.shape[1]))
        return np.vstack([self._a(l, cs, Z) for l in range(self.L)])

    def tau_vec(self):
        return np.repeat(self.tau, self.n)

    def dfeatures_T(self, X, Z):
        R = self.R_out
        Pz = self.Psi_out / self.n
        out = []
        for l, x in enumerate(self._blocks(X)):
            zx = Z[1 + 2 * R * l: 1 + 2 * R * l + R]
            zq = Z[1 + 2 * R * l + R: 1 + 2 * R * (l + 1)]
            out.append(Pz @ zx + 2 * x * (Pz @ zq))
        return np.vstack(out)

    def step_jvp(self, X, U, V, dU):
        xs, vs = self._blocks(X), self._blocks(V)
        cs = [self.Psi.T @ x / self.n for x in xs]
        dcs = [self.Psi.T @ v / self.n for v in vs]
        out = []
        for l in range(self.L):
            a = self._a(l, cs, U)
            topo = getattr(self, "topo", 0) > 0
            m = self.C[l] @ dcs[l] + (0.0 if topo else self.Bm[l] @ dU)
            for k in range(l):
                if self.G[l, k] != 0:
                    m = m + self.G[l, k] * (self.D @ dcs[k])
            s = 1 - np.tanh(a) ** 2
            xn = (1 - self.leak[l]) * xs[l] + self.leak[l] * np.tanh(a)
            vn = (1 - self.leak[l]) * vs[l] + self.leak[l] * s * (self.Psi @ m + (self.Bn[l] @ dU if topo else 0.0))
            cs[l] = self.Psi.T @ xn / self.n
            dcs[l] = self.Psi.T @ vn / self.n
            out.append(vn)
        return np.vstack(out)


def _cwd_step_vjp(self, X, U, G):
    xs = self._blocks(X)
    Gs = [g.copy() for g in self._blocks(G)]
    cs = [self.Psi.T @ x / self.n for x in xs]
    A = []
    for l in range(self.L):
        a = self._a(l, cs, U)
        xn = (1 - self.leak[l]) * xs[l] + self.leak[l] * np.tanh(a)
        A.append(a)
        cs[l] = self.Psi.T @ xn / self.n
    gc_new = [np.zeros_like(c) for c in cs]
    gx = [None] * self.L
    gU = np.zeros_like(U)
    for l in range(self.L - 1, -1, -1):
        Gl = Gs[l] + self.Psi @ gc_new[l] / self.n
        gA = self.leak[l] * (1 - np.tanh(A[l]) ** 2) * Gl
        gm = self.Psi.T @ gA
        gx[l] = (1 - self.leak[l]) * Gl + self.Psi @ (self.C[l].T @ gm) / self.n
        for k in range(l):
            if self.G[l, k] != 0:
                gc_new[k] = gc_new[k] + self.G[l, k] * (self.D.T @ gm)
        gU = gU + (self.Bn[l].T @ gA if getattr(self, "topo", 0) > 0 else self.Bm[l].T @ gm)
    return np.vstack(gx), gU


CWDESN.step_vjp = _cwd_step_vjp


# ============================================================ NG-RC
class NGRC:
    """Next-generation RC (Gauthier et al. 2021): y_{n+1} = y_n + W [1, lin, quad(lin)]."""
    kind = "NG-RC"
    continuous = False

    def __init__(self, d, k=2, skip=1, dt=0.02, deg=2, **kw):
        self.d, self.k, self.skip, self.dt, self.deg = d, k, skip, dt, deg
        self.lin = d * k
        iu = np.triu_indices(self.lin)
        self.iu = iu
        self.P = 1 + self.lin + len(iu[0])
        if deg >= 3:                         # cubic monomials (i <= j <= l) for non-quadratic fields
            from itertools import combinations_with_replacement
            self.ic = np.array(list(combinations_with_replacement(range(self.lin), 3))).T
            self.P += self.ic.shape[1]

    def feats_from_lin(self, Lin):          # Lin: (lin, B)
        Q = Lin[self.iu[0]] * Lin[self.iu[1]]
        parts = [np.ones((1, Lin.shape[1])), Lin, Q]
        if self.deg >= 3:
            parts.append(Lin[self.ic[0]] * Lin[self.ic[1]] * Lin[self.ic[2]])
        return np.vstack(parts)
