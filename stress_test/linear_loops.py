"""Exact worst-case responses of linear stale-state roll-forward (SRF) loops.

Plant      x+ = A x + B (u + v)
Simulator  x~+ = Ah x~ + Bh K x~ = F x~,  F := Ah + Bh K
Policy     u_{t_j+k} = K F^(h-1+k) x_{t_j-h+1}   (exact reconstruction)

For a linear loop the response to an impulse v_i = e is delta x_t = Phi(t, i) B e, so
sup_{|e|=1} |delta x_t| = ||Phi(t, i) B||_2 is computed exactly.  The theorem's bound must
hold for every phase i mod l, every direction e and every initial window.  Previous
experiments only pulsed one coordinate at a chunk start.
"""
import numpy as np


def plans(K, F, h, ell):
    P, M = [], np.linalg.matrix_power(F, h - 1)
    for _ in range(ell):
        P.append(K @ M)
        M = F @ M
    return P


def _propagate(A, B, P, h, ell, window, start_phase, steps, inject=None):
    """Propagate a window (list of n x c arrays, oldest first, length h+l-1).

    inject: matrix added to the first step's input channel (impulse response).
    Returns list of delta x_{t} for t = 1..steps relative to the start.
    """
    win = list(window)
    out = []
    for s in range(steps):
        k = (start_phase + s) % ell
        u = P[k] @ win[ell - 1 - k]
        if s == 0 and inject is not None:
            u = u + inject
        x = A @ win[-1] + B @ u
        win = win[1:] + [x]
        out.append(x)
    return out


def impulse_norms(A, B, K, F, h, ell, steps=400):
    """norms[phase][t-1] = sup_|e|=1 |delta x_{i+t}| for an impulse at i with i mod l = phase."""
    n, m = B.shape
    W = h + ell - 1
    P = plans(K, F, h, ell)
    result = []
    for phase in range(ell):
        zero = [np.zeros((n, m)) for _ in range(W)]
        xs = _propagate(A, B, P, h, ell, zero, phase, steps, inject=np.eye(m))
        result.append(np.linalg.norm(np.array(xs), 2, axis=(-2, -1)))
    return result


def window_blocks(A, B, K, F, h, ell, steps=400):
    """M[t-1][s] maps the window state x_{-h+1+s} (s = 0..h-1) to delta x_t, chunk-aligned start."""
    n = len(A)
    W = h + ell - 1
    P = plans(K, F, h, ell)
    # Window entries older than x_{-h+1} are never read by a chunk-aligned SRF loop.
    eye = np.eye(n * h)
    window = [np.zeros((n, n * h)) for _ in range(W - h)] + [eye[i * n:(i + 1) * n] for i in range(h)]
    xs = _propagate(A, B, P, h, ell, window, 0, steps)
    return [[x[:, s * n:(s + 1) * n] for s in range(h)] for x in xs]


def window_worst(blocks, restarts=4, iters=60, rng=None):
    """Upper (sum of block norms) and lower (alternating ascent) bounds on
    sup { |sum_s M_s d_s| : |d_s| <= 1 }."""
    rng = rng or np.random.default_rng(0)
    upper = sum(np.linalg.norm(M, 2) for M in blocks)
    best = 0.
    n = blocks[0].shape[1]
    for _ in range(restarts):
        d = [v / np.linalg.norm(v) for v in rng.normal(size=(len(blocks), n))]
        for _ in range(iters):
            w = sum(M @ x for M, x in zip(blocks, d))
            nw = np.linalg.norm(w)
            if nw == 0:
                break
            d = []
            for M in blocks:
                g = M.T @ w
                ng = np.linalg.norm(g)
                d.append(g / ng if ng > 0 else np.zeros(n))
        best = max(best, np.linalg.norm(sum(M @ x for M, x in zip(blocks, d))))
    return upper, best


def spectral_rate(A, B, K, F, h, ell):
    """Exact per-action spectral radius of the l-periodic loop (lifted over one chunk)."""
    n = len(A)
    W = h + ell - 1
    P = plans(K, F, h, ell)
    eye = np.eye(n * W)
    window = [eye[i * n:(i + 1) * n] for i in range(W)]
    xs = _propagate(A, B, P, h, ell, window, 0, ell)
    full = window[ell:] + xs if ell < W else xs[-W:]
    M = np.concatenate(full)
    return float(max(abs(np.linalg.eigvals(M))) ** (1 / ell))


def window_array(A, B, K, F, h, ell, steps=400):
    """Array (steps, h, n, n): block s maps x_{-h+1+s} to delta x_t (chunk-aligned start)."""
    n = len(A)
    W = h + ell - 1
    P = plans(K, F, h, ell)
    eye = np.eye(n * h)
    window = [np.zeros((n, n * h)) for _ in range(W - h)] + [eye[i * n:(i + 1) * n] for i in range(h)]
    xs = np.array(_propagate(A, B, P, h, ell, window, 0, steps))       # (steps, n, n*h)
    return xs.reshape(steps, n, h, n).transpose(0, 2, 1, 3)
