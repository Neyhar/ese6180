"""Certificates from theory-notes/stale-state-roll-forward.tex, written as plain functions.

Every function is named after the quantity in the note so the report can cite it.
Nothing here depends on a particular plant.
"""
import math

import numpy as np


def count(h, ell, j):
    """N_{h,l}(j): actions of chunk m-j already played before the stale state x_{tau_m}."""
    return min(ell, max(0, j * ell - h + 1))


def gamma(h, ell, q):
    """Closed form of Gamma_alpha(h, l) = sum_j N_{h,l}(j) q^{j l}."""
    p, r = divmod(h - 1, ell)
    return (ell - r) * q ** ((p + 1) * ell) + ell * q ** ((p + 2) * ell) / (1 - q ** ell)


def gamma_brute(h, ell, q, terms=None):
    terms = terms or (h // ell + 4000 // ell + 50)
    return math.fsum(count(h, ell, j) * q ** (j * ell) for j in range(1, terms))


def delay_gain(h, ell, C, L, rho, alpha=.5):
    """Lambda_alpha(h, l) = C^2 L / rho * Gamma_alpha(h, l), with q = rho^alpha."""
    return C * C * L / rho * gamma(h, ell, rho ** alpha)


def sigma_bar(h, ell, q):
    tail = ell * q ** ell / (1 - q ** ell)
    return q ** (h - 1) * max(q ** r * (r + tail) for r in range(ell))


def transient(h, ell, C, L, rho, alpha=.5):
    """Return (Lambda, C_bar, lambda). C_bar is None when Lambda >= 1."""
    q = rho ** alpha
    lam = delay_gain(h, ell, C, L, rho, alpha)
    if lam >= 1:
        return lam, None, rho ** (1 - alpha)
    return lam, C * (1 + C * C * L * sigma_bar(h, ell, q) / (rho * (1 - lam))), rho ** (1 - alpha)


def best_alpha(h, ell, C, L, rho):
    """Largest alpha with Lambda_alpha < 1 (root of Lambda_alpha = 1); None if Lambda_1 >= 1."""
    if delay_gain(h, ell, C, L, rho, 1.) >= 1:
        return None
    lo, hi = 1e-12, 1.
    if delay_gain(h, ell, C, L, rho, lo) < 1:
        return lo
    for _ in range(200):
        mid = (lo + hi) / 2
        if delay_gain(h, ell, C, L, rho, mid) < 1:
            hi = mid
        else:
            lo = mid
    return hi


def best_rate(h, ell, C, L, rho):
    """lambda*(h, l) = rho^(1-alpha*) from Remark 'best certified rate'."""
    a = best_alpha(h, ell, C, L, rho)
    return None if a is None else rho ** (1 - a)


def h_one(C, L, rho, alpha=.5):
    """Corollary 'no chunking needed': certified for l=1 iff h > h_1."""
    q = rho ** alpha
    return math.log(C * C * L / (rho * (1 - q))) / math.log(1 / q)


def ell_min(h, C, L, rho, alpha=.5, ell_max=400):
    return next((e for e in range(1, ell_max + 1) if delay_gain(h, e, C, L, rho, alpha) < 1), None)


# ---------------------------------------------------------------- model-matched (Section 4)

def transient_constants(M, rho, horizon=2000, B=None):
    """sup_k ||M^k B|| / rho^k (B = I when omitted), the C of a (C, rho) bound."""
    n = len(M)
    P = np.eye(n) if B is None else B.copy()
    best = np.linalg.norm(P, 2)
    for k in range(1, horizon):
        P = M @ P
        best = max(best, np.linalg.norm(P, 2) / rho ** k)
        if rho ** k < 1e-300:
            break
    return best


def model_gain(h, ell, lam, C_A, C_F, rho_A, rho_F, L=0., M_x=0., M_u=0.):
    """Lambda'' of the model-matched theorem."""
    qa, qf = rho_A / lam, rho_F / lam
    matched = C_A * C_F * qf ** (h - 1) * (qa + qf + (qa ** ell + qf ** ell) / (1 - qa ** ell))
    return (matched + C_A * C_F * L * M_u * qf ** (h - 1) / (lam * (1 - qa))
            + C_A * M_x / (lam * (1 - qa)))


def model_transient(h, ell, lam, C_A, C_B, C_F, rho_A, rho_F, L=0., M_x=0., M_u=0.):
    g = model_gain(h, ell, lam, C_A, C_F, rho_A, rho_F, L, M_x, M_u)
    if g >= 1:
        return g, None
    return g, max(C_A, C_B + C_A * M_u) / (1 - g)


def local_gain(h, ell, lam, C_A, C_B, C_F, rho_A, rho_F, L, M_x, M_u, M_F, M_pi):
    """Lambda_loc of the nonlinear model-matched theorem."""
    rho_t = rho_F + C_F * M_F
    qa, qf, qt = rho_A / lam, rho_F / lam, rho_t / lam
    D = np.arange(h - 1, h - 1 + 4000)
    theta = float(np.max(qt ** D - qf ** D))
    matched = C_A * C_F * qf ** (h - 1) * (qa + qf + (qa ** ell + qf ** ell) / (1 - qa ** ell))
    rest = (C_B * C_F * (L * theta + M_pi * qt ** (h - 1))
            + C_A * C_F * M_u * (L + M_pi) * qt ** (h - 1) + C_A * M_x) / (lam * (1 - qa))
    return matched + rest


def local_transient(h, ell, lam, C_A, C_B, C_F, rho_A, rho_F, L, M_x, M_u, M_F, M_pi):
    g = local_gain(h, ell, lam, C_A, C_B, C_F, rho_A, rho_F, L, M_x, M_u, M_F, M_pi)
    if g >= 1:
        return g, None
    return g, max(C_A, C_B + C_A * M_u) / (1 - g)
