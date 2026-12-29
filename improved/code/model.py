"""The job-success model of Celis, Huang and Vishnoi (ICML 2025), coded from the paper.

Section 2: a job has n skills; skill j has a decision-level difficulty s_j1 and an action-level difficulty s_j2 in [0, 1].
A worker has ability profiles alpha_1, alpha_2. For a difficulty s the performance is X ~ alpha_l(s) and the subskill
error is zeta = 1 - X. The skill error h is the average of the two subskill errors; task and job errors are (weighted)
averages. The job succeeds when Err <= tau; P is the probability of success (equation (1)).
Linear profile (Section 2): E(s) = 1 - (1 - a) s.
"""
import numpy as np
from scipy.special import ndtr, ndtri


def profile_mean(s, a):
    """Average ability at difficulty s for the linear profile with parameter a (c = 1)."""
    return 1.0 - (1.0 - a) * s


def perform(E, U, sigma, noise):
    """Performance X for average ability E and uniform draws U in [0, 1).

    noise = "scaled": X = E + min{E, 1 - E} * Unif[-sigma, sigma]   (Section 2, uniform noise)
    noise = "unscaled": X = clip(E + Unif[-sigma, sigma], 0, 1)      (Section 3.2 text; clipping is our addition)
    noise = "truncnorm": X ~ TrunN(E, sigma^2; 0, 1)                 (Section 2, truncated normal noise)
    X rises with E for a fixed U in every case, so P is found draw by draw.
    """
    if noise == "scaled":
        return E + np.minimum(E, 1.0 - E) * sigma * (2.0 * U - 1.0)
    if noise == "unscaled":
        return np.clip(E + sigma * (2.0 * U - 1.0), 0.0, 1.0)
    if noise == "truncnorm":
        lo = ndtr((0.0 - E) / sigma)
        hi = ndtr((1.0 - E) / sigma)
        p = np.clip(lo + U * (hi - lo), 1e-300, 1 - 1e-16)
        return np.clip(E + sigma * ndtri(p), 0.0, 1.0)
    raise ValueError(noise)


def skill_error(z1, z2):
    """h: the average of the decision-level and action-level errors."""
    return 0.5 * (z1 + z2)


def skill_weights(n, tasks=None):
    """Weight of each skill in Err when g and f are averages. Balanced case: 1/n each.

    tasks: list of lists of skill indices; Err = (1/m) sum_i (1/|T_i|) sum_{j in T_i} h_j.
    """
    if tasks is None:
        return np.full(n, 1.0 / n)
    w = np.zeros(n)
    for T in tasks:
        for j in T:
            w[j] += 1.0 / (len(tasks) * len(T))
    return w


def job_error(a1, a2, s1, s2, U1, U2, sigma1, sigma2, noise, w):
    """Err for each of the N draws (rows of U1, U2)."""
    z1 = 1.0 - perform(profile_mean(s1, a1), U1, sigma1, noise)
    z2 = 1.0 - perform(profile_mean(s2, a2), U2, sigma2, noise)
    return skill_error(z1, z2) @ w


def success(err, tau):
    return err <= tau


def critical_a1(a2, s1, s2, U1, U2, sigma1, sigma2, noise, w, tau, tol=1e-8):
    """For each draw, the smallest a1 in [0, 1] at which the job succeeds (+inf when it fails at a1 = 1)."""
    N = U1.shape[0]
    ok0 = success(job_error(0.0, a2, s1, s2, U1, U2, sigma1, sigma2, noise, w), tau)
    ok1 = success(job_error(1.0, a2, s1, s2, U1, U2, sigma1, sigma2, noise, w), tau)
    lo = np.zeros(N)
    hi = np.ones(N)
    while np.max(hi - lo) > tol:
        mid = 0.5 * (lo + hi)
        ok = success(job_error(mid[:, None], a2, s1, s2, U1, U2, sigma1, sigma2, noise, w), tau)
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    out = hi.copy()
    out[ok0] = 0.0
    out[~ok1] = np.inf
    return out


def success_prob(a1, astar):
    """P(a1) = share of draws whose critical a1 is at most a1."""
    return np.mean(astar[None, :] <= np.atleast_1d(a1)[:, None], axis=1)


def a1_at(q, astar):
    """a1 at which P = q: the q-quantile of the critical values (inf kept as 10, i.e. outside [0, 1])."""
    a = np.where(np.isfinite(astar), astar, 10.0)
    return float(np.quantile(a, q))


# Theorem 3.2, coded from the paper (Section 3.2), for the linear profile with zero-mean noise.
def err_avg(a1, a2, s1, s2, w):
    """Erravg: E[Err] when the noise has mean zero (scaled uniform noise)."""
    return float(w @ (0.5 * ((1.0 - a1) * s1 + (1.0 - a2) * s2)))


def theorem_band(a2, s1, s2, w, sigma1, sigma2, tau, theta):
    """a1c (Erravg(a1c) = tau) and gamma1 = L sqrt(n (sigma1^2 + sigma2^2) ln(1/theta)) / MinDer."""
    n = len(s1)
    L = float(np.max(w)) / 2.0           # Lipschitz constant of Err in the l1 norm; 1/(2n) in the balanced case
    minder = float(w @ (0.5 * s1))       # |d Erravg / d a1|, constant in a1 for the linear profile
    a1c = 1.0 - (tau - float(w @ (0.5 * (1.0 - a2) * s2))) / minder
    gamma1 = L * np.sqrt(n * (sigma1 ** 2 + sigma2 ** 2) * np.log(1.0 / theta)) / minder
    return a1c, gamma1


def err_var_scaled(a1, a2, s1, s2, w, sigma1, sigma2):
    """Variance of Err under scaled uniform noise: sum_j (w_j/2)^2 (c1^2 sigma1^2 + c2^2 sigma2^2) / 3."""
    E1 = profile_mean(s1, a1)
    E2 = profile_mean(s2, a2)
    c1 = np.minimum(E1, 1 - E1)
    c2 = np.minimum(E2, 1 - E2)
    return float(np.sum((w / 2.0) ** 2 * (c1 ** 2 * sigma1 ** 2 + c2 ** 2 * sigma2 ** 2) / 3.0))
