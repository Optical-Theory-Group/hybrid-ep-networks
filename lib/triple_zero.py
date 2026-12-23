"""
Model, root search and extended-precision checks for the third example.

This module contains functions for computing the scattering matrix of the cross
network, searching for an exceptional point whose eigenvalue splitting grows as t^(3/2)
along the thermal direction, and certifying it in extended precision.
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import mpmath as mp
import numpy as np


# ----------------------------------------------------------------------------
# Network Model
# ----------------------------------------------------------------------------

# Physical parameters, entered as exact rationals so that the extended-precision model
# has no rounding in its constants
N_REF = Fraction(3, 2)  # Refractive index of every link and lead
WAVELENGTH_NM = Fraction(600)  # Vacuum wavelength [nm]
RADIUS_UM = Fraction(100)  # Radius of the circle carrying nodes 0-3 [um]
LEAD_UM = Fraction(10)  # Length of each lead [um]

# Optical path n*L/lambda of a spoke (L = radius) and of a lead, in vacuum wavelengths
TURNS_RADIUS = N_REF * RADIUS_UM * 1000 / WAVELENGTH_NM  # = 250
TURNS_LEAD = N_REF * LEAD_UM * 1000 / WAVELENGTH_NM  # = 25
K0 = 2.0 * math.pi / float(WAVELENGTH_NM / 10 ** 9)  # Vacuum wavenumber [1/m]

# End nodes of the eight internal links
LINKS = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 2), (1, 4), (4, 3))
N_LINKS = len(LINKS)
N_NODES = 5
N_PORTS = 4
N_SLOTS = 2 * N_LINKS  # Directed internal channels

# Thermal direction: a uniform index change shifts each phase in proportion to link length
_LENGTH_OVER_R = np.array([math.sqrt(2.0)] * 4 + [1.0] * 4)
V_THERMAL = _LENGTH_OVER_R / np.linalg.norm(_LENGTH_OVER_R)

# Directed channels ("slots"): slot 2l sits at the first end node of link l and slot 2l+1
# at the second. y[slot] is the amplitude arriving at that node along link l.
SLOT_NODE = np.array([node for ends in LINKS for node in ends])
SLOT_LINK = np.repeat(np.arange(N_LINKS), 2)
SLOT_SWAP = np.arange(N_SLOTS) ^ 1  # The other end of the same link

# Vertex scattering coefficients sigma_jk = 1/2 - delta_jk
W_BB = np.where(SLOT_NODE[:, None] == SLOT_NODE[None, :], 0.5, 0.0) - np.eye(N_SLOTS)
W_BE = np.where(SLOT_NODE[:, None] == np.arange(N_PORTS)[None, :], 0.5, 0.0)  # Shape (16, 4)

# The coefficients above assume that every vertex has degree 4 (nodes 0-3 count their lead)
assert np.all(np.bincount(SLOT_NODE, minlength=N_NODES) + np.array([1, 1, 1, 1, 0]) == 4), \
    "sigma = 1/2 - delta assumes every vertex has degree 4"


def wrap(x):
    """
    Wrap angles into the range [-pi, pi).

    Parameters
    ----------
    x : array_like
        Angles in radians

    Returns
    -------
    ndarray
        Wrapped angles
    """
    return (np.asarray(x) + np.pi) % (2.0 * np.pi) - np.pi


def mp_thermal_direction():
    """
    Compute the thermal direction L/|L| at the current mpmath precision.

    Returns
    -------
    list
        The eight components (mpmath numbers)
    """
    root2 = mp.sqrt(2)
    lengths = [root2] * 4 + [mp.mpf(1)] * 4
    norm = mp.sqrt(sum(x * x for x in lengths))

    return [x / norm for x in lengths]


def mp_base_phases():
    """
    Compute the exact base phases n*K0*L of the eight links and of a lead.

    The phases are reduced into [-pi, pi). The optical paths are 250*sqrt(2) wavelengths
    on the ring and exactly 250 and 25 wavelengths on the spokes and leads, so only the
    ring links have a non-zero base phase.

    Returns
    -------
    beta : list
        Base phases of the eight links (mpmath numbers)
    beta_lead : mpf
        Base phase of a lead
    """
    def reduced_phase(turns):
        """Phase 2*pi*turns, reduced into [-pi, pi)."""
        return 2 * mp.pi * (turns - mp.floor(turns + mp.mpf(1) / 2))

    # Work with extra digits, then round to the current precision
    with mp.workdps(mp.mp.dps + 15):
        spoke = mp.mpf(TURNS_RADIUS.numerator) / TURNS_RADIUS.denominator
        lead = mp.mpf(TURNS_LEAD.numerator) / TURNS_LEAD.denominator
        beta = [reduced_phase(spoke * mp.sqrt(2))] * 4 + [reduced_phase(spoke)] * 4
        beta_lead = reduced_phase(lead)

    return [+b for b in beta], +beta_lead


# Base phases in double precision, from a 40-digit evaluation
with mp.workdps(40):
    _beta_mp, _beta_lead_mp = mp_base_phases()

    # Base phases of the internal links modulo 2*pi (correctly rounded)
    BETA = np.array([float(b) for b in _beta_mp])

    # Base phase of a lead modulo 2*pi (exactly zero)
    BETA_LEAD = float(_beta_lead_mp)


def _k_matrix(zinv: np.ndarray) -> np.ndarray:
    """
    Build the matrix K = Pi(1/z) - W_BB.

    Parameters
    ----------
    zinv : ndarray
        Inverse link phase factors 1/z_l, shape (..., 8)

    Returns
    -------
    ndarray
        K, shape (..., 16, 16)
    """
    k = np.empty(zinv.shape[:-1] + (N_SLOTS, N_SLOTS), dtype=complex)
    k[...] = -W_BB
    k[..., np.arange(N_SLOTS), SLOT_SWAP] += zinv[..., SLOT_LINK]

    return k


def _guarded(operation, *arrays):
    """
    Apply a batched inv or solve that survives one exactly singular matrix in the batch.

    If the batched operation fails, the pseudo-inverse is used for the whole batch.

    Parameters
    ----------
    operation : callable
        np.linalg.inv or np.linalg.solve
    *arrays : ndarray
        Arguments of the operation

    Returns
    -------
    ndarray
        Result of the operation
    """
    try:
        return operation(*arrays)
    except np.linalg.LinAlgError:
        if operation is np.linalg.inv:
            return np.linalg.pinv(arrays[0])
        
        return np.linalg.pinv(arrays[0]) @ arrays[1]


def scattering_matrix(theta, beta=None, beta_lead=None) -> np.ndarray:
    """
    Compute the 4x4 scattering matrix for added link phases theta.

    Parameters
    ----------
    theta : array_like
        Added link phases, shape (..., 8); may be complex
    beta : array_like, optional
        Base phases of the links, default BETA. Only used to reproduce the rounding of
        another implementation.
    beta_lead : float, optional
        Base phase of the leads, default BETA_LEAD. Only used to reproduce the rounding
        of another implementation.

    Returns
    -------
    ndarray
        Scattering matrix S, shape (..., 4, 4)
    """
    theta = np.asarray(theta)
    beta = BETA if beta is None else np.asarray(beta)
    beta_lead = BETA_LEAD if beta_lead is None else beta_lead

    # Solve K y = W_BE u for all four inputs at once
    zinv = np.exp(-1j * (beta + theta))
    rhs = np.broadcast_to(W_BE.astype(complex), zinv.shape[:-1] + W_BE.shape)
    y = np.linalg.solve(_k_matrix(zinv), rhs)

    return np.exp(2j * beta_lead) * (W_BE.T @ y - 0.5 * np.eye(N_PORTS))


def port_block(s_matrix: np.ndarray, ports) -> np.ndarray:
    """
    Extract the 2x2 block A of S for the two observed ports.

    Parameters
    ----------
    s_matrix : ndarray
        Scattering matrix, shape (..., 4, 4)
    ports : tuple of int
        Pair of observed ports (p, q)

    Returns
    -------
    ndarray
        2x2 block S[[p, q], [p, q]], shape (..., 2, 2)
    """
    p, q = ports
    
    return s_matrix[..., [p, q], :][..., :, [p, q]]


def block_jets(theta, ports, direction, order: int = 3):
    """
    Compute the Taylor coefficients of the 2x2 block along theta + t * direction.

    Parameters
    ----------
    theta : array_like
        Link phases, shape (..., 8)
    ports : tuple of int
        Pair of observed ports
    direction : array_like
        Direction v, shape (8,)
    order : int, optional
        Highest order of the coefficients, default 3

    Returns
    -------
    a_jet : ndarray
        Taylor coefficients of A, shape (..., order+1, 2, 2), so that
        A(theta + t v) = sum_k a_jet[k] t^k
    y_jet : ndarray
        Internal amplitudes for unit input at each observed port,
        shape (..., order+1, 16, 2)
    zinv : ndarray
        1/z_l at t = 0, shape (..., 8)
    """
    theta = np.asarray(theta, dtype=float)
    v = np.asarray(direction, dtype=float)
    zinv = np.exp(-1j * (BETA + theta))
    kinv = _guarded(np.linalg.inv, _k_matrix(zinv))
    w = W_BE[:, list(ports)].astype(complex)

    # c[m] holds the non-zero entries of K_m: (1/z) (-i v)^m / m!
    c = [zinv * (-1j * v) ** m / math.factorial(m) for m in range(order + 1)]

    # Recursion K_0 y_k = - sum_{m=1..k} K_m y_{k-m}
    y = [kinv @ w]
    for k in range(1, order + 1):
        rhs = sum(c[m][..., SLOT_LINK, None] * y[k - m][..., SLOT_SWAP, :]
                  for m in range(1, k + 1))
        y.append(-(kinv @ rhs))
    y_jet = np.stack(y, axis=-3)

    # A = e^2 (W_BE^T y - 1/2)
    e2 = np.exp(2j * BETA_LEAD)
    a_jet = e2 * (w.T @ y_jet)
    a_jet[..., 0, :, :] -= 0.5 * e2 * np.eye(2)

    return a_jet, y_jet, zinv


# ----------------------------------------------------------------------------
# Discriminant Factors and Their Exact Derivatives
# ----------------------------------------------------------------------------

def g_factors(a_block: np.ndarray):
    """
    Compute the two factors (g_+, g_-) of the discriminant of a symmetric 2x2 block.

    The block may also be a Taylor coefficient of a block, in which case the result is
    the corresponding Taylor coefficient of each factor.

    Parameters
    ----------
    a_block : ndarray
        2x2 block(s), shape (..., 2, 2)

    Returns
    -------
    tuple of ndarray
        (g_+, g_-) = (a + i b, a - i b) with a = (A11 - A22)/2 and b = (A12 + A21)/2
    """
    a = 0.5 * (a_block[..., 0, 0] - a_block[..., 1, 1])
    b = 0.5 * (a_block[..., 0, 1] + a_block[..., 1, 0])
    return a + 1j * b, a - 1j * b


def discriminant(a_block: np.ndarray) -> np.ndarray:
    """
    Compute the discriminant Delta = (tr A)^2 - 4 det A.

    Parameters
    ----------
    a_block : ndarray
        2x2 block(s), shape (..., 2, 2)

    Returns
    -------
    ndarray
        Discriminant Delta
    """
    tr = a_block[..., 0, 0] + a_block[..., 1, 1]
    det = a_block[..., 0, 0] * a_block[..., 1, 1] - a_block[..., 0, 1] * a_block[..., 1, 0]
    return tr * tr - 4.0 * det


def splitting(a_block: np.ndarray) -> np.ndarray:
    """
    Compute the eigenvalue splitting |lambda_+ - lambda_-| = |Delta|^(1/2).

    Parameters
    ----------
    a_block : ndarray
        2x2 block(s), shape (..., 2, 2)

    Returns
    -------
    ndarray
        Eigenvalue splitting
    """
    return np.sqrt(np.abs(discriminant(a_block)))


def phase_rigidity(a_block: np.ndarray) -> np.ndarray:
    """
    Calculate the phase rigidity |<L|R>| / (|L| |R|) of a symmetric 2x2 block.

    The right eigenvectors are u_+ +- rho u_- with rho^2 = g_+/g_-, which gives

        r = 2 sqrt(|g_+ g_-|) / (|g_+| + |g_-|)

    for both. r -> 0 at an EP, and r = 1 when |g_+| = |g_-| (in particular for a normal
    block).

    Parameters
    ----------
    a_block : ndarray
        2x2 block(s), shape (..., 2, 2)

    Returns
    -------
    ndarray
        Phase rigidity r
    """
    gp, gm = (np.abs(g) for g in g_factors(a_block))
    return 2.0 * np.sqrt(gp * gm) / np.maximum(gp + gm, 1e-300)


def g_jet_and_gradient(theta, ports, sign, direction, order: int = 2):
    """
    Compute the Taylor coefficients of g_sign along a direction, and of its gradient.

    Parameters
    ----------
    theta : array_like
        Link phases, shape (..., 8)
    ports : tuple of int
        Pair of observed ports
    sign : int
        +1 for g_+, -1 for g_-
    direction : array_like
        Direction v, shape (8,)
    order : int, optional
        Highest order of the gradient coefficients, default 2

    Returns
    -------
    g : ndarray
        Taylor coefficients of g_sign, shape (..., order+2), so that
        g_sign(theta + t v) = sum_k g[k] t^k and D_v^k g = k! g[k]
    grad : ndarray
        grad[k, j] = d g[k] / d theta_j, shape (..., order+1, 8)
    g_other : ndarray
        Taylor coefficients of the other factor, shape (..., order+1)
    """
    a_jet, y_jet, zinv = block_jets(theta, ports, direction, order)
    v = np.asarray(direction, dtype=float)

    # Taylor coefficients of the two factors
    gp, gm = g_factors(a_jet)
    g_low, g_other = (gp, gm) if sign > 0 else (gm, gp)

    # Amplitudes driven by the isotropic input u_sign = (1, sign*i)/sqrt(2)
    y = (y_jet[..., 0] + 1j * sign * y_jet[..., 1]) / math.sqrt(2.0)
    y_fwd, y_bwd = y[..., 0::2], y[..., 1::2]  # The two directions on each link

    # Gradient: product of the two counter-propagating amplitudes on each link
    grad = np.zeros(y.shape[:-1] + (N_LINKS,), dtype=complex)
    for k in range(order + 1):
        for m in range(k + 1):
            cm = zinv * (-1j * v) ** m / math.factorial(m)
            for n in range(k - m + 1):
                grad[..., k, :] += cm * y_fwd[..., n, :] * y_bwd[..., k - m - n, :]

    grad *= 2j * np.exp(2j * BETA_LEAD)

    # dg/dt = sum_j v_j dg/dtheta_j supplies one further Taylor coefficient
    g_next = (grad[..., order, :] @ v) / (order + 1)

    return np.concatenate([g_low, g_next[..., None]], axis=-1), grad, g_other


def local_exponent(theta, ports, direction, taus):
    """
    Compute the local exponent n(tau) = d ln|lambda_+ - lambda_-| / d ln tau.

    The exponent is evaluated along theta + tau * direction, exactly as
    (tau/2) Re[g_+'/g_+ + g_-'/g_-] rather than by differencing the curve.

    Parameters
    ----------
    theta : array_like
        Link phases, shape (8,)
    ports : tuple of int
        Pair of observed ports
    direction : array_like
        Direction, shape (8,)
    taus : array_like
        Perturbation sizes tau

    Returns
    -------
    ndarray
        Local exponent at each tau
    """
    taus = np.asarray(taus, dtype=float)
    points = (np.asarray(theta, dtype=float)[None, :]
              + taus[:, None] * np.asarray(direction)[None, :])
    
    a_jet, _, _ = block_jets(points, ports, direction, order=1)
    gp, gm = g_factors(a_jet)

    return 0.5 * taus * np.real(gp[:, 1] / gp[:, 0] + gm[:, 1] / gm[:, 0])


# ----------------------------------------------------------------------------
# Root Search: g = D_v g = D_v^2 g = 0
# ----------------------------------------------------------------------------

def triple_zero_system(theta, ports, sign, free, direction):
    """
    Evaluate the residual and Jacobian of the triple-zero conditions.

    The residual is (Re, Im) of the Taylor coefficients g[0], g[1], g[2] along the
    direction.

    Parameters
    ----------
    theta : ndarray
        Link phases, shape (n, 8)
    ports : tuple of int
        Pair of observed ports
    sign : int
        +1 for g_+, -1 for g_-
    free : list of int
        Programmable links
    direction : array_like
        Direction v, shape (8,)

    Returns
    -------
    resid : ndarray
        Residual, shape (n, 6)
    jac : ndarray
        Jacobian with respect to the free phases, shape (n, 6, len(free))
    """
    g, grad, _ = g_jet_and_gradient(theta, ports, sign, direction, order=2)
    n = g.shape[0]

    resid = np.empty((n, 6))
    resid[:, 0::2] = g[:, :3].real
    resid[:, 1::2] = g[:, :3].imag

    jac = np.empty((n, 6, len(free)))
    jac[:, 0::2, :] = grad[:, :, free].real
    jac[:, 1::2, :] = grad[:, :, free].imag

    return resid, jac


def levenberg_marquardt(theta, ports, sign, free, direction, max_iter: int = 80):
    """
    Run a batched Levenberg-Marquardt iteration on the triple-zero system.

    Parameters
    ----------
    theta : ndarray
        Starting phases, shape (n, 8)
    ports : tuple of int
        Pair of observed ports
    sign : int
        +1 for g_+, -1 for g_-
    free : list of int
        Programmable links
    direction : array_like
        Direction v, shape (8,)
    max_iter : int, optional
        Number of iterations, default 80

    Returns
    -------
    theta : ndarray
        Final phases, shape (n, 8)
    residual : ndarray
        Norm of the residual at each final point, shape (n,)
    """
    theta = theta.copy()
    eye = np.eye(len(free))
    damping = np.full(theta.shape[0], 1e-2)
    resid, jac = triple_zero_system(theta, ports, sign, free, direction)
    cost = np.einsum("ij,ij->i", resid, resid)

    for _ in range(max_iter):
        # Damped Gauss-Newton step
        jt = jac.transpose(0, 2, 1)
        step = -_guarded(np.linalg.solve,
                         jt @ jac + damping[:, None, None] * eye,
                         jt @ resid[..., None])[..., 0]
        trial = theta.copy()
        trial[:, free] += step

        # Accept the step where it lowers the cost (the comparison is False for NaN)
        resid_t, jac_t = triple_zero_system(trial, ports, sign, free, direction)
        cost_t = np.einsum("ij,ij->i", resid_t, resid_t)
        better = cost_t < cost
        theta[better] = trial[better]
        resid[better] = resid_t[better]
        jac[better] = jac_t[better]
        cost[better] = cost_t[better]

        # Decrease the damping after a successful step, increase it otherwise
        damping = np.clip(np.where(better, damping / 4.0, damping * 6.0), 1e-14, 1e8)

    return theta, np.sqrt(cost)


def newton_polish(theta, ports, sign, free, direction, iterations: int = 8):
    """
    Polish roots of the triple-zero system with plain Newton iterations.

    The minimum-norm step is used if there are more than six free links.

    Parameters
    ----------
    theta : ndarray
        Starting phases, shape (n, 8)
    ports : tuple of int
        Pair of observed ports
    sign : int
        +1 for g_+, -1 for g_-
    free : list of int
        Programmable links
    direction : array_like
        Direction v, shape (8,)
    iterations : int, optional
        Number of Newton steps, default 8

    Returns
    -------
    theta : ndarray
        Polished phases, shape (n, 8)
    residual : ndarray
        Norm of the residual at each point, shape (n,)
    """
    theta = theta.copy()
    if not len(theta):
        return theta, np.zeros(0)

    for _ in range(iterations):
        resid, jac = triple_zero_system(theta, ports, sign, free, direction)

        # A diverged point stays where it is
        lost = ~(np.isfinite(resid).all(axis=1) & np.isfinite(jac).all(axis=(1, 2)))
        resid[lost] = 0.0
        jac[lost] = 0.0

        theta[:, free] -= (np.linalg.pinv(jac) @ resid[..., None])[..., 0]

    resid, _ = triple_zero_system(theta, ports, sign, free, direction)

    return theta, np.linalg.norm(resid, axis=1)


def merge_modulo_2pi(theta, free, tol: float = 1e-6):
    """
    Merge phase settings that coincide modulo 2*pi.

    Parameters
    ----------
    theta : ndarray
        Phase settings, shape (n, 8)
    free : list of int
        Programmable links (only these are compared)
    tol : float, optional
        Largest difference of exp(i theta) counted as coincident, default 1e-6

    Returns
    -------
    representatives : ndarray
        One setting per group, with the free phases wrapped into [-pi, pi)
    counts : ndarray
        Number of settings in each group
    """
    theta = np.atleast_2d(theta)
    z = np.exp(1j * theta[:, free])
    remaining = np.arange(theta.shape[0])

    reps, counts = [], []
    while remaining.size:
        # Group everything that coincides with the first remaining setting
        same = np.abs(z[remaining] - z[remaining[0]]).max(axis=1) < tol
        reps.append(remaining[0])
        counts.append(int(same.sum()))
        remaining = remaining[~same]

    out = theta[reps].copy()
    out[:, free] = wrap(out[:, free])

    return out, np.array(counts, dtype=int)


def _search_batch(task):
    """
    Run one batch of random starts and return the polished points that converged.

    Parameters
    ----------
    task : tuple
        (ports, sign, free, direction, fixed, n, seed)

    Returns
    -------
    ndarray
        Converged phase settings, shape (m, 8)
    """
    ports, sign, free, direction, fixed, n, seed = task

    # Random starts for the free links; the other links keep their fixed phases
    rng = np.random.default_rng(seed)
    theta = np.tile(fixed, (n, 1))
    theta[:, free] = rng.uniform(-np.pi, np.pi, (n, len(free)))

    # Levenberg-Marquardt, then Newton on the points that came close
    theta, resid = levenberg_marquardt(theta, ports, sign, free, direction)
    theta, resid = newton_polish(theta[resid < 1e-8], ports, sign, free, direction)

    return theta[resid < 1e-12]


def find_roots(ports, sign, free, direction, n_starts, seed, workers: int = 1, fixed=None,
               batch: int = 20000, log=print):
    """
    Find the roots of the triple-zero system reached from random phase settings.

    Each batch has its own random stream derived from seed, so the outcome does not
    depend on the number of worker processes.

    Parameters
    ----------
    ports : tuple of int
        Pair of observed ports
    sign : int
        +1 for g_+, -1 for g_-
    free : list of int
        Programmable links
    direction : array_like
        Direction v, shape (8,)
    n_starts : int
        Number of random starts
    seed : int
        Seed of the random starts
    workers : int, optional
        Number of worker processes, default 1
    fixed : array_like, optional
        Phases of the links that are not free, default all zero
    batch : int, optional
        Number of starts per batch, default 20000
    log : callable, optional
        Function used for progress output, default print

    Returns
    -------
    roots : ndarray
        Distinct roots, shape (m, 8)
    hits : ndarray
        Number of converged starts that reached each root, shape (m,)
    n_converged : int
        Total number of converged starts
    """
    fixed = np.zeros(N_LINKS) if fixed is None else np.asarray(fixed, dtype=float)

    # Split the starts into batches, each with its own random stream
    sizes = [batch] * (n_starts // batch) + ([n_starts % batch] if n_starts % batch else [])
    seeds = np.random.SeedSequence([seed, 0 if sign > 0 else 1]).spawn(len(sizes))
    tasks = [(ports, sign, list(free), np.asarray(direction), fixed, n, sd)
             for n, sd in zip(sizes, seeds)]

    # Run the batches, in parallel if requested
    converged, done = [], 0
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        results = pool.map(_search_batch, tasks) if pool else map(_search_batch, tasks)
        for n, points in zip(sizes, results):
            converged.append(points)
            done += n
            if log and (done % (10 * batch) == 0 or done == n_starts):
                log(f"    sheet {sign:+d}: {done:>8d} starts, "
                    f"{sum(len(c) for c in converged):>7d} converged")
    finally:
        if pool:
            pool.shutdown()

    # Merge the converged points into distinct roots
    converged = np.concatenate(converged) if converged else np.zeros((0, N_LINKS))
    if not len(converged):
        return np.zeros((0, N_LINKS)), np.zeros(0, dtype=int), 0
    
    roots, hits = merge_modulo_2pi(converged, free)

    return roots, hits, len(converged)


def gauge_moves(free, ports):
    """
    List the vertex sign flips that can be made with the programmable links.

    Adding pi to every internal link at a vertex flips the sign of the wave there. This
    leaves A unchanged if the vertex carries no observed port, and conjugates A by
    diag(1, -1) if it does, which exchanges g_+ and g_-. The eigenvalues, and every
    response to a further perturbation, are the same.

    Parameters
    ----------
    free : list of int
        Programmable links
    ports : tuple of int
        Pair of observed ports

    Returns
    -------
    list of tuple
        (phase shift, sheet factor) for each possible flip; the phase shift has shape
        (8,) and the sheet factor is -1 if the flip exchanges g_+ and g_-
    """
    moves = []
    for node in range(N_NODES):
        links = [l for l, ends in enumerate(LINKS) if node in ends]

        if all(l in free for l in links):
            shift = np.zeros(N_LINKS)
            shift[links] = np.pi
            moves.append((shift, -1 if node in ports else +1))

    return moves


def equivalent_settings(theta, sign, free, ports):
    """
    List all settings related to (theta, sign) by gauge moves, canonical one first.

    The canonical setting lies on the g_+ sheet if possible and has the smallest sum of
    squared phases.

    Parameters
    ----------
    theta : array_like
        Link phases, shape (8,)
    sign : int
        +1 for g_+, -1 for g_-
    free : list of int
        Programmable links
    ports : tuple of int
        Pair of observed ports

    Returns
    -------
    list of tuple
        (phases, sign) of every equivalent setting, with the free phases wrapped
    """
    # Apply every combination of gauge moves
    images = [(np.asarray(theta, dtype=float), int(sign))]
    for shift, factor in gauge_moves(free, ports):
        images += [(t + shift, s * factor) for t, s in images]

    # Wrap the free phases; sort with the g_+ sheet first, then by the sum of squares
    images = [(np.where(np.isin(np.arange(N_LINKS), free), wrap(t), t), s) for t, s in images]
    images.sort(key=lambda ts: (-ts[1], float(np.sum(ts[0] ** 2))))

    return images


def group_equivalent(roots_by_sign, hits_by_sign, free, ports):
    """
    Group roots from both sheets into classes of gauge-equivalent settings.

    Parameters
    ----------
    roots_by_sign : dict
        Mapping sign -> roots found on that sheet, shape (m, 8)
    hits_by_sign : dict
        Mapping sign -> number of converged starts that reached each root
    free : list of int
        Programmable links
    ports : tuple of int
        Pair of observed ports

    Returns
    -------
    list of dict
        One dict per class, with the canonical setting ('theta', 'sign'), the total
        number of hits ('hits') and the number of members of the class that were found
        independently ('members_found')
    """
    # Canonical setting of every root
    canon, signs, hits = [], [], []
    for sign in roots_by_sign:
        for theta, h in zip(roots_by_sign[sign], hits_by_sign[sign]):
            t, s = equivalent_settings(theta, sign, free, ports)[0]
            canon.append(t)
            signs.append(s)
            hits.append(h)

    classes = []
    if not canon:
        return classes

    # Merge coincident canonical settings, sheet by sheet
    canon, signs, hits = np.array(canon), np.array(signs), np.array(hits)
    for s in sorted(set(signs.tolist()), reverse=True):
        idx = np.flatnonzero(signs == s)
        z = np.exp(1j * canon[idx][:, free])
        remaining = np.arange(len(idx))

        while remaining.size:
            same = np.abs(z[remaining] - z[remaining[0]]).max(axis=1) < 1e-6
            members = idx[remaining[same]]
            classes.append(dict(theta=canon[members[0]].copy(), sign=int(s),
                                hits=int(hits[members].sum()), members_found=int(len(members))))
            remaining = remaining[~same]

    return classes


# ----------------------------------------------------------------------------
# Characterization of a Root (Double Precision)
# ----------------------------------------------------------------------------

SIGNAL_TOL = 0.02  # Tolerance on the s^(1/2) exponent
THERMAL_TOL = 0.05  # Tolerance on the t^(3/2) exponent
MIN_DEFECT = 0.05  # sigma_max(A - lambda I) required of a real EP
WINDOW = 1e-2  # Perturbation up to which both power laws must hold [rad]
MARGIN = 3.0  # Preferred safety factor on WINDOW


def power_law_limit(theta, ports, direction, exponent, tol, taus):
    """
    Find the largest tau for which the local exponent stays within tol of exponent.

    The crossing is interpolated in ln(tau).

    Parameters
    ----------
    theta : array_like
        Link phases, shape (8,)
    ports : tuple of int
        Pair of observed ports
    direction : array_like
        Direction of the perturbation, shape (8,)
    exponent : float
        Nominal exponent of the power law
    tol : float
        Tolerance on the exponent
    taus : ndarray
        Increasing grid of perturbation sizes

    Returns
    -------
    float
        Upper limit of the power law: taus[-1] if the law holds on the whole grid, and 0
        if it already fails at taus[0]
    """
    dev = np.abs(local_exponent(theta, ports, direction, taus) - exponent) - tol
    bad = ~(dev <= 0.0)
    if not bad.any():
        return float(taus[-1])

    # First grid point where the law fails
    i = int(np.argmax(bad))
    if i == 0:
        return 0.0
    if not np.isfinite(dev[i]):
        return float(taus[i - 1])

    # Interpolate the crossing in ln(tau)
    frac = dev[i - 1] / (dev[i - 1] - dev[i])
    
    return float(taus[i - 1] * (taus[i] / taus[i - 1]) ** frac)


# Grids on which the power laws are tested. They stop short of the region where a
# double-precision root (accurate to ~1e-15) no longer resolves the triple zero.
THERMAL_GRID = np.logspace(-3.5, -0.5, 181)
SIGNAL_GRID = np.logspace(-6.0, -0.5, 331)


def characterise(theta, sign, ports, free, direction, signal_link):
    """
    Compute the figures of merit of a root of the triple-zero system.

    Parameters
    ----------
    theta : array_like
        Link phases of the root, shape (8,)
    sign : int
        +1 for g_+, -1 for g_-
    ports : tuple of int
        Pair of observed ports
    free : list of int
        Programmable links
    direction : array_like
        Thermal direction v, shape (8,)
    signal_link : int
        Link carrying the signal

    Returns
    -------
    dict
        Figures of merit: the residual, the defective part sigma_max(A - lambda I), the
        EP eigenvalue, the signal and thermal prefactors, the upper limits of the two
        power laws and related quantities
    """
    theta = np.asarray(theta, dtype=float)
    jets = g_jet_and_gradient(theta[None, :], ports, sign, direction, order=2)
    g, grad, g_other = (x[0] for x in jets)
    a = port_block(scattering_matrix(theta), ports)
    lam = 0.5 * (a[0, 0] + a[1, 1])
    _, jac = triple_zero_system(theta[None, :], ports, sign, free, direction)
    e_sig = np.zeros(N_LINKS)
    e_sig[signal_link] = 1.0
    defect = abs(g_other[0])

    info = dict(
        theta=theta,
        sign=int(sign),
        residual=float(np.max(np.abs(g[:3]))),
        defect=float(defect),  # sigma_max(A - lambda I)
        lambda_ep=complex(lam),
        a_norm=float(np.linalg.norm(a, 2)),
        g3=complex(g[3]),  # D_v^3 g / 3!
        d3_delta=complex(24.0 * g_other[0] * g[3]),  # D_v^3 Delta
        link_gradient=np.abs(grad[0]),  # |dg/dtheta_j| for all eight links
        signal_prefactor=float(2.0 * math.sqrt(defect * abs(grad[0, signal_link]))),
        thermal_prefactor=float(2.0 * math.sqrt(defect * abs(g[3]))),
        jacobian_condition=float(np.linalg.cond(jac[0])),
        thermal_limit=(
            power_law_limit(theta, ports, direction, 1.5, THERMAL_TOL, THERMAL_GRID),
            power_law_limit(theta, ports, -np.asarray(direction), 1.5, THERMAL_TOL,
                            THERMAL_GRID),
        ),
        signal_limit=(
            power_law_limit(theta, ports, e_sig, 0.5, SIGNAL_TOL, SIGNAL_GRID),
            power_law_limit(theta, ports, -e_sig, 0.5, SIGNAL_TOL, SIGNAL_GRID),
        ),
    )

    # Largest departure of the local exponent from 3/2 and 1/2 inside the plotted window
    t_in = THERMAL_GRID[THERMAL_GRID <= WINDOW]
    s_in = SIGNAL_GRID[SIGNAL_GRID <= WINDOW]

    info["thermal_exponent_error_in_window"] = float(max(
        np.max(np.abs(local_exponent(theta, ports, sg * np.asarray(direction), t_in) - 1.5))
        for sg in (1, -1)))
    
    info["signal_exponent_error_in_window"] = float(max(
        np.max(np.abs(local_exponent(theta, ports, sg * e_sig, s_in) - 0.5))
        for sg in (1, -1)))
    
    return info


# ----------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------

def is_valid(info, window=WINDOW):
    """
    Check whether a root is a real EP at which both power laws hold up to window.

    Parameters
    ----------
    info : dict
        Figures of merit, from characterise()
    window : float, optional
        Perturbation up to which both power laws must hold [rad], default WINDOW

    Returns
    -------
    bool
        True if the root is valid
    """
    return (info["defect"] >= MIN_DEFECT
            and min(info["thermal_limit"]) >= window
            and min(info["signal_limit"]) >= window)


def rank_key(info):
    """
    Compute the sort key of a root (larger is better).

    Roots whose power laws hold up to MARGIN * WINDOW for either sign of the perturbation
    come first. Within a tier the signal prefactor 2 sqrt(sigma_max |dg/dtheta_signal|) is
    maximized, which rewards a large defective part and a large signal response together.

    Parameters
    ----------
    info : dict
        Figures of merit, from characterise()

    Returns
    -------
    tuple
        (valid, power laws hold up to MARGIN * WINDOW, signal prefactor)
    """
    roomy = (min(info["thermal_limit"]) >= MARGIN * WINDOW
             and min(info["signal_limit"]) >= MARGIN * WINDOW)
    
    return (is_valid(info), roomy, info["signal_prefactor"])


# ----------------------------------------------------------------------------
# Extended Precision: Model, Refinement and Certification
# ----------------------------------------------------------------------------

def mp_k_matrix(zinv):
    """
    Build the matrix K = Pi(1/z) - W_BB in mpmath.

    Parameters
    ----------
    zinv : list
        Inverse link phase factors 1/z_l (mpmath numbers)

    Returns
    -------
    mp.matrix
        K, 16 x 16
    """
    k = mp.matrix(N_SLOTS, N_SLOTS)
    for s in range(N_SLOTS):
        for t in range(N_SLOTS):
            if W_BB[s, t] != 0.0:
                k[s, t] = -mp.mpf(float(W_BB[s, t]))  # +-1/2, exact
        k[s, int(SLOT_SWAP[s])] += zinv[int(SLOT_LINK[s])]

    return k


def mp_block_jets(theta, ports, direction, order: int = 3):
    """
    Compute the Taylor coefficients of the 2x2 block in mpmath, for one point.

    This is the mpmath version of block_jets; theta may be complex.

    Parameters
    ----------
    theta : list
        Link phases (eight numbers)
    ports : tuple of int
        Pair of observed ports
    direction : list
        Direction v (eight numbers)
    order : int, optional
        Highest order of the coefficients, default 3

    Returns
    -------
    a_jet : list of mp.matrix
        Taylor coefficients of A
    y : list of mp.matrix
        Taylor coefficients of the internal amplitudes for unit input at each observed port
    zinv : list
        1/z_l at t = 0
    """
    beta, beta_lead = mp_base_phases()
    theta = [mp.mpmathify(t) for t in theta]
    v = [mp.mpmathify(x) for x in direction]
    zinv = [mp.exp(-1j * (beta[l] + theta[l])) for l in range(N_LINKS)]
    kinv = mp.inverse(mp_k_matrix(zinv))

    # W_BE restricted to the observed ports
    half = mp.mpf(1) / 2
    w = mp.matrix(N_SLOTS, 2)
    for s in range(N_SLOTS):
        for col, p in enumerate(ports):
            if SLOT_NODE[s] == p:
                w[s, col] = half

    # c[m][l] = (1/z_l) (-i v_l)^m / m!, the non-zero entries of K_m
    c = [[zinv[l] * (-1j * v[l]) ** m / mp.factorial(m) for l in range(N_LINKS)]
         for m in range(order + 1)]

    # Recursion K_0 y_k = - sum_{m=1..k} K_m y_{k-m}
    y = [kinv * w]
    for k in range(1, order + 1):
        rhs = mp.matrix(N_SLOTS, 2)
        for m in range(1, k + 1):
            for s in range(N_SLOTS):
                cs = c[m][int(SLOT_LINK[s])]
                for col in range(2):
                    rhs[s, col] += cs * y[k - m][int(SLOT_SWAP[s]), col]
        y.append(-(kinv * rhs))

    # A = e^2 (W_BE^T y - 1/2)
    e2 = mp.exp(2j * beta_lead)
    a_jet = []
    for k in range(order + 1):
        a = e2 * (w.T * y[k])
        if k == 0:
            a[0, 0] -= half * e2
            a[1, 1] -= half * e2
        a_jet.append(a)

    return a_jet, y, zinv


def mp_g_factors(a):
    """
    Compute the two factors (g_+, g_-) of the discriminant of a 2x2 block in mpmath.

    Parameters
    ----------
    a : mp.matrix
        2x2 block

    Returns
    -------
    tuple
        (g_+, g_-)
    """
    half_diff = (a[0, 0] - a[1, 1]) / 2
    b = (a[0, 1] + a[1, 0]) / 2

    return half_diff + 1j * b, half_diff - 1j * b


def mp_g_jet_and_gradient(theta, ports, sign, direction, order: int = 2):
    """
    Compute the Taylor coefficients of g_sign and of its gradient in mpmath, for one point.

    This is the mpmath version of g_jet_and_gradient.

    Parameters
    ----------
    theta : list
        Link phases (eight numbers)
    ports : tuple of int
        Pair of observed ports
    sign : int
        +1 for g_+, -1 for g_-
    direction : list
        Direction v (eight numbers)
    order : int, optional
        Highest order of the gradient coefficients, default 2

    Returns
    -------
    g : list
        Taylor coefficients of g_sign (order+2 entries)
    grad : list of list
        grad[k][j] = d g[k] / d theta_j
    g_other : list
        Taylor coefficients of the other factor (order+1 entries)
    """
    a_jet, y_jet, zinv = mp_block_jets(theta, ports, direction, order)
    v = [mp.mpmathify(x) for x in direction]

    # Taylor coefficients of the two factors
    g_low, g_other = [], []
    for k in range(order + 1):
        gp, gm = mp_g_factors(a_jet[k])
        g_low.append(gp if sign > 0 else gm)
        g_other.append(gm if sign > 0 else gp)

    # Amplitudes driven by the isotropic input u_sign = (1, sign*i)/sqrt(2)
    root2 = mp.sqrt(2)
    y = [[(y_jet[k][s, 0] + 1j * sign * y_jet[k][s, 1]) / root2 for s in range(N_SLOTS)]
         for k in range(order + 1)]

    # Gradient: product of the two counter-propagating amplitudes on each link
    e2 = mp.exp(2j * mp_base_phases()[1])
    grad = [[mp.mpc(0)] * N_LINKS for _ in range(order + 1)]
    for k in range(order + 1):
        for j in range(N_LINKS):
            acc = mp.mpc(0)
            for m in range(k + 1):
                cm = zinv[j] * (-1j * v[j]) ** m / mp.factorial(m)
                for n in range(k - m + 1):
                    acc += cm * y[n][2 * j] * y[k - m - n][2 * j + 1]
            grad[k][j] = 2j * e2 * acc

    # dg/dt = sum_j v_j dg/dtheta_j supplies one further Taylor coefficient
    g_next = sum(grad[order][j] * v[j] for j in range(N_LINKS)) / (order + 1)

    return g_low + [g_next], grad, g_other


def mp_scattering_matrix_bond_form(theta):
    """
    Compute S in mpmath a second, independent way, with the formula of complex_network.

    S = P_ei (1 - S_ii P_ii)^-1 S_ii P_ie is evaluated on all 20 vertex channels (leads
    included), with the channels ordered vertex by vertex and by ascending neighbor, and
    without elimination. It shares only the base phases with mp_block_jets.

    Parameters
    ----------
    theta : list
        Link phases (eight numbers, may be complex)

    Returns
    -------
    mp.matrix
        Scattering matrix S, 4 x 4
    """
    beta, beta_lead = mp_base_phases()
    theta = [mp.mpmathify(t) for t in theta]

    # Neighbors of each vertex, including the lead of each port
    neighbors = {n: [] for n in range(N_NODES)}
    for a, b in LINKS:
        neighbors[a].append(b)
        neighbors[b].append(a)

    for p in range(N_PORTS):
        neighbors[p].append(N_NODES + p)  # The lead of port p

    # Channel index of each (vertex, neighbor) pair
    index = {}
    for n in range(N_NODES):
        for m in sorted(neighbors[n]):
            index[(n, m)] = len(index)
    dim = len(index)

    # Neumann vertex scattering matrices
    s_ii = mp.matrix(dim, dim)
    for n in range(N_NODES):
        slots = [index[(n, m)] for m in neighbors[n]]
        for r in slots:
            for c in slots:
                s_ii[r, c] = mp.mpf(1) / 2 - (1 if r == c else 0)

    # Propagation along the internal links
    p_ii = mp.matrix(dim, dim)
    for l, (a, b) in enumerate(LINKS):
        z = mp.exp(1j * (beta[l] + theta[l]))
        p_ii[index[(a, b)], index[(b, a)]] = z
        p_ii[index[(b, a)], index[(a, b)]] = z

    # Propagation along the leads to the ports
    p_ei = mp.matrix(N_PORTS, dim)
    for p in range(N_PORTS):
        p_ei[p, index[(p, N_NODES + p)]] = mp.exp(1j * beta_lead)

    # Solve column by column (mp.lu_solve takes one column)
    bracket = mp.eye(dim) - s_ii * p_ii
    rhs = s_ii * p_ei.T
    s_ee = mp.matrix(N_PORTS, N_PORTS)
    for q in range(N_PORTS):
        column = p_ei * mp.lu_solve(bracket, rhs[:, q])
        for p in range(N_PORTS):
            s_ee[p, q] = column[p]

    return s_ee


def mp_refine(theta, sign, ports, free, dps: int = 60, max_iter: int = 12):
    """
    Refine a root of the triple-zero system with Newton's method in mpmath.

    Links outside free are kept exactly as given. At a regular root the residual is
    squared from one step to the next; at a singular root (such as a diabolic point of a
    discriminant-based system) it would only shrink by a constant factor.

    Parameters
    ----------
    theta : list
        The eight starting phases
    sign : int
        +1 for g_+, -1 for g_-
    ports : tuple of int
        Pair of observed ports
    free : list of int
        Programmable links
    dps : int, optional
        Number of accurate digits wanted, default 60
    max_iter : int, optional
        Maximum number of Newton steps, default 12

    Returns
    -------
    x : list
        The eight phases (mpmath numbers), accurate to about dps digits
    history : list of str
        Residual norm before each Newton step

    Raises
    ------
    RuntimeError
        If the iteration does not converge
    """
    history = []
    with mp.workdps(dps + 10):
        v = mp_thermal_direction()
        x = [mp.mpf(t) for t in theta]

        for _ in range(max_iter):
            # Residual: (Re, Im) of the Taylor coefficients g[0], g[1], g[2]
            g, grad, _ = mp_g_jet_and_gradient(x, ports, sign, v, order=2)
            resid = mp.matrix([part(g[k]) for k in range(3) for part in (mp.re, mp.im)])
            history.append(mp.nstr(mp.norm(resid), 3))

            # Jacobian with respect to the free phases
            jac = mp.matrix(6, len(free))
            for k in range(3):
                for col, j in enumerate(free):
                    jac[2 * k, col] = mp.re(grad[k][j])
                    jac[2 * k + 1, col] = mp.im(grad[k][j])

            # Newton step
            step = mp.lu_solve(jac, -resid)
            for col, j in enumerate(free):
                x[j] += step[col]

            if mp.norm(step) < mp.mpf(10) ** (-(dps + 5)):
                break
        else:
            raise RuntimeError("Newton refinement did not converge")
        
    return x, history


def _series_product(a, b, order):
    """Multiply two truncated power series given by their coefficients."""
    return [sum(a[i] * b[k - i] for i in range(k + 1)) for k in range(order + 1)]


def mp_delta_jet(theta, ports, direction, order: int = 3):
    """
    Compute the Taylor coefficients of Delta along a direction from the exact recursion.

    Parameters
    ----------
    theta : list
        Link phases (eight numbers)
    ports : tuple of int
        Pair of observed ports
    direction : list
        Direction v (eight numbers)
    order : int, optional
        Highest order of the coefficients, default 3

    Returns
    -------
    list
        Taylor coefficients of Delta
    """
    a_jet, _, _ = mp_block_jets(theta, ports, direction, order)
    tr = [a[0, 0] + a[1, 1] for a in a_jet]
    a11 = [a[0, 0] for a in a_jet]
    a22 = [a[1, 1] for a in a_jet]
    a12 = [a[0, 1] for a in a_jet]
    a21 = [a[1, 0] for a in a_jet]

    # Delta = tr^2 - 4 det, as power series
    tr2 = _series_product(tr, tr, order)
    det = [x - y for x, y in zip(_series_product(a11, a22, order),
                                 _series_product(a12, a21, order))]
    
    return [t - 4 * d for t, d in zip(tr2, det)]


def mp_delta_jet_by_contour(theta, ports, direction, order: int = 3, radius="1e-3",
                            samples: int = 32):
    """
    Compute the Taylor coefficients of Delta along a direction by a contour rule.

    Delta is sampled with mp_scattering_matrix_bond_form at complex t on the circle
    |t| = radius, and the coefficients follow from the trapezoidal rule. This check
    shares neither the reduced formulation nor the recursion with mp_delta_jet. The
    aliasing error is of relative order (radius/rho)^samples, with rho the distance to
    the nearest singularity of S in the complex t-plane.

    Parameters
    ----------
    theta : list
        Link phases (eight numbers)
    ports : tuple of int
        Pair of observed ports
    direction : list
        Direction v (eight numbers)
    order : int, optional
        Highest order of the coefficients, default 3
    radius : str, optional
        Radius of the circle, default "1e-3"
    samples : int, optional
        Number of points on the circle, default 32

    Returns
    -------
    list
        Taylor coefficients of Delta
    """
    radius = mp.mpf(radius)
    theta = [mp.mpmathify(t) for t in theta]
    v = [mp.mpmathify(x) for x in direction]
    p, q = ports

    # Sample Delta on the circle
    values = []
    for m in range(samples):
        t = radius * mp.expjpi(mp.mpf(2 * m) / samples)
        s = mp_scattering_matrix_bond_form([theta[l] + t * v[l] for l in range(N_LINKS)])
        tr = s[p, p] + s[q, q]
        values.append(tr * tr - 4 * (s[p, p] * s[q, q] - s[p, q] * s[q, p]))

    # Discrete Fourier transform of the samples
    return [sum(values[m] * mp.expjpi(-mp.mpf(2 * k * m) / samples) for m in range(samples))
            / (samples * radius ** k)
            for k in range(order + 1)]


def mp_scan(theta, ports, direction, taus, dps: int = 50):
    """
    Scan the splitting, phase rigidity and local exponent along theta + tau * direction.

    Parameters
    ----------
    theta : list
        Link phases (eight numbers)
    ports : tuple of int
        Pair of observed ports
    direction : list
        Direction of the scan (eight numbers)
    taus : array_like
        Perturbation sizes tau
    dps : int, optional
        Decimal digits of the evaluation, default 50

    Returns
    -------
    dict
        Lists 'tau', 'splitting', 'rigidity' and 'exponent' (floats)
    """
    out = dict(tau=[float(t) for t in taus], splitting=[], rigidity=[], exponent=[])
    with mp.workdps(dps):
        theta = [mp.mpf(t) for t in theta]
        v = [mp.mpf(x) for x in direction]

        for tau in taus:
            tau = mp.mpf(float(tau))
            point = [theta[l] + tau * v[l] for l in range(N_LINKS)]
            a_jet, _, _ = mp_block_jets(point, ports, v, order=1)
            gp, gm = mp_g_factors(a_jet[0])
            dgp, dgm = mp_g_factors(a_jet[1])

            # Splitting 2 sqrt(|g_+ g_-|), phase rigidity and local exponent
            out["splitting"].append(float(2 * mp.sqrt(abs(gp) * abs(gm))))
            out["rigidity"].append(float(2 * mp.sqrt(abs(gp) * abs(gm)) / (abs(gp) + abs(gm))))
            out["exponent"].append(float(tau / 2 * mp.re(dgp / gp + dgm / gm)))

    return out


def fitted_slope(taus, values, lo, hi):
    """
    Fit the slope of log10(values) against log10(taus) for lo <= tau <= hi.

    Parameters
    ----------
    taus : array_like
        Perturbation sizes
    values : array_like
        Values to fit (only positive values are used)
    lo, hi : float
        Range of tau

    Returns
    -------
    float
        Least-squares slope
    """
    taus = np.asarray(taus, dtype=float)
    values = np.asarray(values, dtype=float)
    keep = (taus >= lo * (1 - 1e-12)) & (taus <= hi * (1 + 1e-12)) & (values > 0)

    return float(np.polyfit(np.log10(taus[keep]), np.log10(values[keep]), 1)[0])


def certify(theta_hp, sign, ports, free, signal_link, dps: int = 50, log=print):
    """
    Evaluate a root in extended precision and collect the results.

    Everything is computed from the given phases at dps digits; nothing is taken from
    the search.

    Parameters
    ----------
    theta_hp : list
        The eight phases as decimal strings (or mpmath numbers)
    sign : int
        +1 for g_+, -1 for g_-
    ports : tuple of int
        Pair of observed ports
    free : list of int
        Programmable links
    signal_link : int
        Link carrying the signal
    dps : int, optional
        Decimal digits of the evaluation, default 50
    log : callable, optional
        Function used for output, default print (None for no output)

    Returns
    -------
    dict
        JSON-ready report
    """
    def cplx(z):
        """Complex number as a [real, imag] pair of floats."""
        return [float(mp.re(z)), float(mp.im(z))]

    def sci(x):
        """Number as a string with 6 significant digits."""
        return mp.nstr(x, 6)

    report = dict(dps=dps)
    with mp.workdps(dps):
        theta = [mp.mpf(t) for t in theta_hp]
        v = mp_thermal_direction()

        # The root: Taylor coefficients of Delta and of the two factors along v
        delta = mp_delta_jet(theta, ports, v, order=3)

        with mp.workdps(dps + 25):
            delta_check = mp_delta_jet_by_contour([mp.mpf(t) for t in theta_hp], ports,
                                                  mp_thermal_direction(), order=3)
        derivs = [mp.factorial(k) * delta[k] for k in range(4)]
        derivs_check = [mp.factorial(k) * delta_check[k] for k in range(4)]
        g, grad, g_other = mp_g_jet_and_gradient(theta, ports, sign, v, order=2)

        names = ["Delta", "Dv_Delta", "Dv2_Delta", "Dv3_Delta"]
        report["discriminant_along_thermal"] = {
            name: dict(abs=sci(abs(derivs[k])),
                       abs_contour_check=sci(abs(derivs_check[k])),
                       value=cplx(derivs[k]))
            for k, name in enumerate(names)
        }
        dv3 = report["discriminant_along_thermal"]["Dv3_Delta"]
        dv3["relative_difference_of_the_two_methods"] = sci(abs(derivs[3] - derivs_check[3])
                                                            / abs(derivs[3]))
        
        report["factor_along_thermal"] = {
            "sheet": "+" if sign > 0 else "-",
            "abs_g": sci(abs(g[0])),
            "abs_Dv_g": sci(abs(g[1])),
            "abs_Dv2_g": sci(2 * abs(g[2])),
            "Dv3_g": cplx(6 * g[3]),
            "abs_Dv3_g": float(6 * abs(g[3])),
            "other_factor": cplx(g_other[0]),
            "abs_other_factor": float(abs(g_other[0])),
        }

        # The matrix at the point
        a = mp_block_jets(theta, ports, v, order=0)[0][0]
        gp, gm = mp_g_factors(a)
        lam = (a[0, 0] + a[1, 1]) / 2
        a_np = np.array([[complex(a[i, j]) for j in range(2)] for i in range(2)])
        s_full = mp_scattering_matrix_bond_form(theta)
        unitarity = max(abs(x) for x in (s_full.H * s_full - mp.eye(N_PORTS)))
        report["matrix"] = {
            "A": [[cplx(a[i, j]) for j in range(2)] for i in range(2)],
            "lambda_ep": cplx(lam),
            "sigma_max_A_minus_lambda": float(max(abs(gp), abs(gm))),
            "sigma_min_A_minus_lambda": sci(min(abs(gp), abs(gm))),
            "A_norm": float(np.linalg.norm(a_np, 2)),
            "A12_minus_A21": sci(abs(a[0, 1] - a[1, 0])),
            "phase_rigidity": sci(2 * mp.sqrt(abs(gp) * abs(gm)) / (abs(gp) + abs(gm))),
            "S_unitarity_error": sci(unitarity),
        }

        # Gradient of the vanishing factor: the s^(1/2) response of every link
        report["link_response"] = {
            "abs_dg_dtheta": [float(abs(grad[0][j])) for j in range(N_LINKS)],
            "splitting_prefactor": [float(2 * mp.sqrt(abs(g_other[0]) * abs(grad[0][j])))
                                    for j in range(N_LINKS)],
            "note": "splitting ~ prefactor * s^(1/2) when link j alone is perturbed by s",
        }
        report["thermal_response"] = {
            "splitting_prefactor": float(2 * mp.sqrt(abs(g_other[0]) * abs(g[3]))),
            "note": "splitting ~ prefactor * t^(3/2) along v = L/|L|",
        }

    # Power laws: extended-precision scans over the plotted window
    taus = np.logspace(-8, -2, 61)
    e_sig = [1 if l == signal_link else 0 for l in range(N_LINKS)]
    with mp.workdps(dps):
        v = mp_thermal_direction()
        scans = {
            "signal_plus": mp_scan(theta_hp, ports, e_sig, taus, dps),
            "signal_minus": mp_scan(theta_hp, ports, [-x for x in e_sig], taus, dps),
            "thermal_plus": mp_scan(theta_hp, ports, v, taus, dps),
            "thermal_minus": mp_scan(theta_hp, ports, [-x for x in v], taus, dps),
        }

    # Fitted slopes, and the largest departure from the nominal exponent
    report["fitted_slopes"] = {}
    for name, sc in scans.items():
        nominal = 0.5 if name.startswith("signal") else 1.5
        report["fitted_slopes"][name] = {
            "1e-8..1e-3": fitted_slope(sc["tau"], sc["splitting"], 1e-8, 1e-3),
            "1e-8..1e-2": fitted_slope(sc["tau"], sc["splitting"], 1e-8, 1e-2),
            "rigidity_1e-8..1e-2": fitted_slope(sc["tau"], sc["rigidity"], 1e-8, 1e-2),
            "max_local_exponent_error_up_to_1e-2":
                float(np.max(np.abs(np.array(sc["exponent"]) - nominal))),
        }
    report["scans"] = scans

    # Where the laws fail at the high end (the local exponent leaves the tolerance)
    theta_d = np.array([float(mp.mpf(t)) for t in theta_hp])
    e_sig_d = np.array(e_sig, dtype=float)
    report["power_law_upper_limits"] = {
        "definition": f"largest perturbation with |local exponent - nominal| <= tolerance "
                      f"({SIGNAL_TOL} for the signal, {THERMAL_TOL} for the thermal "
                      f"direction); grids end at {SIGNAL_GRID[-1]:.3g} rad",
        "signal_plus": power_law_limit(theta_d, ports, e_sig_d, 0.5, SIGNAL_TOL, SIGNAL_GRID),
        "signal_minus": power_law_limit(theta_d, ports, -e_sig_d, 0.5, SIGNAL_TOL, SIGNAL_GRID),
        "thermal_plus": power_law_limit(theta_d, ports, V_THERMAL, 1.5, THERMAL_TOL,
                                        THERMAL_GRID),
        "thermal_minus": power_law_limit(theta_d, ports, -V_THERMAL, 1.5, THERMAL_TOL,
                                         THERMAL_GRID),
    }

    # The root is regular: Jacobian of (g, Dv g, Dv^2 g) with respect to the free phases
    _, jac = triple_zero_system(theta_d[None, :], ports, sign, free, V_THERMAL)
    svals = np.linalg.svd(jac[0], compute_uv=False)
    report["root_regularity"] = {
        "jacobian_singular_values": svals.tolist(),
        "jacobian_condition_number": float(svals[0] / svals[-1]),
    }

    if log:
        d = report["discriminant_along_thermal"]
        log(f"    |Delta| = {d['Delta']['abs']}   |Dv Delta| = {d['Dv_Delta']['abs']}   "
            f"|Dv^2 Delta| = {d['Dv2_Delta']['abs']}   |Dv^3 Delta| = {d['Dv3_Delta']['abs']}")
        log(f"    contour check:  {d['Delta']['abs_contour_check']}"
            f"   {d['Dv_Delta']['abs_contour_check']}"
            f"   {d['Dv2_Delta']['abs_contour_check']}"
            f"   {d['Dv3_Delta']['abs_contour_check']}")
        
    return report
