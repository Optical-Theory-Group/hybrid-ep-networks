"""
Riemann surface tracking and computation functions.

This module contains functions for tracking eigenvalue sheets across parameter
space, computing Riemann surfaces on 2D grids, and analyzing parameter sweeps.
"""

import numpy as np
import heapq
from typing import Tuple, Optional, List
from dataclasses import dataclass
import tqdm

from .network import wrap_to_pi, apply_phases_generic
from .eigenanalysis import eigenvalues_2x2, A_at, See, A_block2, phase_rigidity_min


def _sort_pair_by_reim(e2: np.ndarray) -> np.ndarray:
    """
    Sort eigenvalue pair with stability near degeneracy points.

    Uses a tolerance of 1e-14 to prevent noise-induced swapping when
    real parts are nearly identical. Sorts first by real part, then
    by imaginary part if real parts are degenerate.

    Parameters
    ----------
    e2 : ndarray
        Array of 2 complex eigenvalues

    Returns
    -------
    ndarray
        Sorted eigenvalue pair [e_lower, e_higher]
    """
    e = np.array(e2, dtype=complex)
    # Sort by real part first, with tolerance; if equal, sort by imaginary part
    if (e[0].real > e[1].real) or (
        abs(e[0].real - e[1].real) < 1e-14 and e[0].imag > e[1].imag
    ):
        e = e[[1, 0]]
    return e


def _best_pairing(ref0: complex, ref1: complex, cand: np.ndarray):
    """
    Find optimal eigenvalue pairing based on proximity to reference.

    Uses L1 norm (Manhattan distance) for computational efficiency.
    Returns the pairing that minimizes total distance to reference eigenvalues.

    Parameters
    ----------
    ref0 : complex
        Reference eigenvalue for sheet 0
    ref1 : complex
        Reference eigenvalue for sheet 1
    cand : ndarray
        Array of 2 candidate eigenvalues to pair

    Returns
    -------
    tuple
        (paired_0, paired_1, cost, was_swapped)
    """
    c0, c1 = cand[0], cand[1]
    # L1 norm is faster for large grids
    cost_id = abs(ref0 - c0) + abs(ref1 - c1)  # Identity pairing
    cost_sw = abs(ref0 - c1) + abs(ref1 - c0)  # Swapped pairing

    if cost_sw < cost_id:
        return c1, c0, cost_sw, True
    return c0, c1, cost_id, False


def track_two_sheets_1d(Eline: np.ndarray):
    """
    Track eigenvalues along a 1D parameter slice.

    Uses continuity-based pairing to maintain sheet identity along a line
    in parameter space. Suitable for simple parameter sweeps without branch cuts.

    Parameters
    ----------
    Eline : ndarray
        Array of shape (N, 2) containing eigenvalue pairs along the line

    Returns
    -------
    s0 : ndarray
        Sheet 0 eigenvalues, shape (N,)
    s1 : ndarray
        Sheet 1 eigenvalues, shape (N,)
    """
    N = Eline.shape[0]
    s0 = np.zeros(N, dtype=complex)  # Sheet 0
    s1 = np.zeros(N, dtype=complex)  # Sheet 1

    # Seed the first point with stable sorting
    e0 = _sort_pair_by_reim(Eline[0])
    s0[0], s1[0] = e0[0], e0[1]

    # Propagate along the line using continuity
    for i in range(1, N):
        cand = np.array(Eline[i], dtype=complex)
        # Use previous point as reference to find best pairing
        a0, a1, _, _ = _best_pairing(s0[i-1], s1[i-1], cand)
        s0[i], s1[i] = a0, a1

    return s0, s1


def order_eigs_continuous(lams: Tuple[complex, complex],
                          prev: Optional[Tuple[complex, complex]]) -> Tuple[complex, complex]:
    """
    Order eigenvalues continuously based on proximity to previous values.

    Used for simple 1D parameter sweeps to maintain consistent ordering
    along the sweep direction.

    Parameters
    ----------
    lams : tuple of complex
        Current eigenvalue pair (a, b)
    prev : tuple of complex or None
        Previous eigenvalue pair (p0, p1), or None for first point

    Returns
    -------
    tuple of complex
        Ordered eigenvalue pair
    """
    a, b = lams
    if prev is None:
        # First point: sort by real part
        return (a, b) if (a.real <= b.real) else (b, a)

    p0, p1 = prev
    # Choose ordering that minimizes distance to previous
    cost1 = abs(a - p0) + abs(b - p1)
    cost2 = abs(b - p0) + abs(a - p1)
    return (a, b) if cost1 <= cost2 else (b, a)


def track_two_sheets_on_grid(E: np.ndarray):
    """
    Track eigenvalues across a 2D grid using priority-queue wavefront propagation.

    This robust algorithm uses a Dijkstra-like approach to propagate sheet
    assignment from a seed point, prioritizing regions where eigenvalues
    are most separated (easiest to track). Includes iterative smoothing
    to fix seams or noise.

    Parameters
    ----------
    E : ndarray
        Raw eigenvalue array, shape (Ny, Nx, 2)

    Returns
    -------
    sheet0 : ndarray
        Sheet 0 eigenvalues, shape (Ny, Nx)
    sheet1 : ndarray
        Sheet 1 eigenvalues, shape (Ny, Nx)
    """
    Ny, Nx, _ = E.shape
    sheet0 = np.full((Ny, Nx), np.nan + 1j*np.nan, dtype=complex)
    sheet1 = np.full((Ny, Nx), np.nan + 1j*np.nan, dtype=complex)
    vis = np.zeros((Ny, Nx), dtype=bool)  # Track visited points

    # 1. FIND A STABLE STARTING POINT
    # Start from corner (0,0) - far from typical exceptional points
    sy, sx = 0, 0

    # Seed the starting point
    e0 = _sort_pair_by_reim(E[sy, sx])
    sheet0[sy, sx], sheet1[sy, sx] = e0[0], e0[1]
    vis[sy, sx] = True

    # 2. WAVEFRONT PROPAGATION (Dijkstra-like)
    nbrs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    heap = []  # Stores (cost, source_y, source_x, target_y, target_x)

    def push_edges(y, x):
        """Add neighbors of (y,x) to the priority queue."""
        for dy, dx in nbrs:
            yy, xx = y + dy, x + dx
            if 0 <= yy < Ny and 0 <= xx < Nx and not vis[yy, xx]:
                cand = E[yy, xx]
                # Priority is the 'cost' (closeness) to the current sorted point
                _, _, cost, _ = _best_pairing(sheet0[y, x], sheet1[y, x], cand)
                heapq.heappush(heap, (cost, y, x, yy, xx))

    push_edges(sy, sx)

    # Propagate until all points are visited
    while heap:
        _, y, x, yy, xx = heapq.heappop(heap)
        if vis[yy, xx]:
            continue

        cand = E[yy, xx]
        # Assign sheets based on the neighbor that brought us here
        a0, a1, _, _ = _best_pairing(sheet0[y, x], sheet1[y, x], cand)
        sheet0[yy, xx], sheet1[yy, xx] = a0, a1
        vis[yy, xx] = True
        push_edges(yy, xx)

    # 3. FILL GAPS (if any points were missed)
    if not vis.all():
        for y in range(Ny):
            for x in range(Nx):
                if not vis[y, x]:
                    cand = _sort_pair_by_reim(E[y, x])
                    sheet0[y, x], sheet1[y, x] = cand[0], cand[1]
                    vis[y, x] = True

    # 4. ITERATIVE SMOOTHING PASS
    # Recalculate based on 2D neighborhood to fix seams or noise
    def neighborhood_cost(y, x, a0, a1):
        """Calculate total distance to neighbors on the same sheets."""
        c = 0.0
        for dy, dx in nbrs:
            yy, xx = y + dy, x + dx
            if 0 <= yy < Ny and 0 <= xx < Nx:
                b0, b1 = sheet0[yy, xx], sheet1[yy, xx]
                # Total distance to neighbors on the same sheets
                c += abs(a0 - b0) + abs(a1 - b1)
        return c

    # Perform up to 10 relaxation passes
    for _ in range(10):
        changed = 0
        for y in range(Ny):
            for x in range(Nx):
                a0, a1 = sheet0[y, x], sheet1[y, x]
                c_current = neighborhood_cost(y, x, a0, a1)
                c_swapped = neighborhood_cost(y, x, a1, a0)
                # If swapping sheets improves 2D local continuity, swap them
                if c_swapped + 1e-12 < c_current:
                    sheet0[y, x], sheet1[y, x] = a1, a0
                    changed += 1
        if changed == 0:
            break

    return sheet0, sheet1


def compute_riemann_grid(base_net, ports_pair, var_links, x_star, idx_w1, idx_w2,
                         xmin, xmax, ymin, ymax, gridx, gridy, k):
    """
    Compute eigenvalue Riemann sheets on a 2D parameter grid.

    This function evaluates eigenvalues across a 2D parameter space and
    tracks the Riemann sheets to maintain continuity. Also computes
    1D cuts through the center along both axes.

    Parameters
    ----------
    base_net : Network
        Base network structure
    ports_pair : tuple of int
        Pair of port indices
    var_links : list of int
        List of variable link indices
    x_star : ndarray
        Reference phase configuration
    idx_w1 : int
        Index in var_links for first parameter (x-axis)
    idx_w2 : int
        Index in var_links for second parameter (y-axis)
    xmin, xmax : float
        Range for x-axis parameter
    ymin, ymax : float
        Range for y-axis parameter
    gridx, gridy : int
        Number of grid points in x and y directions
    k : float
        Wavenumber (1/m)

    Returns
    -------
    xs : ndarray
        1D x-coordinate array
    ys : ndarray
        1D y-coordinate array
    E : ndarray
        Raw eigenvalues, shape (gridy, gridx, 2)
    L0 : ndarray
        Sheet 0 eigenvalues, shape (gridy, gridx)
    L1 : ndarray
        Sheet 1 eigenvalues, shape (gridy, gridx)
    cut_x_s0 : ndarray
        X-axis cut through center for sheet 0
    cut_x_s1 : ndarray
        X-axis cut through center for sheet 1
    cut_y_s0 : ndarray
        Y-axis cut through center for sheet 0
    cut_y_s1 : ndarray
        Y-axis cut through center for sheet 1
    """
    # Create coordinate arrays
    xs = np.linspace(xmin, xmax, gridx)
    ys = np.linspace(ymin, ymax, gridy)

    # Initialize array to store raw eigenvalue pairs
    E = np.zeros((gridy, gridx, 2), dtype=complex)

    # Iterate through the 2D parameter space
    for jj, dw2 in tqdm.tqdm(enumerate(ys), total=gridy, desc="Computing Riemann grid"):
        for ii, dw1 in enumerate(xs):
            # Copy reference configuration
            x = np.array(x_star, float)

            # Perturb the two selected parameters and wrap to [-pi, pi]
            x[idx_w1] = wrap_to_pi(x_star[idx_w1] + float(dw1))
            x[idx_w2] = wrap_to_pi(x_star[idx_w2] + float(dw2))

            # Compute scattering matrix at this parameter point
            A = A_at(base_net, ports_pair, x, var_links, k)

            # Store raw eigenvalues
            E[jj, ii, :] = eigenvalues_2x2(A)

    # Track continuous Riemann sheets across the grid
    L0, L1 = track_two_sheets_on_grid(E)

    # Extract 1D cross-sections through the center
    mid_x = gridx // 2
    mid_y = gridy // 2

    # Horizontal cut (along x-axis at y=0)
    cut_x_s0, cut_x_s1 = track_two_sheets_1d(E[mid_y, :, :])

    # Vertical cut (along y-axis at x=0)
    cut_y_s0, cut_y_s1 = track_two_sheets_1d(E[:, mid_x, :])

    return xs, ys, E, L0, L1, cut_x_s0, cut_x_s1, cut_y_s0, cut_y_s1


@dataclass
class ScanResult:
    """
    Data structure for 1D parameter scan results.

    Attributes
    ----------
    t : ndarray
        Parameter values along the scan
    lam_minus : ndarray
        Eigenvalues on sheet 0 (lower branch)
    lam_plus : ndarray
        Eigenvalues on sheet 1 (upper branch)
    rmin : ndarray
        Minimum phase rigidity values
    """
    t: np.ndarray
    lam_minus: np.ndarray
    lam_plus: np.ndarray
    rmin: np.ndarray


def scan_direction(
    base_net,
    ports_pair: Tuple[int, int],
    x_star: np.ndarray,
    var_links: List[int],
    link_id: int,
    k: float,
    t_span: float = 0.08,
    n_t: int = 401,
) -> ScanResult:
    """
    Scan eigenvalues and phase rigidity along a single parameter direction.

    Performs a 1D sweep along one link's phase, computing eigenvalues and
    phase rigidity at each point. Used for analyzing behavior near exceptional
    points along a specific direction.

    Parameters
    ----------
    base_net : Network
        Base network structure
    ports_pair : tuple of int
        Pair of port indices
    x_star : ndarray
        Reference phase configuration
    var_links : list of int
        List of variable link indices
    link_id : int
        Link ID to scan (must be in var_links)
    k : float
        Wavenumber (1/m)
    t_span : float, optional
        Scan range +/- t_span around reference, default 0.08
    n_t : int, optional
        Number of scan points, default 401

    Returns
    -------
    ScanResult
        Dataclass containing scan results

    Raises
    ------
    ValueError
        If link_id is not in var_links
    """
    if link_id not in var_links:
        raise ValueError(f"link{link_id} not in var_links={var_links}")

    idx = var_links.index(link_id)
    t = np.linspace(-t_span, +t_span, n_t)

    lam_m = np.zeros(n_t, dtype=complex)
    lam_p = np.zeros(n_t, dtype=complex)
    rmin = np.zeros(n_t, dtype=float)

    prev = None
    for i, ti in enumerate(t):
        # Perturb the selected parameter
        x = np.array(x_star, float)
        x[idx] = wrap_to_pi(x_star[idx] + float(ti))

        # Compute matrices at this point
        net = apply_phases_generic(base_net, x, var_links, k)
        S = See(net, k)
        A = A_block2(S, ports_pair)

        # Track eigenvalues continuously
        lams = eigenvalues_2x2(A)
        lm, lp = order_eigs_continuous(lams, prev)
        prev = (lm, lp)

        lam_m[i] = lm
        lam_p[i] = lp
        rmin[i] = phase_rigidity_min(A)

    return ScanResult(t=t, lam_minus=lam_m, lam_plus=lam_p, rmin=rmin)
