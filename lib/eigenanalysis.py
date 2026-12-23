"""
Eigenvalue and matrix analysis functions.

This module contains functions for computing scattering matrices, extracting
port blocks, and analyzing eigenvalues and discriminants.
"""

import numpy as np
import math
from typing import Tuple, List

from .network import wrap_to_pi, apply_phases_generic


def See(net, k):
    """
    Compute the external scattering matrix S_ee of the network.

    Parameters
    ----------
    net : Network
        The network object
    k : float
        Wavenumber (1/m)

    Returns
    -------
    ndarray
        External scattering matrix S_ee
    """
    return np.asarray(net.get_S_ee(k))


def A_block2(S, ports_pair):
    """
    Extract a 2x2 block from the scattering matrix.

    This extracts the scattering submatrix between two specified ports,
    which is central to analyzing exceptional points.

    Parameters
    ----------
    S : ndarray
        Full scattering matrix
    ports_pair : tuple of int
        Pair of port indices (p, q) to extract

    Returns
    -------
    ndarray
        2x2 submatrix S[[p,q], [p,q]]
    """
    p, q = ports_pair
    sel = np.array([p, q], dtype=int)
    return S[np.ix_(sel, sel)]


def A_at(base_net, ports_pair, x, var_links, k):
    """
    Compute the 2x2 scattering block matrix A for a given phase configuration.

    This is a convenience function that:
    1. Applies phase perturbations to the network
    2. Computes the external scattering matrix
    3. Extracts the 2x2 port block

    Parameters
    ----------
    base_net : Network
        The base unperturbed network
    ports_pair : tuple of int
        Pair of external port indices (p, q)
    x : array_like
        Phase configuration vector (radians)
    var_links : list of int
        List of internal link IDs corresponding to phase vector x
    k : float
        Wavenumber (1/m)

    Returns
    -------
    ndarray
        2x2 scattering submatrix A between the specified ports
    """
    net = apply_phases_generic(base_net, x, var_links, k)
    S = See(net, k)
    return A_block2(S, ports_pair)


def eigenvalues_2x2(A: np.ndarray) -> np.ndarray:
    """
    Compute eigenvalues of a 2x2 matrix.

    Parameters
    ----------
    A : ndarray
        2x2 complex matrix

    Returns
    -------
    ndarray
        Array of 2 eigenvalues
    """
    return np.asarray(np.linalg.eigvals(A), dtype=complex)


def discriminant_2x2(A: np.ndarray) -> complex:
    """
    Compute the discriminant of a 2x2 matrix.

    The discriminant is defined as:
        Delta = tr(A)^2 - 4*det(A)

    The eigenvalues are:
        lambda_+/- = (tr +/- sqrt(Delta)) / 2

    An exceptional point (EP) occurs when Delta = 0, causing eigenvalues to coalesce.

    Parameters
    ----------
    A : ndarray
        2x2 complex matrix

    Returns
    -------
    complex
        Discriminant Delta = tr^2 - 4*det
    """
    tr = A[0, 0] + A[1, 1]
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    return tr * tr - 4.0 * det


def phase_rigidity_min(A: np.ndarray) -> float:
    """
    Calculate minimum phase rigidity from left and right eigenvectors.

    Phase rigidity quantifies the non-orthogonality of eigenvectors and is
    defined as:
        r_j = |<L_j|R_j>| / (||L_j|| * ||R_j||)

    where R_j are right eigenvectors and L_j are left eigenvectors.
    Returns the minimum over all eigenvector pairs.

    Parameters
    ----------
    A : ndarray
        2x2 complex matrix

    Returns
    -------
    float
        Minimum phase rigidity (0 at exceptional points, 1 for normal modes)
    """
    # Compute right eigenvectors
    evals, R = np.linalg.eig(A)

    # Compute left eigenvectors (eigenvectors of A^H, the conjugate transpose)
    evals_L, Lcols = np.linalg.eig(A.conj().T)

    # Match left eigenvectors to right eigenvectors
    L = np.zeros_like(R, dtype=complex)
    for j, lam in enumerate(evals):
        idx = int(np.argmin(np.abs(evals_L - lam.conjugate())))
        L[:, j] = Lcols[:, idx]

    # Compute phase rigidity for each eigenvector pair
    r_list = []
    for j in range(2):
        Rj = R[:, j]
        Lj = L[:, j]
        num = abs(np.vdot(Lj, Rj))
        denom = math.sqrt(
            max(np.vdot(Rj, Rj).real, 1e-30) * max(np.vdot(Lj, Lj).real, 1e-30)
        )
        r_list.append(float(num / denom))

    return float(min(r_list))


def scan_tuning_vector(base_net, ports_pair: Tuple[int, int], x_star: np.ndarray,
                       var_links: List[int], tuning_vector: dict, t_values: np.ndarray, k: float) -> dict:
    """
    Scan eigenvalue splitting along a custom tuning vector direction.

    This function computes eigenvalues and phase rigidity as a function of scalar
    parameter t, where multiple links are tuned simultaneously according to the
    tuning vector.

    The tuning vector can specify ANY internal link (0-7).
    Links not in var_links start at phase 0, while links in var_links start at x_star.

    Parameters
    ----------
    base_net : Network
        Base network structure
    ports_pair : tuple
        Port pair for scattering matrix block
    x_star : ndarray
        Reference phase configuration (EP location) for var_links only
    var_links : list
        List of variable link indices that were tuned to reach EP
    tuning_vector : dict
        Tuning specification with keys:
        - 'name': str, descriptive name
        - 'links': dict mapping link_index -> coefficient (can include any link 0-7)
    t_values : ndarray
        Array of scalar parameter values to scan
    k : float
        Wavenumber

    Returns
    -------
    dict
        Dictionary with keys:
        - 't': parameter values
        - 'eigenvalues': array of shape (N, 2) with eigenvalue pairs
        - 'lambda0': eigenvalue sheet 0
        - 'lambda1': eigenvalue sheet 1
        - 'gap': eigenvalue splitting |lambda1 - lambda0|
        - 'rmin': phase rigidity values
        - 'tuning_vector': the input tuning vector dict
        - 'scan_result': ScanResult object for visualization
    """

    n_t = len(t_values)
    eigenvalues = np.zeros((n_t, 2), dtype=complex)

    # Determine all internal links in the network (0-7 for this network)
    # We'll work with all 8 internal links
    all_links = list(range(8))

    # Also store phase rigidity
    rmin_values = np.zeros(n_t, dtype=float)

    for i, t in enumerate(t_values):
        # Build full phase vector for ALL internal links (8 links total)
        # Start with zeros for all links
        full_phases = np.zeros(8, dtype=float)

        # Set var_links to their x_star values (the EP working point)
        for j, link_idx in enumerate(var_links):
            full_phases[link_idx] = x_star[j]

        # Now apply tuning to any links specified in the tuning vector
        for link_idx, coeff in tuning_vector['links'].items():
            if 0 <= link_idx < 8:
                # Apply tuning: new_phase = base_phase + coeff * t
                full_phases[link_idx] = wrap_to_pi(full_phases[link_idx] + coeff * t)
            else:
                print(f"      Warning: Link {link_idx} out of range [0-7], skipping")

        # Compute eigenvalues and phase rigidity at this configuration
        # Apply phases to all links
        net = apply_phases_generic(base_net, full_phases, all_links, k)
        S = See(net, k)
        A = A_block2(S, ports_pair)
        eigs = eigenvalues_2x2(A)
        eigenvalues[i] = eigs
        rmin_values[i] = phase_rigidity_min(A)

    # Track eigenvalue sheets for continuity
    # Import here to avoid circular dependency
    from .riemann import track_two_sheets_1d, ScanResult

    lambda0, lambda1 = track_two_sheets_1d(eigenvalues)

    # Compute eigenvalue gap
    gap = np.abs(lambda1 - lambda0)

    # Create ScanResult object for compatibility with visualization functions
    result = ScanResult(
        t=t_values,
        lam_minus=lambda0,
        lam_plus=lambda1,
        rmin=rmin_values
    )

    return {
        't': t_values,
        'eigenvalues': eigenvalues,
        'lambda0': lambda0,
        'lambda1': lambda1,
        'gap': gap,
        'rmin': rmin_values,
        'tuning_vector': tuning_vector,
        'scan_result': result  # ScanResult object for visualization
    }
