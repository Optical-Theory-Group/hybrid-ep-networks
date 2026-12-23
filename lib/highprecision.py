"""
Extended-precision evaluation of the complex_network scattering matrix. It takes a 
network built by the library (lib.network.build_cross_8link_4port) and evaluates 

    S_ee = P_ei (1 - S_ii P_ii)^-1 S_ii P_ie   

with mpmath instead of double precision. The node scattering matrices, the channel
ordering and the port ordering are read from the library's network object. The only
thing computed here is the propagation factor of each link,

    exp[i (n k0 L + w)]

to as many digits as requested, where L is the link length from the exact geometry of
the cross network (rebuilt with the formulas of build_cross_8link_4port) and w is the
added phase.

"""

from __future__ import annotations

import json
import sys

import mpmath as mp
import numpy as np

from .network import build_cross_8link_4port, apply_phases_generic
from .eigenanalysis import scan_tuning_vector
from .riemann import track_two_sheets_1d, ScanResult

# Design parameters of the cross network, as decimal strings so that they are exact
WAVELENGTH = "600e-9"  # Vacuum wavelength [m]
TARGET_R_UM = "100"  # Radius of the circle carrying nodes 0-3 [um]
EXT_SCALE = "1.10"  # External nodes sit at EXT_SCALE * radius


# ----------------------------------------------------------------------------
# Exact geometry and propagation factors
# ----------------------------------------------------------------------------

def exact_link_lengths(net, target_r_um=TARGET_R_UM, ext_scale=EXT_SCALE):
    """
    Compute the length of every link of the cross network at the current mpmath precision.

    The node positions are rebuilt with the formulas of lib.network.build_cross_8link_4port.

    Parameters
    ----------
    net : Network
        Network built by lib.network.build_cross_8link_4port
    target_r_um : str, optional
        Radius of the circle carrying nodes 0-3 [um], default TARGET_R_UM
    ext_scale : str, optional
        External nodes sit at ext_scale * radius, default EXT_SCALE

    Returns
    -------
    dict
        Mapping link index -> length [m] (mpmath number)

    """
    r = mp.mpf(target_r_um) / 10 ** 6
    scale = mp.mpf(ext_scale)

    # Node positions: nodes 0-3 on the circle, node 4 at the center, nodes 5-8 outside
    position = {4: (mp.mpf(0), mp.mpf(0))}
    for i in range(4):
        angle = 2 * mp.pi * i / 4
        position[i] = (r * mp.cos(angle), r * mp.sin(angle))
        position[5 + i] = (scale * r * mp.cos(angle), scale * r * mp.sin(angle))

    # Link lengths
    lengths = {}
    for link in net.links:
        a, b = link.node_indices
        length = mp.sqrt((position[a][0] - position[b][0]) ** 2
                         + (position[a][1] - position[b][1]) ** 2)
        lengths[link.index] = length

    return lengths


def exact_thermal_direction(net):
    """
    Compute the thermal drift direction v = L/|L| from the exact link lengths.

    Parameters
    ----------
    net : Network
        Network built by lib.network.build_cross_8link_4port

    Returns
    -------
    dict
        Mapping internal link index -> component of v (mpmath number)
    """
    internal = sorted(link.index for link in net.internal_links)
    lengths = exact_link_lengths(net)
    norm = mp.sqrt(sum(lengths[l] ** 2 for l in internal))
    return {l: lengths[l] / norm for l in internal}


def exact_link_factors(net, added_phase, k, wavelength=WAVELENGTH):
    """
    Compute the propagation factor exp[i (n k0 L + w)] of every link.

    The factors are computed at the current mpmath precision. 

    Parameters
    ----------
    net : Network
        Network built by lib.network.build_cross_8link_4port
    added_phase : dict
        Mapping internal link index -> added phase w (mpmath number, real or complex);
        links not listed have w = 0
    k : float
        Double-precision wavenumber used by network library (1/m). It is used to read
        the refractive index and to check that wavelength gives the same wavenumber.
    wavelength : str, optional
        Vacuum wavelength [m], default WAVELENGTH

    Returns
    -------
    dict
        Mapping link index -> propagation factor (mpmath number)
    """
    k0 = 2 * mp.pi / mp.mpf(wavelength)
    if abs(k0 - mp.mpf(float(k))) > mp.mpf(10) ** -12 * k0:
        raise ValueError("the wavelength given here and the wavenumber k do not agree")

    lengths = exact_link_lengths(net)

    factors = {}
    for link in net.links:
        n = mp.mpf(float(np.real(link.n(float(k))))) + mp.mpf(float(np.real(link.Dn)))
        w = added_phase.get(link.index, 0) if link.link_type == "internal" else 0
        factors[link.index] = mp.exp(1j * (n * k0 * lengths[link.index] + w))

    return factors


# ----------------------------------------------------------------------------
# Scattering matrix
# ----------------------------------------------------------------------------

def scattering_columns(net, factors, k, columns):
    """
    Compute columns of S_ee = P_ei (1 - S_ii P_ii)^-1 S_ii P_ie for given link factors.

    This mirrors Network.get_S_ii, get_P_ii, get_P_ei and get_S_ee but using mpmath arithmetic.

    Parameters
    ----------
    net : Network
        Network built by lib.network.build_cross_8link_4port
    factors : dict
        Mapping link index -> propagation factor
    k : float
        Wavenumber (1/m)
    columns : iterable of int
        External columns to compute

    Returns
    -------
    dict
        Mapping column -> mp.matrix of shape (n_ports, 1)
    """
    dim = net.internal_vector_length
    n_ext = net.external_vector_length

    # Node scattering matrices from the library
    s_ii = mp.matrix(np.asarray(net.get_S_ii(float(k))).tolist())

    # Propagation between internal channels
    p_ii = mp.matrix(dim, dim)
    for link in net.internal_links:
        one, two = link.node_indices
        row = net.internal_scattering_map[(one, two)]
        col = net.internal_scattering_map[(two, one)]
        p_ii[row, col] = factors[link.index]
        p_ii[col, row] = factors[link.index]

    # Propagation from internal channels to the ports
    p_ei = mp.matrix(n_ext, dim)
    for link in net.external_links:
        one, two = link.node_indices
        row = net.external_scattering_map[two]
        col = net.internal_scattering_map[(one, two)]
        p_ei[row, col] = factors[link.index]

    # Solve (1 - S_ii P_ii) x = S_ii P_ie for each requested column
    bracket = mp.eye(dim) - s_ii * p_ii
    rhs = s_ii * p_ei.T
    return {q: p_ei * mp.lu_solve(bracket, rhs[:, q]) for q in columns}


def block_exact(net, ports_pair, added_phase, k):
    """
    Compute the 2x2 block of S_ee for the two observed ports.

    Extended-precision version of lib.eigenanalysis.A_block2.

    Parameters
    ----------
    net : Network
        Network built by lib.network.build_cross_8link_4port
    ports_pair : tuple of int
        Pair of observed ports (p, q)
    added_phase : dict
        Mapping internal link index -> added phase w
    k : float
        Wavenumber (1/m)

    Returns
    -------
    mp.matrix
        2x2 block S_ee[[p, q], [p, q]]
    """
    cols = scattering_columns(net, exact_link_factors(net, added_phase, k), k, ports_pair)
    return mp.matrix([[cols[q][p] for q in ports_pair] for p in ports_pair])


def _block_along(net, ports_pair, base, direction, t, k):
    """
    Compute the 2x2 block of S_ee at the phases base + t * direction.

    Parameters
    ----------
    net : Network
        Network built by lib.network.build_cross_8link_4port
    ports_pair : tuple of int
        Pair of observed ports (p, q)
    base : dict
        Mapping link index -> phase at t = 0; links not listed start at phase 0
    direction : dict
        Mapping internal link index -> coefficient of t
    t : mpmath number
        Scalar parameter (may be complex)
    k : float
        Wavenumber (1/m)

    Returns
    -------
    mp.matrix
        2x2 block S_ee[[p, q], [p, q]]
    """
    phases = {l: base.get(l, mp.mpf(0)) + direction[l] * t for l in direction}
    return block_exact(net, ports_pair, phases, k)


# ----------------------------------------------------------------------------
# Discriminant
# ----------------------------------------------------------------------------

def discriminant_mp(a):
    """
    Compute the discriminant Delta = tr^2 - 4*det of a 2x2 matrix in mpmath.

    Parameters
    ----------
    a : mp.matrix
        2x2 complex matrix

    Returns
    -------
    mpc
        Discriminant Delta
    """
    tr = a[0, 0] + a[1, 1]
    return tr * tr - 4 * (a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0])


def discriminant_taylor_coefficients(net, ports_pair, base, direction, k, order: int = 3,
                                     radius="1e-3", samples: int = 32):
    """
    Compute the Taylor coefficients of the discriminant along base + t * direction.

    The coefficients are obtained with the trapezoidal rule on the circle |t| = radius
    in the complex t-plane.

    Parameters
    ----------
    net : Network
        Network built by lib.network.build_cross_8link_4port
    ports_pair : tuple of int
        Pair of observed ports
    base : dict
        Mapping link index -> phase at t = 0; links not listed start at phase 0
    direction : dict
        Mapping internal link index -> coefficient of t
    k : float
        Wavenumber (1/m)
    order : int, optional
        Highest order of the coefficients, default 3
    radius : str, optional
        Radius of the circle, default "1e-3"
    samples : int, optional
        Number of points on the circle, default 32

    Returns
    -------
    list
        Taylor coefficients c_0 ... c_order (mpmath numbers); the n-th derivative of
        Delta along the direction is n! * c_n
    """
    radius = mp.mpf(radius)

    # Sample Delta on the circle
    values = []
    for m in range(samples):
        t = radius * mp.expjpi(mp.mpf(2 * m) / samples)
        values.append(discriminant_mp(_block_along(net, ports_pair, base, direction, t, k)))

    # Discrete Fourier transform of the samples
    return [sum(values[m] * mp.expjpi(-mp.mpf(2 * n * m) / samples) for m in range(samples))
            / (samples * radius ** n)
            for n in range(order + 1)]


# ----------------------------------------------------------------------------
# Eigenvalues and phase rigidity
# ----------------------------------------------------------------------------

def eigenvalues_2x2_mp(a):
    """
    Compute the eigenvalues of a 2x2 matrix in mpmath.

    Parameters
    ----------
    a : mp.matrix
        2x2 complex matrix

    Returns
    -------
    tuple
        ((tr - sqrt(Delta)) / 2, (tr + sqrt(Delta)) / 2)
    """
    tr = a[0, 0] + a[1, 1]
    root = mp.sqrt(discriminant_mp(a))
    return (tr - root) / 2, (tr + root) / 2


def phase_rigidity_min_mp(a):
    """
    Calculate the minimum phase rigidity in mpmath.

    Extended-precision version of lib.eigenanalysis.phase_rigidity_min:

    Parameters
    ----------
    a : mp.matrix
        2x2 complex matrix

    Returns
    -------
    mpf
        Minimum phase rigidity over the two eigenvector pairs
    """
    # Right eigenvectors, and eigenvectors of the conjugate transpose
    values, right = mp.eig(a)
    values_left, left = mp.eig(a.H)

    rigidity = []
    for j in range(2):
        # Match the left eigenvector through its eigenvalue
        idx = min(range(2), key=lambda m: abs(values_left[m] - mp.conj(values[j])))

        overlap = sum(mp.conj(left[i, idx]) * right[i, j] for i in range(2))
        norm_r = mp.sqrt(sum(abs(right[i, j]) ** 2 for i in range(2)))
        norm_l = mp.sqrt(sum(abs(left[i, idx]) ** 2 for i in range(2)))
        rigidity.append(abs(overlap) / (norm_r * norm_l))

    return min(rigidity)


# ----------------------------------------------------------------------------
# Scan along a tuning vector
# ----------------------------------------------------------------------------

def _tuning_direction(net, tuning_vector):
    """
    Get the coefficients of a tuning vector for the eight internal links using mpmath.

    Parameters
    ----------
    net : Network
        Network built by lib.network.build_cross_8link_4port
    tuning_vector : dict
        Tuning vector with key 'links': dict mapping link index -> coefficient

    Returns
    -------
    dict
        Mapping internal link index -> coefficient (mpmath number)
    """
    internal = sorted(link.index for link in net.internal_links)
    coeff = {l: float(tuning_vector["links"].get(l, 0.0)) for l in internal}

    # Use the exact thermal drift direction if the tuning vector is proportional to it
    unit = exact_thermal_direction(net)
    scale = sum(coeff[l] * float(unit[l]) for l in internal)
    if scale != 0.0 and all(abs(coeff[l] - scale * float(unit[l])) < 1e-12 for l in internal):
        return {l: mp.mpf(scale) * unit[l] for l in internal}
    return {l: mp.mpf(coeff[l]) for l in internal}


def scan_direction_hp(net, ports_pair, base, direction, t_values, k, dps: int = 50):
    """
    Scan the eigenvalues, splitting and phase rigidity along base + t * direction.

    Parameters
    ----------
    net : Network
        Network built by lib.network.build_cross_8link_4port
    ports_pair : tuple of int
        Pair of observed ports
    base : dict
        Mapping link index -> phase at t = 0; links not listed start at phase 0
    direction : dict
        Mapping internal link index -> coefficient of t
    t_values : array_like
        Values of the scalar parameter t
    k : float
        Wavenumber (1/m)
    dps : int, optional
        Decimal digits of the evaluation, default 50

    Returns
    -------
    eigenvalues : ndarray
        Eigenvalue pairs, shape (N, 2)
    gap : ndarray
        Eigenvalue splitting |lambda+ - lambda-|, shape (N,)
    rmin : ndarray
        Minimum phase rigidity, shape (N,)
    """
    t_values = np.asarray(t_values, dtype=float)
    eigenvalues = np.zeros((len(t_values), 2), dtype=complex)
    gap = np.zeros(len(t_values))
    rmin = np.zeros(len(t_values))

    with mp.workdps(dps):
        for i, t in enumerate(t_values):
            a = _block_along(net, ports_pair, base, direction, mp.mpf(float(t)), k)
            low, high = eigenvalues_2x2_mp(a)
            eigenvalues[i] = complex(low), complex(high)
            gap[i] = float(abs(high - low))
            rmin[i] = float(phase_rigidity_min_mp(a))

    return eigenvalues, gap, rmin


def scan_tuning_vector_hp(base_net, ports_pair, x_star_hp, var_links, tuning_vector, t_values,
                          k, dps: int = 50):
    """
    Scan eigenvalue splitting along a tuning vector in extended precision.

    This is lib.eigenanalysis.scan_tuning_vector evaluated with mpmath. The arguments
    and return value are the same as the library routine, except that the operating
    point x_star_hp is given as decimal strings. Links outside var_links start at
    phase 0; the tuning vector may act on any internal link.

    Parameters
    ----------
    base_net : Network
        Base network structure
    ports_pair : tuple of int
        Port pair for scattering matrix block
    x_star_hp : list of str
        Operating point as decimal strings, one per link in var_links
    var_links : list of int
        Links tuned to reach the EP
    tuning_vector : dict
        Tuning specification with keys:
        - 'name': str, descriptive name
        - 'links': dict mapping link_index -> coefficient (can include any link 0-7)
    t_values : ndarray
        Array of scalar parameter values to scan
    k : float
        Wavenumber (1/m)
    dps : int, optional
        Decimal digits of the evaluation, default 50

    Returns
    -------
    dict
        Same keys as lib.eigenanalysis.scan_tuning_vector: 't', 'eigenvalues',
        'lambda0', 'lambda1', 'gap', 'rmin', 'tuning_vector' and 'scan_result'
    """
    t_values = np.asarray(t_values, dtype=float)

    # Operating point (links outside var_links start at 0) and scan direction
    with mp.workdps(dps):
        base = {int(l): mp.mpf(x) for l, x in zip(var_links, x_star_hp)}
        direction = _tuning_direction(base_net, tuning_vector)

    eigenvalues, gap, rmin = scan_direction_hp(base_net, ports_pair, base, direction,
                                               t_values, k, dps)

    # Track eigenvalue sheets for continuity
    lambda0, lambda1 = track_two_sheets_1d(eigenvalues)

    return {
        "t": t_values,
        "eigenvalues": eigenvalues,
        "lambda0": lambda0,
        "lambda1": lambda1,
        "gap": gap,
        "rmin": rmin,
        "tuning_vector": tuning_vector,
        "scan_result": ScanResult(t=t_values, lam_minus=lambda0, lam_plus=lambda1, rmin=rmin),
    }


# ----------------------------------------------------------------------------
# Checks against the network library
# ----------------------------------------------------------------------------

def check_assembly_against_library(base_net, k, trials: int = 5, seed: int = 0):
    """
    Sanity check: Compare the assembly of S_ee used here with the library's get_S_ee.

    For random phases the library builds the perturbed network. Its double-precision
    link factors link.get_S(k)[0, 1] are passed through scattering_columns and the
    result is compared with get_S_ee. 

    Parameters
    ----------
    base_net : Network
        Base network structure
    k : float
        Wavenumber (1/m)
    trials : int, optional
        Number of random phase settings, default 5
    seed : int, optional
        Seed of the random phases, default 0

    Returns
    -------
    float
        Largest |S - get_S_ee| over all trials
    """
    rng = np.random.default_rng(seed)
    internal = sorted(link.index for link in base_net.internal_links)
    n_ext = base_net.external_vector_length

    worst = 0.0
    with mp.workdps(30):
        for _ in range(trials):
            # Random phases on all internal links, applied by the library
            net = apply_phases_generic(base_net, rng.uniform(-np.pi, np.pi, len(internal)),
                                       internal, k)

            # The library link factors found through the assembly used here
            factors = {link.index: mp.mpc(complex(link.get_S(k)[0, 1])) for link in net.links}
            cols = scattering_columns(net, factors, k, range(n_ext))
            s_here = np.array([[complex(cols[q][p]) for q in range(n_ext)]
                               for p in range(n_ext)])

            worst = max(worst, float(np.abs(s_here - np.asarray(net.get_S_ee(k))).max()))

    return worst


def verify_operating_point(base_net, ports_pair, x_star_hp, var_links, k, dps: int = 50,
                           radius="1e-3", samples: int = 32):
    """
    Evaluate the discriminant and its derivatives along the thermal drift direction.

    Parameters
    ----------
    base_net : Network
        Base network structure
    ports_pair : tuple of int
        Pair of observed ports
    x_star_hp : list of str
        Operating point as decimal strings, one per link in var_links
    var_links : list of int
        Links that were tuned to reach the EP
    k : float
        Wavenumber (1/m)
    dps : int, optional
        Decimal digits of the evaluation, default 50
    radius : str, optional
        Radius of the circle, default "1e-3"
    samples : int, optional
        Number of points on the circle, default 32

    Returns
    -------
    derivs : list of float
        |Delta|, |D Delta|, |D^2 Delta| and |D^3 Delta| along the thermal direction
    a0 : mp.matrix
        The 2x2 block at the operating point
    """
    with mp.workdps(dps + 25):
        # Operating point and thermal drift direction
        base = {int(l): mp.mpf(x) for l, x in zip(var_links, x_star_hp)}
        direction = exact_thermal_direction(base_net)

        # Derivatives n! * c_n from the Taylor coefficients c_n of Delta
        coeffs = discriminant_taylor_coefficients(base_net, ports_pair, base, direction, k,
                                                  order=3, radius=radius, samples=samples)
        derivs = [mp.factorial(n) * c for n, c in enumerate(coeffs)]

        a0 = block_exact(base_net, ports_pair, base, k)
        return [float(abs(d)) for d in derivs], a0


# ----------------------------------------------------------------------------
# Main Execution
# ----------------------------------------------------------------------------

def main(argv=None):
    """
    Run the checks against the library for an operating point.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; the first one, if given, is the configuration file
        (default ./configs/ep3_tempdrift_suppress_result.json)

    Returns
    -------
    int
        Exit code (0 on success)
    """
    argv = sys.argv[1:] if argv is None else argv
    config_file = argv[0] if argv else "./configs/ep3_tempdrift_suppress_result.json"

    # Load EP configuration from JSON
    with open(config_file) as fh:
        data = json.load(fh)

    # Build base network
    k = 2 * np.pi / float(WAVELENGTH)
    ports_pair = tuple(data["ports_pair"])
    var_links = list(data["var_links"])
    base_net, _ = build_cross_8link_4port(target_r_um=float(TARGET_R_UM),
                                          ext_scale=float(EXT_SCALE))

    # 1. Assembly against the library
    print("1. Assembly against the library, using the library link factors")
    worst = check_assembly_against_library(base_net, k)
    print(f"   largest |S - get_S_ee| over 5 random phase settings: {worst:.1e}")

    # 2. Operating point
    print("2. Operating point, from the 50-digit phases")
    derivs, a0 = verify_operating_point(base_net, ports_pair, data["phases_hp"], var_links, k)

    with mp.workdps(50):
        low, high = eigenvalues_2x2_mp(a0)
        mean = (low + high) / 2
        dev = a0 - mean * mp.eye(2)
        sigma = mp.svd_c(dev, compute_uv=False)
        
        print(f"  lambda_EP = {complex(mean):.10f}"
              f"  sigma_max(A - lambda I) = {float(sigma[0]):.10f}")
        print(f"  |Delta| = {derivs[0]:.1e}   |D Delta| = {derivs[1]:.1e}"
              f"  |D^2 Delta| = {derivs[2]:.1e}   |D^3 Delta| = {derivs[3]:.4f}"
              f"  (derivatives along the thermal drift direction)")

    # 3. Scans along the signal and thermal directions
    print("3. Do parameter scans")
    grid = np.logspace(-8, -2, 25)
    signal_link = int(data.get("signal_link", 2))
    vectors = [
        {"name": f"link_{signal_link}", "links": {signal_link: 1.0}},
        {"name": "thermal",
         "links": {link.index: float(link.length) for link in base_net.internal_links}},
    ]

    norm = np.sqrt(sum(v * v for v in vectors[1]["links"].values()))
    vectors[1]["links"] = {l: v / norm for l, v in vectors[1]["links"].items()}
    x_star = np.array(data["phases"], dtype=float)

    for tv in vectors:
        exact = scan_tuning_vector_hp(base_net, ports_pair, data["phases_hp"], var_links, tv,
                                      grid, k)
        library = scan_tuning_vector(base_net, ports_pair, x_star, var_links, tv, grid, k)
        slope = np.polyfit(np.log10(grid), np.log10(exact["gap"]), 1)[0]

        print(f"   {tv['name']}: fitted slope of the exact gap {slope:.4f}")
        print(f"   {'t':>9} {'gap, exact':>13} {'gap, library':>13} "
              f"{'rigidity, exact':>16} {'rigidity, library':>18}")
        for i in range(0, len(grid), 4):
            print(f"   {grid[i]:>9.1e} {exact['gap'][i]:>13.4e} {library['gap'][i]:>13.4e} "
                  f"{exact['rmin'][i]:>16.4e} {library['rmin'][i]:>18.4e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
