"""
Network construction and physics functions.

This module contains functions for building photonic network structures and
applying phase perturbations via refractive index modulation.

Links, nodes and ports are numbered from zero, as in the complex_network library.
The paper numbers them from one, so link 0 here is link 1 in the paper.
"""

import numpy as np
import math
import copy

from complex_network.networks import network_factory, network_perturbator as npert
from complex_network.components.link import Link
from complex_network.components.node import Node
from complex_network.networks.network_spec import NetworkSpec


def build_cross_8link_4port(target_r_um: float = 100.0, ext_scale: float = 1.10):
    """
    Build a cross network with 8 internal links and 4 ports.

    This creates a symmetric cross network structure with:
    - 4 link nodes at inscribed circle vertices (nodes 0-3)
    - 1 central node (node 4)
    - 4 external port nodes (nodes 5-8)
    - 8 internal links: 4 outer ring + 4 cross links (links 0-7)
    - 4 external links connecting ports to link nodes (links 8-11)

    Parameters
    ----------
    target_r_um : float, optional
        Inscribed radius in micrometers, default 100.0
    ext_scale : float, optional
        Scale factor for external port distance, default 1.10

    Returns
    -------
    net : Network
        The constructed network object
    r_inscribed : float
        The inscribed radius in meters
    """
    r_inscribed = float(target_r_um) * 1e-6  # Convert um to meters
    num_edge = 4

    # Create node positions: inscribed circle vertices
    th = np.linspace(0, 2*np.pi, num_edge, endpoint=False)
    Ix = r_inscribed * np.cos(th)
    Iy = r_inscribed * np.sin(th)

    # External port positions
    Ex = (float(ext_scale) * r_inscribed) * np.cos(th)
    Ey = (float(ext_scale) * r_inscribed) * np.sin(th)

    # Build node dictionary
    node_dict = {}

    # Internal link nodes (0-3)
    for i in range(num_edge):
        node_dict[i] = Node(i, "internal", (float(Ix[i]), float(Iy[i])))

    # Central node (4)
    node_dict[4] = Node(4, "internal", (0.0, 0.0))

    # External port nodes (5-8)
    for i in range(num_edge):
        node_dict[5 + i] = Node(5 + i, "external", (float(Ex[i]), float(Ey[i])))

    # Build link dictionary
    link_dict = {}

    # Internal links (0-7):
    # - 4 outer ring links (0-3)
    # - 4 cross links to center (4-7)
    internal_pairs = [
        (0, 1),  # Link 0: outer ring
        (1, 2),  # Link 1: outer ring
        (2, 3),  # Link 2: outer ring
        (3, 0),  # Link 3: outer ring
        (0, 4),  # Link 4: to center
        (4, 2),  # Link 5: to center
        (1, 4),  # Link 6: to center
        (4, 3),  # Link 7: to center
    ]

    lid = 0
    for (a, b) in internal_pairs:
        link_dict[lid] = Link(lid, "internal", (a, b))
        lid += 1

    # External links (8-11): connecting ports to link nodes
    for i in range(num_edge):
        link_dict[lid] = Link(lid, "external", (5 + i, i))
        lid += 1

    # Create network specification
    spec = NetworkSpec(
        network_type="custom",
        node_dict=node_dict,
        link_dict=link_dict,
        network_shape=None,
        network_size=r_inscribed,
        node_S_mat_type="neumann",
    )

    net = network_factory.generate_network(spec)
    return net, r_inscribed


def wrap_to_pi(x):
    """
    Wrap angle to the range [-pi, pi].

    Parameters
    ----------
    x : float
        Angle in radians

    Returns
    -------
    float
        Wrapped angle in the range [-pi, pi]
    """
    return (x + math.pi) % (2 * math.pi) - math.pi


def wrap_vec_to_pi(v):
    """
    Vectorized version of wrap_to_pi.

    Parameters
    ----------
    v : array_like
        Array of angles in radians

    Returns
    -------
    ndarray
        Array of wrapped angles in the range [-pi, pi]
    """
    v = np.asarray(v)
    return (v + np.pi) % (2 * np.pi) - np.pi


def inject_phase_lossless(net, link_index: int, w: float, k: float):
    """
    Inject a phase shift on a link via refractive index perturbation.

    The phase shift is achieved by modifying the refractive index:
        w = k * dn * L  =>  dn = w / (k * L)

    where L is the link length and k is the wavenumber.

    Parameters
    ----------
    net : Network
        The network to perturb
    link_index : int
        Index of the link to perturb
    w : float
        Phase shift to inject (radians)
    k : float
        Wavenumber (1/m)

    Returns
    -------
    Network
        Network with perturbed link (deep copy if w != 0)
    """
    w = float(w)
    if abs(w) < 1e-16:
        return net

    P = npert.NetworkPerturbator(net)
    L = float(net.get_link(link_index).length)
    dn = w / (float(k) * L)
    return P.perturb_link_n(link_index, dn)


def apply_phases_generic(base_net, phases, var_links, k):
    """
    Apply phase shifts to multiple links in the network.

    This creates a perturbed version of the network with phase shifts applied
    to the specified links. All phase values are wrapped to [-pi, pi] before
    application.

    Parameters
    ----------
    base_net : Network
        The base unperturbed network
    phases : array_like
        Array of length len(var_links) containing phase values (radians)
    var_links : list of int
        List of internal link IDs to perturb (e.g., [0, 1, 2, 4])
    k : float
        Wavenumber (1/m)

    Returns
    -------
    Network
        Network with all specified phase perturbations applied
    """
    net = copy.deepcopy(base_net)

    for phase, lid in zip(np.asarray(phases, float), var_links):
        phase = wrap_to_pi(float(phase))
        if abs(phase) < 1e-16:
            continue
        net = inject_phase_lossless(net, int(lid), phase, k)

    return net
