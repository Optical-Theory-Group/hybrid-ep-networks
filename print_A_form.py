#!/usr/bin/env python3
"""
For every operating-point JSON file: build the network with the library, apply stored
phases, compute the 4x4 scattering matrix, extract the 2x2 block A of the observed ports
and print the form of A.

    python print_A_form.py                 # every config file in the configs folder
    python print_A_form.py FILE [FILE...]  # only these
    python print_A_form.py --show-S        # also print the full scattering matrix

A file counts as a config file if it has the keys ``var_links`` and ``phases``.  The
observed ports are read from ``ports_pair``.

See paper for the form of A and definitions.
  * g_plus = 0, g_minus != 0 :  exceptional point.  A = lam*I + (g_minus/2)*M_plus, the only
                                eigenvector is (1, i)/sqrt(2), and |g_minus| is the size of the
                                defective part, sigma_max(A - lam*I).
  * g_minus = 0, g_plus != 0 :  exceptional point with eigenvector (1, -i)/sqrt(2).
  * both zero                :  A = lam*I, a diabolic point (degenerate but not defective).
  * neither zero             :  two distinct eigenvalues.

Everything here is the library's double-precision evaluation, so a factor that is exactly
zero shows up as about 1e-12.

Requires numpy and the library (``complex_network`` and ``lib``).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

from lib.network import build_cross_8link_4port, apply_phases_generic, wrap_vec_to_pi
from lib.eigenanalysis import See, A_block2

CUR_DIR = os.path.dirname(os.path.abspath(__file__))

LAMBDA = 600e-9                # wavelength [m]
K0 = 2 * np.pi / LAMBDA        # wavenumber [1/m]
TARGET_R_UM = 100.0            # network radius [um]
EXT_SCALE = 1.10


def cfmt(z, digits=6):
    """A complex number as text; small values in scientific notation."""
    z = complex(z)
    if abs(z) < 1e-4:
        return f"{z.real:+.3e}{z.imag:+.3e}i"
    
    return f"{z.real:+.{digits}f}{z.imag:+.{digits}f}i"


def print_matrix(m, indent="      "):
    for row in np.atleast_2d(m):
        print(indent + "[ " + "   ".join(cfmt(x) for x in row) + " ]")


def describe(path, show_s=False, tol=1e-5):
    with open(path) as fh:
        data = json.load(fh)

    if not isinstance(data, dict) or "var_links" not in data or "phases" not in data:
        return False
    
    var_links = list(map(int, data["var_links"]))
    x_star = wrap_vec_to_pi(np.array(data["phases"], float))
    ports_pair = tuple(map(int, data.get("ports_pair", [0, 1])))

    base_net, _ = build_cross_8link_4port(target_r_um=float(data.get("target_r_um", TARGET_R_UM)),
                                          ext_scale=float(data.get("ext_scale", EXT_SCALE)))
    net = apply_phases_generic(base_net, x_star, var_links, K0)
    S = See(net, K0)
    A = A_block2(S, ports_pair)

    lam = 0.5 * (A[0, 0] + A[1, 1])
    half_diff = 0.5 * (A[0, 0] - A[1, 1])
    b = 0.5 * (A[0, 1] + A[1, 0])
    
    g_plus, g_minus = half_diff + 1j * b, half_diff - 1j * b
    eigenvalues = np.linalg.eigvals(A)
    sigma = np.linalg.svd(A - lam * np.eye(2), compute_uv=False)

    print("=" * 78)
    print(os.path.basename(path))
    print(f"  kind: {data.get('kind', 'N/A')}")
    print(f"  ports {ports_pair}, programmable links {var_links}")
    print("  phases: " + ", ".join(f"{x:+.6f}" for x in x_star))

    if show_s:
        print(f"  S (unitarity error {np.abs(S.conj().T @ S - np.eye(len(S))).max():.1e}):")
        print_matrix(S)
    print("  A =")
    print_matrix(A)

    print("  Form:  A = lam*I + (g_minus/2)*[[1, i],[i, -1]] + (g_plus/2)*[[1, -i],[-i, -1]]")
    print(f"      lam     = {cfmt(lam)}     |lam|     = {abs(lam):.6f}")
    print(f"      g_plus  = {cfmt(g_plus)}     |g_plus|  = {abs(g_plus):.3e}")
    print(f"      g_minus = {cfmt(g_minus)}     |g_minus| = {abs(g_minus):.3e}")
    small = (abs(g_plus) < tol, abs(g_minus) < tol)

    if all(small):
        print(f"  -> Diabolic point: both factors vanish, so A = lam*I to within {max(abs(g_plus), abs(g_minus)):.1e}.")
        print("     A is degenerate but not defective.")
    elif any(small):
        sign, kept, name, matrix = (("+", g_minus, "g_minus", "[[1, i],[i, -1]]") if small[0]
                                    else ("-", g_plus, "g_plus", "[[1, -i],[-i, -1]]"))
        print(f"  -> Exceptional point: {'g_plus' if small[0] else 'g_minus'} vanishes, so")
        print(f"        A = ({cfmt(lam)}) * I  +  ({cfmt(kept / 2)}) * {matrix}")
        print(f"     Single eigenvector (1, {sign}i)/sqrt(2); defective part |{name}| = {abs(kept):.6f}.")
    else:
        root = np.sqrt(g_plus * g_minus)
        print(f"  -> Not degenerate: eigenvalues lam +- sqrt(g_plus*g_minus) = {cfmt(lam + root)}, {cfmt(lam - root)}.")
    
    print(f"  Checks: eigenvalues (numpy) {cfmt(eigenvalues[0])}, {cfmt(eigenvalues[1])}")
    print(f"          sigma(A - lam*I) = {sigma[0]:.6e}, {sigma[1]:.3e}    ||A|| = {np.linalg.norm(A, 2):.6f}"
          f"    |A12 - A21| = {abs(A[0, 1] - A[1, 0]):.1e}")
    
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description="Print the form of the 2x2 block A for each operating-point file.")

    parser.add_argument("files", nargs="*", help="config files (default: every *.json in the configs folder)")
    parser.add_argument("--show-S", action="store_true", help="also print the 4x4 scattering matrix")
    parser.add_argument("--tol", type=float, default=1e-5, help="a factor below this counts as zero (default 1e-5)")
    args = parser.parse_args(argv)

    files = args.files or sorted(glob.glob(os.path.join(CUR_DIR, "configs", "*.json")))
    skipped = [os.path.basename(f) for f in files if not describe(f, show_s=args.show_S, tol=args.tol)]

    print("=" * 78)
    if skipped:
        print("Not config files (no 'var_links' and 'phases'), skipped: " + ", ".join(skipped))

    return 0


if __name__ == "__main__":
    sys.exit(main())
