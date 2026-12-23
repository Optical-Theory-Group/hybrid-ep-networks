#!/usr/bin/env python3
"""
Generate Figure 4b .

This script computes the eigenvalue splitting and the phase rigidity at the EP of the
third example for non uniform thermal drift. We consider

    theta(t) = theta* + t * (v + eta * u)

where v = L/|L| is the thermal direction and u is a unit vector. The direction
v + eta * u is not renormalized. Two choices of u are scanned:
- link2: the unit vector on link 2 (the signal link)
- gradient: a linear temperature gradient along x, with u_l proportional to L_l * xbar_l,
  where xbar_l is the x-coordinate of the midpoint of link l

Curves are evaluated in 50-digit arithmetic with lib.highprecision

Outputs:
- datafiles/misalignment_scan.npz, datafiles/misalignment_scan.csv (raw data)
- output/figure4b_misalignment_scan_link2.png/.svg,
  output/figure4b_misalignment_scan_gradient.png/.svg

Usage:
    python generate_figure4b.py
    python generate_figure4b.py --replot    # redraw the plots from the saved .npz only
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

from lib.network import build_cross_8link_4port
from lib.highprecision import (WAVELENGTH, TARGET_R_UM, EXT_SCALE, exact_link_lengths,
                               exact_thermal_direction, discriminant_taylor_coefficients,
                               scan_direction_hp)


# ----------------------------------------------------------------------------
# Simulation Parameters
# ----------------------------------------------------------------------------

# Output and cache directories
OUT_DIR = "./output/"
CACHE_DIR = "./datafiles/"

# EP configuration file
CONFIG_FILE = "./configs/ep3_tempdrift_suppress_result.json"

SIGNAL_LINK = 2  # Link that carries the signal (the generic, square-root direction)
ETAS = ["0", "1e-8", "1e-6", "1e-4", "1e-2"]  # Values of eta, as decimal strings (exact)
T_VALUES = np.logspace(-8, -1, 71)  # Scalar parameter t (10 points per decade)
DPS = 50  # Decimal digits of the mpmath evaluation


# ----------------------------------------------------------------------------
# Plot Configuration
# ----------------------------------------------------------------------------
X_LIMITS = (1e-8, 1e-2)  # x-range of the splitting plot
Y_LIMITS = (1.5e-12, 1.5)  # Left-axis limits

COLORS = ["#7570b3", "#d95f02", "#1b9e77", "#e7298a", "#66a61e"]


# ----------------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------------

def gradient_direction(net, links):
    """
    Compute the direction u of a linear temperature gradient along x.

    The component on link l is proportional to L_l * xbar_l, where xbar_l is the
    x-coordinate of the midpoint of the link. The vector is normalized to unit length.

    Parameters
    ----------
    net : Network
        The base network
    links : list of int
        Internal link indices

    Returns
    -------
    dict
        Mapping link index -> component of u (mpmath number)
    """
    lengths = exact_link_lengths(net)

    raw = {}
    for l in links:
        a, b = net.get_link(l).node_indices
        xbar = (mp.mpf(float(net.get_node(a).position[0]))
                + mp.mpf(float(net.get_node(b).position[0]))) / 2
        raw[l] = lengths[l] * xbar

    norm = mp.sqrt(sum(x * x for x in raw.values()))
    return {l: x / norm for l, x in raw.items()}


def format_max(x):
    """Format the largest entry of x for the comparison table ("no points" if x is empty)."""
    return f"{np.max(x):.1e}" if x.size else "no points"


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------

def plot_scans(t_values, splitting, d_u_abs, t_c):
    """
    Plot the eigenvalue splitting against t for each eta.

    One figure is made for each choice of u, styled like
    lib.visualization.plot_combined_loglog.

    Parameters
    ----------
    t_values : ndarray
        Values of the scalar parameter t
    splitting : dict
        Mapping name of u -> splitting, shape (len(ETAS), len(t_values))
    d_u_abs : dict
        Mapping name of u -> |D_u(Delta)|
    t_c : dict
        Mapping name of u -> predicted intersection t_c for each eta
    """

    os.makedirs(OUT_DIR, exist_ok=True)
    etas = np.array([float(e) for e in ETAS])

    for name in splitting:
        fig, ax = plt.subplots()

        for j, eta in enumerate(ETAS):
            # Computed splitting
            ax.plot(t_values, splitting[name][j], "-",
                    color=COLORS[j], lw=1.8, label=f"eta = {eta}")
            if j:
                # Square-root law below the intersection, and the predicted intersection
                ax.plot(t_values, np.sqrt(etas[j] * d_u_abs[name] * t_values), ":",
                        color=COLORS[j], lw=2.5, alpha=0.7)
                ax.plot([t_c[name][j]], [np.sqrt(etas[j] * d_u_abs[name] * t_c[name][j])], "o",
                        mfc="none", mec=COLORS[j], ms=8, mew=1.5)

        # Legend entries for the reference lines and the intersections
        ax.plot([], [], ":", color="gray", lw=2.5, alpha=0.7, label="|eta D_u(Delta) t|^(1/2)")
        ax.plot([], [], "o", mfc="none", mec="gray", ms=8, mew=1.5, label="predicted intersection t_c")

        ax.set_xscale("log", base=10)
        ax.set_yscale("log", base=10)
        ax.set_xlim(*X_LIMITS)
        ax.set_ylim(*Y_LIMITS)
        ax.set_xlabel(r'Parameter deviation $|\delta w|$ (rad)', fontsize=12)
        ax.set_ylabel(r'Eigenvalue splitting $|\lambda_- - \lambda_+|$', fontsize=12)
        ax.legend(loc='upper left', fontsize=10, title=f"u = {name}", title_fontsize=10)
        ax.grid(True, alpha=0.3, which='both')

        fig.savefig(os.path.join(OUT_DIR, f"figure4b_misalignment_scan_{name}.png"), dpi=300)
        fig.savefig(os.path.join(OUT_DIR, f"figure4b_misalignment_scan_{name}.svg"), dpi=300)
        plt.close(fig)


# ----------------------------------------------------------------------------
# Main Execution
# ----------------------------------------------------------------------------

def main():
    """Generate Figure 4b"""

    # Redraw the plots from the saved data only
    if "--replot" in sys.argv[1:]:
        saved = np.load(os.path.join(CACHE_DIR, "misalignment_scan.npz"))
        if not np.allclose(saved["eta"], [float(e) for e in ETAS]):
            raise ValueError("the saved data were computed for different eta values")

        names = ("link2", "gradient")
        plot_scans(saved["t"],
                   {n: saved[f"splitting_{n}"] for n in names},
                   {n: abs(complex(saved[f"D_u_Delta_{n}"])) for n in names},
                   {n: saved[f"t_c_{n}"] for n in names})
        print(f"redrew figure4b_misalignment_scan_link2 / _gradient as .png and .svg in {OUT_DIR}")

        return 0

    # Load EP configuration from JSON
    with open(CONFIG_FILE) as fh:
        data = json.load(fh)

    ports = tuple(int(p) for p in data["ports_pair"])

    # Build base network
    k = 2 * np.pi / float(WAVELENGTH)
    net, _ = build_cross_8link_4port(target_r_um=float(TARGET_R_UM), ext_scale=float(EXT_SCALE))
    links = sorted(link.index for link in net.internal_links)
    etas = np.array([float(e) for e in ETAS])

    with mp.workdps(DPS + 10):
        # Operating point and scan directions
        base = {l: mp.mpf(data["phases8_hp"][l]) for l in links}
        v = exact_thermal_direction(net)
        directions = {
            "link2": {l: mp.mpf(1 if l == SIGNAL_LINK else 0) for l in links},
            "gradient": gradient_direction(net, links),
        }

        print("v (thermal)  =", np.array([float(v[l]) for l in links]))
        for name, u in directions.items():
            print(f"u ({name:<8}) =", np.array([float(u[l]) for l in links]),
                  f"  |u| = {float(mp.sqrt(sum(x * x for x in u.values()))):.15f}"
                  f"   u.v = {float(sum(u[l] * v[l] for l in links)):.1e}")

        # Derivatives of Delta along v at theta*, from the 50-digit S
        along_v = discriminant_taylor_coefficients(net, ports, base, v, k, order=3)
        d3v = 6 * along_v[3]

        print(f"\nAlong v:  |Delta| = {float(abs(along_v[0])):.1e}"
              f"   |D_v Delta| = {float(abs(along_v[1])):.1e}"
              f"   |D_v^2 Delta| = {float(2 * abs(along_v[2])):.1e}")
        print(f"D_v^3(Delta) = {complex(d3v):.6f}   |.| = {float(abs(d3v)):.6f}")

        # First derivative of Delta along each u, and the predicted intersection
        du = {name: discriminant_taylor_coefficients(net, ports, base, u, k, order=1)[1]
              for name, u in directions.items()}
        t_c = {name: np.sqrt(6.0 * etas * float(abs(du[name])) / float(abs(d3v)))
               for name in directions}

        for name in directions:
            phase = float(mp.arg(du[name] / d3v))
            print(f"D_u(Delta), u = {name:<8}: {complex(du[name]):.6f}"
                  f"   |.| = {float(abs(du[name])):.6f}"
                  f"   phase relative to D_v^3(Delta) = {np.degrees(phase):.1f} deg")
                  
            intersections = ",  ".join(f"eta = {e}: {tc:.3e}" for e, tc in zip(ETAS[1:], t_c[name][1:]))
            print("   predicted intersection t_c: " + intersections)

    # Scan along t * (v + eta * u) for every u and eta
    splitting = {name: np.zeros((len(ETAS), len(T_VALUES))) for name in directions}
    rigidity = {name: np.zeros((len(ETAS), len(T_VALUES))) for name in directions}
    with mp.workdps(DPS):
        for name, u in directions.items():
            for j, eta in enumerate(ETAS):
                # The direction is not renormalized
                direction = {l: v[l] + mp.mpf(eta) * u[l] for l in links}
                _, gap, rmin = scan_direction_hp(net, ports, base, direction, T_VALUES, k, DPS)
                splitting[name][j] = gap
                rigidity[name][j] = rmin
                print(f"scanned u = {name}, eta = {eta}")

    # Splitting exactly at each predicted intersection. Used to check the agreement with leading-order prediction.
    splitting_at_intersection = {name: np.zeros(len(ETAS)) for name in directions}
    with mp.workdps(DPS):
        for name, u in directions.items():
            for j in range(1, len(ETAS)):
                direction = {l: v[l] + mp.mpf(ETAS[j]) * u[l] for l in links}
                _, gap, _ = scan_direction_hp(net, ports, base, direction, [t_c[name][j]], k, DPS)
                splitting_at_intersection[name][j] = gap[0]

    # Compare with the leading-order prediction
    print("\nAgreement with the leading-order prediction (largest |ratio - 1|):")
    print(f"  {'u':<9}{'eta':>6}{'t_c':>11}"
          f"   {'sqrt law, t <= t_c/10':>23}"
          f"   {'eta=0 curve, t >= 10 t_c':>25}"
          f"   {'two-term formula, t <= 1e-2':>28}"
          f"   {'splitting / asymptote at t_c: found, predicted':>47}")

    d3 = complex(d3v)
    for name in directions:
        d1 = complex(du[name])
        intersection_ratio = np.sqrt(2 * abs(np.cos(0.5 * np.angle(d1 / d3))))

        for j in range(1, len(ETAS)):
            eta = etas[j]
            tc = t_c[name][j]
            curve = splitting[name][j]

            # Ranges of t: well below the intersection, well above it, and the plotted window
            low = T_VALUES <= tc / 10
            high = T_VALUES >= 10 * tc
            window = T_VALUES <= 1e-2

            # Square-root law and two-term prediction
            sqrt_law = np.sqrt(eta * abs(d1) * T_VALUES)
            two_term = np.sqrt(np.abs(eta * T_VALUES * d1 + T_VALUES ** 3 * d3 / 6))

            # Largest relative deviations and splitting at the intersection
            dev_low = format_max(np.abs(curve[low] / sqrt_law[low] - 1))
            dev_high = format_max(np.abs(curve[high] / splitting[name][0][high] - 1))
            dev_window = format_max(np.abs(curve[window] / two_term[window] - 1))
            intersection_found = splitting_at_intersection[name][j] / np.sqrt(eta * abs(d1) * tc)

            print(f"  {name:<9}{ETAS[j]:>6}{tc:>11.3e}   {dev_low:>23}   {dev_high:>25}   "
                  f"{dev_window:>28}   {intersection_found:>38.3f}, {intersection_ratio:.3f}")

    # Save the raw data
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(os.path.join(CACHE_DIR, "misalignment_scan.npz"),
             t=T_VALUES,
             eta=etas,
             splitting_link2=splitting["link2"],
             rigidity_link2=rigidity["link2"],
             splitting_gradient=splitting["gradient"],
             rigidity_gradient=rigidity["gradient"],
             D_u_Delta_link2=complex(du["link2"]),
             D_u_Delta_gradient=complex(du["gradient"]),
             D_v3_Delta=d3,
             t_c_link2=t_c["link2"],
             t_c_gradient=t_c["gradient"],
             splitting_at_t_c_link2=splitting_at_intersection["link2"],
             splitting_at_t_c_gradient=splitting_at_intersection["gradient"],
             v=np.array([float(v[l]) for l in links]),
             u_link2=np.array([float(directions["link2"][l]) for l in links]),
             u_gradient=np.array([float(directions["gradient"][l]) for l in links]),
             phases8=np.array([float(base[l]) for l in links]),
             ports=np.array(ports))

    with open(os.path.join(CACHE_DIR, "misalignment_scan.csv"), "w", newline="") as fh:
        # Header: the derivatives of Delta and the predicted intersections
        fh.write("# Misalignment scan: theta* + t (v + eta u), 50-digit evaluation; "
                 "splitting = |lambda+ - lambda-|\n")
        fh.write(f"# D_v^3(Delta) = {d3.real:.15e} {d3.imag:+.15e}j"
                 f"   |D_v^3(Delta)| = {abs(d3):.15e}\n")
        
        for name in directions:
            d1 = complex(du[name])
            fh.write(f"# u = {name}: D_u(Delta) = {d1.real:.15e} {d1.imag:+.15e}j"
                     f"   |D_u(Delta)| = {abs(d1):.15e}\n")
            fh.write(f"# u = {name}: predicted t_c for eta = {', '.join(ETAS)}: "
                     + ", ".join(f"{tc:.15e}" for tc in t_c[name]) + "\n")

        # Column names
        columns = ["t"] + [f"{quantity}_{name}_eta{eta}"
                           for name in directions
                           for eta in ETAS
                           for quantity in ("splitting", "rigidity")]
        fh.write(",".join(columns) + "\n")

        # One row per value of t
        for i, t in enumerate(T_VALUES):
            row = [t] + [x
                         for name in directions
                         for j in range(len(ETAS))
                         for x in (splitting[name][j, i], rigidity[name][j, i])]
            fh.write(",".join(f"{x:.15e}" for x in row) + "\n")

    # Plot the scans
    plot_scans(T_VALUES, splitting, {name: abs(complex(du[name])) for name in directions}, t_c)
    print(f"\nwrote misalignment_scan.npz and misalignment_scan.csv in {CACHE_DIR}, and "
          f"figure4b_misalignment_scan_link2 / _gradient as .png and .svg in {OUT_DIR}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
