#!/usr/bin/env python3
"""
Generate Figure 4a - Temperature drift suppression (third example).

This script analyzes the exceptional point with suppressed temperature drift response.
It loads data from ep3_tempdrift_suppress_result.json and plots the eigenvalue gap and
the phase rigidity against the perturbation strength for
- a uniform thermal drift
- a phase change on link 2 only (link 3 in the numbering of the paper).

Note
- Uses ports (0, 1)
- Tunes 6 links: [0, 1, 2, 4, 5, 6] (links 3 and 7 are NOT tuned) to reach the EP
- Designed to suppress temperature drift response (Delta = DDelta_temp = D2Delta_temp = 0)

1D scans are evaluated in extended precision with lib.highprecision.scan_tuning_vector_hp.
"""

import numpy as np
import json
import os
import contextlib
import matplotlib.pyplot as plt

from lib.network import build_cross_8link_4port, wrap_vec_to_pi
from lib.eigenanalysis import scan_tuning_vector
from lib.visualization import plot_combined_loglog
from lib.highprecision import scan_tuning_vector_hp, check_assembly_against_library


# ----------------------------------------------------------------------------
# Simulation Parameters
# ----------------------------------------------------------------------------

LAMBDA = 600e-9  # Wavelength [m]
K0 = 2 * np.pi / LAMBDA  # Wavenumber [1/m]
TARGET_R_UM = 100.0  # Network radius [um]

N_T = 500  # Number of points in scan

# Output directory
OUT_DIR = "./output/"

# Design identifier
DESIGN_NAME = "ep3_tempdrift_suppress"
CONFIG_FILE = "./configs/ep3_tempdrift_suppress_result.json"

# Link that carries the signal (the generic, square-root direction)
SIGNAL_LINK = 2

# Also run the double-precision library scan to compare against the extended-precision version
CHECK_AGAINST_LIBRARY = True

# ----------------------------------------------------------------------------
# Tuning Vector Configuration
# ----------------------------------------------------------------------------
# Each tuning vector is a dict with:
#   - 'name': descriptive name for this tuning direction
#   - 'links': dict mapping link_index -> coefficient
#
# Any internal link (0-7) can be tuned, not just those in var_links.
# Links in var_links start at their x_star values; other links start at phase 0.
# ----------------------------------------------------------------------------

TUNING_VECTORS = [
    # The signal link
    {'name': f'link_{SIGNAL_LINK}', 'links': {SIGNAL_LINK: 1.0}},

    # Thermal drift: all links, in proportion to their length (normalised)
    {'name': 'equal_all_varlinks', 'links': {0:  0.4082482904638631,
                                             1:  0.4082482904638631,
                                             2:  0.4082482904638631,
                                             3:  0.4082482904638631,
                                             4:  0.2886751345948129,
                                             5:  0.2886751345948129,
                                             6:  0.2886751345948129,
                                             7:  0.2886751345948129}},
]

# Scanning parameters for tuning vector analysis
T_VALUES = np.logspace(-8, -2, N_T)  # Scalar parameter t


# ----------------------------------------------------------------------------
# Main Execution
# ----------------------------------------------------------------------------

def main():
    """Generate Figure 4a."""

    os.makedirs(OUT_DIR, exist_ok=True)

    # Load EP configuration from JSON
    print("Loading EP configuration...")
    print(f"  Config file: {CONFIG_FILE}")
    with open(CONFIG_FILE, "r") as f:
        data = json.load(f)

    var_links = list(map(int, data["var_links"]))
    x_star = wrap_vec_to_pi(np.array(data["phases"], float))
    ports_pair = tuple(map(int, data["ports_pair"]))

    print(f"  var_links: {var_links}")
    print(f"  ports_pair: {ports_pair}")
    print(f"  x_star: {x_star}")

    # Build base network
    print("Building base network...")
    base_net, _ = build_cross_8link_4port(target_r_um=TARGET_R_UM, ext_scale=1.10)

    # Scan eigenvalue splitting along tuning vectors
    print("Scanning eigenvalue splitting along tuning vectors...")
    tuning_results = []

    if CHECK_AGAINST_LIBRARY:
        worst = check_assembly_against_library(base_net, K0)
        print(f"  Extended-precision assembly against get_S_ee (library link factors): {worst:.1e}")

    for tv in TUNING_VECTORS:
        print(f"  Processing tuning vector: {tv['name']}")
        # Extended precision: the library's formula in mpmath, from the 50-digit phases
        result = scan_tuning_vector_hp(base_net, ports_pair, data["phases_hp"], var_links, tv, T_VALUES, K0)
        tuning_results.append(result)
        print(f"    Gap range: [{result['gap'].min():.6e}, {result['gap'].max():.6e}]")

        if CHECK_AGAINST_LIBRARY:
            lib_result = scan_tuning_vector(base_net, ports_pair, x_star, var_links, tv, T_VALUES, K0)
            deviation = np.abs(lib_result['gap'] / result['gap'] - 1.0)
            print("      Library (double precision) against exact, largest |gap ratio - 1|:")
        
            for lo in (1e-8, 1e-6, 1e-4, 1e-3):
                print(f"        t >= {lo:.0e}: {deviation[T_VALUES >= lo].max():.1e}")

    # Plot eigenvalue splitting and phase rigidity using the combined log-log plot
    print("Plotting eigenvalue splitting and phase rigidity...")
    res_design = tuning_results[1]['scan_result']  # equal_all_varlinks
    res_generic = tuning_results[0]['scan_result']  # signal link

    sc = 1.5
    decades = 12
    ylim1 = [sc * 1e0 * 10**(-decades), sc * 1e0]  # eigenvalue splitting
    ylim2 = [sc * 1e0 * 10**(-decades), sc * 1e0]  # phase rigidity
    plot_combined_loglog(
        res_design=res_design,
        res_generic=res_generic,
        design_link=-1,  # Combined tuning vector (not a single link)
        generic_link=SIGNAL_LINK,
        output_dir=OUT_DIR,
        filename_base="figure4a_combined_loglog",
        color_design="#7570b3",
        color_generic="#d95f02",
        gradient_design=1.5,  # Expected slope from temperature drift suppression
        gradient_generic=0.5,
        print_fit_results=False,
        show_phase_rigidity=True,
        ylim1=ylim1,
        ylim2=ylim2,
    )

    print(f"Figure saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
