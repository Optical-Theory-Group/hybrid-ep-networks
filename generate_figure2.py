"""
Generate Figure 2 - Anisotropic EP (first example).

This script generates plots showing:
- Figure 2a: Real part of eigenvalues vs parameter deviation
- Figure 2b: Imaginary part of eigenvalues vs parameter deviation
- Figure 2c: Combined eigenvalue splitting and phase rigidity (log-log)

The design direction is link 0 and the generic direction is link 1
(links 1 and 2 in the numbering of the paper).
"""

import numpy as np
import json
import os

from lib.network import build_cross_8link_4port, wrap_vec_to_pi
from lib.riemann import scan_direction
from lib.visualization import (plot_eigenvalue_real,
                               plot_eigenvalue_imag,
                               plot_combined_loglog)


# ----------------------------------------------------------------------------
# Simulation Parameters
# ----------------------------------------------------------------------------

LAMBDA = 600e-9  # Wavelength [m]
K0 = 2 * np.pi / LAMBDA  # Wavenumber [1/m]
TARGET_R_UM = 100.0  # Network radius [um]

# EP configuration file
CONFIG_FILE = "./configs/w1_linear_EP_result_large.json"

# Scan parameters
DESIGN_LINK = 0  # Link index for design direction scan
GENERIC_LINK = 1  # Link index for generic direction scan
T_SPAN = 0.06  # Parameter deviation range [rad]
N_T = 1199  # Number of points in scan

# Plot styling
COLOR_GENERIC = "#d95f02"  # Dark orange
COLOR_DESIGN = "#7570b3"  # Deep purple

# Output directory
OUT_DIR = "./output/"


# ----------------------------------------------------------------------------
# Main Execution
# ----------------------------------------------------------------------------

def main():
    """Generate Figure 2 plots."""

    os.makedirs(OUT_DIR, exist_ok=True)

    # Load EP configuration from JSON
    print("Loading EP configuration...")
    with open(CONFIG_FILE, "r") as f:
        data = json.load(f)
    var_links = list(map(int, data["var_links"]))
    x_star = wrap_vec_to_pi(np.array(data["phases"], float))
    ports_pair = tuple(map(int, data.get("ports_pair", [0, 1])))
    print(f"  var_links: {var_links}")
    print(f"  ports_pair: {ports_pair}")
    print(f"  x_star: {x_star}")

    # Build base network
    print("Building base network...")
    base_net, _ = build_cross_8link_4port(target_r_um=TARGET_R_UM, ext_scale=1.10)

    # Perform 1D scans
    print(f"Scanning design direction (link {DESIGN_LINK})...")
    res_design = scan_direction(base_net, ports_pair, x_star, var_links,
                                DESIGN_LINK, k=K0, t_span=T_SPAN, n_t=N_T)
    print(f"Scanning generic direction (link {GENERIC_LINK})...")
    res_generic = scan_direction(base_net, ports_pair, x_star, var_links,
                                 GENERIC_LINK, k=K0, t_span=T_SPAN, n_t=N_T)

    # Generate all plots using library functions
    print("Generating plots...")
    plot_eigenvalue_real(res_design, res_generic, DESIGN_LINK, GENERIC_LINK,
                         OUT_DIR, filename_base="figure2a_eigenvalue_real",
                         color_design=COLOR_DESIGN, color_generic=COLOR_GENERIC)

    plot_eigenvalue_imag(res_design, res_generic, DESIGN_LINK, GENERIC_LINK,
                         OUT_DIR, filename_base="figure2b_eigenvalue_imag",
                         color_design=COLOR_DESIGN, color_generic=COLOR_GENERIC)

    sc = 1.2
    decades = 5
    ylim1 = [sc * 1e0 * 10**(-decades), sc * 1e0]
    ylim2 = [sc * 1e0 * 10**(-decades), sc * 1e0]
    plot_combined_loglog(res_design, res_generic, DESIGN_LINK, GENERIC_LINK,
                         OUT_DIR, filename_base="figure2c_combined_loglog",
                         color_design=COLOR_DESIGN, color_generic=COLOR_GENERIC,
                         ylim1=ylim1, ylim2=ylim2)

    print(f"Figures saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
