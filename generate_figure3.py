"""
Generate Figure 3 - Riemann surfaces and phase rigidity maps (second example).

This script generates plots showing:
- 3D Riemann surface plots (real and imaginary parts of the eigenvalues) over the plane
  of links 0 and 1 (both design directions) and over the plane of links 1 and 2
  (one design direction and one generic direction)
- 2D phase rigidity heatmaps for the same two parameter pairs

Links 0, 1 and 2 are links 1, 2 and 3 in the numbering of the paper.
"""

import numpy as np
import json
import os

from lib.network import build_cross_8link_4port, wrap_vec_to_pi
from lib.riemann import compute_riemann_grid
from lib.visualization import plot_riemann_surface, plot_phase_rigidity_2d


# ----------------------------------------------------------------------------
# Simulation Parameters
# ----------------------------------------------------------------------------

LAMBDA = 600e-9  # Wavelength [m]
K0 = 2 * np.pi / LAMBDA  # Wavenumber [1/m]
TARGET_R_UM = 100.0  # Network radius [um]

# Riemann surface grid parameters
RIEMANN_GRIDX = 151  # Number of grid points in X direction
RIEMANN_GRIDY = 151  # Number of grid points in Y direction

# Output and cache directories
OUT_DIR = "./output/"
CACHE_DIR = "./datafiles/"

# Design identifier (used in cache filenames to separate different configurations)
DESIGN_NAME = "example2"
CONFIG_FILE = "./configs/Jw_zero_Dirac_result.json"  # EP configuration file

# Parameter pairs to compute
# Format: (w1_link, w2_link, xmin, xmax, ymin, ymax)
riemann_configs = [
    (0, 1, -0.06, 0.06, -0.06, 0.06),
    (1, 2, -0.06, 0.06, -0.0001, 0.0001),
]


# ----------------------------------------------------------------------------
# Main Execution
# ----------------------------------------------------------------------------

def main():
    """Generate Figure 3 plots."""

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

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

    # Compute and plot Riemann surfaces
    for w1_link, w2_link, xmin, xmax, ymin, ymax in riemann_configs:
        idx_w1 = var_links.index(w1_link)
        idx_w2 = var_links.index(w2_link)

        cache_filename = (
            f"{CACHE_DIR}riemann_grid_{DESIGN_NAME}_w{idx_w1}_w{idx_w2}"
            f"_x{xmin:.4f}to{xmax:.4f}"
            f"_y{ymin:.4f}to{ymax:.4f}"
            f"_gridx{RIEMANN_GRIDX}_gridy{RIEMANN_GRIDY}.npz"
        )

        if os.path.exists(cache_filename):
            print(f"Loading cached Riemann grid: w{idx_w1} vs w{idx_w2}")
            cached_data = np.load(cache_filename, allow_pickle=True)
            xs = cached_data['xs']
            ys = cached_data['ys']
            L0 = cached_data['L0']
            L1 = cached_data['L1']
            cut_x_s0 = cached_data['cut_x_s0']
            cut_x_s1 = cached_data['cut_x_s1']
            cut_y_s0 = cached_data['cut_y_s0']
            cut_y_s1 = cached_data['cut_y_s1']
        else:
            print(f"Computing Riemann grid: w{idx_w1} vs w{idx_w2}")
            xs, ys, E, L0, L1, cut_x_s0, cut_x_s1, cut_y_s0, cut_y_s1 = \
                compute_riemann_grid(base_net, ports_pair, var_links, x_star,
                                     idx_w1, idx_w2, xmin, xmax,
                                     ymin, ymax, RIEMANN_GRIDX, RIEMANN_GRIDY, K0)

            np.savez(cache_filename,
                     xs=xs, ys=ys, E=E,
                     L0=L0, L1=L1,
                     cut_x_s0=cut_x_s0, cut_x_s1=cut_x_s1,
                     cut_y_s0=cut_y_s0, cut_y_s1=cut_y_s1)

        # Create meshgrid for plotting
        Xg, Yg = np.meshgrid(xs, ys)

        # Real part of the Riemann surface
        print(f"Plotting Riemann surface (Real): w{idx_w1} vs w{idx_w2}")
        plot_riemann_surface(
            Xg=Xg, Yg=Yg, xs=xs, ys=ys,
            Z0=np.real(L0), Z1=np.real(L1),
            cutx0=np.real(cut_x_s0), cutx1=np.real(cut_x_s1),
            cuty0=np.real(cut_y_s0), cuty1=np.real(cut_y_s1),
            zlabel_base=r"$\mathrm{Re}\,\lambda$",
            filename_base=f"figure3_riemann_w{idx_w1}_w{idx_w2}_Re",
            output_dir=OUT_DIR,
            elev=15,
            azim=130,
            xlabel=rf"dw{idx_w1}",
            ylabel=rf"dw{idx_w2}",
            surf_alpha=0.95,
            show_wall_projections=False,
            show_sheet0=True,
            show_sheet1=True,
            show_cuts=True,
        )

        # Imaginary part of the Riemann surface
        print(f"Plotting Riemann surface (Imaginary): w{idx_w1} vs w{idx_w2}")
        plot_riemann_surface(
            Xg=Xg, Yg=Yg, xs=xs, ys=ys,
            Z0=np.imag(L0), Z1=np.imag(L1),
            cutx0=np.imag(cut_x_s0), cutx1=np.imag(cut_x_s1),
            cuty0=np.imag(cut_y_s0), cuty1=np.imag(cut_y_s1),
            zlabel_base=r"$\mathrm{Im}\,\lambda$",
            filename_base=f"figure3_riemann_w{idx_w1}_w{idx_w2}_Im",
            output_dir=OUT_DIR,
            elev=15,
            azim=130,
            xlabel=rf"dw{idx_w1}",
            ylabel=rf"dw{idx_w2}",
            surf_alpha=0.95,
            show_wall_projections=False,
            show_sheet0=True,
            show_sheet1=True,
            show_cuts=True,
        )

        # 2D phase rigidity map over the same parameter pair
        print(f"Computing phase rigidity: w{idx_w1} vs w{idx_w2}")
        plot_phase_rigidity_2d(
            base_net, ports_pair, x_star, var_links, K0,
            idx_w1, idx_w2, xmin, xmax, ymin, ymax,
            RIEMANN_GRIDX, RIEMANN_GRIDY,
            OUT_DIR,
            f"figure3_phase_rigidity_2d_w{idx_w1}_w{idx_w2}",
            use_cache=True,
            cache_dir=CACHE_DIR,
            design_name=DESIGN_NAME
        )

    print(f"Figures saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
