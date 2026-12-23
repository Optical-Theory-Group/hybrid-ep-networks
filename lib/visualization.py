"""
Plotting functions for the figures: line scans through an operating point, Riemann
surfaces of the two eigenvalues and maps of the phase rigidity.
"""

import numpy as np
import os
import tqdm
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from matplotlib.colors import to_rgba, LinearSegmentedColormap
from scipy.interpolate import RegularGridInterpolator
from typing import Optional

from .riemann import ScanResult
from .network import wrap_to_pi
from .eigenanalysis import A_at, phase_rigidity_min


def create_modified_puor(brightness=0.85):
    """
    Create a modified PuOr colormap with reduced brightness in the white region.

    This prevents the white center from getting lost on white backgrounds.

    Parameters
    ----------
    brightness : float
        Brightness factor for the center (0-1). Default 0.85 makes white ~15% darker.

    Returns
    -------
    LinearSegmentedColormap
        Modified PuOr colormap
    """
    # Get the original PuOr colormap
    puor = plt.get_cmap('PuOr')

    # Sample the colormap at many points
    n_points = 256
    colors = puor(np.linspace(0, 1, n_points))

    # Darken the center region (reduce brightness of RGB values near white)
    for i in range(n_points):
        # Get distance from center (0.5)
        dist_from_center = abs(i / (n_points - 1) - 0.5) * 2  # 0 at center, 1 at edges

        # Apply brightness reduction more strongly near center
        if dist_from_center < 0.5:  # Central 50%
            factor = brightness + (1 - brightness) * (dist_from_center / 0.5)
            colors[i, :3] *= factor  # Multiply RGB, keep alpha

    # Create new colormap
    return LinearSegmentedColormap.from_list('PuOr_modified', colors)


def plot_eigenvalue_real(res_design: ScanResult, res_generic: ScanResult,
                         design_link: int, generic_link: int,
                         output_dir: str,
                         filename_base: str = "eigenvalue_real",
                         color_design: str = "#7570b3",
                         color_generic: str = "#d95f02"):
    """
    Plot real part of eigenvalues vs parameter deviation.

    Parameters
    ----------
    res_design : ScanResult
        Scan results for design direction
    res_generic : ScanResult
        Scan results for generic direction
    design_link : int
        Design link index for labeling
    generic_link : int
        Generic link index for labeling
    output_dir : str
        Directory to save output figures
    filename_base : str, optional
        Base filename (without extension) for saving
    color_design : str, optional
        Color for design direction
    color_generic : str, optional
        Color for generic direction
    """
    fig = plt.figure(figsize=(8, 7))
    ax = plt.gca()

    ax.plot(res_design.t, np.abs(np.real(res_design.lam_minus)), "-",
            color=color_design, lw=1.8, label=f'Design (link {design_link})')
    ax.plot(res_design.t, np.abs(np.real(res_design.lam_plus)), "--",
            color=color_design, lw=1.8)
    ax.plot(res_generic.t, np.abs(np.real(res_generic.lam_minus)), "-",
            color=color_generic, lw=1.8, label=f'Generic (link {generic_link})')
    ax.plot(res_generic.t, np.abs(np.real(res_generic.lam_plus)), "--",
            color=color_generic, lw=1.8)

    ax.set_xlim([res_design.t.min(), res_design.t.max()])
    ax.set_xlabel(r'Parameter deviation $|\delta w|$ (rad)', fontsize=12)
    ax.set_ylabel(r'$|\mathrm{Re}\,\lambda|$', fontsize=12)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, f"{filename_base}.png"), dpi=300)
    plt.savefig(os.path.join(output_dir, f"{filename_base}.svg"), dpi=300)
    plt.close(fig)


def plot_eigenvalue_imag(res_design: ScanResult, res_generic: ScanResult,
                         design_link: int, generic_link: int,
                         output_dir: str,
                         filename_base: str = "eigenvalue_imag",
                         color_design: str = "#7570b3",
                         color_generic: str = "#d95f02"):
    """
    Plot imaginary part of eigenvalues vs parameter deviation.

    Parameters
    ----------
    res_design : ScanResult
        Scan results for design direction
    res_generic : ScanResult
        Scan results for generic direction
    design_link : int
        Design link index for labeling
    generic_link : int
        Generic link index for labeling
    output_dir : str
        Directory to save output figures
    filename_base : str, optional
        Base filename (without extension) for saving
    color_design : str, optional
        Color for design direction
    color_generic : str, optional
        Color for generic direction
    """
    fig = plt.figure(figsize=(8, 7))
    ax = plt.gca()

    ax.plot(res_generic.t, np.abs(np.imag(res_generic.lam_minus)), "-",
            color=color_generic, lw=1.8, label=f'Generic (link {generic_link})')
    ax.plot(res_generic.t, np.abs(np.imag(res_generic.lam_plus)), "--",
            color=color_generic, lw=1.8)
    ax.plot(res_design.t, np.abs(np.imag(res_design.lam_minus)), "-",
            color=color_design, lw=1.8, label=f'Design (link {design_link})')
    ax.plot(res_design.t, np.abs(np.imag(res_design.lam_plus)), "--",
            color=color_design, lw=1.8)

    ax.set_xlim([res_design.t.min(), res_design.t.max()])
    ax.set_xlabel(r'Parameter deviation $|\delta w|$ (rad)', fontsize=12)
    ax.set_ylabel(r'$|\mathrm{Im}\,\lambda|$', fontsize=12)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, f"{filename_base}.png"), dpi=300)
    plt.savefig(os.path.join(output_dir, f"{filename_base}.svg"), dpi=300)
    plt.close(fig)


def plot_combined_loglog(res_design: ScanResult, res_generic: ScanResult,
                         design_link: int, generic_link: int,
                         output_dir: str,
                         filename_base: str = "combined_loglog",
                         color_design: str = "#7570b3",
                         color_generic: str = "#d95f02",
                         gradient_design: float = 1.0,
                         gradient_generic: float = 0.5,
                         print_fit_results: bool = False,
                         show_phase_rigidity: bool = True,
                         logscale: bool = True,
                         ylim1: Optional[tuple] = None,
                         ylim2: Optional[tuple] = None):
    """
    Plot combined eigenvalue splitting and phase rigidity in log-log scale.

    Parameters
    ----------
    res_design : ScanResult
        Scan results for design direction
    res_generic : ScanResult
        Scan results for generic direction
    design_link : int
        Design link index for labeling
    generic_link : int
        Generic link index for labeling
    output_dir : str
        Directory to save output figures
    filename_base : str, optional
        Base filename (without extension) for saving
    color_design : str, optional
        Color for design direction
    color_generic : str, optional
        Color for generic direction
    gradient_design : float, optional
        Expected power-law gradient for design direction
    gradient_generic : float, optional
        Expected power-law gradient for generic direction
    print_fit_results : bool, optional
        Whether to print fitting results to console
    show_phase_rigidity : bool, optional
        Whether to show phase rigidity on secondary axis
    logscale : bool, optional
        Whether to use log-log scale
    ylim1 : tuple, optional
        Y-axis limits for primary axis
    ylim2 : tuple, optional
        Y-axis limits for secondary axis
    """
    fig = plt.figure(figsize=(8, 7))
    ax = plt.gca()
    ax2 = ax.twinx()

    # Calculate eigenvalue splitting
    diff_design = np.abs(np.abs(res_design.lam_minus - res_design.lam_plus)) 
    diff_generic = np.abs(np.abs(res_generic.lam_minus - res_generic.lam_plus))

    # Plot eigenvalue splitting on primary axis
    ax.plot(res_design.t, diff_design, "-", color=color_design, lw=1.8,
            label=f'Design (link {design_link})')
    ax.plot(res_generic.t, diff_generic, "-", color=color_generic, lw=1.8,
            label=f'Generic (link {generic_link})')

    # Perform polynomial fit in log-log space (first half of data)
    mask_design = (res_design.t > 0) & (diff_design > 0)
    mask_generic = (res_generic.t > 0) & (diff_generic > 0)

    log_t_design = np.log10(res_design.t[mask_design])
    log_diff_design = np.log10(diff_design[mask_design])
    log_t_generic = np.log10(res_generic.t[mask_generic])
    log_diff_generic = np.log10(diff_generic[mask_generic])

    # Use only first half for fitting
    half_design = len(log_t_design) // 2
    log_t_design_fit = log_t_design[:half_design]
    log_diff_design_fit = log_diff_design[:half_design]

    half_generic = len(log_t_generic) // 2
    log_t_generic_fit = log_t_generic[:half_generic]
    log_diff_generic_fit = log_diff_generic[:half_generic]

    # Find optimal y-intercept for fixed gradients
    intercept_design = np.mean(log_diff_design_fit - gradient_design * log_t_design_fit)
    intercept_generic = np.mean(log_diff_generic_fit - gradient_generic * log_t_generic_fit)

    if print_fit_results:
        print("Fits with fixed gradient (log-log):")
        print(f"  design link {design_link}:   y = 10^{intercept_design:.4f} * x^{gradient_design}")
        print(f"  generic link {generic_link}: y = 10^{intercept_generic:.4f} * x^{gradient_generic}")

    # Generate fitted lines
    t_fit = np.logspace(np.log10(res_design.t[mask_design].min()),
                        np.log10(res_design.t[mask_design].max()), 100)
    fit_design = 10**intercept_design * t_fit**gradient_design
    fit_generic = 10**intercept_generic * t_fit**gradient_generic

    # Plot fitted lines
    ax.plot(t_fit, fit_design, ':', color=color_design, lw=2.5, alpha=0.7,
            label=f'Fit (slope={gradient_design:.1f})')
    ax.plot(t_fit, fit_generic, ':', color=color_generic, lw=2.5, alpha=0.7,
            label=f'Fit (slope={gradient_generic:.1f})')

    # Add annotations with gradients
    mid_idx = len(t_fit) // 2
    ax.annotate(f'slope = {gradient_design:.1f}',
                xy=(t_fit[mid_idx], fit_design[mid_idx]),
                xytext=(10, 20), textcoords='offset points',
                fontsize=11, color=color_design, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                          edgecolor=color_design, alpha=0.8),
                arrowprops=dict(arrowstyle='->', color=color_design, lw=1.5))

    ax.annotate(f'slope = {gradient_generic:.1f}',
                xy=(t_fit[mid_idx], fit_generic[mid_idx]),
                xytext=(10, -30), textcoords='offset points',
                fontsize=11, color=color_generic, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                          edgecolor=color_generic, alpha=0.8),
                arrowprops=dict(arrowstyle='->', color=color_generic, lw=1.5))

    if show_phase_rigidity:
        # Plot phase rigidity on secondary axis
        mask_rmin_design = (res_design.t > 0) & (res_design.rmin > 0)
        mask_rmin_generic = (res_generic.t > 0) & (res_generic.rmin > 0)

        ax2.plot(res_design.t, res_design.rmin, '-', color=color_design, lw=1.8, alpha=0.45,
                label=r'$r_{\min}$ Design')
        ax2.plot(res_generic.t, res_generic.rmin, '-', color=color_generic, lw=1.8, alpha=0.45,
                label=r'$r_{\min}$ Generic')

        # Fit phase rigidity in log-log space
        log_t_rmin_design = np.log10(res_design.t[mask_rmin_design])
        log_rmin_design = np.log10(res_design.rmin[mask_rmin_design])
        log_t_rmin_generic = np.log10(res_generic.t[mask_rmin_generic])
        log_rmin_generic = np.log10(res_generic.rmin[mask_rmin_generic])

        half_rmin_design = len(log_t_rmin_design) // 2
        half_rmin_generic = len(log_t_rmin_generic) // 2

        intercept_rmin_design = np.mean(log_rmin_design[:half_rmin_design] -
                                        gradient_design * log_t_rmin_design[:half_rmin_design])
        intercept_rmin_generic = np.mean(log_rmin_generic[:half_rmin_generic] -
                                        gradient_generic * log_t_rmin_generic[:half_rmin_generic])

        fit_rmin_design = 10**intercept_rmin_design * t_fit**gradient_design
        fit_rmin_generic = 10**intercept_rmin_generic * t_fit**gradient_generic

        ax2.plot(t_fit, fit_rmin_design, '--', color=color_design, lw=2.5, alpha=0.7,
                label=rf'$r_{{\min}}$ fit (slope={gradient_design:.1f})')
        ax2.plot(t_fit, fit_rmin_generic, '--', color=color_generic, lw=2.5, alpha=0.7,
                label=rf'$r_{{\min}}$ fit (slope={gradient_generic:.1f})')

    # Configure primary axis
    if logscale:
        ax.set_xscale("log", base=10)
        ax.set_yscale("log", base=10)
    ax.set_xlim([res_design.t[mask_design].min(), res_design.t[mask_design].max()])
    ax.set_xlabel(r'Parameter deviation $|\delta w|$ (rad)', fontsize=12)
    ax.set_ylabel(r'Eigenvalue splitting $|\lambda_- - \lambda_+|$', fontsize=12)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, which='both')

    if show_phase_rigidity:
        # Configure secondary axis
        ax2.set_yscale("log", base=10)
        ax2.set_ylabel(r'Phase rigidity $r_{\min}$', fontsize=12)
        ax2.legend(loc='lower right', fontsize=10)

    
    if ylim1 is not None:
        ax.set_ylim(ylim1)
    if ylim2 is not None:
        ax2.set_ylim(ylim2)
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, f"{filename_base}.png"), dpi=300)
    plt.savefig(os.path.join(output_dir, f"{filename_base}.svg"), dpi=300)
    plt.close(fig)


def _scale_z_and_label(Z0, Z1, cutx0, cutx1, cuty0, cuty1, zlabel_base):
    """
    Scale z-values and generate formatted axis label with scientific notation.
    
    Parameters
    ----------
    Z0 : ndarray
        Z-values for Sheet 0
    Z1 : ndarray
        Z-values for Sheet 1
    cutx0 : ndarray
        X-cut values for Sheet 0
    cutx1 : ndarray
        X-cut values for Sheet 1
    cuty0 : ndarray
        Y-cut values for Sheet 0
    cuty1 : ndarray
        Y-cut values for Sheet 1
    zlabel_base : str
        Base label text

    Returns
    -------
    tuple
        (Z0s, Z1s, cx0s, cx1s, cy0s, cy1s, zlabel) - scaled values and formatted label
    """
    import math
    
    z_all = np.concatenate([Z0.ravel(), Z1.ravel()])
    mask = np.isfinite(z_all)
    if not np.any(mask):
        power = 0
    else:
        z_abs_max = np.max(np.abs(z_all[mask]))
        if z_abs_max == 0:
            power = 0
        else:
            power = int(math.floor(math.log10(z_abs_max)))
    scale = 10.0**(-power)

    Z0s = Z0 * scale
    Z1s = Z1 * scale
    cx0s, cx1s = cutx0 * scale, cutx1 * scale
    cy0s, cy1s = cuty0 * scale, cuty1 * scale

    if power != 0:
        if zlabel_base.startswith("$") and zlabel_base.endswith("$"):
            core = zlabel_base[1:-1]
            zlabel = rf"${core}\times 10^{{{power}}}$"
        else:
            zlabel = zlabel_base + rf" $\times 10^{{{power}}}$"
    else:
        zlabel = zlabel_base

    return Z0s, Z1s, cx0s, cx1s, cy0s, cy1s, zlabel, scale


def plot_riemann_surface(Xg, Yg, xs, ys,
                         Z0, Z1, cutx0, cutx1, cuty0, cuty1,
                         zlabel_base: str,
                         filename_base: str,
                         output_dir: str = "./output/",
                         elev: float = 15,
                         azim: float = 130,
                         xlabel: str = r"$\delta w_1$ (rad)",
                         ylabel: str = r"$\delta w_2$ (rad)",
                         figsize: tuple = (2*8.6, 2*6.4),
                         surf_alpha: float = 0.95,
                         sheet0_color: str = '#2176ae',
                         sheet1_color: str = '#3a9e5f',
                         sheet0_ls: str = '-',
                         sheet1_ls: str = '--',
                         cut_lw: float = 2.0,
                         xcut_color: str = '#7671b3',
                         ycut_color: str = '#d76127',
                         show_surface: bool = True,
                         show_wall_projections: bool = True,
                         show_sheet0: bool = True,
                         show_sheet1: bool = True,
                         show_cuts: bool = True,):
    """
    Plot a 3D Riemann surface with two sheets and cut lines.
    
    This function creates a 3D visualization of eigenvalue Riemann sheets over
    a 2D parameter space, with optional projections onto back walls.
    
    Parameters
    ----------
    Xg, Yg : ndarray
        2D meshgrid coordinate arrays
    xs, ys : ndarray
        1D coordinate arrays
    Z0, Z1 : ndarray
        2D arrays of z-values for each sheet (can be real or complex)
    cutx0, cutx1 : ndarray
        1D arrays of z-values along x-axis cut for each sheet
    cuty0, cuty1 : ndarray
        1D arrays of z-values along y-axis cut for each sheet
    zlabel_base : str
        Base label for z-axis (e.g., the LaTeX string for Re lambda)
    filename_base : str
        Base filename for saving (without extension)
    output_dir : str, optional
        Directory to save output files (default: "./output/")
    elev : float, optional
        Elevation angle for 3D view (default: 15)
    azim : float, optional
        Azimuth angle for 3D view (default: 130)
    xlabel : str, optional
        Label for x-axis
    ylabel : str, optional
        Label for y-axis
    figsize : tuple, optional
        Figure size in inches (matplotlib only)
    surf_alpha : float, optional
        Surface transparency (default: 0.95)
    sheet0_color, sheet1_color : str, optional
        Colors for surfaces (matplotlib only)
    sheet0_ls, sheet1_ls : str, optional
        Line styles for cuts (matplotlib only)
    cut_lw : float, optional
        Cut line width
    xcut_color, ycut_color : str, optional
        Colors for cut lines
    show_surface : bool, optional
        Draw 3D surface sheets (default: True)
    show_wall_projections : bool, optional
        Draw cut-line projections onto back panels (default: True)
    show_sheet0 : bool, optional
        Draw sheet 0 surface (default: True)
    show_sheet1 : bool, optional
        Draw sheet 1 surface (default: True)
    show_cuts : bool, optional
        Draw cut lines on surfaces (default: True)
    """
   
    
    # Save original Z0 and Z1 before remapping (for intersection curves)
    Z0_orig = Z0.copy()
    Z1_orig = Z1.copy()
    
    # form data into min and max surfaces for consistent rendering
    Zlow = np.minimum(Z0, Z1)
    Zhigh = np.maximum(Z0, Z1)
    Z0 = Zlow
    Z1 = Zhigh

    # Matplotlib backend (original implementation)
    Z0s, Z1s, cx0s, cx1s, cy0s, cy1s, zlabel, scale = _scale_z_and_label(
        Z0, Z1, cutx0, cutx1, cuty0, cuty1, zlabel_base
    )
    
    # Scale the original surfaces for intersection plotting
    Z0s_orig = Z0_orig * scale
    Z1s_orig = Z1_orig * scale
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    raster = False
    edge_alpha = 0.3

    if show_surface:
        edge0_rgba = to_rgba('white', alpha=edge_alpha)
        edge1_rgba = to_rgba('white', alpha=edge_alpha)
        
        minZpm = np.min([np.min(Z0s[:]), np.min(Z1s[:])])
        maxZpm = np.max([np.max(Z0s[:]), np.max(Z1s[:])])

        ZEP = Z0s[np.where(xs==0)[0][0], np.where(ys==0)[0][0]]
        czrange = 2*np.max([np.abs(ZEP - minZpm), np.abs(ZEP - maxZpm)])
        
        # Use modified PuOr colormap
        puor_modified = create_modified_puor()

        if show_sheet0:
            ax.plot_surface(
                Xg, Yg, Z0s, linewidth=0.1, edgecolor=edge0_rgba,
                facecolors=puor_modified((Z0s - ZEP + 0.5*czrange) / (czrange)),
                alpha=surf_alpha, rstride=3, cstride=3,
                antialiased=False, shade=False, rasterized=raster
            )
        if show_sheet1:
            ax.plot_surface(
                Xg, Yg, Z1s, linewidth=0.1, edgecolor=edge1_rgba,
                facecolors=puor_modified((Z1s - ZEP + 0.5*czrange) / (czrange)),
                alpha=surf_alpha, rstride=3, cstride=3,
                antialiased=False, shade=False, rasterized=raster
            )

        if show_cuts:
            # Cut lines at y=0 and x=0 through the EP
            if show_sheet0:
                ax.plot(xs, np.zeros_like(xs), cx0s,
                        sheet0_ls, lw=cut_lw, color=xcut_color, zorder=6, alpha=0.55)
                ax.plot(np.zeros_like(ys), ys, cy0s,
                        sheet0_ls, lw=cut_lw, color=ycut_color, zorder=6, alpha=0.55)
            if show_sheet1:
                ax.plot(xs, np.zeros_like(xs), cx1s,
                        sheet1_ls, lw=cut_lw, color=xcut_color, zorder=6, alpha=0.55)
                ax.plot(np.zeros_like(ys), ys, cy1s,
                        sheet1_ls, lw=cut_lw, color=ycut_color, zorder=6, alpha=0.55)

        # Plot intersection curves of original Z0 and Z1 surfaces
        if show_sheet0 and show_sheet1:
            # Find where original Z0 and Z1 surfaces intersect
            diff = Z0s_orig - Z1s_orig

            # Use contour to find the intersection curves
            # Create a temporary figure for contour computation
            temp_fig, temp_ax = plt.subplots()
            contour_set = temp_ax.contour(Xg, Yg, diff, levels=[0.0])

            # Extract the contour paths and plot them in 3D
            z_interp = RegularGridInterpolator((ys, xs), Z0s_orig,
                                               bounds_error=False, fill_value=None)

            # allsegs[i] is a list of segments for level i
            for level_idx, level_segments in enumerate(contour_set.allsegs):
                for segment in level_segments:
                    if len(segment) > 1:
                        # Get x, y coordinates from contour
                        x_contour = segment[:, 0]
                        y_contour = segment[:, 1]

                        # Create points for interpolation (note: interpolator expects (y, x) order)
                        points = np.column_stack([y_contour, x_contour])
                        z_contour = z_interp(points)

                        # Plot the intersection curve
                        ax.plot(x_contour, y_contour, z_contour,
                                color='red', linewidth=cut_lw*2.0,
                                linestyle='-', alpha=1.0, zorder=10)

            plt.close(temp_fig)  # Close the temporary figure

    if show_wall_projections:
        azim_rad = np.radians(azim)

        if np.cos(azim_rad) < 0:
            xback = float(xs[-1])
        else:
            xback = float(xs[0])

        if np.sin(azim_rad) > 0:
            yback = float(ys[0])
        else:
            yback = float(ys[-1])

        wall_lw = cut_lw * 0.7
        wall_alpha = 1

        # x-cut projected onto back y-wall
        if show_cuts:
            if show_sheet0:
                ax.plot(xs, np.full_like(xs, yback), cx0s,
                        sheet0_ls, lw=wall_lw, color=xcut_color, alpha=wall_alpha, zorder=3)
            if show_sheet1:
                ax.plot(xs, np.full_like(xs, yback), cx1s,
                        sheet1_ls, lw=wall_lw, color=xcut_color, alpha=wall_alpha, zorder=3)

        # y-cut projected onto back x-wall
        if show_cuts:
            if show_sheet0:
                ax.plot(np.full_like(ys, xback), ys, cy0s,
                        sheet0_ls, lw=wall_lw, color=ycut_color, alpha=wall_alpha, zorder=3)
            if show_sheet1:
                ax.plot(np.full_like(ys, xback), ys, cy1s,
                        sheet1_ls, lw=wall_lw, color=ycut_color, alpha=wall_alpha, zorder=3)

    ax.set_xlabel(xlabel, labelpad=10)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.set_zlabel(zlabel, labelpad=18)

    ax.zaxis.set_rotate_label(False)
    ax.zaxis.label.set_rotation(90)
    ax.zaxis.label.set_rotation_mode("anchor")
    ax.zaxis.label.set_va("center")
    ax.zaxis.label.set_ha("left")

    ax.grid(False)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.zaxis.set_major_locator(MaxNLocator(4))

    zfmt = ScalarFormatter(useMathText=True)
    zfmt.set_powerlimits((0, 0))
    zfmt.set_useOffset(False)
    ax.zaxis.set_major_formatter(zfmt)

    ax.xaxis.pane.set_edgecolor('black')
    ax.yaxis.pane.set_edgecolor('black')
    ax.zaxis.pane.set_edgecolor('black')
    ax.xaxis.pane.set_linewidth(1.5)
    ax.yaxis.pane.set_linewidth(1.5)
    ax.zaxis.pane.set_linewidth(1.5)

    ax.view_init(elev=elev, azim=azim)

    # Always set xlim and ylim to data ranges
    ax.set_xlim([xs[0], xs[-1]])
    ax.set_ylim([ys[0], ys[-1]])
    # 1. Calculate your raw absolute min and max (simplified syntax)
    raw_zmin = np.nanmin([np.min(Z0s), np.min(Z1s)])
    raw_zmax = np.nanmax([np.max(Z0s), np.max(Z1s)])

    # 2. Process them to get nice bounds (adds 5% padding by default)
    zlim_nice = get_nice_limits(raw_zmin, raw_zmax, padding_factor=0.05)

    # 3. Apply to your axis
    ax.set_zlim(zlim_nice)

    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, f"{filename_base}.svg"), format="svg", bbox_inches="tight")
    fig.savefig(os.path.join(output_dir, f"{filename_base}.png"), format="png", bbox_inches="tight")
    plt.close(fig)


def get_nice_limits(vmin, vmax, padding_factor=0.05):
    """
    Calculates padded and 'nicely' rounded limits for plotting.
    
    padding_factor: The percentage of the range to add to the top and bottom (0.05 = 5%)
    """
    rng = vmax - vmin
    
    # Fallback for flat data where max == min
    if rng == 0:
        rng = 1.0 if vmax == 0 else abs(vmax) * 0.1
        
    # 1. Find the order of magnitude of the data range
    scale = 10 ** np.floor(np.log10(rng))
    
    # 2. Determine a 'nice' step size based on the normalized range
    normalized_range = rng / scale
    if normalized_range <= 2:
        step = 0.2 * scale
    elif normalized_range <= 5:
        step = 0.5 * scale
    else:
        step = 1.0 * scale
        
    # 3. Add padding and snap outwards (floor for min, ceil for max) to the nearest step
    nice_vmin = np.floor((vmin - rng * padding_factor) / step) * step
    nice_vmax = np.ceil((vmax + rng * padding_factor) / step) * step
    
    return nice_vmin, nice_vmax


def plot_phase_rigidity_2d(base_net, ports_pair, x_star, var_links, k,
                           idx_w1, idx_w2, xmin, xmax, ymin, ymax,
                           gridx, gridy, output_dir, filename_base,
                           use_cache=True, cache_dir="./datafiles/",
                           design_name="default"):
    """
    Compute and plot 2D phase rigidity heatmap for two parameters.
    
    Parameters
    ----------
    base_net : Network
        Base network
    ports_pair : tuple
        Port pair indices
    x_star : ndarray
        Reference phase configuration
    var_links : list
        Variable link indices
    k : float
        Wavenumber
    idx_w1, idx_w2 : int
        Indices in var_links for the two parameters
    xmin, xmax, ymin, ymax : float
        Parameter ranges
    gridx, gridy : int
        Grid dimensions
    output_dir : str
        Output directory
    filename_base : str
        Base filename
    use_cache : bool, optional
        Whether to use cached data
    cache_dir : str, optional
        Cache directory
    design_name : str, optional
        Design identifier for cache filename (default: 'default')
    """
    os.makedirs(cache_dir, exist_ok=True)
    
    cache_filename = os.path.join(
        cache_dir,
        f"phase_rigidity_{design_name}_w{idx_w1}_w{idx_w2}"
        f"_x{xmin:.4f}to{xmax:.4f}"
        f"_y{ymin:.4f}to{ymax:.4f}"
        f"_gridx{gridx}_gridy{gridy}.npz"
    )

    if use_cache and os.path.exists(cache_filename):
        print(f"  Loading cached phase rigidity from: {cache_filename}")
        cached = np.load(cache_filename)
        xs_pr = cached['xs']
        ys_pr = cached['ys']
        rmin_grid = cached['rmin_grid']
        print(f"    loaded, shape={rmin_grid.shape}")
    else:
        print(f"  Computing phase rigidity grid for w{idx_w1} vs w{idx_w2}...")
        xs_pr = np.linspace(xmin, xmax, gridx)
        ys_pr = np.linspace(ymin, ymax, gridy)
        rmin_grid = np.zeros((gridy, gridx), dtype=float)

        for jj, dw2 in tqdm.tqdm(enumerate(ys_pr), total=gridy,
                                 desc=f"    w{idx_w1},w{idx_w2}"):
            for ii, dw1 in enumerate(xs_pr):
                x = np.array(x_star, float)
                x[idx_w1] = wrap_to_pi(x_star[idx_w1] + float(dw1))
                x[idx_w2] = wrap_to_pi(x_star[idx_w2] + float(dw2))
                A = A_at(base_net, ports_pair, x, var_links, k=k)
                rmin_grid[jj, ii] = phase_rigidity_min(A)

        np.savez(cache_filename, xs=xs_pr, ys=ys_pr, rmin_grid=rmin_grid)
        print(f"    saved to {cache_filename}")

    # Plot
    Xg_pr, Yg_pr = np.meshgrid(xs_pr, ys_pr)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    pcm = ax.pcolormesh(Xg_pr, Yg_pr, rmin_grid,
                        cmap='viridis', shading='auto',rasterized=True)
    ax.contour(Xg_pr, Yg_pr, rmin_grid, levels=10, colors='white', linewidths=0.8, alpha=0.7)
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label(r'Phase rigidity $r_{\mathrm{min}}$', fontsize=12)

    ax.set_xlabel(rf'$\delta w_{{{idx_w1}}}$ (rad)', fontsize=13)
    ax.set_ylabel(rf'$\delta w_{{{idx_w2}}}$ (rad)', fontsize=13)
    ax.set_title(rf'Phase rigidity: $w_{{{idx_w1}}}$ vs $w_{{{idx_w2}}}$', fontsize=13)
    ax.axhline(0, color='white', lw=0.8, ls='--', alpha=0.6)
    ax.axvline(0, color='white', lw=0.8, ls='--', alpha=0.6)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.tick_params(labelsize=11)
    # ax.set_aspect('equal')
    ax.set_box_aspect(1)
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    out_svg = os.path.join(output_dir, f"{filename_base}.svg")
    fig.savefig(out_svg, format='svg', bbox_inches='tight')
    out_png = os.path.join(output_dir, f"{filename_base}.png")
    fig.savefig(out_png, format='png', bbox_inches='tight')
    print(f"    saved {out_svg}")
    plt.close(fig)
