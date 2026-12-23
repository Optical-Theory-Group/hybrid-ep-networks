# -*- coding: utf-8 -*-
"""
Search for the operating point of the second example.

Goal: in the cross network with 8 internal links and 4 ports, find an EP of the 2x2
block for ports (0, 1) at which the response to the phases of links 0 and 1 is linear,
so that the eigenvalues form a Dirac cone over the (w1, w2) plane. With w1 and w2 the
phases of links 0 and 1, the conditions are

    Delta = 0,   dDelta/dw1 = 0,   dDelta/dw2 = 0

(the Jacobian of Delta with respect to (w1, w2) is zero). These are 6 real equations,
so 6 link phases are varied. All combinations of 6 internal links that contain links
0 and 1 are tried in turn, each from a zero start and a number of random starts.

A converged point is accepted only if
  - it is an EP (Delta very small and A - lambda*I singular),
  - the Hessian of Delta in the (w1, w2) plane is not degenerate, and
  - the eigenvalue gap grows linearly along 8 directions in the (w1, w2) plane.

After a solution is found, the index change dn = w / (k0 * L) needed on each varied
link is printed, to judge whether the phases can be realised.

Usage:
    python search_example2.py

The result is written to output/Jw_zero_Dirac_result.json. Note that Newton's method
from a random start is sensitive to rounding, so on a different machine the search
can stop at a different solution.
"""

import os, json, math, itertools
import numpy as np
import numpy.linalg as la

from lib.network import build_cross_8link_4port, wrap_to_pi, wrap_vec_to_pi, apply_phases_generic
from lib.eigenanalysis import See, A_block2, discriminant_2x2

# ---------- Parameters ----------
RNG_SEED          = 2025
K0                = 2*np.pi/(600e-9)   # fixed working wavelength, lambda = 600 nm

FD_H              = 2e-5               # step of the first-order finite differences
HESS_FD_H         = 5e-4               # step of the second-order finite differences

NEWTON_MAX_IT     = 60
NEWTON_TOLF       = 1e-10
NEWTON_TOLX       = 1e-10
LINESEARCH_STEPS  = 12

N_RANDOM_SEEDS    = 20                 # random starts per combination of links

# Thresholds of the EP check
DELTA_ABS_GATE    = 1e-9
SIGMA_REL_GATE    = 5e-8

# Threshold for the first derivatives
JW_GRAD_GATE      = 1e-8

# Thresholds for the Hessian
HESS_SMAX_ABS_GATE = 1e-4      # s_max has to be larger than this
HESS_SMIN_REL_GATE = 0.08      # s_min / s_max has to be at least this

# Test of the Dirac-cone scaling in the w plane
T_MIN_W           = 1e-4
T_MAX_W           = 5e-2
N_T_W             = 21
SLOPE_W_MIN       = 0.90
SLOPE_W_MAX       = 1.10

# Geometry
TARGET_R_UM       = 100.0      # radius of the ring of the cross network [um]
EXT_SCALE         = 1.10       # radius of the port nodes = EXT_SCALE * ring radius

PORTS_PAIR        = (0, 1)

OUT_DIR = "./output/"


# ==================== Small helpers ====================
def Anorm2(A):
    return float(la.norm(A, 2))

def phase_to_dn(net, link_index, phase_rad, k=K0):
    """
    Index change dn needed to realise the phase w on a link.
    Relation: w = k * dn * L  ->  dn = w / (k * L)
    """
    L = float(net.get_link(link_index).length)

    return float(phase_rad) / (float(k) * L)

def jordan_sigma_min_2x2(A):
    """Smallest singular value of A - lambda*I, with lambda the mean of the eigenvalues."""
    lam = 0.5*(A[0,0]+A[1,1])
    svals = la.svd(A - lam*np.eye(2), compute_uv=False)

    return float(np.min(svals)), lam

def eigenvalues_2x2(A):
    ev, _ = la.eig(A)

    return ev[0], ev[1]


# ---------- Delta(x) and its derivatives ----------
def Delta_and_A(base_net, ports_pair, x, var_links, k=K0):
    """
    x: phase vector, one entry per link in var_links
    Returns Delta(x), A(x)
    """
    net = apply_phases_generic(base_net, x, var_links, k)
    S = See(net, k)
    A = A_block2(S, ports_pair)
    D = discriminant_2x2(A)

    return D, A

def dDelta_dxi(base_net, ports_pair, x, var_links, idx, h=FD_H, k=K0):
    """Partial derivative of Delta with respect to the idx-th phase, by central differences."""
    x = np.asarray(x, float)
    xL = x.copy(); xR = x.copy()
    xL[idx] -= h; xR[idx] += h
    
    DL, _ = Delta_and_A(base_net, ports_pair, xL, var_links, k)
    DR, _ = Delta_and_A(base_net, ports_pair, xR, var_links, k)

    return (DR - DL)/(2*h)


# ==================== Residual F(x) ====================
def residual_F(base_net, ports_pair, x, var_links, w1_idx, w2_idx,
               h=FD_H, k=K0):
    """
    F(x) in R^6:
      [ Re Delta,
        Im Delta,
        Re dDelta/dw1,
        Im dDelta/dw1,
        Re dDelta/dw2,
        Im dDelta/dw2 ]

    w1 is the phase of link 0, at position w1_idx in x;
    w2 is the phase of link 1, at position w2_idx in x.
    """
    D, A = Delta_and_A(base_net, ports_pair, x, var_links, k)
    dD_dw1 = dDelta_dxi(base_net, ports_pair, x, var_links, idx=w1_idx, h=h, k=k)
    dD_dw2 = dDelta_dxi(base_net, ports_pair, x, var_links, idx=w2_idx, h=h, k=k)

    F = np.array([
        float(np.real(D)),
        float(np.imag(D)),
        float(np.real(dD_dw1)),
        float(np.imag(dD_dw1)),
        float(np.real(dD_dw2)),
        float(np.imag(dD_dw2)),
    ], float)

    return F, D, A, dD_dw1, dD_dw2

def jacobian_numeric(fun, x, h=FD_H):
    """
    Numerical Jacobian: central difference in each component of x.
    fun(x) -> (F, ...)
    """
    x = np.asarray(x, float)
    F0, *_ = fun(x)
    m = len(F0)
    n = len(x)
    J = np.zeros((m, n), float)

    for j in range(n):
        xL = x.copy(); xR = x.copy()
        xL[j] -= h; xR[j] += h
        FL, *_ = fun(xL)
        FR, *_ = fun(xR)
        J[:, j] = (FR - FL)/(2*h)

    return J


# ==================== Hessian in the w plane ====================
def hessian_w_plane(base_net, ports_pair, x, var_links, w1_idx, w2_idx,
                    h=HESS_FD_H, k=K0):
    """
    2x2 complex Hessian of Delta with respect to (w1, w2):
      H_ij = d^2 Delta / dw_i dw_j    (i, j in {1, 2})
    """
    x = np.asarray(x, float)
    H = np.zeros((2, 2), dtype=complex)
    base_D, _ = Delta_and_A(base_net, ports_pair, x, var_links, k)

    idxs = [w1_idx, w2_idx]

    # diagonal terms
    for a in range(2):
        ia = idxs[a]
        xL = x.copy(); xR = x.copy()
        xL[ia] -= h; xR[ia] += h
        DL, _ = Delta_and_A(base_net, ports_pair, xL, var_links, k)
        DR, _ = Delta_and_A(base_net, ports_pair, xR, var_links, k)
        H[a, a] = (DR - 2.0*base_D + DL)/(h*h)

    # mixed term
    i1, i2 = idxs[0], idxs[1]
    x_pp = x.copy(); x_pm = x.copy()
    x_mp = x.copy(); x_mm = x.copy()
    x_pp[i1] += h; x_pp[i2] += h
    x_pm[i1] += h; x_pm[i2] -= h
    x_mp[i1] -= h; x_mp[i2] += h
    x_mm[i1] -= h; x_mm[i2] -= h

    D_pp, _ = Delta_and_A(base_net, ports_pair, x_pp, var_links, k)
    D_pm, _ = Delta_and_A(base_net, ports_pair, x_pm, var_links, k)
    D_mp, _ = Delta_and_A(base_net, ports_pair, x_mp, var_links, k)
    D_mm, _ = Delta_and_A(base_net, ports_pair, x_mm, var_links, k)

    H12 = (D_pp - D_pm - D_mp + D_mm)/(4.0*h*h)
    H[0,1] = H12
    H[1,0] = H12

    return H

def analyze_hessian(H):
    """
    Build the real 2x2 matrix M_ij = |H_ij| from the complex Hessian H and
    return its singular values smax, smin and the ratio smin/smax.
    """
    M = np.abs(H.astype(complex))
    svals = la.svd(M, compute_uv=False)
    smax = float(svals[0])
    smin = float(svals[-1])
    cond = smin / smax if smax > 0 else 0.0

    return smax, smin, cond


# ==================== log-log fit and scaling test in the w plane ====================
def loglog_fit(t_arr, y_arr):
    """
    Fit log(y) = k * log(t) + b and return (k, b).
    The first third of the points is left out of the fit.
    """
    t = np.asarray(t_arr, float)
    y = np.asarray(y_arr, float)
    mask = (t > 0) & (y > 0)
    t = t[mask]; y = y[mask]

    if len(t) < 4:
        return float("nan"), float("nan")

    n = len(t)
    start = n // 3
    T = t[start:]
    Y = y[start:]

    X = np.log(T); Z = np.log(Y)
    A = np.vstack([X, np.ones_like(X)]).T
    k, b = la.lstsq(A, Z, rcond=None)[0]

    return float(k), float(b)

def scaling_w_plane_check(base_net, ports_pair, x_star, var_links, w1_idx, w2_idx):
    """
    Scaling test along 8 directions in the w1-w2 plane:
      - directions theta = 0, 45, ..., 315 degrees
      - t in [T_MIN_W, T_MAX_W], logarithmically spaced
      - gap = |lambda+ - lambda-|
      - fitted log-log slope k(theta)
    """

    print("\n[scaling] w1-w2 plane directions (Dirac test):")
    angles_deg = [0,45,90,135,180,225,270,315]
    angles_rad = [np.deg2rad(a) for a in angles_deg]
    ts = np.geomspace(T_MIN_W, T_MAX_W, N_T_W)

    slopes = []

    for theta_deg, theta in zip(angles_deg, angles_rad):
        dir6 = np.zeros(len(var_links), float)
        dir6[w1_idx] = math.cos(theta)
        dir6[w2_idx] = math.sin(theta)

        gaps = []
        for t in ts:
            x = x_star + t*dir6
            xw = wrap_vec_to_pi(x)
            D, A = Delta_and_A(base_net, ports_pair, xw, var_links, k=K0)
            lam1, lam2 = eigenvalues_2x2(A)
            gap = abs(lam1 - lam2)
            gaps.append(gap)

        gaps = np.asarray(gaps, float)
        k, b = loglog_fit(ts, gaps)
        slopes.append((theta_deg, k))
        print(f"   dir theta = {theta_deg:5.1f} deg : slope = {k: .3f}")

    ks = [k for _,k in slopes]
    ok = all((SLOPE_W_MIN <= k <= SLOPE_W_MAX) for k in ks if not math.isnan(k))

    if ok:
        print(f"[scaling] all directions in the w plane are inside the window "
              f"[{SLOPE_W_MIN:.2f}, {SLOPE_W_MAX:.2f}]")
    else:
        print("[scaling] at least one direction is outside the window.")

    return ok, slopes


# ==================== Newton solve ====================
def newton_Jw_zero(base_net, ports_pair, x0, var_links, w1_idx, w2_idx,
                   tolF=NEWTON_TOLF, tolX=NEWTON_TOLX,
                   max_it=NEWTON_MAX_IT, h=FD_H, k=K0):
    """
    Solve F(x) = 0 for the phases x of the links in var_links.
    The positions of w1 and w2 in x are w1_idx and w2_idx.
    """
    x = np.array(x0, float)
    for it in range(max_it):
        F, D, A, dD1, dD2 = residual_F(
            base_net, ports_pair, x, var_links, w1_idx, w2_idx, h=h, k=k
        )
        nF = la.norm(F)
        print(f"[iter {it:02d}] ||F||={nF:.3e}, "
              f"x=({', '.join(f'{wrap_to_pi(v):+.3f}' for v in x)})")

        if nF < tolF:
            break

        J = jacobian_numeric(
            lambda z: residual_F(base_net, ports_pair, z, var_links,
                                 w1_idx, w2_idx, h=h, k=k),
            x, h=h
        )

        try:
            dx = la.solve(J, -F)
        except la.LinAlgError:
            dx = la.lstsq(J, -F, rcond=None)[0]

        # line search: halve the step until the residual decreases
        alpha = 1.0
        improved = False
        for _ in range(LINESEARCH_STEPS):
            xt = x + alpha*dx
            xt = wrap_vec_to_pi(xt)
            Ft, *_ = residual_F(base_net, ports_pair, xt, var_links,
                                 w1_idx, w2_idx, h=h, k=k)
            if la.norm(Ft) < nF:
                x = xt
                improved = True
                break

            alpha *= 0.5

        if (not improved) and la.norm(dx)*alpha < tolX:
            break

    F, D, A, dD1, dD2 = residual_F(
        base_net, ports_pair, x, var_links, w1_idx, w2_idx, h=h, k=k
    )
    
    return x, F, D, A, dD1, dD2


# ==================== Main search ====================
def main():
    np.random.seed(RNG_SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    base_net, r_inscribed = build_cross_8link_4port(target_r_um=TARGET_R_UM, ext_scale=EXT_SCALE)
    ports_pair = PORTS_PAIR

    all_internal = tuple(range(8))  # 0..7
    combos = [
        comb for comb in itertools.combinations(all_internal, 6)
        if (0 in comb and 1 in comb)
    ]

    print(f"total var_links combinations (contain 0 & 1): {len(combos)}")
    best = None

    for cid, var_links in enumerate(combos, 1):
        var_links = tuple(var_links)
        dim = len(var_links)
        w1_idx = var_links.index(0)  # position of link 0 in x
        w2_idx = var_links.index(1)  # position of link 1 in x

        print("\n====================================================")
        print(f"[combo #{cid:02d}] var_links = {var_links}")
        print("====================================================")

        # starting points: all zeros, then a number of random points
        seeds = [np.zeros(dim, float)]
        for _ in range(N_RANDOM_SEEDS):
            seeds.append(np.random.uniform(-np.pi, np.pi, size=dim))

        for sid, x0 in enumerate(seeds, 1):
            print(f"\n[seed #{sid:02d}] x0=({', '.join(f'{v:+.3f}' for v in x0)})")
            x_sol, F_sol, D_sol, A_sol, dD1_sol, dD2_sol = newton_Jw_zero(
                base_net, ports_pair, x0, var_links, w1_idx, w2_idx,
                tolF=NEWTON_TOLF, tolX=NEWTON_TOLX,
                max_it=NEWTON_MAX_IT, h=FD_H, k=K0
            )
            nF = la.norm(F_sol)
            print(f"[seed #{sid:02d}] final ||F||={nF:.3e}")

            if nF > NEWTON_TOLF:
                print(f"[seed #{sid:02d}] not converged to tolerance; skip.")
                continue

            # EP check: Delta very small and A - lambda*I singular
            An = Anorm2(A_sol)
            smin, lam = jordan_sigma_min_2x2(A_sol)
            print(f"[EP-check] |Delta|={abs(D_sol):.3e}, ||A||={An:.3e}, "
                  f"smin(A-lambda*I)={smin:.3e}, lambda={lam:.6e}")

            cond_delta = (abs(D_sol) < DELTA_ABS_GATE*(An**2 + 1.0))
            cond_sigma = (smin < SIGMA_REL_GATE*An) if An > 0 else True

            if not (cond_delta and cond_sigma):
                print(f"[seed #{sid:02d}] EP check failed; continue.")
                continue

            # first derivatives along w1 and w2
            g1 = abs(dD1_sol)
            g2 = abs(dD2_sol)
            print(f"[Jw-check] |dDelta/dw1|={g1:.3e}, |dDelta/dw2|={g2:.3e}")

            if g1 > JW_GRAD_GATE or g2 > JW_GRAD_GATE:
                print(f"[seed #{sid:02d}] first derivatives not small enough; continue.")
                continue

            # Hessian check
            H = hessian_w_plane(base_net, ports_pair, x_sol, var_links,
                                w1_idx, w2_idx, h=HESS_FD_H, k=K0)
            smax_H, smin_H, cond_H = analyze_hessian(H)
            print(f"[Hessian] H_w =\n{H}")
            print(f"[Hessian] smax={smax_H:.3e}, smin={smin_H:.3e}, "
                  f"smin/smax={cond_H:.3e}")

            cond_h_smax = (smax_H >= HESS_SMAX_ABS_GATE)
            cond_h_full = (cond_H >= HESS_SMIN_REL_GATE)

            if not (cond_h_smax and cond_h_full):
                print(f"[seed #{sid:02d}] Hessian rank/scale condition failed; continue.")
                continue

            # numerical test of the Dirac-cone scaling
            ok_dirac, slopes = scaling_w_plane_check(
                base_net, ports_pair, x_sol, var_links, w1_idx, w2_idx
            )
            if not ok_dirac:
                print(f"[seed #{sid:02d}] Dirac-cone scaling failed; continue.")
                continue

            print(f"[seed #{sid:02d}] found an EP with linear response to links 0 and 1.")
            best = dict(
                kind="EP_with_Jw_zero_Dirac_large_geom",
                var_links=list(var_links),
                w1_idx=int(w1_idx),
                w2_idx=int(w2_idx),
                phases=[float(wrap_to_pi(v)) for v in x_sol],
                residual_norm=float(nF),
                Delta=[float(np.real(D_sol)), float(np.imag(D_sol))],
                dDelta_dw1=[float(np.real(dD1_sol)), float(np.imag(dD1_sol))],
                dDelta_dw2=[float(np.real(dD2_sol)), float(np.imag(dD2_sol))],
                lambda_ep=[float(np.real(lam)), float(np.imag(lam))],
                sigma_min=float(smin),
                A_norm=float(An),
                H_w=[[float(H[0,0].real), float(H[0,0].imag),
                      float(H[0,1].real), float(H[0,1].imag)],
                     [float(H[1,0].real), float(H[1,0].imag),
                      float(H[1,1].real), float(H[1,1].imag)]],
                H_smax=float(smax_H),
                H_smin=float(smin_H),
                H_cond=float(cond_H),
                slopes_w_plane=[{"theta_deg": float(d), "k": float(k)} for d,k in slopes],
                seed_used=[float(v) for v in x0],
                RNG_SEED=int(RNG_SEED),
                target_r_um=float(TARGET_R_UM),
                ext_scale=float(EXT_SCALE),
            )
            break  # leave the loop over seeds

        if best is not None:
            break  # leave the loop over combinations

    if best is None:
        print("\nNo solution found in any combination.")
        return

    # ---- save the result ----
    out_json = os.path.join(OUT_DIR, "Jw_zero_Dirac_result.json")
    with open(out_json, "w") as f:
        json.dump(best, f, indent=2)
    print(f"\nresult written to {out_json}")
    print("phases (wrapped to (-pi,pi]) for var_links:")
    for lid, phi in zip(best["var_links"], best["phases"]):
        print(f"  link {lid}: phase = {phi:+.6f} rad")

    # ---- index change needed to realise these phases ----
    print("\nRequired dn to realize these phases (lambda0 = 600 nm)")
    for lid, phi in zip(best["var_links"], best["phases"]):
        L_um = float(base_net.get_link(lid).length) * 1e6
        dn = phase_to_dn(base_net, lid, phi, k=K0)
        print(f"  link{lid}: dn = {dn:+.6e}   (phase={phi:+.6f} rad, L={L_um:7.3f} um)")


if __name__ == "__main__":
    main()
