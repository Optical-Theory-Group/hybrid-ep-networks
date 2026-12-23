# -*- coding: utf-8 -*-
"""
Search for the operating point of the first example.

Goal: in the cross network with 8 internal links and 4 ports, find an EP of the 2x2
block for ports (0, 1) at which the response to the phase of link 0 is linear. The
conditions are

    Delta = 0   and   dDelta/dw0 = 0,

where Delta is the discriminant of the block and w0 the phase of link 0. These are
4 real equations, so 4 link phases are varied. All combinations of 4 internal links
that contain link 0 are tried in turn, each from a zero start and a number of random
starts, until a solution is found.

The phase w of a link is injected through its refractive index, dn = w / (k0 * L),
so for a longer link the same phase needs a smaller index change. The required dn
of each varied link is printed at the end.

Usage:
    python search_example1.py

The result is written to output/w1_linear_EP_result_large.json. Note that Newton's
method from a random start is sensitive to rounding, so on a different machine the
search can stop at a different solution.
"""

import os, json, itertools
import numpy as np
import numpy.linalg as la

from lib.network import build_cross_8link_4port, wrap_to_pi, wrap_vec_to_pi, apply_phases_generic
from lib.eigenanalysis import See, A_block2, discriminant_2x2

# ================================================================
# Parameters
# ================================================================
RNG_SEED          = 2025

LAMBDA0           = 600e-9          # working wavelength 600 nm
K0                = 2*np.pi/LAMBDA0

TARGET_R_UM       = 100.0           # radius of the ring of the cross network [um]

FD_H              = 2e-5            # step of the first-order finite differences
NEWTON_MAX_IT     = 60
NEWTON_TOLF       = 1e-10
NEWTON_TOLX       = 1e-10
LINESEARCH_STEPS  = 12

N_RANDOM_SEEDS    = 20              # random starts per combination of links

# Thresholds of the EP check
DELTA_ABS_GATE    = 1e-9
SIGMA_REL_GATE    = 5e-8

PORTS_PAIR        = (0, 1)
SPECIAL_LINK      = 0               # the link with the linear response

OUT_DIR = "./output/"


# ==================== Discriminant and its derivatives ====================
def Anorm2(A):
    return float(la.norm(A, 2))

def jordan_sigma_min_2x2(A):
    """Smallest singular value of A - lambda*I, with lambda the mean of the eigenvalues."""
    lam = 0.5*(A[0,0]+A[1,1])
    svals = la.svd(A - lam*np.eye(2), compute_uv=False)
    return float(np.min(svals)), lam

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


# ==================== Residual F(x): EP + linear response to one link ====================
def residual_single_linear(base_net, ports_pair, x, var_links, special_idx,
                           h=FD_H, k=K0):
    """
    F(x) in R^4:
      [ Re Delta,
        Im Delta,
        Re dDelta/du,
        Im dDelta/du ]

    where u is the phase of the special link, at position special_idx in x.
    """
    D, A = Delta_and_A(base_net, ports_pair, x, var_links, k)
    dD_du = dDelta_dxi(base_net, ports_pair, x, var_links,
                       idx=special_idx, h=h, k=k)
    
    F = np.array([
        float(np.real(D)),
        float(np.imag(D)),
        float(np.real(dD_du)),
        float(np.imag(dD_du)),
    ], float)

    return F, D, A, dD_du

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


# ==================== Newton solve of F = 0 ====================
def newton_single_linear(base_net, ports_pair, x0, var_links, special_idx,
                         tolF=NEWTON_TOLF, tolX=NEWTON_TOLX,
                         max_it=NEWTON_MAX_IT, h=FD_H, k=K0):
    """
    Solve F(x) = 0 for the phases x of the links in var_links, with
      F = [Re Delta, Im Delta, Re dDelta/du, Im dDelta/du].
    special_idx is the position of u in x.
    """
    x = np.array(x0, float)
    
    for it in range(max_it):
        F, D, A, dD_du = residual_single_linear(
            base_net, ports_pair, x, var_links, special_idx, h=h, k=k
        )
    
        nF = la.norm(F)
        print(f"[iter {it:02d}] ||F||={nF:.3e}, "
              f"x=({', '.join(f'{wrap_to_pi(v):+.3f}' for v in x)})")

        if nF < tolF:
            break

        J = jacobian_numeric(
            lambda z: residual_single_linear(
                base_net, ports_pair, z, var_links, special_idx, h=h, k=k
            ),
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
            Ft, *_ = residual_single_linear(
                base_net, ports_pair, xt, var_links, special_idx, h=h, k=k
            )
    
            if la.norm(Ft) < nF:
                x = xt
                improved = True
                break
    
            alpha *= 0.5

        if (not improved) and la.norm(dx)*alpha < tolX:
            break

    F, D, A, dD_du = residual_single_linear(
        base_net, ports_pair, x, var_links, special_idx, h=h, k=k
    )
    
    return x, F, D, A, dD_du


# ==================== Search over combinations of links ====================
def search_linear_EP_for_link(base_net, ports_pair, special_link):
    """
    Try every combination of 4 internal links that contains special_link and return
    the first EP found with zero dDelta/du, where u is the phase of special_link.
    """
    
    all_internal = tuple(range(8))      # 0..7
    combos = [
        comb for comb in itertools.combinations(all_internal, 4)
        if (special_link in comb)
    ]

    print(f"special_link = {special_link}")
    print(f"total var_links combinations (contain {special_link}): {len(combos)}")

    best = None

    for cid, var_links in enumerate(combos, 1):
        var_links = tuple(var_links)
        dim = len(var_links)
        special_idx = var_links.index(special_link)

        print("\n----------------------------------------------------")
        print(f"[combo #{cid:02d}] var_links = {var_links}")
        print("----------------------------------------------------")

        # starting points: all zeros, then a number of random points
        seeds = [np.zeros(dim, float)]
        for _ in range(N_RANDOM_SEEDS):
            seeds.append(np.random.uniform(-np.pi, np.pi, size=dim))

        for sid, x0 in enumerate(seeds, 1):
            print(f"\n[seed #{sid:02d}] x0="
                  f"({', '.join(f'{v:+.3f}' for v in x0)})")

            x_sol, F_sol, D_sol, A_sol, dD_sol = newton_single_linear(
                base_net, ports_pair, x0, var_links, special_idx,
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

            print(f"[seed #{sid:02d}] found an EP with linear response to link {special_link}.")
            best = dict(
                kind="EP_with_linear_w1",
                special_link=int(special_link),
                special_label="w1",
                var_links=list(var_links),
                special_idx=int(special_idx),
                phases=[float(wrap_to_pi(v)) for v in x_sol],
                residual_norm=float(nF),
                Delta=[float(np.real(D_sol)), float(np.imag(D_sol))],
                dDelta_du=[float(np.real(dD_sol)), float(np.imag(dD_sol))],
                lambda_ep=[float(np.real(lam)), float(np.imag(lam))],
                sigma_min=float(smin),
                A_norm=float(An),
                seed_used=[float(v) for v in x0],
                RNG_SEED=int(RNG_SEED),
            )
            break  # leave the loop over seeds

        if best is not None:
            break  # leave the loop over combinations

    return best


# ==================== Required index change ====================
def report_required_dn(base_net, result):
    """Print the index change needed on each varied link to realise its phase."""
    var_links = result["var_links"]
    phases = np.array(result["phases"], float)
    print(f"\nRequired dn (lambda0 = {LAMBDA0*1e9:.1f} nm)")

    for lid, w in zip(var_links, phases):
        L = float(base_net.get_link(lid).length)  # [m]
        dn = float(w) / (K0 * L)
        print(f"  link{lid}: dn = {dn:+.6e}   (phase={w:+.6f} rad, L={L*1e6:.3f} um)")


# ==================== main ====================
def main():
    np.random.seed(RNG_SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    base_net, _ = build_cross_8link_4port(target_r_um=TARGET_R_UM)

    best = search_linear_EP_for_link(base_net, PORTS_PAIR, special_link=SPECIAL_LINK)

    if best is None:
        print("\nNo solution found.")
        return

    out_json = os.path.join(OUT_DIR, "w1_linear_EP_result_large.json")
    with open(out_json, "w") as f:
        json.dump(best, f, indent=2)

    print(f"\nresult written to {out_json}")
    print("phases (wrapped to (-pi,pi]) for var_links:")

    for lid, phi in zip(best["var_links"], best["phases"]):
        print(f"  link {lid}: phase = {phi:+.6f} rad")

    report_required_dn(base_net, best)


if __name__ == "__main__":
    main()
