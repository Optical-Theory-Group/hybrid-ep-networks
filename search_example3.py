#!/usr/bin/env python3
"""
Search for the operating point of the third example.

Goal: find an exceptional point (EP) of the 2x2 scattering block for ports (0, 1) of the
four-port cross network whose eigenvalue splitting
- grows as t^(3/2) under a uniform ("thermal") change of all link phases, and
- keeps the ordinary s^(1/2) response when a single "signal" link is perturbed,

and certify it in extended precision. The model, the root search and the certification
are in lib/triple_zero.py.

Procedure:
1. Levenberg-Marquardt from many random phase settings (vectorized, with the exact
   Jacobian). Converged points are polished by Newton's method and merged modulo 2*pi.
2. Settings related by a sign flip of the wave at a vertex (pi added to every link at
   that vertex) give the same A up to the sign convention of a port. They are grouped.
3. Every root is characterized: defective part, EP eigenvalue, signal and thermal
   prefactors, and the perturbation size up to which each power law holds.
4. The best root is refined by Newton's method in mpmath and certified. The Taylor
   coefficients of Delta along v are evaluated from the exact recursion and,
   independently, by a contour rule applied to a second, unreduced implementation of S.

Usage:
    python search_example3.py
        Search, select, certify and write the JSON files
    python search_example3.py --starts 3000000 --workers 12
        The search used for the paper
    python search_example3.py --from-candidates output/ep3_candidates.json --pick 9
        Certify another candidate of an earlier search
    python search_example3.py --certify-only FILE
        Re-certify the point stored in a result file

The default run (200000 random starts, about six minutes on one core) selects the same
point as the longer one. Outputs, in the output folder:
- ep3_tempdrift_suppress_result.json: the chosen point, in the layout of the result
  files of the other examples, with the phases in double precision and as 50-digit
  strings
- ep3_candidates.json: every root found
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import mpmath as mp
import numpy as np

from lib.triple_zero import (K0, LEAD_UM, LINKS, MARGIN, MIN_DEFECT, N_REF, RADIUS_UM,
                             SIGNAL_TOL, THERMAL_TOL, V_THERMAL, WAVELENGTH_NM, WINDOW,
                             certify, characterise, discriminant, equivalent_settings,
                             find_roots, g_factors, gauge_moves, group_equivalent, is_valid,
                             mp_refine, port_block, rank_key, scattering_matrix, splitting)


# ----------------------------------------------------------------------------
# Output Helpers
# ----------------------------------------------------------------------------

def _jsonable(obj):
    """
    Convert numpy and complex values to types that json can write.

    Dicts, lists and tuples are converted recursively; complex numbers become
    [real, imag] pairs.

    Parameters
    ----------
    obj : object
        Value to convert

    Returns
    -------
    object
        The converted value
    """
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (complex, np.complexfloating)):
        return [float(obj.real), float(obj.imag)]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def candidate_record(info, hits=None, members_found=None):
    """
    Build the record of a root as stored in the candidates file.

    Parameters
    ----------
    info : dict
        Figures of merit of the root, from characterise()
    hits : int, optional
        Number of converged starts that reached the root's class
    members_found : int, optional
        Number of members of the class that were found independently

    Returns
    -------
    dict
        JSON-ready record
    """
    rec = {k: v for k, v in info.items()}
    rec["valid"] = bool(is_valid(info))
    if hits is not None:
        rec["hits"] = hits
        rec["equivalent_settings_found"] = members_found
    return _jsonable(rec)


def build_result(theta_hp, sign, ports, free, signal_link, cert, search_meta, dps):
    """
    Build the result dictionary, in the layout of the result files of the other examples.

    Parameters
    ----------
    theta_hp : list of str
        The eight link phases as decimal strings
    sign : int
        Sheet of the vanishing factor (+1 for g_+, -1 for g_-)
    ports : tuple of int
        Pair of observed ports
    free : list of int
        Programmable links
    signal_link : int
        Link carrying the signal
    cert : dict
        Certification report, from certify()
    search_meta : dict
        Description of the search
    dps : int
        Decimal digits of the stored phases

    Returns
    -------
    dict
        JSON-ready result
    """
    # Phases in double precision and as decimal strings
    with mp.workdps(dps):
        theta_mp = [mp.mpf(t) for t in theta_hp]
        phases8 = [float(t) for t in theta_mp]
        digits = [mp.nstr(t, dps, strip_zeros=False) if t != 0 else "0" for t in theta_mp]

    # Double-precision evaluation at the stored phases
    a = port_block(scattering_matrix(np.array(phases8)), ports)
    gp, gm = g_factors(a)
    eigvals = np.linalg.eigvals(a)
    m = cert["matrix"]

    # Gauge-equivalent settings of the same point
    equivalents = [dict(sheet="+" if s > 0 else "-", phases8=t.tolist())
                   for t, s in equivalent_settings(np.array(phases8), sign, free, ports)[1:]]

    return _jsonable({
        "kind": "EP2_with_thermal_response_suppressed_to_t^(3/2)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "generator": "search_example3.py",
        "ports_pair": list(ports),
        "var_links": list(free),
        "phases": [phases8[j] for j in free],
        "phases8": phases8,
        "phases_hp": [digits[j] for j in free],
        "phases8_hp": digits,
        "hp_digits": dps,
        "signal_link": signal_link,
        "v_temp": V_THERMAL.tolist(),
        "sheet": "+" if sign > 0 else "-",
        "sheet_note": "g_sheet = (A11 - A22)/2 + sheet*i*A12 has a triple zero along v_temp; "
                      "the other factor is the defective part",
        "residual_norm": float(abs(gp if sign > 0 else gm)),
        "metrics": {
            "Delta": discriminant(a),
            "Delta_abs": float(abs(discriminant(a))),
            "gap_from_sqrtDelta": float(splitting(a)),
            "eigen_gap_numpy": float(abs(eigvals[0] - eigvals[1])),
            "sigma_min": float(min(abs(gp), abs(gm))),
            "sigma_max": float(max(abs(gp), abs(gm))),
            "defect_ratio": float(min(abs(gp), abs(gm)) / max(abs(gp), abs(gm))),
            "A_norm": float(np.linalg.norm(a, 2)),
            "lambda_ep": 0.5 * (a[0, 0] + a[1, 1]),
            "eigvals": [eigvals[0], eigvals[1]],
            "note": "double-precision evaluation at 'phases8'; "
                    "see 'certification' for the exact values",
        },
        "certification": cert,
        "equivalent_settings": equivalents,
        "search": search_meta,
        "geometry": {
            "K0": K0,
            "LAMBDA0": float(WAVELENGTH_NM) * 1e-9,
            "TARGET_R_UM": float(RADIUS_UM),
            "ext_scale": float(1 + LEAD_UM / RADIUS_UM),
            "n": float(N_REF),
            "links": [list(e) for e in LINKS],
        },
    })


def print_table(records, log=print, limit=15):
    """
    Print a table of the best candidates.

    Parameters
    ----------
    records : list of dict
        Candidate records, best first
    log : callable, optional
        Function used for output, default print
    limit : int, optional
        Number of rows, default 15
    """
    log(f"    {'#':>3} {'valid':>5} {'hits':>6} {'sigma_max':>9} {'|lam|':>6} {'||A||':>6} "
        f"{'c_signal':>8} {'c_thermal':>9} {'t-limit +/-':>17} {'s-limit +/-':>17}")

    for i, r in enumerate(records[:limit]):
        lam = complex(*r["lambda_ep"])
        log(f"    {i + 1:>3} {str(r['valid']):>5} {r.get('hits', 0):>6} {r['defect']:>9.4f} "
            f"{abs(lam):>6.3f} {r['a_norm']:>6.3f} {r['signal_prefactor']:>8.3f} "
            f"{r['thermal_prefactor']:>9.3f} "
            f"{r['thermal_limit'][0]:>8.2e}/{r['thermal_limit'][1]:<8.2e} "
            f"{r['signal_limit'][0]:>8.2e}/{r['signal_limit'][1]:<8.2e}")


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------

def search(ports, free, signal_link, n_starts, seed, workers=1, both_sheets=False, log=print):
    """
    Find, group, characterize and rank the roots of the triple-zero system.

    Parameters
    ----------
    ports : tuple of int
        Pair of observed ports
    free : list of int
        Programmable links
    signal_link : int
        Link carrying the signal
    n_starts : int
        Number of random starts per sheet
    seed : int
        Seed of the random starts
    workers : int, optional
        Number of worker processes, default 1
    both_sheets : bool, optional
        Search the g_- sheet even when it mirrors the g_+ sheet, default False
    log : callable, optional
        Function used for progress output, default print

    Returns
    -------
    records : list of dict
        Candidate records, best first
    meta : dict
        Description of the search
    """
    # A vertex flip at an observed port maps one sheet onto the other, so one sheet is enough
    mirrored = any(factor < 0 for _, factor in gauge_moves(free, ports))
    sheets = (+1,) if mirrored and not both_sheets else (+1, -1)
    name = {+1: "+", -1: "-"}

    # Find the roots on each sheet
    roots, hits, n_conv = {}, {}, {}
    for sign in sheets:
        roots[sign], hits[sign], n_conv[sign] = find_roots(ports, sign, free, V_THERMAL,
                                                           n_starts, seed,
                                                           workers=workers, log=log)
        once = int(np.sum(hits[sign] == 1))
        log(f"  sheet {name[sign]}: {len(roots[sign])} distinct roots from "
            f"{n_conv[sign]} converged starts; "
            f"{once} found only once (estimated unseen fraction of converged starts "
            f"{once / max(n_conv[sign], 1):.1e})")

    # Group gauge-equivalent settings
    classes = group_equivalent(roots, hits, free, ports)
    n_gauge = 2 ** len(gauge_moves(free, ports))
    n_searched = n_gauge // 2 if mirrored and len(sheets) == 1 else n_gauge
    log(f"  {len(classes)} classes of gauge-equivalent settings "
        f"({n_gauge} settings per class, {n_searched} of them on the searched sheets)")

    # Characterize and rank the classes
    ranked = []
    for c in classes:
        info = characterise(c["theta"], c["sign"], ports, free, V_THERMAL, signal_link)
        ranked.append((rank_key(info), candidate_record(info, c["hits"], c["members_found"])))
    ranked.sort(key=lambda kr: kr[0], reverse=True)

    records = [r for _, r in ranked]
    for i, r in enumerate(records):
        r["rank"] = i + 1

    # Description of the search, stored with the results
    meta = dict(
        method="Levenberg-Marquardt multistart on (g, Dv g, Dv^2 g) with exact Jacobian",
        starts_per_sheet=n_starts,
        seed=seed,
        sheets_searched=[name[sg] for sg in sheets],
        converged_starts={name[sg]: n_conv[sg] for sg in sheets},
        distinct_roots={name[sg]: len(roots[sg]) for sg in sheets},
        found_only_once={name[sg]: int(np.sum(hits[sg] == 1)) for sg in sheets},
        settings_per_class=n_gauge,
        settings_per_class_on_searched_sheets=n_searched,
        classes=len(classes),
        valid_classes=sum(r["valid"] for r in records),
        validity=f"sigma_max >= {MIN_DEFECT}; local exponent within {THERMAL_TOL} of 3/2 "
                 f"(thermal) and {SIGNAL_TOL} of 1/2 (signal) for perturbations of either "
                 f"sign up to {WINDOW:g} rad",
        ranking=f"valid first; then roots whose power laws hold up to {MARGIN:g} x {WINDOW:g} "
                f"rad for either sign; then the largest signal prefactor "
                f"2 sqrt(sigma_max |dg/dtheta_signal|)",
    )
    return records, meta


# ----------------------------------------------------------------------------
# Main Execution
# ----------------------------------------------------------------------------

def main(argv=None):
    """
    Run the search, select a candidate and certify it.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments, default sys.argv[1:]

    Returns
    -------
    int
        Exit code (0 on success)
    """
    parser = argparse.ArgumentParser(
        description="Find and certify an EP whose thermal response is suppressed to t^(3/2).")
    parser.add_argument("--ports", type=int, nargs=2, default=[0, 1],
                        help="observed ports (default 0 1)")
    parser.add_argument("--links", type=int, nargs="+", default=[0, 1, 2, 4, 5, 6],
                        help="programmable links; the others are held at zero "
                             "(default 0 1 2 4 5 6)")
    parser.add_argument("--signal-link", type=int, default=2,
                        help="link carrying the signal (default 2)")
    parser.add_argument("--starts", type=int, default=200000,
                        help="random starts per sheet (default 200000)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=1,
                        help="worker processes for the search; the result does not depend "
                             "on it (default 1)")
    parser.add_argument("--both-sheets", action="store_true",
                        help="search the g_- sheet too even when it mirrors the g_+ sheet")
    parser.add_argument("--dps", type=int, default=50,
                        help="decimal digits of the certification (default 50)")
    parser.add_argument("--out", default="output/ep3_tempdrift_suppress_result.json",
                        help="result file")
    parser.add_argument("--candidates", default="output/ep3_candidates.json",
                        help="file listing every root found")
    parser.add_argument("--pick", type=int, default=1,
                        help="certify the candidate of this rank (default 1)")
    parser.add_argument("--from-candidates", metavar="FILE",
                        help="skip the search and take the candidate from an existing "
                             "candidates file")
    parser.add_argument("--certify-only", metavar="FILE",
                        help="skip the search; refine and certify the point stored in a "
                             "result file")
    args = parser.parse_args(argv)

    # Show progress lines as soon as they are printed
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    ports = tuple(args.ports)
    free = sorted(args.links)
    signal_link = args.signal_link
    t_start = time.time()

    if args.certify_only:
        # Start from the point stored in a result file
        with open(args.certify_only) as fh:
            stored = json.load(fh)
        ports = tuple(stored["ports_pair"])
        free = list(stored["var_links"])
        signal_link = stored.get("signal_link", signal_link)
        sign = +1 if stored.get("sheet", "+") == "+" else -1
        start = stored.get("phases8_hp") or stored["phases8"]
        meta = stored.get("search", {})
        print(f"Re-certifying the point in {args.certify_only}")
    else:
        if args.from_candidates:
            # Read the candidates of an earlier search
            with open(args.from_candidates) as fh:
                listing = json.load(fh)
            ports = tuple(listing["ports_pair"])
            free = list(listing["var_links"])
            signal_link = listing["signal_link"]
            records = listing["candidates"]
            meta = dict(listing["search"])
            print(f"Candidates read from {args.from_candidates}")
        else:
            # Search for the roots and write the candidates file
            print(f"Searching: ports {ports}, programmable links {free}, signal link {signal_link}")
            print(f"  thermal direction v = {np.array2string(V_THERMAL, precision=6)}")
            records, meta = search(ports, free, signal_link, args.starts, args.seed,
                                   workers=args.workers, both_sheets=args.both_sheets)
            with open(args.candidates, "w") as fh:
                json.dump(dict(ports_pair=list(ports), var_links=free, signal_link=signal_link,
                               search=meta, candidates=records), fh, indent=1)
            print(f"  wrote {args.candidates}   ({time.time() - t_start:.0f} s)")

        if not records:
            print("  No root of the triple-zero system was found.")
            return 1

        # Show the candidates and pick one
        print(f"  {meta['valid_classes']} of {meta['classes']} classes are valid "
              f"({meta['validity']})")
        print_table(records)
        if not 1 <= args.pick <= len(records):
            print(f"  --pick {args.pick} is outside 1..{len(records)}")
            return 1

        chosen = records[args.pick - 1]
        if not chosen["valid"]:
            print(f"  Candidate {args.pick} is not valid in this configuration; nothing certified.")
            return 1
        sign = chosen["sign"]
        start = chosen["theta"]
        meta["certified_rank"] = args.pick
        meta["certified_candidate_hits"] = chosen["hits"]

    # Refine the candidate in mpmath
    print(f"Refining candidate on sheet {'+' if sign > 0 else '-'} to {args.dps} digits")
    theta_mp, newton_history = mp_refine(start, sign, ports, free, dps=args.dps + 10)
    print("  residual norm before each Newton step: " + "  ".join(newton_history))
    with mp.workdps(args.dps):
        theta_hp = [mp.nstr(t, args.dps, strip_zeros=False) if t != 0 else "0"
                    for t in theta_mp]

    # Certify the point from the stored digits
    print("Certifying from the stored digits")
    cert = certify(theta_hp, sign, ports, free, signal_link, dps=args.dps)
    cert["root_regularity"]["newton_residual_norms"] = newton_history

    # Write the result file
    result = build_result(theta_hp, sign, ports, free, signal_link, cert, meta, args.dps)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)

    # Print a summary
    m = cert["matrix"]
    f = cert["fitted_slopes"]
    lim = cert["power_law_upper_limits"]
    print(f"  phases8 = {result['phases8']}")
    print(f"  lambda_EP = {complex(*m['lambda_ep']):.10f}"
          f"   sigma_max = {m['sigma_max_A_minus_lambda']:.6f}"
          f"   sigma_min = {m['sigma_min_A_minus_lambda']}"
          f"   ||A|| = {m['A_norm']:.6f}")
    print(f"  fitted slopes 1e-8..1e-3 / 1e-8..1e-2:"
          f"  signal {f['signal_plus']['1e-8..1e-3']:.4f}"
          f" / {f['signal_plus']['1e-8..1e-2']:.4f}"
          f"   thermal {f['thermal_plus']['1e-8..1e-3']:.4f}"
          f" / {f['thermal_plus']['1e-8..1e-2']:.4f}")
    print(f"  power laws hold up to:"
          f"  signal +{lim['signal_plus']:.3g} / -{lim['signal_minus']:.3g} rad"
          f"   thermal +{lim['thermal_plus']:.3g} / -{lim['thermal_minus']:.3g} rad")
    print(f"  wrote {args.out}   ({time.time() - t_start:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
