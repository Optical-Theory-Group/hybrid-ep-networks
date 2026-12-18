# Programmable hybrid exceptional points in passive scattering networks

Code and operating points for the paper

> K. Wang, N. Byrnes and M. R. Foreman, "Programmable Hybrid Exceptional Points in Passive Scattering Networks".

The scripts reproduce Figures 2 to 4 of the paper and contain the searches that were used to find the three operating points.

## Contents

| File or folder | What it is |
| --- | --- |
| `configs/` | The three operating points used in the paper (see below) |
| `generate_figure2.py` | Figure 2: eigenvalues, splitting and phase rigidity for the first example |
| `generate_figure3.py` | Figure 3: Riemann surfaces and phase rigidity maps for the second example |
| `generate_figure4a.py` | Figure 4(a): splitting and phase rigidity for the third example |
| `generate_figure4b.py` | Figure 4(b): drift with a non-uniform component, third example |
| `search_example1.py` | Search for the operating point of the first example |
| `search_example2.py` | Search for the operating point of the second example |
| `search_example3.py` | Search for the operating point of the third example |
| `print_A_form.py` | Prints the 2x2 block **A**, its eigenvalue and the factors g+ and g- at each operating point |
| `lib/` | Functions shared by the scripts |
| `output/` | Figures and search results are written here |

The operating points in `configs/`:

| Example | File | Tuned links | Design direction |
| --- | --- | --- | --- |
| 1 | `w1_linear_EP_result_large.json` | 0, 1, 2, 4 | link 0 (linear response) |
| 2 | `Jw_zero_Dirac_result.json` | 0, 1, 2, 4, 5, 6 | links 0 and 1 (linear response) |
| 3 | `ep3_tempdrift_suppress_result.json` | 0, 1, 2, 4, 5, 6 | uniform thermal drift (3/2 power law) |

In each file `var_links` lists the tuned links and `phases` their control phases in radians. All other links have zero control phase. The observed ports are 0 and 1. The third file also holds the phases to 50 digits (`phases_hp`), which are needed for Figure 4.

## Numbering

Links, nodes and ports are numbered from zero in the code, as in the network library. The paper numbers them from one, so link 0 in the code is link 1 in the paper.

| Link (code) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| End nodes | (0,1) | (1,2) | (2,3) | (3,0) | (0,4) | (4,2) | (1,4) | (4,3) |

Nodes 0 to 3 sit on a circle of radius 100 um and node 4 is at the center. Port `p` is attached to node `p` by a 10 um lead.

## Requirements

Python 3 with numpy, scipy, matplotlib, mpmath and tqdm:

    pip install -r requirements.txt

The scattering matrices are calculated with the `complex_network` library, which is not included here. Get it from

    https://github.com/Optical-Theory-Group/networklibrary

and make it importable, for example by adding the folder that contains `complex_network` to `PYTHONPATH`, or by copying the `complex_network` folder next to the scripts.

**Note on quadpy.** The library imports `quadpy` in `complex_network/networks/pole_calculator.py`. That package is only used for the pole calculations of the library, which are not needed here. If you do not have `quadpy`, comment out the line `import quadpy` at the top of that file. Everything in this repository runs without it.

`search_example3.py` and `lib/triple_zero.py` use their own implementation of the scattering matrix of this network and need only numpy and mpmath.

## Reproducing the figures

Run the scripts from the top folder of the repository:

    python generate_figure2.py
    python generate_figure3.py
    python generate_figure4a.py
    python generate_figure4b.py

Each panel is saved in `output/` as `.svg` and `.png`. The figures in the paper were assembled from these panels.

- Figure 2 takes about a minute. Panels (a) and (b) show the magnitudes of the real and imaginary parts of the two eigenvalues.
- Figure 3 takes about ten minutes, because each panel needs the scattering matrix on a 151 x 151 grid. The grids are stored in `datafiles/` and reused the next time.
- Figure 4 is evaluated with 50-digit arithmetic (mpmath). In double precision the eigenvalue splitting at an exceptional point has a rounding floor near 1e-6, which hides the 3/2 power law at small perturbations. Each of the two scripts takes a few minutes. `generate_figure4b.py` also writes the raw data (`misalignment_scan.npz` and `.csv`), and makes the plot for a second choice of the non-uniform component (a perturbation of link 2 only) in addition to the temperature gradient shown in the paper.

## Checking the operating points

    python print_A_form.py

prints, for each file in `configs/`, the block **A**, the degenerate eigenvalue and the two factors g+ and g- of the discriminant. At an exceptional point exactly one of the two factors is zero. These are the values listed in the table of operating points in the Methods of the paper.

    python -m lib.highprecision

checks the extended-precision evaluation against the library and prints the discriminant of the third operating point and its derivatives along the thermal direction.

## Searches

### Examples 1 and 2

    python search_example1.py
    python search_example2.py

Both scripts solve the design conditions on the discriminant by Newton's method. The unknowns are the control phases of a subset of the links, the derivatives are taken by central finite differences, and each subset is tried from a zero start and from 20 random starts. The scripts go through the subsets in order and stop at the first solution that passes the checks described at the top of each script. The result is written to `output/` in the same format as the files in `configs/`, so it can be copied there and used with the figure scripts.

The random starts are fixed by the seed (2025), and the files in `configs/` record the start from which each operating point was reached (`seed_used`). Newton's method from a random start is, however, sensitive to rounding. On a different machine, or with a different version of numpy, the iteration from the same start can take a different path, and the script can then stop at a different solution from the one in `configs/`. Every solution it returns satisfies the same design conditions.

These searches take between a few minutes and an hour.

### Example 3

    python search_example3.py
    python search_example3.py --starts 3000000 --workers 12

The first command uses 200,000 random starts and takes a few minutes. The second is the search used for the paper. Both return the operating point in `configs/`, and so do runs with other seeds (`--seed`). Unlike the operating points of the first two examples, this one is an isolated root that is reached from many different starts, so the outcome does not depend on the path of any single iteration. The design conditions are imposed on one factor of the discriminant, the derivatives are exact, and the roots are found by Levenberg-Marquardt iteration from random starts. The roots are then ranked and the best one is refined to 50 digits. The method is described at the top of `lib/triple_zero.py`. The script writes `ep3_tempdrift_suppress_result.json` and a list of all roots found (`ep3_candidates.json`) to `output/`.

## Citation

If you use this code, please cite the paper above. The details are in `CITATION.cff`.

## License

GNU General Public License v3.0, see `LICENSE`.
