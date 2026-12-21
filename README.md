# Sharp energy limit on suppressing quantum revivals: code

This repository contains the Python code that generates the figures and the numerical values in the paper
"Sharp energy limit on suppressing quantum revivals" by Yu-Hao Chen and Renata Wong, and in its Supplemental Material.

All times are measured in units of the orthogonality time τ and all energies in units of ħ/τ.

## Requirements

Python 3.11 or newer with the package versions in `requirements.txt`:

    python -m pip install -r requirements.txt

## Usage

Run each script from this folder. Each one writes its output files into the current folder.

    python figures.py
    python locality.py
    python gaussian_comparison.py

`figures.py` and `locality.py` take a few seconds each. `gaussian_comparison.py` takes about one to two minutes.

## What each script produces

**figures.py** generates Figs. 1 and 2 of the main text and Fig. S1 of the Supplemental Material.

| Output | Content |
|---|---|
| `comparison.pdf`, `returns.csv` | Fig. 1. Survival probability of the 48-spin system for the dyadic design and the two controls, at 15,001 times on [1, 16]. Columns: time, dyadic, control (equal gaps), same_grid (same energies). |
| `rates.pdf`, `rates.csv` | Fig. 2. Suppression rate of the explicit construction and the upper bound, for 401 values of the mean energy x. Columns: x, achieved_lower, upper. |
| `robust.pdf`, `synthetic_counts.csv` | Fig. S1. Worst-case bound under static calibration errors and the simulated four-spin test. Each row gives the scale index, register index (both zero-based), rescaled time, simulated probability and number of successes in 33,000 trials. The random seed is 1729. |

The script also prints the quoted values for Fig. 1 (the dyadic peak 1.105×10⁻⁸, the control peaks 0.978 and 0.237) and for the test (the 95% upper limit 1.27×10⁻⁷, quoted as 1.28×10⁻⁷ after rounding up, and the static-error bound 2.53×10⁻⁷).

**locality.py** generates Fig. 3 of the main text.

| Output | Content |
|---|---|
| `locality.pdf` | Fig. 3. Spectral weights of the product, Kaiser and Dolph-Chebyshev preparations, and the survival probability of the Kaiser preparation. |
| `local_weights.csv` | Energy weights on the common grid. Columns: energy, product, correlated (Kaiser). |
| `local_trace.csv` | Survival probability of the Kaiser preparation at 30,001 times on [1, 16]. |
| `local_state.csv` | The normalized Kaiser input state in sparse form. Each bit string lists the six eight-spin registers, largest gap first. Read `basis_bits` as a string to keep leading zeros. |

The script prints the Kaiser peak 1.91×10⁻¹⁵ and the rigorous upper bound 2.71×10⁻¹⁵ of Eq. (13).

**gaussian_comparison.py** prints the mean durations for phase randomization in Sec. III B of the main text and Sec. S3.2 of the Supplemental Material, at coherence targets 10⁻³, 10⁻⁶ and 10⁻⁹. It compares the optimized shifted Gaussian, the construction of Eq. (9), the Kaiser distribution and the lower bound 2 log(1/η)/π. It writes no files.

## Notes

Floating-point results may differ in the last digits across platforms and library versions.
The large-energy results in the paper are proved analytically. The code evaluates the finite examples.
