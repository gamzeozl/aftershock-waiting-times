# Interevent times of the 2023 Kahramanmaraş earthquake sequence

On 6 February 2023, two major earthquakes (Mw 7.7 and 7.6) struck Kahramanmaraş, Türkiye. In the following year AFAD recorded 9,403 earthquakes of magnitude 2.5 or larger in the 11 affected provinces, some seconds apart and others separated by weeks. This repository contains the code used to model the interevent times (the time between successive earthquakes), for the whole region and province by province.

The interevent times are described with the flexible power-generalized Lindley–Benini (FPGLB) distribution and compared with ten other models. The analysis also examines how the results change with the magnitude threshold, the time window and the recording of near-simultaneous events. The earthquake records come from AFAD; see `data/README.md`.

## Contents

| Folder | Content |
|---|---|
| `simulation/` | Small-sample likelihood and Bayesian experiments (Tables 5 and 6, Figure 3) with all replicate-level results |
| `legacy/` | Experiment with n = 250, 500 and 1000 (Supplementary Material) |
| `revision/` | Catalogue likelihood, model fits, completeness, profiles, HMC and paired parameterizations (Section 5) |
| `checks/` | Second integration method for the credible intervals and wider search bounds (Supplementary Sections S6 and S7) |
| `tables/` | Closing gaps, starting values and nested selections read by the scripts |

## Setup

Linux, Python 3.12 and GCC. Run all commands from the repository root.

```bash
python -m pip install -r requirements.txt
gcc -O3 -fPIC -shared revision/exact.c -lm -o revision/exact.so
gcc -Ofast -march=native -shared -fPIC -o checks/fp.so checks/fp.c -lmvec -lm
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## Simulations (no earthquake data needed)

```bash
python simulation/summarize.py small      # Table 5 from the stored replicates
python simulation/summarize.py bayes      # Table 6 from the stored replicates
python simulation/run_small.py 500        # repeats the experiment and overwrites small_results.json
python simulation/run_bayes.py 200        # repeats the experiment and overwrites bayes_results.json
python simulation/verify_distribution_table4.py
python checks/archived_replicates.py      # writes .npy files with interval endpoints and refits
python checks/brute_force_check.py        # large Sobol check where the two methods disagree; writes brute.npy
python checks/larger_samples_bounds.py 1  # n >= 250 under three sets of bounds (Table S6.2); writes large.npy
```

## Catalogue analysis (needs `data/`)

```bash
python revision/empirical.py              # threshold, time-block and time-scale fits; completeness
python revision/catalogue_bounds.py       # five nested models, three observation rules, three sets of bounds
python revision/external_models.py        # six external models, three observation rules
python revision/competitors.py            # after empirical.py
python revision/checks.py
python revision/final_checks.py           # after checks.py
python revision/matched.py
mkdir -p publication && python revision/figures.py   # last; reads the files written above
HMC_PRIOR=baseline python revision/hmc.py
```

Model selection in Tables 7 and 10 and the last row of Table 9 use the BIC values from `catalogue_bounds.py` and `external_models.py`, stored in `revision/out/catalogue_bic_all_models.csv`.

## Project and funding

This work was carried out within the project "Preparation of Landslide Hazard Maps for Risk Assessment Processes Following the February 6, 2023 Earthquakes and the March 15, 2023 Flood Disasters" (2024–2026), supported by the Scientific and Technological Research Council of Türkiye (TÜBİTAK) under the 1001 programme, Project No. 123Y476.
