# The Cost of Caution: Auditing Customer-Retention Policies Under Distribution Shift

Code, fixed seeds and outputs for the synthetic benchmark in the paper of the same title
(Alrikaby, Al-Omairi and Hussien).

All data are synthetic. No customer records are used.

## What it does
Seven retention policies share one customer pool and one 20% monthly contact budget: no action, static, rolling, margin, a normal-approximation audit gate, an empirical-Bernstein audit gate and an oracle. A rolling + audit control with no gate shares them too. They are tested under six regimes: stationary data, covariate shift, gradual, recurring and abrupt loss of treatment response, and a cost shock. Audit offers, audit overhead (kappa) and, optionally, randomised training contacts are charged against the policy that uses them.

## Reproduce
```bash
pip install -r requirements.txt
bash run_all.sh
```
Python 3.13 was used. Each run's random-number generator is seeded with `1000*seed + regime_index`.
Seeds 0-9 are used, and calibration uses seed 20261218. Outputs are deterministic for the pinned versions.

| Paper item | Script | Output |
|---|---|---|
| Table II, Fig. 2 | `run_main.py`, `report_main.py`, `figs.py` | `results/main_summary.json`, `figures/fig2_policies.pdf` |
| Table III (training charged) | `report_main.py` | `results/main_summary.json` (keys `<regime>\|True`) |
| Fig. 3 (audit pool x propensity) | `run_sweep.py`, `figs.py` | `results/sweep.json`, `figures/fig4_sweep.pdf` |
| Fig. 4, Eq. (8) (kappa) | `figs.py` | `figures/fig3_kappa.pdf`, `results/kstar.json` |
| Table IV (calibration) | `run_calib.py` | `results/calib.json` |

All values in `main_summary.json` are net value per eligible customer x 1,000, given as the mean and SD across 10 seeds over months 13-24.
`harm_given_contact` is the pooled share of contacts with negative expected net gain.

## Key settings (`src/sim.py`)
- 650 ordinary and 1,000 audit-eligible customers each month
- audit propensity 0.15 and kappa = 0.004
- 950 randomised training records each month, with treatment probability 0.5
- a T-learner using L2 logistic regression (C = 1)
- a 20% cutoff, margin 0.05 and alpha = 0.05

## Licence
MIT
