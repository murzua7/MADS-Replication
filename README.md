# Multi-Agent Differentiable Simulators (MADS) — Replication Package

Replication scripts, aggregate experimental outputs, and public-data baselines for:

> **Matias Urzúa, Anisoara Calinescu, and Michael Wooldridge (2026).** *Multi-Agent Differentiable Simulators.*

## Data Custody Notice

**No proprietary or licensed microdata are included in this repository.**

- `data/france_national_accounts_2003_2019.csv` contains strictly public quarterly aggregate French national accounts (real gross domestic product (GDP), household consumption, gross fixed capital formation, consumer price index, and unemployment rate from 2003Q1 through 2019Q4, sourced from Eurostat and the French National Institute of Statistics and Economic Studies (INSEE)).
- `results/*.json` contains strictly aggregate summary statistics, timings, and evaluation metrics produced by the Differentiable Agent-Based Simulator (DABS) experiments in Section 5 of the paper.
- Opening balance-sheet microdata used to initialise the 38,219-agent French economy (such as Household Finance and Consumption Survey, Compustat, or bank-panel microdata) are excluded by license and must be obtained directly from their official providers.

## Repository Structure

```text
MADS-Replication/
├── data/
│   └── france_national_accounts_2003_2019.csv   # Public French quarterly aggregates (2003Q1–2019Q4)
├── results/                                      # Aggregate JSON outputs backing Section 5 & Tables 3–6
│   ├── deriv_gpu_2019Q1.json                     # Section 5.1: GH200 GPU forward / grad / 8x84 Jacobian
│   ├── deriv_cpu4_2019Q1.json                    # Section 5.1: 4-thread Grace CPU timings
│   ├── deriv_gpu_88q.json                        # Section 5.1: 88-quarter rollout timing (0.205 s)
│   ├── cmaes_summary.json                        # Section 5.1: CMA-ES vs Levenberg-Marquardt (33 starts)
│   ├── scaling_bench.json                        # Section 5.1 & Fig. 5: Horizon & population scaling
│   ├── building_scores.json                      # Section 5.2 & Table 3: 12 rolling refits, 48 origins
│   ├── forecast_baselines.json                   # Section 5.2 & Table 3: VAR(1), VAR(2), GRU-RNN, NK-DSGE
│   ├── fair_hardware_speed_bench.json            # Section 5.2 & Table 4: Same-server 700W H200 & 96-core Xeon timings
│   ├── tier0_tier2b_audit.json                   # Section 5.2: Tier-0 balance gate & Tier-2 regularities
│   ├── spectrum_and_twin.json                    # Section 2.5 & 6: Jacobian spectrum & 12-start twin
│   ├── confinement_ablation.json                 # Section 5.2 & Table 5: C5 historical confinement ablation
│   ├── confinement_policy_ablation.json          # Section 5.3 & Table 6: C5 counterfactual policy confinement ablation
│   ├── neural_tier3.json                         # Section 5.2: 401-weight neural Tier-3 consumption rule
│   ├── france_policy_suite.json                  # Section 5.3 & Figs. 6–7: Optimal policy & conformal bands
│   └── stress_2019Q4.json                        # Section 5.3 & Fig. 8: 18-industry reverse stress test
└── scripts/
    ├── verify_paper_tables.py                    # Prints & checks all headline numbers in Tables 3–6
    ├── reproduce_figures.py                      # Regenerates all four data-driven paper PDFs
    └── run_forecast_baselines.py                 # Reproduces Table 3 VAR, GRU-RNN & NK-DSGE from public CSV
```

## Quick Start (Zero Proprietary Data Required)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. Print and verify all headline numbers in Tables 3, 4, 5, 6 and Section 5
python scripts/verify_paper_tables.py

# 2. Regenerate all four data-driven figures into figures/
python scripts/reproduce_figures.py

# 3. Re-run the rolling VAR(1), Ridge-VAR(2), 10-seed GRU-RNN, and 3-equation NK-DSGE
#    baselines from scratch on the public French quarterly national accounts (2003Q1–2019Q4)
python scripts/run_forecast_baselines.py \
    --data data/france_national_accounts_2003_2019.csv \
    --out results/forecast_baselines_repro.json
```

## Mapping to Paper Tables and Figures

| Paper Item | Source JSON | Script |
|---|---|---|
| Section 5.1 Derivative cost & CMA-ES | `deriv_gpu_2019Q1.json`, `deriv_cpu4_2019Q1.json`, `deriv_gpu_88q.json`, `cmaes_summary.json` | `verify_paper_tables.py` |
| Figure 5 (`sim_scaling.pdf`) | `scaling_bench.json` | `reproduce_figures.py` |
| Table 3 (DABS & baselines) | `building_scores.json`, `forecast_baselines.json` | `run_forecast_baselines.py`, `verify_paper_tables.py` |
| Table 4 (Same-server speed benchmark) | `fair_hardware_speed_bench.json` | `verify_paper_tables.py` |
| Table 5 (Historical confinement ablation) | `confinement_ablation.json` | `verify_paper_tables.py` |
| Table 6 (Counterfactual policy confinement ablation) | `confinement_policy_ablation.json` | `verify_paper_tables.py` |
| Section 5.2 Neural Tier-3 & Audits | `neural_tier3.json`, `tier0_tier2b_audit.json`, `spectrum_and_twin.json` | `verify_paper_tables.py` |
| Figures 6 & 7 (`sim_policy_france.pdf`, `sim_conformal_france.pdf`) | `france_policy_suite.json` | `reproduce_figures.py` |
| Figure 8 (`sim_stress.pdf`) | `stress_2019Q4.json` | `reproduce_figures.py` |

## License

Massachusetts Institute of Technology (MIT) License — see `LICENSE`.
