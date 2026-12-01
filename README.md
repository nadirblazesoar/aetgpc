> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# Machine Learning Stock Selection and Multi-Asset Risk Control in China's A-Share Market

End-to-end reproducible research codebase, classified Jupyter notebooks, and published reference results evaluating monthly nonlinear machine learning stock selection in China's A-share market (**March 2012 – September 2026**) and risk-managed CNY multi-asset allocation (**March 2013 – September 2026**) under dated statutory stamp duties, 1% daily volume participation caps, and investable money-market cash returns (`ChinaAMC 003003`).

---

## Key Empirical Findings

| Research Pillar | Main Result (Published Snapshot through 2026-09-17) |
| --- | --- |
| **Broad A-Share Stock Selection** (174 formations, net of dated stamp duty) | Continuous Rank-Regression RF achieves **25.32% net CAGR** (Rank IC **0.121**, Excess-MMF Sharpe **0.882**) and Two-Stage Screened RF achieves **24.57% net CAGR** (Rank IC **0.117**, Excess-MMF Sharpe **0.892**), vs. **18.09%** for Cross-Validated Ridge, **16.36%** for Style-Matched controls, and **4.92%** for CSI All Share. |
| **Liquid Half Nonlinearity Advantage** (Top 50% by formation ADV) | Two-Stage Screened RF (**12.50% CAGR**) and XGBoost (**11.98%**) more than double Cross-Validated Ridge (**5.46%**) and treble Style-Matched controls (**3.85%**). |
| **Factor & Brinson Attribution** | Broad Screened RF earns **13.59% annualized alpha** ($t = 4.54$) under Chinese 4-factor + reversal + illiquidity regressions (`CH4_REV_ILLIQ`), driven primarily by within-industry stock selection (**+12.07%**) rather than industry allocation (**+2.25%**). |
| **Multi-Asset Allocation & Risk Control** (2013–2026, ChinaAMC 003003 cash) | A static 80/20 global satellite basket raises full-sample Excess-MMF Sharpe to **0.927** and strengthens in the **2020–2026 holdout** (**0.732** vs. **0.664** for 100% A-shares). Adding an **18% EWMA volatility cap** cuts maximum drawdown from **−48.10%** to **−26.66%** (Sharpe **0.990**). |
| **Overfitting, Capacity & Vintage Limits** | Across a 192-configuration overlay grid, dev-to-holdout rank persistence is zero ($\rho = 0.065$, **CSCV PBO = 40.9%**). NAV-scaled liquidity screens reveal a sharp capacity cliff at **CNY 500M** (**1.17% CAGR**), and statutory filing lags remove the incremental Rank IC gain from the 13 added accounting predictors while preserving core 40-factor predictability. |

Browse the full results summary in [`results/README.md`](results/README.md) and the complete file inventory in [`results/INDEX.md`](results/INDEX.md).

---

## Quickstart

### Option 1: Explore Results & Rebuild All 27 Tables and 8 Figures (No Private Data Required)

All aggregate reference CSVs and compact plotting series (~38 MB total) are already included in `results/`. You can clone this repository, install dependencies, and immediately explore the findings or regenerate every publication table and figure:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name china-ashare-ml --display-name "Python (China A-Share ML)"
python -m jupyter lab
```

Open and run (selecting kernel **Python (China A-Share ML)**):
1. [`notebooks/05_results_and_reproduction/01_explore_published_results.ipynb`](notebooks/05_results_and_reproduction/01_explore_published_results.ipynb) — Interactive walkthrough of all headline tables and figures.
2. [`notebooks/05_results_and_reproduction/02_build_publication_tables.ipynb`](notebooks/05_results_and_reproduction/02_build_publication_tables.ipynb) — Deterministically builds all 27 LaTeX tables in `outputs/tables/` and verifies exact byte-for-byte parity with `results/tables/`.
3. [`notebooks/05_results_and_reproduction/03_build_publication_figures.ipynb`](notebooks/05_results_and_reproduction/03_build_publication_figures.ipynb) — Deterministically builds all 8 vector PDF figures in `outputs/figures/`.
4. Verify from terminal: `python scripts/verify_results.py --exhibits`

### Option 2: Full End-to-End Reproduction (With Private Data Archive)

Raw market and financial datasets (~40+ GB) are excluded from GitHub. If you have an authorized copy of the private workspace matching the layout in [`DATA.md`](DATA.md), stage read-only symlinks into your checkout:

```bash
python scripts/stage_workspace.py /path/to/private/research-archive --mode replay
```

| Mode | Scope |
| --- | --- |
| `replay` | Audits the frozen feature panel and upstream 151-formation RF archive, then rebuilds the full continuous 175-formation stock study (all 9 arms, Broad & Liquid Half, dated stamp duty), CH-4/Brinson attribution, MMF allocation, multiple-testing/CSCV PBO, robustness/capacity/vintage audits, and all tables/figures. |
| `train` | Refits the upstream 4 baseline Random Forest arms from the frozen 53-factor panel (~10 hours), then executes the complete downstream pipeline. |
| `features` | Reconstructs point-in-time accounting features `F42`–`F54` from raw financial statements against the checksum-verified `F01`–`F40` archive, then runs full training and downstream evaluation. |

Run the notebooks sequentially from `01_data_and_feature_engineering/` through `05_results_and_reproduction/`, then verify exact parity across all reproduced CSVs, tables, and figures:

```bash
python scripts/verify_results.py
```

---

## Notebook Classification and Execution Order

All notebooks live under [`notebooks/`](notebooks/), grouped by research stage with saved outputs preserved for direct inspection on GitHub.

### 1. Data Preparation & Feature Engineering (`notebooks/01_data_and_feature_engineering/`)
| Notebook | Purpose |
| --- | --- |
| [`01_stage_private_inputs.ipynb`](notebooks/01_data_and_feature_engineering/01_stage_private_inputs.ipynb) | Links the local private archive (`replay`, `train`, or `features` mode) and confirms pinned package versions. |
| [`02_construct_equity_factor_library.ipynb`](notebooks/01_data_and_feature_engineering/02_construct_equity_factor_library.ipynb) | Builds and validates the 53-active-factor monthly A-share panel (`F01`–`F40` core + `F42`–`F54` point-in-time accounting additions; `F41` reserved). |
| [`03_align_global_multiasset_data.ipynb`](notebooks/01_data_and_feature_engineering/03_align_global_multiasset_data.ipynb) | Verifies and aligns global USD satellites (`IVV`, `BIL`, `IEF`, `GLD`, `AQMIX`), FRED/SAFE USD/CNY FX clocks, exchange calendars, and ChinaAMC `003003` cash marks. |

### 2. Stock Selection Models & Attribution (`notebooks/02_stock_selection_models/`)
| Notebook | Purpose |
| --- | --- |
| [`01_train_baseline_random_forests.ipynb`](notebooks/02_stock_selection_models/01_train_baseline_random_forests.ipynb) | Trains (in `train`/`features` mode) or audits (in `replay` mode) the upstream rolling 24-month Random Forest models and execution handoff. |
| [`02_train_and_backtest_stock_models.ipynb`](notebooks/02_stock_selection_models/02_train_and_backtest_stock_models.ipynb) | Repairs the 24 outage formations (175 continuous formations total), fits all 9 model comparators (Screened RF, Single-Stage RF, Rank-Regression RF, XGBoost, Ridge CV, Fixed Ridge, Style Controls), and simulates funded execution in Broad & Liquid Half universes under dated China stamp duty. |
| [`03_factor_and_brinson_attribution.ipynb`](notebooks/02_stock_selection_models/03_factor_and_brinson_attribution.ipynb) | Estimates Chinese 4-factor (`CH-4`) + reversal + illiquidity HAC regressions, exact daily-open-split Brinson–Fachler attribution, complete 53-factor Rank IC / OOB audit, and post-2020 `F52` structural-break diagnostics. |

### 3. Multi-Asset Allocation & Risk Control (`notebooks/03_multiasset_allocation/`)
| Notebook | Purpose |
| --- | --- |
| [`01_multiasset_allocation_and_risk_control.ipynb`](notebooks/03_multiasset_allocation/01_multiasset_allocation_and_risk_control.ipynb) | Simulates CNY multi-asset allocation around the equity sleeves with ChinaAMC `003003` MMF cash, static and trend-filtered global satellites, exposure-matched equity timing, 18%/20% EWMA volatility caps, constant-FX counterfactuals, and Euler risk attribution. |

### 4. Statistical Inference & Robustness (`notebooks/04_inference_and_robustness/`)
| Notebook | Purpose |
| --- | --- |
| [`01_statistical_inference_and_multiple_testing.ipynb`](notebooks/04_inference_and_robustness/01_statistical_inference_and_multiple_testing.ipynb) | Runs paired Newey–West HAC & circular block bootstrap tests (Holm & BH-FDR adjusted), 192-configuration grid PSR/DSR, White's Reality Check, Hansen's SPA, 2020–2026 holdout & expanding walk-forward OOS, and 12,870-split CSCV PBO. |
| [`02_robustness_capacity_and_accounting_vintage.ipynb`](notebooks/04_inference_and_robustness/02_robustness_capacity_and_accounting_vintage.ipynb) | Runs component ablation ladders (LOCO/LOAO), transaction-cost sweeps & break-even fees, fixed vs. NAV-scaled AUM capacity scaling (CNY 10M–500M), statutory accounting filing-lag & vintage audits, historical crisis windows, market regimes, and parameter surfaces. |

### 5. Results Exploration, Tables, Figures & Verification (`notebooks/05_results_and_reproduction/`)
| Notebook | Purpose |
| --- | --- |
| [`01_explore_published_results.ipynb`](notebooks/05_results_and_reproduction/01_explore_published_results.ipynb) | Zero-data interactive walkthrough displaying all headline results tables and figures directly from `results/`. |
| [`02_build_publication_tables.ipynb`](notebooks/05_results_and_reproduction/02_build_publication_tables.ipynb) | Deterministically generates all 27 publication LaTeX tables (`outputs/tables/`). |
| [`03_build_publication_figures.ipynb`](notebooks/05_results_and_reproduction/03_build_publication_figures.ipynb) | Deterministically generates all 8 publication vector PDF figures (`outputs/figures/`). |
| [`04_verify_reproduced_results.ipynb`](notebooks/05_results_and_reproduction/04_verify_reproduced_results.ipynb) | Runs automated numerical parity checks comparing `outputs/` against `results/`. |

---

## Repository Structure

| Folder / File | Responsibility |
| --- | --- |
| [`notebooks/`](notebooks/) | 13 classified, clearly explained notebooks spanning data/feature engineering through results verification. |
| [`study_pipeline/`](study_pipeline/) | Main institutional study orchestration layer (continuous stock models, CH-4/Brinson attribution, MMF allocation, multiple testing/PBO, capacity & vintage stress tests, deterministic table & figure builders). |
| [`data_preparation/`](data_preparation/) | Archive path relocation, market & FX alignment, stock eligibility, and forward-label construction. |
| [`stock_selection/`](stock_selection/) | Rolling Random Forest rankers, OOB factor screening, and cohort-repair engines. |
| [`portfolio_execution/`](portfolio_execution/) | Daily cash-and-shares equity order simulator, dated China cost schedules, and multi-asset ledgers. |
| [`asset_allocation/`](asset_allocation/) | Global satellite trend signals and constrained portfolio optimization. |
| [`risk_control/`](risk_control/) | Equity exposure timing, EWMA volatility targeting, and risk-scaling overlays. |
| [`evaluation/`](evaluation/) | Statistical inference primitives, drawdown/refit diagnostics, and supplementary evaluation helpers. |
| [`configs/`](configs/) | Frozen study parameters (`study_config.json`, `stock_model.json`), dated China statutory cost schedule (`china_dated_costs.csv`), and SHA-256 verification manifests. |
| [`scripts/`](scripts/) | CLI tools for staging private inputs (`stage_workspace.py`) and verifying reproduction parity (`verify_results.py`). |
| [`results/`](results/) | Published lightweight reference CSVs, 27 LaTeX tables, and 8 vector PDF figures + PNG previews (~38 MB total). |
| [`DATA.md`](DATA.md) | Complete specification of raw data sources, archive directory layout, and methodological limits. |


---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)
