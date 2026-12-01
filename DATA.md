# Data Sources, Private Archive Layout, and Reproduction Inputs

This study uses a security-level mainland China A-share equity/accounting archive paired with a daily global multi-asset and currency archive covering **March 2012 – September 17, 2026** (stock selection) and **March 1, 2013 – September 17, 2026** (CNY multi-asset allocation).

Because raw equity datasets occupy ~40+ GB and are subject to vendor licensing terms, raw market/accounting archives and security-level caches are excluded from GitHub. Instead, lightweight aggregate tables and figures are published under [`results/`](results/), and this guide documents the exact inputs required to reproduce every stage locally.

## 1. Data Sources

| Input | Source & Fields | Role in Study |
| --- | --- | --- |
| Mainland A-Share Equities | Tushare Pro `stk_factor_pro` daily panel (stock identifiers, opens/closes, adjustment factors, traded value, turnover, shares, market cap), supplemented by `stock_st/` status snapshots and listing/delisting workbooks (`上市股票<=20260913.xlsx`, `退市股票>=20100101.xlsx`). | Universe eligibility, 20-session ADV liquidity screens, core market/valuation factors (`F01`–`F40`), open-to-open forward return labels, and funded execution simulation. |
| CITIC Level-1 Industries | Local `CITIC_L1_Price/` workbooks, historical membership workbook (`20100101constituents.xlsx`), and derived `industry_constituent_weights/` snapshots across 28 industries. | Dated industry membership, 15% (18-name) industry concentration caps, and exact daily-open-split Brinson–Fachler attribution. |
| Financial Statements | Tushare Pro `income/`, `balancesheet/`, and `cashflow/` Parquet exports containing statement period (`end_date`), company type (`comp_type`), `report_type`, `update_flag`, and disclosure dates (`ann_date`, `f_ann_date`). | Expanded point-in-time accounting factors (`F42`–`F54`) and statutory filing-lag / vintage audits. |
| Domestic Equity Benchmarks | Local `index_daily/` archive for CSI All Share (`000985.CSI`) and CSI 300 (`000300.SH`). | Broad-market and large-cap benchmarks, Chinese market excess return (`MKT`), and passive portfolio comparisons. |
| Global USD Satellites | Yahoo Finance adjusted total-return series for `IVV` (U.S. equity), `BIL` (U.S. T-bills), `IEF` (U.S. 7–10Y Treasuries), `GLD` (gold), and `AQMIX` (managed futures), with archived `XSHG` and `XNYS` calendars. | Global multi-asset diversification sleeve. Decision clocks enforce known U.S. closes prior to Shanghai execution plus an extra U.S. session lag for `AQMIX` mutual-fund NAVs. |
| USD/CNY FX Rates | FRED H.10 noon spot rate (`DEXCHUS`) for valuation; SAFE/CFETS published morning central parity (CNY per USD) for Shanghai decision signals. | Marks USD sleeves in CNY and prevents decision-clock FX look-ahead bias. |
| CNY Money-Market Cash | ChinaAMC Cash Income Fund A/E (`003003`), historical cumulative wealth per CNY 100 (`chinaamc_003003_cash_wealth.csv`). | Investable CNY cash sleeve return, excess-over-MMF Sharpe benchmark, and cash-hurdle sensitivity tests. |
| China Statutory Trading Costs | [`configs/china_dated_costs.csv`](configs/china_dated_costs.csv) (included in this repository). | 3 bps commission + 10 bps slippage per side, plus China's dated sell stamp duty (10 bps through August 27, 2023; 5 bps from August 28, 2023). |

## 2. Staging Private Inputs for Local Reproduction

Keep your authorized private archive **outside** this Git checkout (preserving original directory names, file sizes, and modification timestamps for frozen-source verification), then run:

```bash
python scripts/stage_workspace.py /path/to/private/research-archive --mode replay
```

Staging creates read-only symbolic links inside your local checkout (ignored by `.gitignore`) so all generated outputs write cleanly to `outputs/` without modifying your source archive. Use a separate checkout when switching between `replay`, `train`, and `features` modes.

### Required Directory Layout Inside `/path/to/private/research-archive/`

#### Raw Market & Statement Directories (required in all modes for market-map verification & execution replay)
- `stk_factor_pro/` (`year=YYYY/` Parquet partitions; ~38 GB)
- `CITIC_L1_Price/`, `industry_constituent_weights/`, `20100101constituents.xlsx`
- `stock_st/`, `index_daily/`, `上市股票<=20260913.xlsx`, `退市股票>=20100101.xlsx`
- `income/`, `balancesheet/`, `cashflow/` (`year=YYYY/` Parquet partitions)

#### Frozen Reference Checkpoints
- `feature_construction_output/run_20261115T155655Z_f1da5d/` — 200-formation, 692,124-row monthly feature panel (`feature_panel_raw/`, `feature_panel_model/`, `financial_release_inputs_{income,balancesheet,cashflow}_54.parquet`, manifests, and dictionary). *(Rebuilt from raw inputs in `features` mode; reused in `replay` and `train` modes.)*
- `outputs/v5/run_20261115T185230Z_ef1b97/` — Upstream 151-formation base RF checkpoint (`config.json`, `environment.json`, `benchmark.parquet`, `eligible_panel/`, `models/`, `market_relative_outcomes/`). *(Rebuilt in `train` and `features` modes; reused in `replay` mode.)*
- `outputs/v5_global_assets/run_20261122T092556734727Z/` — Frozen global asset snapshots (`run_manifest.json`, `asset_catalog.csv`, `v5_cny_daily.csv`, `calendar_XSHG.csv`, `calendar_XNYS.csv`, `series/`).
- `outputs/v5_3/fx_source/` — `sw_v52_safe_parity_1994_2025.xlsx` and `sw_v52_safe_parity_2026-01-01_2026-09-17.html`.
- `outputs/v5_3/run_20261122T164447298521Z/` — Archived zero-yield allocation baseline used for reconciliation checks.
- `outputs/v5_further_evaluation/` — `allocation/` (contains `chinaamc_003003_cash_wealth.csv` and `fund_cash_comparison.csv`), `accounting/`, `refit/repaired_scores/`, and `original_release_audit/`.
- `outputs/runs/run_20261115T064539Z_17d9b3/`, `change-in-point_RF-RF_v1_output/run_20261025T115155Z_f59b07/`, and `change-in-point_RF-RF_v1_cache/305c67bcc0ca89ce841040980d3d9b89fda771b9e118723d919d0678cfcd9f52/` — Frozen market-map and baseline `F01`–`F40` parity references.

## 3. Reproduction Notes & Methodological Limits

- **Pinned Runtime:** Exact bit-for-bit parity on Random Forest and XGBoost forecasts was produced on **Python 3.13.5** (macOS Apple Silicon) with `numpy==2.4.6`, `pandas==2.2.3`, `pyarrow==19.0.0`, `scikit-learn==1.6.1`, `scipy==1.15.3`, and `xgboost==3.4.1`. Different CPU/BLAS or scikit-learn versions can introduce small floating-point drift in tree splits.
- **Dividend Feature (`F41`):** Reserved slot `F41` remains inactive because qualified cash-dividend event timestamps and eligible share bases were absent from the raw vendor export; 53 active factors enter the expanded models.
- **Accounting Vintages:** Vendor financial statements are latest downloads with `ann_date` / `f_ann_date` timestamps rather than verified point-in-time original-release databases; Notebook [`04_inference_and_robustness/02_robustness_capacity_and_accounting_vintage.ipynb`](notebooks/04_inference_and_robustness/02_robustness_capacity_and_accounting_vintage.ipynb) explicitly quantifies sensitivity under China's statutory filing delays and manual first-release audits.
- **Execution Assumptions:** Funded backtests use observed-quote adjusted-unit proxies, next-session open execution, 1% daily ADV participation caps, and dated statutory stamp duties (`configs/china_dated_costs.csv`).
