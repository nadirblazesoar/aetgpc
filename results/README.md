# Published Reference Results

This directory archives the lightweight aggregate results, publication tables, and vector figures from the frozen research snapshot (**March 2012 – September 17, 2026** for A-share stock selection; **March 1, 2013 – September 17, 2026** for CNY multi-asset allocation).

Raw vendor datasets, security-level feature/prediction panels, and multi-gigabyte execution replay caches are intentionally excluded. All published files here are self-contained and compact (~38 MB total), allowing anyone cloning the repository to inspect every finding and deterministically regenerate all 27 tables and 8 figures with no private inputs.

## Headline Empirical Findings

### 1. A-Share Stock Selection (174 Evaluated Monthly Formations, Net of Dated China Stamp Duty)

| Universe | Model | Mean Rank IC | Net CAGR | Volatility | Excess-MMF Sharpe | Max Drawdown |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Broad (ADV ≥ CNY 8.33M) | Continuous Rank-Regression RF | 0.1206 | 25.32% | 26.77% | 0.882 | −47.84% |
| Broad | Two-Stage Screened RF | 0.1173 | 24.57% | 25.59% | 0.892 | −48.10% |
| Broad | Single-Stage Expanded RF | 0.1186 | 24.35% | 25.85% | 0.879 | −46.94% |
| Broad | Gradient-Boosted Trees (XGBoost) | 0.1087 | 21.34% | 26.33% | 0.772 | −46.08% |
| Broad | Cross-Validated Ridge | 0.1056 | 18.09% | 25.02% | 0.704 | −46.25% |
| Broad | Style-Matched Control | — | 16.36% | 25.40% | 0.642 | −49.33% |
| Liquid Half (Top 50% ADV) | Two-Stage Screened RF | 0.1121 | 12.50% | 25.07% | 0.485 | −49.66% |
| Liquid Half | Continuous Rank-Regression RF | 0.1160 | 12.03% | 25.45% | 0.473 | −49.50% |
| Liquid Half | Gradient-Boosted Trees (XGBoost) | 0.1030 | 11.98% | 25.69% | 0.471 | −49.56% |
| Liquid Half | Cross-Validated Ridge | 0.0950 | 5.46% | 25.09% | 0.243 | −60.71% |
| Liquid Half | Style-Matched Control | — | 3.85% | 24.74% | 0.186 | −63.35% |
| Benchmark | CSI All Share (`000985.CSI`) | — | 4.92% | 22.35% | 0.217 | −57.85% |

- **Factor Attribution:** Broad Two-Stage Screened RF earns **13.59% annualized alpha** ($t = 4.54$, $R^2_{\text{adj}} = 0.827$) under Chinese four-factor plus reversal and illiquidity regressions (`CH4_REV_ILLIQ`).
- **Brinson–Fachler Attribution:** Active returns come primarily from within-industry stock selection (**+12.07%**) rather than industry allocation (**+2.25%**).

### 2. Multi-Asset Allocation and Risk Control (March 2013 – September 2026, ChinaAMC 003003 MMF Cash)

| Strategy | Full-Sample CAGR | Full-Sample Excess-MMF Sharpe | Full-Sample Max DD | Holdout (2020–2026) CAGR | Holdout Excess-MMF Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100% A-Share Equity Sleeve | 24.87% | 0.885 | −48.10% | 15.93% | 0.664 |
| 80% A-Share / 20% MMF Cash | 20.85% | 0.889 | −40.39% | 13.45% | 0.666 |
| Static 80/20 Global Satellite Basket | 21.89% | 0.927 | −40.42% | 15.02% | 0.732 |
| Core Min-Variance + 18% Vol Cap | 17.42% | 0.990 | −26.66% | 9.23% | 0.562 |
| CSI All Share Benchmark | 5.20% | 0.218 | −57.85% | 3.95% | 0.208 |
| Domestic 60/40 Benchmark | 4.12% | 0.167 | −30.02% | — | — |

### 3. Multiple Testing, Capacity, and Accounting Vintage Limits

- **Overfitting Diagnostics (192-Configuration Overlay Grid):** Development-to-holdout rank correlation is negligible ($\rho = 0.065$, $p = 0.372$), with a Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting of **PBO = 40.86%** across 12,870 splits.
- **Capacity Cliff:** Under NAV-scaled liquidity screens (20-session ADV ≥ $100 \times \text{NAV} / 120$), Screened RF net CAGR drops from **19.39%** (CNY 10M) to **9.35%** (CNY 100M) and **1.17%** (CNY 500M).
- **Accounting Filing Lag:** Enforcing China statutory disclosure lags (May 1 for annual statements, two full calendar months for interim reports) eliminates the incremental Rank IC gain of the 13 added accounting predictors (0.1172 vs. 0.1175 for the 40-factor baseline) while core predictability remains intact.

## Directory Layout

- [`reference/`](reference/) — 57 aggregate CSV result tables across upstream data prep and all 5 analysis stages, plus 3 compact Parquet files (`targets_all.parquet`, `portfolio_daily_canonical.parquet`, `overlay_grid_daily_returns.parquet`) supporting zero-data figure reproduction.
- [`figures/`](figures/) — All 8 publication vector PDF figures alongside 180-DPI PNG previews.
- [`tables/`](tables/) — All 27 deterministically generated LaTeX table fragments (`.tex`).
- [`INDEX.md`](INDEX.md) — Complete file-by-file inventory linking each result artifact to its generating notebook.
