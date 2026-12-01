# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Paired inference, deflation, data-snooping tests and validation of the Option A grid."""

from itertools import combinations, product
import json
from math import comb

import numpy as np
import pandas as pd
from scipy import integrate, stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from evaluation.paper_analysis.common import (
    benjamini_hochberg_qvalues, circular_block_bootstrap_mean,
    holm_bonferroni_pvalues, newey_west_tstat,
)

from .allocation import (
    BENCHMARKS, EQUITY_80_MMF, HEADLINE, MMF, PRIMARY_SLEEVE,
    custom_targets, metrics, monthly_returns, replay,
)


from .common import atomic_text


SESSIONS = 252
SCALE = np.sqrt(SESSIONS)
DAY_BLOCK = 21
DAY_DRAWS = 5_000
MONTH_BLOCK = 6
MONTH_DRAWS = 10_000
GRID_SIZE = 192
REPORT_ARMS = (
    HEADLINE, "M5_HRP_VOL18", "M5_SAT_MIN_VAR_VOL18", "M4_INV_VOL_VOL18",
    "TIMED_EW_TREND_VOL18", "TIMED_TREND", "FIXED_MATCHED", "FIXED_MATCHED_VOL18", "FIXED_BASKET",
)
FUNDED_STRATEGIES = (
    "V5", EQUITY_80_MMF, "FIXED_BASKET",
    "TREND_SLOTS", "SLOTS_MMF_MATCHED", "TREND_EQUAL", "TREND_INV_VOL", "NORMALIZED_MMF_MATCHED",
    "TIMED_MMF", "TIMED_TREND", "TIMED_MMF_MATCHED", "FIXED_MATCHED", "FIXED_MATCHED_VOL18",
    "TIMED_EW_TREND_VOL18", "M4_INV_VOL_VOL18", "M4_INV_VOL_VOL20",
    "M5_SAT_MIN_VAR_VOL18", "M5_SAT_MIN_VAR_VOL20", "M5_HRP_VOL18", "M5_HRP_VOL20",
    HEADLINE, "M5_CORE_MIN_VAR_VOL20",
)
PAIRED_BENCHMARKS = (*BENCHMARKS, "V5", EQUITY_80_MMF, "FIXED_BASKET")
FEATURED_ALLOCATION_PAIRS = (
    *((HEADLINE, comparator) for comparator in (*PAIRED_BENCHMARKS, "M5_HRP_VOL18")),
    ("TIMED_TREND", "FIXED_MATCHED"), ("M4_INV_VOL_VOL18", "FIXED_MATCHED_VOL18"),
    ("M4_INV_VOL_VOL18", "TIMED_TREND"), ("FIXED_MATCHED_VOL18", "FIXED_MATCHED"),
    ("TIMED_TREND", "TIMED_MMF_MATCHED"), ("FIXED_BASKET", EQUITY_80_MMF),
    ("TIMED_EW_TREND_VOL18", HEADLINE),
)
JOINT_BENCHMARKS = ("CSI_ALL_SHARE", "GLOBAL_80_20_INDEX", "V5", "FIXED_BASKET")
STOCK_PAIRS = (
    ("expanded_vs_baseline_screened", "EXPANDED_RF_RF", "ORIGINAL_RF_RF"),
    ("expanded_vs_baseline_single", "EXPANDED_RF2", "ORIGINAL_RF2"),
    ("screened_vs_single", "EXPANDED_RF_RF", "EXPANDED_RF2"),
    ("rf_vs_ridge_cv", "EXPANDED_RF_RF", "EXPANDED_RIDGE_CV"),
    ("rf_vs_xgb", "EXPANDED_RF_RF", "EXPANDED_XGB"),
    ("rf_vs_style_matched", "EXPANDED_RF_RF", "STYLE_MATCHED"),
)
STOCK_METRICS = ("rank_ic", "d10_minus_d1", "top120_gross_excess")


def _corrections(frame, family):
    groups = frame.groupby(family, sort=False)["hac_pval"]
    frame["holm_hac_pval"] = groups.transform(holm_bonferroni_pvalues)
    frame["bh_fdr_qval"] = groups.transform(benjamini_hochberg_qvalues)
    if "boot_pval" in frame.columns:
        boot = frame.groupby(family, sort=False)["boot_pval"]
        frame["holm_boot_pval"] = boot.transform(holm_bonferroni_pvalues)
        frame["bh_boot_qval"] = boot.transform(benjamini_hochberg_qvalues)
    return frame


def _mean_test(delta, seed):
    delta = delta.sort_index().dropna()
    mean, se, tstat, pval = newey_west_tstat(delta, lags=6)
    boot = circular_block_bootstrap_mean(delta, block_size=MONTH_BLOCK, n_boot=MONTH_DRAWS, seed=seed)
    return {
        "observations": len(delta), "mean_difference": mean,
        "hac_se": se, "hac_tstat": tstat, "hac_pval": pval,
        "boot_ci95_low": boot["ci95_low"], "boot_ci95_high": boot["ci95_high"], "boot_pval": boot["boot_pval"],
    }


def stock_inference(settings):
    source = settings.stage("01_stock")
    forecast = pd.read_csv(source / "forecast_monthly.csv", parse_dates=["formation_date"])
    funded = pd.read_csv(source / "funded_monthly.csv", dtype={"month": str})
    funded = funded.loc[funded["complete_month"]]
    seed = int(settings.options["seed"])
    result = []
    for universe, group in forecast.groupby("universe", sort=False):
        by_date = group.pivot(index="formation_date", columns="arm", values=list(STOCK_METRICS))
        by_month = funded.loc[funded["universe"].eq(universe)].pivot(
            index="month", columns="arm", values="net_return",
        )
        for contrast, strategy, comparator in STOCK_PAIRS:
            names = {"universe": universe, "contrast": contrast, "strategy": strategy, "comparator": comparator}
            for metric in STOCK_METRICS:
                if comparator == "STYLE_MATCHED" and metric != "top120_gross_excess":
                    continue
                gap = by_date[metric][strategy] - by_date[metric][comparator]
                result.append({**names, "metric": metric, **_mean_test(gap, seed)})
            result.append({
                **names, "metric": "funded_net_monthly_return",
                **_mean_test(by_month[strategy] - by_month[comparator], seed),
            })
    return _corrections(pd.DataFrame(result), ["universe", "metric"])


def load_primary_allocation(settings):
    daily = pd.read_parquet(settings.stage("03_allocation") / "portfolio_daily_all.parquet")
    primary = daily.loc[
        daily["sleeve"].eq(PRIMARY_SLEEVE) & daily["signal_variant"].eq("positive") & daily["fx_mode"].eq("observed")
    ].copy()
    primary["date"] = pd.to_datetime(primary["date"])
    return primary.sort_values(["arm", "date"])


def _on_common_dates(primary):
    pivot = primary.pivot(index="date", columns="arm", values="daily_return")
    arms = sorted(arm for arm in pivot if not arm.endswith("_OOS"))
    raw = pivot.loc[:, arms].iloc[1:]
    if not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Primary inference requires finite returns on a common daily calendar.")
    return raw, raw.sub(raw[MMF], axis=0)


def _block_indices(n, draws, block, rng):
    blocks = (n + block - 1) // block
    starts = rng.integers(n, size=(draws, blocks, 1))
    return ((starts + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def _block_moments(matrix, *, seed, draws=DAY_DRAWS, block=DAY_BLOCK):
    """Pair every strategy on each circular block sample and reuse its moments."""
    n, k = matrix.shape
    rng = np.random.default_rng(seed)
    means = np.empty((draws, k))
    squares = np.empty((draws, k))
    squared = np.square(matrix)
    for left in range(0, draws, 256):
        right = min(left + 256, draws)
        indices = _block_indices(n, right - left, block, rng)
        frequencies = np.stack([np.bincount(row, minlength=n) for row in indices]).astype(float) / n
        means[left:right] = frequencies @ matrix
        squares[left:right] = frequencies @ squared
    return means, squares


def _annual_sr(mean, square, n):
    variance = np.maximum(0.0, (square - mean**2) * n / (n - 1))
    if np.any(variance <= 0):
        raise ValueError("Sharpe inference requires a nonzero sample variance.")
    return mean * SCALE / np.sqrt(variance)


def _sharpe_series(returns):
    if isinstance(returns, pd.DataFrame):
        return returns.mean() * SCALE / returns.std(ddof=1)
    x = np.asarray(returns)
    return x.mean(axis=0) * SCALE / x.std(axis=0, ddof=1)


def _hac_lrv(columns, bandwidth):
    """Bartlett long-run variance along the time axis."""
    x = columns - columns.mean(axis=0)
    n = len(x)
    variance = np.square(x).mean(axis=0)
    for lag in range(1, bandwidth + 1):
        variance += 2 * (1 - lag / (bandwidth + 1)) * (x[lag:] * x[:-lag]).sum(axis=0) / n
    return np.maximum(variance, 0.0)


def _sharpe_influence(x):
    n = len(x)
    mu = x.mean(axis=0)
    raw_second = np.square(x).mean(axis=0)
    var = raw_second - np.square(mu)
    if np.any(var <= 0):
        raise ValueError("A strategy is constant over the Sharpe test sample.")
    correction = SCALE * np.sqrt((n - 1) / n)
    return correction * (
        raw_second * (x - mu) - 0.5 * mu * (np.square(x) - raw_second)
    ) / np.power(var, 1.5)


def _allocation_pairs():
    pairs = {frozenset(pair): pair for pair in FEATURED_ALLOCATION_PAIRS}
    for strategy, comparator in product((*FUNDED_STRATEGIES, *BENCHMARKS), PAIRED_BENCHMARKS):
        if strategy != comparator:
            pair = (strategy, comparator)
            pairs.setdefault(frozenset(pair), pair)
    return tuple(pairs.values())


def allocation_paired_tests(primary, settings):
    seed = int(settings.options["seed"])
    split = pd.Timestamp(settings.options["split_date"])
    _, excess = _on_common_dates(primary)
    pairs = _allocation_pairs()
    arm_names = sorted({arm for pair in pairs for arm in pair})
    months = pd.DataFrame({
        arm: monthly_returns(group)
        for arm, group in primary.loc[primary["arm"].isin(arm_names)].groupby("arm", sort=False)
    })
    sharpe_rows, month_rows = [], []
    for period, x, monthly in (
        ("full", excess[arm_names], months),
        ("holdout", excess.loc[split:, arm_names], months.loc[split.to_period("M"):]),
    ):
        values = x.to_numpy()
        n = len(values)
        width = min(n - 1, max(1, int(4 * (n / 100) ** (2 / 9))))
        influence = _sharpe_influence(values)
        sr = _sharpe_series(x)
        means, squares = _block_moments(values, seed=seed)
        draws = _annual_sr(means, squares, n)
        for strategy, comparator in pairs:
            m, b = x.columns.get_loc(strategy), x.columns.get_loc(comparator)
            diff = sr[strategy] - sr[comparator]
            se = np.sqrt(_hac_lrv(influence[:, m] - influence[:, b], width) / n)
            delta_draws = draws[:, m] - draws[:, b]
            low, high = np.quantile(delta_draws, [0.025, 0.975])
            boot_se = np.std(delta_draws, ddof=1)
            relative_gap = abs(boot_se - se) / se if se > 0 else np.nan
            z = diff / se if se > 0 else np.nan
            p_boot = (1 + np.count_nonzero(np.abs(delta_draws - diff) >= abs(diff))) / (1 + len(delta_draws))
            keys = {
                "period": period, "strategy": strategy, "comparator": comparator,
                "featured_comparison": (strategy, comparator) in FEATURED_ALLOCATION_PAIRS,
            }
            sharpe_rows.append({
                **keys, "observations": n, "sr_strategy": sr[strategy], "sr_benchmark": sr[comparator],
                "delta_sharpe": diff, "hac_bandwidth": width, "hac_se": se, "hac_zstat": z,
                "hac_pval": 2 * stats.norm.sf(abs(z)), "boot_ci95_low": low, "boot_ci95_high": high,
                "boot_pval": p_boot, "boot_se": boot_se, "hac_bootstrap_se_relative_gap": relative_gap,
                "hac_bootstrap_within_15pct": relative_gap <= 0.15,
            })
            month_rows.append({**keys, **_mean_test(monthly[strategy] - monthly[comparator], seed)})
    return (
        _corrections(pd.DataFrame(sharpe_rows), ["period"]),
        _corrections(pd.DataFrame(month_rows), ["period"]),
    )


def build_grid(state, settings):
    """Rebuild the archived grid product using Option A cash and stock marks."""
    cfg_rows, target_rows = [], []
    axes = ((6, 12), ((3, 12), (6, 12)), (30, 60, 120),
            ("INV_VOL", "HRP", "MIN_VAR", "CORE_MIN_VAR"), (0.16, 0.18, 0.20, None))
    for i, (satellite, (short, long), center, sizing, cap) in enumerate(product(*axes)):
        cfg = f"CFG_{i:03d}"
        cfg_rows.append({
            "config_id": cfg, "foreign_lookback_months": satellite, "equity_short_months": short,
            "equity_long_months": long, "ewma_com": center, "sizing": sizing, "volatility_cap": cap,
            "is_structural": (satellite, short, long, center, sizing, cap) == (12, 3, 12, 60, "CORE_MIN_VAR", 0.18),
        })
        target_rows.append(custom_targets(
            state, arm_name=cfg, sat_lookback_months=satellite, v5_short_lookback=short,
            v5_long_lookback=long, vol_com=center, optimizer=sizing, target_vol=cap,
        ))
    metadata = pd.DataFrame(cfg_rows)
    if len(metadata) != GRID_SIZE or metadata["is_structural"].sum() != 1:
        raise AssertionError("The grid must include 192 unique rows and one structural baseline.")

    targets = pd.concat(target_rows, ignore_index=True)
    daily = replay(state, targets)
    returns = daily.pivot(index="date", columns="arm", values="daily_return").iloc[1:]
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Grid inference requires all configurations on one finite return calendar.")
    stage = settings.stage("04_inference")
    stage.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(stage / "overlay_grid_configurations.csv", index=False)
    returns.to_parquet(stage / "overlay_grid_daily_returns.parquet", index=True)
    return metadata, targets, daily, returns


def _aligned_inputs(primary, grid_returns):
    raw, excess = _on_common_dates(primary)
    if not raw.index.equals(grid_returns.index):
        raise ValueError("Primary and grid strategies must share the exact same returns calendar.")
    return raw, excess, grid_returns.sub(raw[MMF], axis=0)


def _effective_trials(x):
    correlation = np.clip(np.corrcoef(x, rowvar=False), -1, 1)
    correlation = (correlation + correlation.T) / 2
    np.fill_diagonal(correlation, 1)
    eigenvalues = np.maximum(np.linalg.eigvalsh(correlation), 0)
    participation = np.square(eigenvalues.sum()) / np.square(eigenvalues).sum()
    distances = squareform(1 - correlation, checks=False)
    groups = hierarchy.fcluster(hierarchy.linkage(distances, method="complete"), t=0.20, criterion="distance")
    return max(1.0, float(participation)), len(np.unique(groups))


def _expected_gaussian_max(n_eff):
    """Expected max of independent standard Gaussian draws, extended to effective trial counts."""
    def integrand(x):
        positive_tail = -np.expm1(n_eff * stats.norm.logcdf(x))
        negative_tail = np.exp(n_eff * stats.norm.logsf(x))
        return positive_tail - negative_tail

    return max(0.0, integrate.quad(integrand, 0, np.inf, epsabs=1e-10)[0])


def _psr_sample(x):
    n = len(x)
    sr = x.mean() / x.std(ddof=1)
    skew = stats.skew(x, bias=False)
    kurt = stats.kurtosis(x, fisher=False, bias=False)
    term = 1 - skew * sr + ((kurt - 1) / 4) * sr**2
    if term <= 0:
        raise ValueError("The non-normal Sharpe variance estimate must be positive.")
    return sr * SCALE, np.sqrt(term / (n - 1)) * SCALE, skew, kurt


def psr_and_dsr(primary, grid_returns, settings):
    _, excess, grid_excess = _aligned_inputs(primary, grid_returns)
    split = pd.Timestamp(settings.options["split_date"])
    seed = int(settings.options["seed"])
    rows = []
    for period in ("full", "holdout"):
        x = excess if period == "full" else excess.loc[split:]
        g = grid_excess.loc[x.index].to_numpy()
        n = len(x)
        n_eff, clusters = _effective_trials(g)
        # Each strategy is centered on its own sample mean before resampling.
        null = g - g.mean(axis=0)
        means, squares = _block_moments(null, seed=seed)
        null_sharpe = _annual_sr(means, squares, n)
        empirical_var = np.var(null_sharpe, axis=1, ddof=1).mean()
        independent_floor = SESSIONS / (n - 1)
        conservative_var = max(empirical_var, independent_floor)
        exp_max = _expected_gaussian_max(n_eff)
        empirical_max = exp_max * np.sqrt(empirical_var)
        conservative_max = exp_max * np.sqrt(conservative_var)
        for arm in (*REPORT_ARMS, "V5"):
            sr, se, skew, kurt = _psr_sample(x[arm].to_numpy())
            psr_zero = stats.norm.cdf(sr / se)
            dsr_empirical = stats.norm.cdf((sr - empirical_max) / se)
            dsr_conservative = stats.norm.cdf((sr - conservative_max) / se)
            if not dsr_conservative <= dsr_empirical <= psr_zero:
                raise AssertionError("Positive null deflation must lower the zero-threshold PSR.")
            for benchmark in ("CSI_ALL_SHARE", "V5", "FIXED_BASKET"):
                if benchmark == arm:
                    continue
                sr_benchmark = _sharpe_series(x[benchmark].to_numpy())
                rows.append({
                    "period": period, "strategy": arm, "benchmark": benchmark, "observations": n,
                    "annualized_sharpe": sr, "benchmark_annual_sharpe": sr_benchmark,
                    "psr_vs_benchmark": stats.norm.cdf((sr - sr_benchmark) / se),
                    "psr_vs_zero": psr_zero, "dsr_empirical": dsr_empirical, "dsr_conservative": dsr_conservative,
                    "n_eff": n_eff, "cluster_count": clusters, "cluster_correlation_cutoff": 0.80,
                    "empirical_grid_variance": empirical_var, "independent_null_floor": independent_floor,
                    "conservative_null_variance": conservative_var,
                    "observed_cross_trial_sharpe_variance": np.var(_sharpe_series(g), ddof=1),
                    "expected_max_null_sr_empirical": empirical_max, "expected_max_null_sr_conservative": conservative_max,
                    "non_normal_sharpe_se": se, "skewness": skew, "pearson_kurtosis": kurt,
                })
    return pd.DataFrame(rows)


def _rc_spa_rows(data, candidates, family, period, seed):
    n = len(data)
    names = tuple(dict.fromkeys((*candidates, *JOINT_BENCHMARKS)))
    values = data[list(names)].to_numpy()
    means, squares = _block_moments(values, seed=seed)
    bootstrap_sr = _annual_sr(means, squares, n)
    influence = _sharpe_influence(values)
    obs_sr = _sharpe_series(values)
    raw_means = values.mean(axis=0)
    positions = {name: j for j, name in enumerate(names)}
    bandwidth = min(DAY_BLOCK, n - 1)
    for benchmark in JOINT_BENCHMARKS:
        j = positions[benchmark]
        candidate_names = [candidate for candidate in candidates if candidate != benchmark]
        jj = [positions[candidate] for candidate in candidate_names]
        for loss in ("mean_excess_return", "sharpe_difference"):
            if loss == "mean_excess_return":
                difference = raw_means[jj] - raw_means[j]
                bootstrap_difference = means[:, jj] - means[:, [j]]
                base = values
            else:
                difference = obs_sr[jj] - obs_sr[j]
                bootstrap_difference = bootstrap_sr[:, jj] - bootstrap_sr[:, [j]]
                base = influence
            se = np.sqrt(_hac_lrv(base[:, jj] - base[:, [j]], bandwidth) / n)
            if (se <= 0).any():
                raise ValueError(f"Constant candidate differential in {family} relative to {benchmark}.")
            root_n = np.sqrt(n)
            centered = bootstrap_difference - difference
            rc_stat = float(root_n * difference.max())
            rc_draws = root_n * centered.max(axis=1)
            # Hansen's consistent null retains the negative means of clearly
            # inferior candidates, with the remaining candidates centered on zero.
            trimmed_mean = np.where(difference / se < -np.sqrt(2 * np.log(np.log(n))), difference, 0)
            spa_stat = float(max(0, np.max(difference / se)))
            spa_draws = np.maximum(0, np.max((centered + trimmed_mean) / se, axis=1))
            best = int(np.argmax(difference))
            yield {
                "period": period, "family": family, "benchmark": benchmark, "loss": loss, "observations": n,
                "candidates": len(candidate_names), "best_candidate": candidate_names[best],
                "best_difference": difference[best], "white_rc_stat": rc_stat, "hansen_spa_stat": spa_stat,
                "white_rc_pvalue": (1 + np.count_nonzero(rc_draws >= rc_stat)) / (1 + len(rc_draws)),
                "hansen_spa_pvalue": (1 + np.count_nonzero(spa_draws >= spa_stat)) / (1 + len(spa_draws)),
                "block_length_sessions": DAY_BLOCK, "bootstrap_draws": DAY_DRAWS,
            }


def reality_check_and_spa(primary, grid_returns, settings):
    _, excess, grid_excess = _aligned_inputs(primary, grid_returns)
    split = pd.Timestamp(settings.options["split_date"])
    seed = int(settings.options["seed"])
    rows = []
    for family, data, candidates in (
        ("canonical", excess, FUNDED_STRATEGIES),
        ("grid_192", grid_excess.join(excess[list(JOINT_BENCHMARKS)]), tuple(grid_excess.columns)),
    ):
        for period, x in (("full", data), ("holdout", data.loc[split:])):
            rows.extend(_rc_spa_rows(x, candidates, family, period, seed))
    return pd.DataFrame(rows)


def _cscv(excess):
    blocks = 16
    usable = len(excess) // blocks * blocks
    removed = len(excess) - usable
    matrix = excess.iloc[removed:].to_numpy()
    block_n = usable // blocks
    panel = matrix.reshape(blocks, block_n, matrix.shape[1])
    sums = panel.sum(axis=1)
    square_sums = np.square(panel).sum(axis=1)
    index = np.array(list(combinations(range(blocks), blocks // 2)))
    flags = np.zeros((len(index), blocks), dtype=bool)
    np.put_along_axis(flags, index, True, axis=1)
    complement = ~flags
    if len(flags) != comb(16, 8) or not np.all(flags.sum(axis=1) == complement.sum(axis=1)):
        raise AssertionError("CSCV must use every balanced 8-of-16 split.")
    if np.any(flags & complement) or not np.all(flags | complement):
        raise AssertionError("The CSCV train/test split must be exhaustive and disjoint.")

    n = block_n * (blocks // 2)
    s_in = _annual_sr((flags @ sums) / n, (flags @ square_sums) / n, n)
    s_out = _annual_sr((complement @ sums) / n, (complement @ square_sums) / n, n)
    winner = s_in.argmax(axis=1)
    out_rank = stats.rankdata(s_out, method="average", axis=1)[np.arange(len(winner)), winner]
    percentile = out_rank / (matrix.shape[1] + 1)
    logit = np.log(percentile / (1 - percentile))
    return {"cscv_pbo": float((logit <= 0).mean()), "cscv_splits": len(flags), "cscv_blocks": blocks,
            "cscv_block_sessions": block_n, "cscv_leading_sessions_omitted": removed,
            "cscv_mean_oos_rank_percentile": percentile.mean()}


def _select_before(excess, targets, calendar_start):
    """Select on marks available before that window's first scheduled signal."""
    resets = targets.loc[targets["date"].ge(calendar_start)].sort_values("date")
    first = resets.iloc[0]
    cutoff = pd.Timestamp(first["signal_date"])
    performance = _sharpe_series(excess.loc[excess.index < cutoff])
    return str(performance.idxmax()), cutoff, float(performance.max())


def oos_and_pbo(primary, state, grid, settings):
    metadata, targets, daily, grid_returns = grid
    raw, _, grid_excess = _aligned_inputs(primary, grid_returns)
    split = pd.Timestamp(settings.options["split_date"])
    selected, cutoff, dev_sr = _select_before(grid_excess, targets, split)
    mmf = raw[MMF]
    rows = []
    period_masks = {
        "development": grid_excess.index < split,
        "holdout": grid_excess.index >= split,
        "full": np.ones(len(grid_excess), dtype=bool),
    }
    ranks = {}
    for period, mask in period_masks.items():
        ranks[period] = _sharpe_series(grid_excess.loc[mask])
        candidates = primary.loc[primary["arm"].isin((*REPORT_ARMS, *BENCHMARKS, "V5", EQUITY_80_MMF))]
        selected_path = daily.loc[daily["arm"].eq(selected)].assign(arm="DEVELOPMENT_SELECTED")
        compared = pd.concat([candidates, selected_path], ignore_index=True)
        dates = grid_excess.index[mask]
        left = state.start if period != "holdout" else dates[0]
        for arm, group in compared.loc[compared["date"].between(left, dates[-1])].groupby("arm"):
            rows.append({
                "analysis": "fixed_split", "period": period, "arm": arm,
                "config_id": selected if arm == "DEVELOPMENT_SELECTED" else "",
                "selection_exclusive_cutoff": cutoff if arm == "DEVELOPMENT_SELECTED" else pd.NaT,
                **metrics(group, state.mmf_returns),
            })
        for cfg, sr in ranks[period].items():
            rows.append({"analysis": "grid_rank", "period": period, "arm": str(cfg),
                         "config_id": str(cfg), "sharpe_excess_mmf": sr})

    rho = stats.spearmanr(ranks["development"], ranks["holdout"])
    structural = metadata.loc[metadata["is_structural"], "config_id"].item()
    np.testing.assert_allclose(grid_returns[structural], raw[HEADLINE], rtol=0, atol=1e-12)
    rows.append({"analysis": "grid_generalization", "period": "full", "config_id": selected,
                 "grid_rank_spearman": rho.statistic, "grid_rank_spearman_pvalue": rho.pvalue,
                 "selection_exclusive_cutoff": cutoff, "selected_development_sharpe": dev_sr,
                 "selected_holdout_sharpe": ranks["holdout"][selected], "structural_holdout_sharpe": ranks["holdout"][structural]})

    paths = []
    for year in range(2017, grid_returns.index[-1].year + 1):
        chosen, selection_cutoff, estimate = _select_before(grid_excess, targets, pd.Timestamp(year, 1, 1))
        annual = targets.loc[targets["arm"].eq(chosen) & targets["date"].dt.year.eq(year)]
        if annual.empty:
            raise ValueError(f"Walk-forward {year} has no execution dates.")
        paths.append(annual.assign(arm="ANNUAL_WALK_FORWARD"))
        rows.append({"analysis": "annual_selection", "period": str(year), "arm": "ANNUAL_WALK_FORWARD",
                     "config_id": chosen, "selection_exclusive_cutoff": selection_cutoff,
                     "first_execution": annual["date"].min(), "selected_development_sharpe": estimate})
    stitched = replay(state, pd.concat(paths, ignore_index=True))
    start, end = stitched["date"].min(), stitched["date"].max()
    for arm, group in pd.concat([primary, stitched], ignore_index=True).groupby("arm"):
        if arm not in (*REPORT_ARMS, *BENCHMARKS, "V5", "ANNUAL_WALK_FORWARD"):
            continue
        window = group.loc[group["date"].between(start, end)].sort_values("date").copy()
        if arm != "ANNUAL_WALK_FORWARD":
            window["nav"] /= window["nav"].iloc[0]
        rows.append({"analysis": "walk_forward", "period": "2017–2026", "arm": arm,
                     **metrics(window, mmf, include_initial=True)})
    rows.append({"analysis": "cscv_pbo", "period": "full", **_cscv(grid_excess)})
    return pd.DataFrame(rows)


def publish_inference(settings, stock, allocation_tests, psr_dsr, rc_spa, oos):
    stage = settings.stage("04_inference")
    stage.mkdir(parents=True, exist_ok=True)
    sharpe, monthly = allocation_tests
    tables = {
        "stock_paired_inference": stock, "allocation_sharpe_tests": sharpe, "allocation_monthly_tests": monthly,
        "psr_dsr_fixed": psr_dsr, "white_rc_hansen_spa_grid": rc_spa, "oos_walkforward_and_cscv_pbo": oos,
    }
    for name, table in tables.items():
        table.to_csv(stage / f"{name}.csv", index=False)
    outputs = [stage / f"{name}.csv" for name in tables]
    outputs += [stage / "overlay_grid_configurations.csv", stage / "overlay_grid_daily_returns.parquet"]
    manifest = stage / "run_manifest.json"
    annual = oos.loc[oos["analysis"].eq("cscv_pbo")]
    atomic_text(manifest, json.dumps({
        "stage": "04_inference", "config_sha256": settings.config_sha256,
        "seed": int(settings.options["seed"]), "holdout_split": settings.options["split_date"],
        "stock_monthly_block_length": MONTH_BLOCK, "stock_monthly_draws": MONTH_DRAWS,
        "allocation_daily_block_length": DAY_BLOCK, "allocation_daily_draws": DAY_DRAWS,
        "allocation_pairs_per_period": sharpe.groupby("period").size().to_dict(),
        "featured_allocation_pairs_per_period": sharpe.groupby("period")["featured_comparison"].sum().to_dict(),
        "canonical_funded_candidates": len(FUNDED_STRATEGIES),
        "grid_configurations": GRID_SIZE, "cscv_splits": int(annual["cscv_splits"].item()),
        "sharpe_hac_bootstrap_outside_15pct": int((~sharpe["hac_bootstrap_within_15pct"]).sum()),
        "outputs": [path.name for path in outputs],
    }, indent=2) + "\n")
    return [*outputs, manifest]
