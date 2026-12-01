"""Option A allocation targets, funded replays and attribution."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from data_preparation.global_inputs import ASSETS
from portfolio_execution.allocation_ledger import run_allocation_backtest
from risk_control.volatility import build_risk_forecasts, scale_risky_target, schedule_for_executions
from evaluation.paper_analysis.common import (
    AllocationContext,
    circular_block_bootstrap_mean,
    load_allocation_context,
)
from evaluation.paper_analysis.empirical_results import build_custom_v53_targets
from evaluation.supplementary.foreign_robustness import _fund_wealth

from .common import atomic_text


WEIGHTS = ("V5", "CNY_CASH", *ASSETS)
HEADLINE = "M5_CORE_MIN_VAR_VOL18"
PRIMARY_SLEEVE = "broad_screened"
EQUITY_80_MMF = "EQUITY_80_MMF"
MMF = "CNY_MMF_003003"
BENCHMARKS = ("CSI_ALL_SHARE", "CSI_300", "DOMESTIC_60_40", "GLOBAL_80_20_INDEX", "GLOBAL_EQUAL_6")
SERIES_KEYS = ["sleeve", "signal_variant", "fx_mode", "arm"]
PERIODS = {
    "full": (None, None),
    "2013–2017": (None, "2017-12-31"),
    "2018–2021": ("2018-01-01", "2021-12-31"),
    "2022–2026": ("2022-01-01", None),
}


@dataclass
class AllocationState:
    context: AllocationContext
    dates: pd.DatetimeIndex
    mmf_wealth: pd.Series
    mmf_returns: pd.Series
    stock_nav: dict
    stock_cash: dict
    start: pd.Timestamp
    end: pd.Timestamp
    hurdle_start: pd.Timestamp
    mmf_first_mark: pd.Timestamp
    fee: float
    seed: int
    archive: Path


def load_state(settings):
    """Read the frozen decision clock, Option A stock ledgers and ChinaAMC marks."""
    context = load_allocation_context(
        settings.workspace,
        stock_run=settings.path("stock_run").name,
        market_run=settings.path("global_run").name,
        allocation_run=settings.path("allocation_archive").name,
    )
    dates = context.inputs.valuation_levels.index.astype("datetime64[ns]")
    start = pd.Timestamp(settings.options["allocation_start"])
    end = pd.Timestamp(settings.options["funded_end"])
    hurdle_start = pd.Timestamp(settings.options["mmf_hurdle_start"])
    if start not in dates or end not in dates or dates[-1] != end:
        raise ValueError("The frozen allocation calendar does not cover the configured valuation window.")

    mmf_source = settings.path("mmf_wealth")
    first_mark = pd.read_csv(mmf_source, usecols=["date"], parse_dates=["date"])["date"].min()
    mmf_wealth, _ = _fund_wealth(mmf_source, dates[dates >= first_mark])
    mmf_wealth = mmf_wealth / mmf_wealth.loc[start]

    stock_nav, stock_cash = {}, {}
    primary = settings.options["primary_stock_arm"]
    for label, arm in {
        PRIMARY_SLEEVE: f"BROAD_{primary}",
        "broad_single": "BROAD_EXPANDED_RF2",
        "liquid_half_screened": f"LIQUID_HALF_{primary}",
    }.items():
        path = settings.stage("01_stock") / "daily" / f"{arm}.parquet"
        rows = pd.read_parquet(path, columns=["trade_date", "nav", "cash_weight", "net_return"])
        rows["trade_date"] = pd.to_datetime(rows["trade_date"]).astype("datetime64[ns]")
        rows = rows.set_index("trade_date", verify_integrity=True).sort_index()
        # The archived allocation clock starts one session before the funded
        # stock-return file. Recover that opening capital from the first return.
        if rows.index.equals(dates[1:]):
            first = rows.iloc[0]
            origin = pd.DataFrame({"nav": [first["nav"] / (1 + first["net_return"])],
                                   "cash_weight": [1.0], "net_return": [0.0]}, index=dates[:1])
            rows = pd.concat([origin, rows])
        if not rows.index.equals(dates) or not np.isfinite(rows.to_numpy()).all() or not rows["nav"].gt(0).all():
            raise ValueError(f"Option A stock ledger {path} must cover the full decision calendar.")
        stock_nav[label] = rows["nav"] / rows.at[start, "nav"]
        stock_cash[label] = rows["cash_weight"]

    return AllocationState(
        context=context, dates=dates, mmf_wealth=mmf_wealth,
        mmf_returns=mmf_wealth.pct_change(fill_method=None),
        stock_nav=stock_nav, stock_cash=stock_cash, start=start, end=end,
        hurdle_start=hurdle_start, mmf_first_mark=first_mark,
        fee=float(context.manifest["transaction_cost_bps"]),
        seed=int(settings.options["seed"]), archive=settings.path("allocation_archive"),
    )


def custom_targets(state, sleeve=PRIMARY_SLEEVE, stock_nav=None, cash_hurdle=False,
                   start_override=None, **kwargs):
    """Use the frozen target engine with the selected causal stock and hurdle inputs."""
    nav = state.stock_nav[sleeve] if stock_nav is None else stock_nav
    schedule = state.context.inputs.schedule
    start = start_override or (state.hurdle_start if cash_hurdle else state.start)
    funded = np.flatnonzero(schedule["execution_date"].ge(start))
    if not len(funded):
        raise ValueError(f"No implementation mark on or after {start}.")
    first = int(funded[0])
    context = state.context
    if cash_hurdle:
        # The archived helper expects a full array. A neutral prefix is read only
        # outside the output window, and no generated signal may reference it.
        longest = max(
            kwargs.get("sat_lookback_months", 12), kwargs.get("v5_short_lookback", 3),
            kwargs.get("v5_long_lookback", 12),
        )
        if first < longest or schedule.iloc[first - longest]["signal_date"] < state.mmf_first_mark:
            raise ValueError("The first hurdle decision requires an unpublished MMF lookback.")
        full_mmf = state.mmf_wealth.reindex(state.dates)
        context = replace(context, mmf_wealth=full_mmf.fillna(state.mmf_wealth.iloc[0]))
    targets, audit = build_custom_v53_targets(
        context, v5_levels_override=nav, use_mmf_cash_hurdle=cash_hurdle,
        first_position_index=first, **kwargs,
    )
    comparable_audit = audit.rename(columns={"execution_date": "date"})
    return targets.merge(comparable_audit, on=["date", "arm"], validate="one_to_one")


def _derived_targets(source, arm, *, v5=None, satellites=None):
    targets = source.copy()
    targets["arm"] = arm
    if v5 is not None:
        targets["V5"] = v5
    if satellites == "equal_budget":
        budget = targets[list(ASSETS)].sum(axis=1) / len(ASSETS)
        for asset in ASSETS:
            targets[asset] = budget
    elif satellites == "cash":
        targets[list(ASSETS)] = 0.0
    targets["CNY_CASH"] = (1 - targets["V5"] - targets[list(ASSETS)].sum(axis=1)).clip(lower=0)
    targets["pre_scale_v5_weight"] = targets["V5"]
    targets["pre_scale_satellite_weight"] = targets[list(ASSETS)].sum(axis=1)
    # Source forecasts are not the derived portfolio's forecasts.
    audit_columns = ["pre_scale_annualized_volatility", "post_scale_annualized_volatility"]
    targets[audit_columns] = np.nan
    return targets


def _cap(state, target, sleeve, arm, fraction):
    inputs = state.context.inputs
    levels = inputs.valuation_levels.assign(V5=state.stock_nav[sleeve])
    schedule = schedule_for_executions(inputs.schedule, target["date"])
    forecasts = build_risk_forecasts(levels, inputs.decision_cny, schedule)
    rows, audit = zip(
        *(scale_risky_target(row, forecasts[row["date"]], fraction, arm)
          for _, row in target.iterrows()),
        strict=True,
    )
    return pd.DataFrame(rows).merge(
        pd.DataFrame(audit).rename(columns={"execution_date": "date"}),
        on=["date", "arm"], validate="one_to_one",
    )


def build_targets(state, sleeve=PRIMARY_SLEEVE, cash_hurdle=False, *, start_override=None):
    """Construct passive, matched, timed and satellite-sizing allocation targets."""
    def build(arm, optimizer, *, timed=False, cap=None, equity=0.80, **kwargs):
        return custom_targets(
            state, sleeve, cash_hurdle=cash_hurdle, start_override=start_override,
            arm_name=arm, optimizer=optimizer,
            target_vol=cap, v5_timing=timed, base_equity_weight=equity, **kwargs,
        )

    slots = build("TREND_SLOTS", "SLOTS")
    equal = build("TREND_EQUAL", "EQUAL")
    inverse = build("TREND_INV_VOL", "INV_VOL")
    timed = build("TIMED_TREND", "INV_VOL", timed=True)
    fixed = _derived_targets(timed, "FIXED_MATCHED", v5=timed["V5"].mean())
    frames = [
        build("V5", "NONE", equity=1.0),
        build(MMF, "NONE", equity=0.0),
        build(EQUITY_80_MMF, "NONE"),
        build("FIXED_BASKET", "FIXED"),
        slots, _derived_targets(slots, "SLOTS_MMF_MATCHED", satellites="equal_budget"),
        equal, inverse, _derived_targets(equal, "NORMALIZED_MMF_MATCHED", satellites="equal_budget"),
        timed, _derived_targets(timed, "TIMED_MMF", satellites="cash"),
        _derived_targets(timed, "TIMED_MMF_MATCHED", satellites="equal_budget"),
        fixed, _cap(state, fixed, sleeve, "FIXED_MATCHED_VOL18", 0.18),
        build("TIMED_EW_TREND_VOL18", "EQUAL", timed=True, cap=0.18),
        *[
            build(f"{arm}_VOL{int(100 * cap)}", optimizer, timed=True, cap=cap)
            for arm, optimizer in (
                ("M4_INV_VOL", "INV_VOL"), ("M5_SAT_MIN_VAR", "MIN_VAR"),
                ("M5_HRP", "HRP"), ("M5_CORE_MIN_VAR", "CORE_MIN_VAR"),
            )
            for cap in (0.18, 0.20)
        ],
    ]
    if not cash_hurdle and start_override is None:
        # Match the date-specific foreign weights and use the same cap on fixed and timed equity.
        split = pd.Timestamp("2018-01-01")
        frozen = timed.loc[timed["date"].lt(split), "V5"].mean()
        later = timed.loc[timed["date"].ge(split)]
        fixed_oos = _derived_targets(later, "FIXED_MATCHED_OOS", v5=frozen)
        frames += [
            fixed_oos, _cap(state, fixed_oos, sleeve, "FIXED_MATCHED_VOL18_OOS", 0.18),
            later.assign(arm="TIMED_TREND_OOS"),
            _cap(state, later, sleeve, "M4_INV_VOL_VOL18_OOS", 0.18),
        ]
    targets = pd.concat(frames, ignore_index=True)
    _verify_targets(targets)
    return targets


def _verify_targets(targets):
    np.testing.assert_allclose(targets[list(WEIGHTS)].sum(axis=1), 1, atol=1e-12, rtol=0)
    if targets.duplicated(["arm", "date"]).any() or targets[list(WEIGHTS)].lt(-1e-12).any().any():
        raise ValueError("Allocation targets must be unique and nonnegative.")
    signals = targets["signal_date"].notna()
    if not targets.loc[signals, "signal_date"].lt(targets.loc[signals, "date"]).all():
        raise ValueError("Allocation signals must precede their execution marks.")


def valuation_levels(state, *, sleeve=PRIMARY_SLEEVE, stock_nav=None, fx_mode="observed",
                     cash_mode="mmf", start=None):
    nav = state.stock_nav[sleeve] if stock_nav is None else stock_nav
    levels = state.context.inputs.valuation_levels.loc[start or state.start : state.end].copy()
    levels["V5"] = nav.reindex(levels.index)
    if cash_mode == "mmf":
        levels["CNY_CASH"] = state.mmf_wealth.reindex(levels.index)
    elif cash_mode != "zero":
        raise ValueError(f"Unknown cash valuation {cash_mode!r}.")
    if fx_mode == "constant":
        levels[list(ASSETS)] = state.context.marks_usd.reindex(levels.index) * state.context.fx_levels.loc[state.start]
    elif fx_mode != "observed":
        raise ValueError(f"Unknown valuation FX mode {fx_mode!r}.")
    return levels


def replay(state, targets, sleeve=PRIMARY_SLEEVE, fx_mode="observed", overlay_cost_bps=None,
           v5_resize_cost_bps=0.0, stock_nav=None, cash_mode="mmf"):
    """Fund targets through the native ledger, preserving each arm's start mark."""
    _verify_targets(targets.assign(signal_date=targets.get("signal_date", pd.NaT)))
    fee = state.fee if overlay_cost_bps is None else overlay_cost_bps
    starts = targets.groupby("arm")["date"].min().rename("start")
    rows = []
    for start, arms in starts.reset_index().groupby("start", sort=True):
        levels = valuation_levels(
            state, sleeve=sleeve, stock_nav=stock_nav, fx_mode=fx_mode, cash_mode=cash_mode, start=start,
        )
        active = targets.loc[targets["arm"].isin(arms["arm"])]
        daily, _ = run_allocation_backtest(
            levels, active, overlay_cost_bps=fee, v5_resize_cost_bps=v5_resize_cost_bps,
        )
        rows.append(daily)
    return pd.concat(rows, ignore_index=True)


def _benchmark_replays(state, source, sleeve, fx_mode):
    source = source.loc[source["arm"].eq("V5")]
    dates = valuation_levels(state, sleeve=sleeve, fx_mode=fx_mode, start=source["date"].min()).index
    index_returns = state.context.benchmarks_daily.reindex(dates)
    rows, targets = [], []
    specs = (
        ("CSI_ALL_SHARE", "CSI_ALL_SHARE", 1, 0, 0, 0),
        ("CSI_300", "CSI_300", 1, 0, 0, 0),
        ("DOMESTIC_60_40", "CSI_300", 0.60, 0, 0, 5.0),
        ("GLOBAL_80_20_INDEX", "CSI_ALL_SHARE", 0.80, 0.04, state.fee, 0),
        ("GLOBAL_EQUAL_6", "CSI_ALL_SHARE", 1 / 6, 1 / 6, state.fee, 0),
    )
    for arm, equity_source, equity_weight, per_foreign, fee, resize_fee in specs:
        returns = index_returns[equity_source].copy()
        returns.iloc[0] = 0
        if returns.isna().any():
            raise ValueError(f"{equity_source} is missing valuation dates.")
        nav = (1 + returns).cumprod()
        weights = source[["date", "signal_date"]].copy()
        if arm == equity_source:
            weights = weights.iloc[:1].copy()
        cash = max(0.0, 1 - equity_weight - per_foreign * len(ASSETS))
        weights = weights.assign(arm=arm, V5=equity_weight, CNY_CASH=cash, equity_source=equity_source,
                                 pre_scale_v5_weight=equity_weight, volatility_scale=1.0)
        for asset in ASSETS:
            weights[asset] = per_foreign
        targets.append(weights)
        rows.append(replay(state, weights, sleeve=sleeve, fx_mode=fx_mode, stock_nav=nav,
                           overlay_cost_bps=fee, v5_resize_cost_bps=resize_fee))
    return pd.concat(rows, ignore_index=True), pd.concat(targets, ignore_index=True)


def metrics(daily, mmf_returns, *, include_initial=None):
    """Compute an actual funded window with sample-SD excess-MMF Sharpe."""
    daily = daily.sort_values("date").set_index("date")
    if include_initial is None:
        include_initial = bool(daily["is_initial"].iloc[0])
    r = daily["daily_return"].iloc[1:] if include_initial else daily["daily_return"]
    mmf = mmf_returns.reindex(r.index)
    if mmf.isna().any():
        raise ValueError("A funded Sharpe window contains a missing aligned MMF return.")
    excess = r - mmf
    nav = daily["nav"]
    origin = 1.0 if include_initial else nav.iloc[0] / (1 + r.iloc[0])
    scale = np.sqrt(252)
    sd_zero, sd_excess = r.std(ddof=1), excess.std(ddof=1)
    return {
        "start_date": daily.index[0], "end_date": daily.index[-1], "sessions": len(r),
        "cagr": (nav.iloc[-1] / origin) ** (252 / len(r)) - 1,
        "total_return": nav.iloc[-1] / origin - 1,
        "annualized_volatility": sd_zero * scale,
        "sharpe_zero": r.mean() * scale / sd_zero if sd_zero > 0 else np.nan,
        "sharpe_excess_mmf": excess.mean() * scale / sd_excess if sd_excess > 1e-15 else np.nan,
        "max_drawdown": (nav / nav.cummax().clip(lower=origin) - 1).min(),
        "annualized_turnover": daily.loc[r.index, "one_way_turnover"].sum() * 252 / len(r),
        "mean_equity_weight": daily["equity_weight"].mean(),
        "mean_cash_weight": daily["cash_weight"].mean(),
        "mean_foreign_weight": daily["overlay_weight"].mean(),
        "allocation_cost": daily["allocation_cost"].sum() / origin,
    }


def _selection(daily, keys):
    return daily.loc[daily["sleeve"].eq(keys[0]) & daily["signal_variant"].eq(keys[1])
                     & daily["fx_mode"].eq(keys[2])]


def _mean_in_worst_equity_months(daily, reference):
    monthly = monthly_returns(daily).iloc[1:]
    equity = monthly_returns(reference).iloc[1:].reindex(monthly.index).dropna()
    if equity.empty:
        return np.nan
    worst = equity.nsmallest(int(np.ceil(len(equity) / 10))).index
    return monthly.loc[worst].mean()


def _summaries(state, daily):
    overall, annual = [], []
    controls = daily.loc[daily["arm"].eq("V5")]
    for key, group in daily.groupby(SERIES_KEYS, sort=False):
        labels = dict(zip(SERIES_KEYS, key, strict=True))
        context = _selection(controls, key[:-1])
        v5 = context.loc[context["arm"].eq("V5")]
        overall.append({
            **labels, **metrics(group, state.mmf_returns),
            "mean_return_in_worst_v5_months": _mean_in_worst_equity_months(group, v5),
        })
        for year, annual_group in group.groupby(group["date"].dt.year, sort=True):
            if len(annual_group) > 1:
                annual.append({**labels, "year": year, **metrics(annual_group, state.mmf_returns)})
    return pd.DataFrame(overall), pd.DataFrame(annual)


def monthly_returns(daily):
    """Aggregate funded returns and drop each arm's incomplete terminal month."""
    g = daily.sort_values("date").copy()
    g["month"] = g["date"].dt.to_period("M")
    values = g.set_index("month")["daily_return"].groupby(level=0).agg(lambda r: (1 + r).prod() - 1)
    # The documented archive ends mid-September 2026; the first month in a
    # full-sample series begins at the opening valuation on March 1.
    return values.iloc[:-1]


def _timing(summary, targets):
    pairs = (
        ("timing_vs_exposure", "TIMED_TREND", "FIXED_MATCHED"),
        ("timing_with_same_cap", "M4_INV_VOL_VOL18", "FIXED_MATCHED_VOL18"),
        ("cap_timed", "M4_INV_VOL_VOL18", "TIMED_TREND"),
        ("cap_fixed", "FIXED_MATCHED_VOL18", "FIXED_MATCHED"),
        ("foreign_vs_cash_timed", "TIMED_TREND", "TIMED_MMF"),
        ("foreign_selection_matched", "TIMED_TREND", "TIMED_MMF_MATCHED"),
        ("timing_vs_exposure_oos", "TIMED_TREND_OOS", "FIXED_MATCHED_OOS"),
        ("timing_with_same_cap_oos", "M4_INV_VOL_VOL18_OOS", "FIXED_MATCHED_VOL18_OOS"),
    )
    fields = ("cagr", "annualized_volatility", "sharpe_excess_mmf", "max_drawdown")
    rows = []
    for keys, g in summary.loc[summary["fx_mode"].eq("observed")].groupby(SERIES_KEYS[:-1], sort=False):
        indexed = g.set_index("arm")
        subset = _selection(targets, keys)
        calibration = subset.loc[subset["arm"].eq("TIMED_TREND") & subset["date"].lt("2018-01-01")]
        for contrast, arm, control in pairs:
            if arm not in indexed.index or control not in indexed.index:
                continue
            records = {
                "sleeve": keys[0], "signal_variant": keys[1], "fx_mode": keys[2],
                "comparison": contrast, "arm": arm, "comparator": control,
                "start_date": indexed.at[arm, "start_date"],
                "end_date": indexed.at[arm, "end_date"],
                "calibration_end": calibration["date"].max() if arm.endswith("_OOS") else indexed.at[arm, "end_date"],
                "pre_cap_equity_target": subset.loc[subset["arm"].eq(arm), "pre_scale_v5_weight"].mean(),
                "pre_cap_equity_target_comparator": subset.loc[subset["arm"].eq(control), "pre_scale_v5_weight"].mean(),
            }
            rows.append({**records, **{f"delta_{field}": indexed.at[arm, field] - indexed.at[control, field]
                                      for field in fields}})
    return pd.DataFrame(rows)


def _window(frame, start, end, column="date"):
    mask = pd.Series(True, index=frame.index)
    if start is not None:
        mask &= frame[column].ge(pd.Timestamp(start))
    if end is not None:
        mask &= frame[column].le(pd.Timestamp(end))
    return frame.loc[mask]


def _foreign_fx(state, daily):
    rows = []
    for keys, group in daily.groupby(SERIES_KEYS[:-1], sort=False):
        if keys[1] != "positive":
            continue
        valid = group.loc[~group["arm"].str.endswith("_OOS")]
        month = pd.DataFrame({arm: monthly_returns(g) for arm, g in valid.groupby("arm")})
        for label, (start, end) in PERIODS.items():
            left = month.index[0] if start is None else pd.Period(start, freq="M")
            right = month.index[-1] if end is None else pd.Period(end, freq="M")
            sampled = month.loc[left:right]
            for arm in sampled:
                if arm in {MMF, EQUITY_80_MMF}:
                    continue
                asset = arm.removeprefix("FOREIGN_ONLY_") if arm.startswith("FOREIGN_ONLY_") else ""
                controls = (MMF,) if asset else (MMF, EQUITY_80_MMF)
                for control in controls:
                    gap = (sampled[arm] - sampled[control]).dropna()
                    result = circular_block_bootstrap_mean(gap, block_size=6, n_boot=10_000, seed=state.seed)
                    metrics_arm = metrics(_window(valid.loc[valid["arm"].eq(arm)], start, end), state.mmf_returns)
                    metrics_control = metrics(_window(valid.loc[valid["arm"].eq(control)], start, end), state.mmf_returns)
                    rows.append({
                        "sleeve": keys[0], "signal_variant": keys[1], "fx_mode": keys[2],
                        "period": label, "arm": arm, "comparator": control, "asset": asset, "months": len(gap),
                        "mean_monthly_gap": gap.mean(), "interval_low": result["ci95_low"],
                        "interval_high": result["ci95_high"], "positive_gap_fraction": gap.gt(0).mean(),
                        "cagr_gap": metrics_arm["cagr"] - metrics_control["cagr"],
                        "max_drawdown_gap": metrics_arm["max_drawdown"] - metrics_control["max_drawdown"],
                    })
    return pd.DataFrame(rows)


def _attribution(state, daily):
    rows = []
    for keys, g in daily.groupby(SERIES_KEYS, sort=False):
        sleeve, variant, fx_mode, arm = keys
        if arm in (*BENCHMARKS, MMF) or arm.endswith("_OOS"):
            continue
        g = g.sort_values("date").set_index("date")
        levels = valuation_levels(state, sleeve=sleeve, fx_mode=fx_mode, start=g.index[0])
        r = levels.pct_change(fill_method=None).fillna(0.0)
        usd = state.context.marks_usd.reindex(g.index).pct_change(fill_method=None).fillna(0.0)
        fx = state.context.fx_levels.reindex(g.index).pct_change(fill_method=None).fillna(0.0)
        if fx_mode == "constant":
            fx = fx * 0.0
        lagged_w = g[[f"weight_{asset}" for asset in WEIGHTS]].set_axis(WEIGHTS, axis=1).shift(fill_value=0.0)
        local = lagged_w * r
        local.loc[:, list(ASSETS)] = lagged_w[list(ASSETS)] * usd
        foreign_fx = lagged_w[list(ASSETS)].mul(fx, axis=0)
        interaction = local[list(ASSETS)].mul(fx, axis=0)
        total = lagged_w * r
        np.testing.assert_allclose(
            total.sum(axis=1), local.sum(axis=1) + foreign_fx.sum(axis=1) + interaction.sum(axis=1), atol=1e-12,
        )
        prev_nav = g["nav"].shift(fill_value=1.0)
        np.testing.assert_allclose(total.sum(axis=1) - g["allocation_cost"] / prev_nav,
                                   g["daily_return"], atol=1e-10, rtol=0)
        fee = -g["allocation_cost"] / prev_nav
        for period, (start, end) in PERIODS.items():
            idx = g.loc[start:end].index
            idx = idx[idx > g.index[0]]
            if len(idx) < 2:
                continue
            port = total.loc[idx].sum(axis=1)
            total_var = port.var(ddof=1)
            volatility = np.sqrt(252 * total_var)
            shares = total.loc[idx].apply(lambda component: component.cov(port) / total_var) if total_var > 0 else None
            if shares is not None:
                np.testing.assert_allclose(shares.sum(), 1.0, rtol=0, atol=1e-10)
            for asset in (*WEIGHTS, "Allocation_Fees"):
                is_fee = asset == "Allocation_Fees"
                local_return = fee.loc[idx].mean() if is_fee else local.loc[idx, asset].mean()
                fx_return = foreign_fx.loc[idx, asset].mean() if asset in ASSETS else 0.0
                cross_return = interaction.loc[idx, asset].mean() if asset in ASSETS else 0.0
                risk_share = np.nan if is_fee or shares is None else shares[asset]
                rows.append({
                    **dict(zip(SERIES_KEYS, keys, strict=True)), "period": period, "component": asset,
                    "mean_weight": 0.0 if is_fee else lagged_w.loc[idx, asset].mean(),
                    "local_return_contrib_ann": 252 * local_return, "fx_return_contrib_ann": 252 * fx_return,
                    "interaction_contrib_ann": 252 * cross_return,
                    "total_return_contrib_ann": 252 * (local_return + fx_return + cross_return),
                    "component_vol_contrib_ann": volatility * risk_share, "pct_risk_contribution": risk_share,
                    "portfolio_vol_ann": volatility, "sessions": len(idx),
                })
    return pd.DataFrame(rows)


def _regressions(state, daily):
    rows = []
    for keys, group in daily.groupby(SERIES_KEYS[:-1], sort=False):
        sleeve, variant, fx_mode = keys
        if variant != "positive":
            continue
        monthly = pd.DataFrame({
            arm: monthly_returns(d)
            for arm, d in group.groupby("arm") if not arm.endswith("_OOS")
        })
        levels = valuation_levels(state, sleeve=sleeve, fx_mode=fx_mode)
        foreign = levels[list(ASSETS)].groupby(levels.index.to_period("M")).last().pct_change(fill_method=None)
        risk_free = monthly[MMF]
        market = monthly["CSI_ALL_SHARE"] - risk_free
        specs = {
            "domestic_capm": pd.DataFrame({"market": market}),
            "multiasset_5_factor": pd.DataFrame({
                "market": market, **{a: foreign[a] - risk_free for a in ("IVV", "IEF", "GLD", "AQMIX")},
            }),
            "henriksson_merton": pd.DataFrame({"market": market, "downside_put": (-market).clip(lower=0)}),
        }
        for period, (start, end) in PERIODS.items():
            left = monthly.index[0] if start is None else pd.Period(start, freq="M")
            right = monthly.index[-1] if end is None else pd.Period(end, freq="M")
            for arm in (HEADLINE, "M5_HRP_VOL18", "TIMED_EW_TREND_VOL18", "M4_INV_VOL_VOL18", "FIXED_BASKET", "V5"):
                for model, x in specs.items():
                    data = x.join((monthly[arm] - risk_free).rename("returns")).loc[left:right].dropna()
                    fit = sm.OLS(data["returns"], sm.add_constant(data[x.columns])).fit(
                        cov_type="HAC", cov_kwds={"maxlags": 6},
                    )
                    rows.append({
                        "sleeve": sleeve, "signal_variant": variant, "fx_mode": fx_mode, "period": period,
                        "arm": arm, "model": model, "months": len(data), "alpha_annualized": fit.params["const"] * 12,
                        "alpha_hac_tstat": fit.tvalues["const"], "alpha_hac_pval": fit.pvalues["const"],
                        "adjusted_r_squared": fit.rsquared_adj,
                        **{f"beta_{col}": fit.params[col] for col in x},
                        **{f"t_{col}": fit.tvalues[col] for col in x},
                    })
    return pd.DataFrame(rows)


def all_replays(state):
    """Fund the main and sensitivity families under both valuation FX conventions."""
    daily_set, target_set = [], []
    for sleeve in state.stock_nav:
        positive = build_targets(state, sleeve)
        hurdle = build_targets(state, sleeve, cash_hurdle=True)
        reference = build_targets(state, sleeve, start_override=state.hurdle_start)
        for variant, targets in (("positive", positive), ("positive_hurdle_window", reference),
                                 ("excess_mmf", hurdle)):
            if variant == "positive":
                first = targets.loc[targets["arm"].eq("V5")].iloc[:1].copy()
                mono_assets = []
                for asset in ASSETS:
                    mono = first.assign(arm=f"FOREIGN_ONLY_{asset}", V5=0.0, CNY_CASH=0.0,
                                        pre_scale_v5_weight=0.0, volatility_scale=1.0)
                    for name in ASSETS:
                        mono[name] = float(name == asset)
                    mono_assets.append(mono)
                targets = pd.concat([targets, *mono_assets], ignore_index=True)
            for fx_mode in ("observed", "constant"):
                daily = replay(state, targets, sleeve, fx_mode)
                benchmark_daily, benchmark_targets = _benchmark_replays(state, targets, sleeve, fx_mode)
                labels = {"sleeve": sleeve, "signal_variant": variant, "fx_mode": fx_mode}
                daily["lookthrough_equity_weight"] = daily["equity_weight"] * (
                    1 - daily["date"].map(state.stock_cash[sleeve])
                )
                daily_set.append(pd.concat([daily, benchmark_daily], ignore_index=True).assign(**labels))
                target_set.append(pd.concat([targets.assign(equity_source=sleeve), benchmark_targets],
                                            ignore_index=True).assign(**labels))
    return pd.concat(daily_set, ignore_index=True), pd.concat(target_set, ignore_index=True)


def global_assets_summary(state):
    dates = state.dates[(state.dates >= state.start) & (state.dates <= state.end)]
    cny = state.context.inputs.valuation_levels.loc[dates, list(ASSETS)]
    usd = state.context.marks_usd.loc[dates, list(ASSETS)]
    v5 = state.stock_nav[PRIMARY_SLEEVE].loc[dates].pct_change(fill_method=None)
    rows = []
    for currency, levels in (("CNY", cny), ("USD", usd)):
        for asset in ASSETS:
            wealth = levels[asset].div(levels[asset].iloc[0])
            r = wealth.pct_change(fill_method=None).iloc[1:]
            rows.append({
                "asset": asset, "currency": currency, "cagr": wealth.iloc[-1] ** (252 / len(r)) - 1,
                "annualized_volatility": r.std() * np.sqrt(252),
                "sharpe_zero": r.mean() / r.std() * np.sqrt(252),
                "max_drawdown": (wealth / wealth.cummax() - 1).min(),
                "correlation_with_v5": r.corr(v5),
            })
    return pd.DataFrame(rows)


def reconciliation(state, option_a, settings):
    archive = state.archive
    archived_nav = state.context.inputs.valuation_levels["V5"]
    align = {
        "CNY_CASH": EQUITY_80_MMF, "SLOTS_CASH_MATCHED": "SLOTS_MMF_MATCHED",
        "NORMALIZED_CASH_MATCHED": "NORMALIZED_MMF_MATCHED",
        "M3_CASH_ONLY": "TIMED_MMF", "M3_TREND_INV_VOL": "TIMED_TREND",
        "M3_NORMALIZED_CASH_MATCHED": "TIMED_MMF_MATCHED",
        **{f"M4_TREND_INV_VOL_VOL{cap}": f"M4_INV_VOL_VOL{cap}" for cap in (18, 20)},
        **{f"M5_MIN_VAR_VOL{cap}": f"M5_SAT_MIN_VAR_VOL{cap}" for cap in (18, 20)},
    }
    old_metrics = {
        "cagr": "cagr", "annualized_volatility": "annualized_volatility", "sharpe_zero": "sharpe",
        "max_drawdown": "max_drawdown", "annualized_turnover": "annualized_one_way_turnover",
        "mean_return_in_worst_v5_months": "mean_return_in_worst_v5_months",
    }
    option = option_a.loc[option_a["sleeve"].eq(PRIMARY_SLEEVE) & option_a["signal_variant"].eq("positive")
                          & option_a["fx_mode"].eq("observed")].set_index("arm")
    rows, seen = [], set()
    m2_targets = None
    for stage in ("", "m3_", "m4_", "m5_"):
        path = archive / f"{stage}targets.csv"
        targets = pd.read_csv(path, parse_dates=["date"], float_precision="round_trip")
        if not stage:
            m2_targets = targets
        targets = targets.loc[~targets["arm"].isin(seen)]
        seen.update(targets["arm"])
        replayed = replay(state, targets, stock_nav=archived_nav, cash_mode="zero")
        saved = pd.read_csv(archive / f"{stage}portfolio_daily.csv", parse_dates=["date"],
                            float_precision="round_trip")
        checked = replayed.merge(saved, on=["arm", "date"], suffixes=("_new", "_arch"), validate="one_to_one")
        if len(checked) != len(replayed):
            raise ValueError(f"Missing full-precision archival valuation rows for {path.name}.")
        np.testing.assert_allclose(checked["nav_new"], checked["nav_arch"], rtol=1e-10, atol=1e-11)
        summary = pd.read_csv(archive / f"{stage}summary.csv").set_index("arm")
        for arm, daily in replayed.groupby("arm"):
            new_arm = align.get(arm, arm)
            if new_arm not in option.index:
                continue
            replayed_metrics = metrics(daily, state.mmf_returns)
            ref_equity = saved.loc[saved["arm"].eq("V5")]
            replayed_metrics["mean_return_in_worst_v5_months"] = _mean_in_worst_equity_months(daily, ref_equity)
            for metric, archived_field in old_metrics.items():
                expected = summary.at[arm, archived_field]
                actual = replayed_metrics[metric]
                np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)
                updated = option.at[new_arm, metric]
                rows.append({
                    "arm": new_arm, "metric": metric, "archived_published_source": f"{stage}summary.csv",
                    "archived_reference": expected, "archived_replay": actual, "option_a": updated,
                    "option_a_minus_archived": updated - actual, "archived_absolute_error": abs(actual - expected),
                })
    fund_check = replay(state, m2_targets.loc[m2_targets["arm"].isin(["CNY_CASH", "FIXED_BASKET"])],
                        stock_nav=archived_nav)
    cagrs = {arm: metrics(daily, state.mmf_returns)["cagr"] for arm, daily in fund_check.groupby("arm")}
    gap = cagrs["FIXED_BASKET"] - cagrs["CNY_CASH"]
    reference_file = settings.path("further_evaluation") / "allocation" / "fund_cash_comparison.csv"
    ref = pd.read_csv(reference_file)
    expected = ref.loc[ref["arm"].eq("FIXED_BASKET") & ref["fx_mode"].eq("Observed USD/CNY"),
                       "cagr_gap_vs_fund_cash"].item()
    np.testing.assert_allclose(gap, expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose(gap, 0.0101, atol=0.00005, rtol=0)
    new = option.at["FIXED_BASKET", "cagr"] - option.at[EQUITY_80_MMF, "cagr"]
    rows.append({
        "arm": "FIXED_BASKET", "metric": "cagr_gap_vs_80_20_mmf",
        "archived_published_source": "fund_cash_comparison.csv", "archived_reference": expected,
        "archived_replay": gap, "option_a": new, "option_a_minus_archived": new - gap,
        "archived_absolute_error": abs(gap - expected),
    })
    return pd.DataFrame(rows)


def publish_allocation(settings, state, daily, targets):
    stage = settings.stage("03_allocation")
    stage.mkdir(parents=True, exist_ok=True)
    overall, annual = _summaries(state, daily)
    tables = {
        "summary_overall": overall, "summary_annual": annual,
        "exposure_matched_timing": _timing(overall, targets),
        "foreign_fx_subperiods": _foreign_fx(state, daily),
        "sleeve_fx_euler_attribution": _attribution(state, daily),
        "multiasset_factor_regressions": _regressions(state, daily),
        "reconciliation_option_a_vs_v53_archived": reconciliation(state, overall, settings),
        "global_assets_summary": global_assets_summary(state),
    }
    outputs = [stage / "portfolio_daily_all.parquet", stage / "targets_all.parquet"]
    daily.to_parquet(outputs[0], index=False)
    targets.to_parquet(outputs[1], index=False)
    for name, table in tables.items():
        path = stage / f"{name}.csv"
        table.to_csv(path, index=False)
        outputs.append(path)
    manifest = stage / "run_manifest.json"
    atomic_text(manifest, json.dumps({
        "stage": "03_allocation", "config_sha256": settings.config_sha256,
        "primary_stock_sleeve": PRIMARY_SLEEVE, "sleeves": list(state.stock_nav),
        "funding_mark": str(state.start.date()), "terminal_mark": str(state.end.date()),
        "published_mmf_first_mark": str(state.mmf_first_mark.date()),
        "mmf_hurdle_first_execution": str(targets.loc[targets["signal_variant"].eq("excess_mmf"), "date"].min().date()),
        "archived_allocation_run": state.archive.name, "overlay_fee_bps": state.fee,
        "daily_ledger_rows": len(daily), "target_rows": len(targets),
        "outputs": [path.name for path in outputs],
    }, indent=2) + "\n")
    return [*outputs, manifest]
