# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Option A ablations, funded cost/capacity replays, and historical regimes."""

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from portfolio_execution.stock_book import build_targets as build_stock_targets
from data_preparation.global_inputs import ASSETS
from evaluation.paper_analysis.robustness import CRISIS_WINDOWS

from . import allocation
from .capacity import dynamic_replay, target_adv
from .common import atomic_text, require_files
from .stock import StockStudy


BROAD = "BROAD"
SCREENED = "EXPANDED_RF_RF"
SINGLE = "EXPANDED_RF2"
FULL = "M5_CORE_MIN_VAR_VOL18"
COST_GRID = ((0.0, False, "0x"), (0.5, True, "0.5x"), (1.0, False, "1x no tax"),
             (1.0, True, "1x Option A"), (1.5, True, "1.5x"), (2.0, True, "2x"),
             (3.0, True, "3x"), (4.0, True, "4x"))
FEE_GRID = (0, 5, 10, 20, 30, 50)
CAPITAL = (10_000_000, 100_000_000, 500_000_000)


def _publish(table, path):
    atomic_text(path, table.to_csv(index=False))
    return table


class RobustnessStudy:
    def __init__(self, settings):
        self.settings = settings
        self.stock_output = settings.stage("01_stock")
        self.allocation_output = settings.stage("03_allocation")
        self.output = settings.stage("05_robustness")
        require_files(self.stock_output / "funded_summary.csv",
                      self.allocation_output / "portfolio_daily_all.parquet",
                      self.allocation_output / "targets_all.parquet")
        self.stock = StockStudy(settings)
        self.allocation = allocation.load_state(settings)
        selectors = "sleeve == 'broad_screened' and fx_mode == 'observed' and signal_variant == 'positive'"
        self.allocated = pd.read_parquet(self.allocation_output / "portfolio_daily_all.parquet").query(selectors).copy()
        self.targets = pd.read_parquet(self.allocation_output / "targets_all.parquet").query(selectors).copy()
        self.options = settings.options

    @lru_cache(maxsize=5)
    def stock_daily(self, arm, universe=BROAD):
        return pd.read_parquet(self.stock_output / "daily" / f"{universe}_{arm}.parquet")

    @lru_cache(maxsize=2)
    def book(self, arm):
        return self.stock.read_book(BROAD, arm)

    def canonical(self, arm):
        rows = self.allocated.loc[self.allocated["arm"].eq(arm)].sort_values("date")
        if rows.empty or rows["date"].duplicated().any():
            raise ValueError(f"Missing or ambiguous Option A daily allocation arm {arm}")
        return rows

    def allocation_metrics(self, daily):
        row = allocation.metrics(daily, self.allocation.mmf_returns)
        return {**row, "excess_sharpe": row["sharpe_excess_mmf"]}

    def custom(self, arm, *, stock_nav=None, minimum_months=0, **options):
        targets = allocation.custom_targets(self.allocation, stock_nav=stock_nav, arm_name=arm, **options)
        if minimum_months:
            first = self.allocation.context.inputs.schedule.iloc[minimum_months]["execution_date"]
            targets = targets.loc[targets["date"].ge(first)]
        return allocation.replay(self.allocation, targets, stock_nav=stock_nav)

    def stock_nav(self, daily):
        rows = daily.set_index("trade_date", verify_integrity=True).sort_index().reindex(self.allocation.dates)
        nav = rows["nav"].copy()
        if pd.isna(nav.iloc[0]) and nav.iloc[1:].notna().all():
            nav.iloc[0] = nav.iloc[1] / (1 + rows["net_return"].iloc[1])
        if not nav.gt(0).all():
            raise ValueError("The exact stock replay must cover the full allocation clock")
        return nav / float(nav.loc[self.allocation.start])

    def replay_stock(self, arm, config, path, *, book=None):
        if book is None:
            book = self.book(arm)
        config = deepcopy(config)
        config["portfolio"]["aggregate_only_execution"] = True
        return self.stock.replay({arm: book}, path, config)[arm]["daily"]

    def cost_config(self, path, multiplier, stamp_duty):
        # Relative stock slippage/commission changes leave the statutory rates fixed.
        config = self.stock.cost_config(multiplier=multiplier, stamp_duty=stamp_duty, output=path)
        if stamp_duty and multiplier != 1.0:
            schedule = Path(config["costs"]["schedule_path"])
            fees = pd.read_csv(schedule)
            statutory = pd.read_csv(self.settings.path("cost_schedule"))
            fees["sell_tax_bps"] = statutory["sell_tax_bps"]
            fees.to_csv(schedule, index=False)
        return config

    def replay_capacity(self, arm, aum, rule):
        destination = self.output / "capacity_replays" / arm / rule / str(aum)
        config = self.stock.cost_config(output=destination)
        config["portfolio"]["initial_capital_cny"] = aum
        book = self.book(arm)
        if rule == "nav_scaled":
            config["portfolio"]["aggregate_only_execution"] = True
            return dynamic_replay(self.stock, self.stock.market, config, book, self.stock.read_scores(arm), destination)
        daily = self.replay_stock(arm, config, destination, book=book)
        samples = [
            month[["ts_code"]].merge(target_adv(self.stock, date), on="ts_code", validate="one_to_one")["adv_cny"]
            for date, month in book["targets"].iter_months()
            if not month.empty
        ]
        return daily, pd.concat(samples, ignore_index=True)


def ablations(study):
    """Rebuild the ladder, LOCO and LOAO under the same cash and stock marks."""
    original_nav = study.stock_nav(study.stock_daily("ORIGINAL_RF2"))
    original_screened_nav = study.stock_nav(study.stock_daily("ORIGINAL_RF_RF"))
    expanded_nav = study.stock_nav(study.stock_daily(SINGLE))
    timed = study.targets.loc[study.targets["arm"].eq("TIMED_TREND"), "V5"].dropna()
    if timed.empty:
        raise ValueError("The Option A timing contrast needs its pre-cap timed target series")
    matched = float(timed.mean())
    ladder = [
        ("CSI_ALL_SHARE", "Passive market", study.canonical("CSI_ALL_SHARE")),
        ("BASELINE_RF", "Baseline single RF", study.custom("BASELINE_RF", stock_nav=original_nav,
            v5_timing=False, base_equity_weight=1.0, optimizer="NONE", target_vol=None)),
        ("EXPANDED_RF", "Add accounting factors", study.custom("EXPANDED_RF", stock_nav=expanded_nav,
            v5_timing=False, base_equity_weight=1.0, optimizer="NONE", target_vol=None)),
        ("V5", "Add RF1 screening", study.canonical("V5")),
        ("EQUITY_80_MMF", "Add MMF buffer", study.canonical("EQUITY_80_MMF")),
        ("FIXED_BASKET", "Add fixed foreign basket", study.canonical("FIXED_BASKET")),
        ("TREND_INV_VOL", "Add foreign trend", study.canonical("TREND_INV_VOL")),
        ("TIMED_TREND", "Add equity timing", study.canonical("TIMED_TREND")),
        ("M4_INV_VOL_VOL18", "Add 18% volatility cap", study.canonical("M4_INV_VOL_VOL18")),
        (FULL, "Add core minimum variance", study.canonical(FULL)),
    ]
    variants = {
        "LOCO_EQUAL_SATELLITES": ("Equal satellite weights", {"optimizer": "EQUAL"}),
        "LOCO_NO_TREND_FILTER": ("Remove trend filter", {"use_trend_filter": False}),
        "LOCO_NO_GLOBAL_SATELLITES": ("Remove foreign assets", {"optimizer": "NONE"}),
        "LOCO_NO_V5_TIMING_80": ("Fix V5 target at 80%", {"v5_timing": False, "base_equity_weight": 0.80}),
        "LOCO_NO_V5_TIMING_MATCHED": ("Fix V5 target at timed mean", {"fixed_equity_weight_override": matched}),
        "LOCO_NO_VOL_TARGET": ("Remove volatility cap", {"target_vol": None}),
        "LOCO_NO_RF1_SCREENING": ("Remove RF1 screening", {"stock_nav": expanded_nav}),
        "LOCO_NO_EXPANDED_FACTORS": ("Remove expanded accounting factors", {"stock_nav": original_screened_nav}),
    }
    full_daily = study.canonical(FULL)
    loco = [(FULL, "Full core minimum variance", full_daily)]
    loco.extend((arm, label, study.custom(arm, **params)) for arm, (label, params) in variants.items())
    loco.extend((arm, label, study.canonical(arm)) for arm, label in (
        ("M5_SAT_MIN_VAR_VOL18", "Remove core–satellite covariance"),
        ("M5_HRP_VOL18", "Replace minimum variance with HRP"),
        ("M4_INV_VOL_VOL18", "Replace minimum variance with inverse volatility"),
    ))
    metrics = ("cagr", "annualized_volatility", "excess_sharpe", "max_drawdown")
    rows = []
    for analysis, data in (("ladder", ladder), ("loco", loco)):
        results = [study.allocation_metrics(daily) for _, _, daily in data]
        for order, ((arm, label, _), row) in enumerate(zip(data, results)):
            ref = results[max(order - 1, 0)] if analysis == "ladder" else results[0]
            rows.append({"analysis": analysis, "stage_order": order, "arm": arm, "label": label, **row,
                         **{f"delta_{key}": float(row[key] - ref[key]) for key in metrics}})
    loa = [{"arm": FULL, "omitted_asset": "None", **study.allocation_metrics(full_daily)}]
    for asset in ASSETS:
        arm = f"OMIT_{asset}"
        remaining = tuple(name for name in ASSETS if name != asset)
        loa.append({"arm": arm, "omitted_asset": asset, **study.allocation_metrics(study.custom(arm, active_assets=remaining))})
    loa = pd.DataFrame(loa)
    for key in metrics:
        loa[f"delta_{key}"] = loa[key] - loa[key].iloc[0]
    return (
        _publish(pd.DataFrame(rows), study.output / "ablation_ladder_and_loco.csv"),
        _publish(loa, study.output / "loao_foreign_assets.csv"),
    )


def capacity(study):
    """Run separate funded states for each capital amount and screen."""
    rows = []
    for arm in (SCREENED, SINGLE):
        for rule in ("fixed", "nav_scaled"):
            for aum in CAPITAL:
                daily, adv = study.replay_capacity(arm, aum, rule)
                rows.append({
                    **study.stock.summarize_funded(daily, BROAD, arm),
                    "rule": rule, "initial_aum_cny": aum,
                    "median_target_adv_cny": float(adv.median()),
                    "target_stock_observations": len(adv),
                    "partially_filled_buys": int(daily["partially_filled_buy_count"].sum()),
                    "partially_filled_sells": int(daily["partially_filled_sell_count"].sum()),
                    "unfilled_buy_notional_cny": float(daily["unfilled_buy_notional_cny"].sum()),
                    "unfilled_sell_notional_cny": float(daily["unfilled_sell_notional_cny"].sum()),
                    "max_order_adv_participation": float(daily["max_participation"].max()),
                })
    table = pd.DataFrame(rows)
    if table["max_order_adv_participation"].gt(0.010000001).any():
        raise AssertionError("Funded capacity replay exceeds the original 1% execution limit")
    audits = []
    for (arm, rule), group in table.groupby(["arm", "rule"], sort=False):
        group = group.sort_values("initial_aum_cny")
        if rule == "fixed":
            values = group["unfilled_buys"] + group["unfilled_sells"]
            measure = "total_unfilled_orders"
        else:
            values, measure = group["median_target_adv_cny"], "median_selected_adv_cny"
        audits.append({"arm": arm, "rule": rule, "measure": measure, "increases_weakly": values.is_monotonic_increasing,
                       **{f"value_at_{aum}": value for aum, value in zip(group["initial_aum_cny"], values)}})
    _publish(pd.DataFrame(audits), study.output / "capacity_monotonicity_audit.csv")
    return _publish(table, study.output / "capacity_aum_scaling.csv")


def _performance(returns, cash):
    if len(returns) < 3 or not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("A matched robustness return series is incomplete")
    excess = returns - cash
    deviation = float(excess.std(ddof=1))
    return {"net_cagr": float(np.expm1(np.log1p(returns).mean() * 252)),
            "excess_sharpe": float(excess.mean() * np.sqrt(252) / deviation) if deviation > 0 else np.nan}


def _paired_metrics(left, right, mmf):
    left, right = left.copy(), right.copy()
    left.index, right.index = pd.to_datetime(left.index), pd.to_datetime(right.index)
    frame = pd.concat([left.rename("left"), right.rename("right"), mmf.rename("mmf")], axis=1, join="inner").dropna()
    return _performance(frame["left"], frame["mmf"]), _performance(frame["right"], frame["mmf"]), len(frame)


def _solve_bracket(objective, bounds):
    previous = None
    for fee in bounds:
        gap = float(objective(fee))
        if not np.isfinite(gap):
            return np.nan, "undefined matched metric"
        if gap == 0.0:
            return fee, "crossing"
        if previous is not None and np.sign(gap) != np.sign(previous[1]):
            return float(brentq(objective, previous[0], fee, xtol=1e-2)), "crossing"
        previous = (fee, gap)
    return np.nan, "no crossing in searched range"


def costs(study):
    """Replay stock and overlay costs, then solve matched portfolio thresholds."""
    rows = []
    existing = pd.read_csv(study.stock_output / "funded_summary.csv", float_precision="round_trip")
    for arm in (SCREENED, SINGLE):
        for multiplier, tax, label in COST_GRID:
            path = study.output / "stock_cost_replays" / arm / label.replace(" ", "_")
            config = study.cost_config(path, multiplier, tax)
            daily = study.replay_stock(arm, config, path)
            row = study.stock.summarize_funded(daily, BROAD, arm)
            if label == "1x Option A":
                base = existing.query("universe == @BROAD and arm == @arm")
                if "scenario" in base:
                    base = base.loc[base["scenario"].isin(["option_a", "Option A", "OPTION_A"])]
                comparable = pd.DataFrame([row])
                pd.testing.assert_frame_equal(comparable, base.loc[:, comparable.columns].reset_index(drop=True),
                                              check_exact=True, check_dtype=False)
                old_daily = study.stock_daily(arm)
                pd.testing.assert_frame_equal(
                    daily[["trade_date", "nav", "net_return"]].reset_index(drop=True),
                    old_daily[["trade_date", "nav", "net_return"]].reset_index(drop=True), check_exact=True,
                )
            rows.append({"analysis": "stock_sweep", "scenario": label, "cost_multiplier": multiplier,
                         "stamp_duty_applied": tax, **row})
    core_targets = study.targets.loc[study.targets["arm"].eq(FULL)].sort_values("date")
    if core_targets.empty:
        raise ValueError("Exact overlay fee replays need the canonical Option A target book")

    @lru_cache(maxsize=64)
    def overlay(foreign_fee, resize_fee):
        return allocation.replay(study.allocation, core_targets, overlay_cost_bps=foreign_fee,
                                 v5_resize_cost_bps=resize_fee)

    for foreign_fee in FEE_GRID:
        for resize_fee in FEE_GRID:
            summary = study.allocation_metrics(overlay(foreign_fee, resize_fee))
            rows.append({"analysis": "overlay_fee_grid", "arm": FULL, "scenario": "independent overlay and resize fees",
                         "foreign_overlay_bps_per_side": foreign_fee, "v5_resize_bps_per_side": resize_fee,
                         "net_cagr": summary["cagr"], **summary})

    @lru_cache(maxsize=120)
    def stock_at_fee(fee):
        key = str(round(float(fee), 8)).replace(".", "_")
        path = study.output / "stock_cost_replays" / SCREENED / f"threshold_{key}"
        config = study.cost_config(path, fee / 13.0, True)
        return study.replay_stock(SCREENED, config, path).set_index("trade_date")["net_return"]

    def combined_at_fee(fee):
        daily = overlay(fee, fee)
        return daily.loc[~daily["is_initial"]].set_index("date")["daily_return"]

    calendar_returns = study.allocation.mmf_returns
    controls = {
        "CSI_ALL_SHARE": study.canonical("CSI_ALL_SHARE").query("not is_initial").set_index("date")["daily_return"],
        "GLOBAL_80_20_INDEX": study.canonical("GLOBAL_80_20_INDEX").query("not is_initial").set_index("date")["daily_return"],
        "STYLE_MATCHED": study.stock_daily("STYLE_MATCHED").set_index("trade_date")["net_return"],
    }
    search_grid = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2500.0)
    for arm, mechanism, returns_function in (
        (SCREENED, "stock commission and slippage with fixed statutory stamp duty", stock_at_fee),
        (FULL, "equal foreign overlay and V5 resize fees", combined_at_fee),
    ):
        for control, benchmark in controls.items():
            for metric in ("net_cagr", "excess_sharpe"):
                def gap(fee):
                    left, right, _ = _paired_metrics(returns_function(fee), benchmark, calendar_returns)
                    return left[metric] - right[metric]

                threshold, status = _solve_bracket(gap, search_grid)
                measured_fee = threshold if np.isfinite(threshold) else 0.0
                left, right, size = _paired_metrics(returns_function(measured_fee), benchmark, calendar_returns)
                rows.append({
                    "analysis": "break_even", "arm": arm, "scenario": mechanism,
                    "benchmark": control, "metric": metric, "status": status, "common_sessions": size,
                    "break_even_bps_per_side": threshold, "searched_max_bps_per_side": search_grid[-1],
                    "cost_multiplier": threshold / 13.0 if arm == SCREENED else np.nan,
                    "candidate_metric_at_reported_fee": left[metric], "benchmark_metric": right[metric],
                })
    return _publish(pd.DataFrame(rows), study.output / "cost_sweep_and_breakeven.csv")


def sensitivities(study):
    """Use exact funded ledgers for the stock surfaces and allocation variants."""
    rows, variants = [], {}

    def stock_case(family, count, cap):
        key = (count, cap)
        if key not in variants:
            if key == (120, 0.15):
                daily = study.stock_daily(SCREENED)
            else:
                path = study.output / "stock_parameter_replays" / f"n{count}_cap{cap:g}"
                config = study.stock.cost_config(output=path)
                config["v5"].update(target_holdings=count, industry_weight_cap=cap)
                books = build_stock_targets({SCREENED: study.stock.read_scores(SCREENED)}, study.stock.market, config, path)
                daily = study.replay_stock(SCREENED, config, path, book=books[SCREENED])
            sleeve = study.stock.summarize_funded(daily, BROAD, SCREENED)
            risk = study.allocation_metrics(study.custom("STOCK_PARAMETER", stock_nav=study.stock_nav(daily)))
            variants[key] = {**{f"stock_{k}": v for k, v in sleeve.items()},
                             **{f"allocation_{k}": v for k, v in risk.items()}}
        rows.append({"parameter_family": family, "target_holdings": count, "industry_weight_cap": cap,
                     "is_baseline": key == (120, 0.15), **variants[key]})

    for count in (60, 90, 120, 150, 200):
        stock_case("Top-N", count, 0.15)
    for cap in (0.10, 0.15, 0.20, 0.25, 1.0):
        stock_case("Industry cap", 120, cap)
    for count in (60, 90, 120, 150, 200):
        for cap in (0.10, 0.15, 0.20, 0.25, 1.0):
            stock_case("Top-N × industry cap", count, cap)

    overlay_results = {}

    def overlay_case(family, params, baseline):
        minimum_months = 18 if "lookback" in family.lower() else 0
        key = (minimum_months, tuple(params.items()))
        if key not in overlay_results:
            daily = study.custom("OVERLAY_PARAMETER", minimum_months=minimum_months, **params)
            overlay_results[key] = study.allocation_metrics(daily)
        rows.append({
            "parameter_family": family, "is_baseline": baseline,
            "volatility_cap": "uncapped" if params.get("target_vol", 0.18) is None else params.get("target_vol", 0.18),
            "ewma_com": params.get("vol_com", 60),
            "satellite_lookback_months": params.get("sat_lookback_months", 12),
            "satellite_cap_fraction": params.get("cap_fraction", 0.50),
            "v5_short_lookback": params.get("v5_short_lookback", 3),
            "v5_long_lookback": params.get("v5_long_lookback", 12),
            **{f"allocation_{k}": v for k, v in overlay_results[key].items()},
        })

    for cap in (0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25, None):
        overlay_case("Volatility cap", {"target_vol": cap}, cap == 0.18)
    for days in (20, 40, 60, 90, 120, 180):
        overlay_case("EWMA center of mass", {"vol_com": days}, days == 60)
    for lookback in (3, 6, 9, 12, 15, 18):
        overlay_case("Foreign trend lookback", {"sat_lookback_months": lookback}, lookback == 12)
    for short, long in ((1, 6), (2, 9), (3, 9), (3, 12), (4, 12), (6, 12), (6, 18)):
        overlay_case("V5 timing lookbacks", {"v5_short_lookback": short, "v5_long_lookback": long},
                     (short, long) == (3, 12))
    for cap in (0.14, 0.16, 0.18, 0.20, 0.22, None):
        for days in (20, 40, 60, 90, 120):
            overlay_case("Volatility cap × EWMA", {"target_vol": cap, "vol_com": days}, (cap, days) == (0.18, 60))
    for lookback in (3, 6, 9, 12, 18):
        for fraction in (0.25, 0.35, 0.50, 0.75, 1.0):
            overlay_case("Foreign lookback × satellite cap",
                         {"sat_lookback_months": lookback, "cap_fraction": fraction}, (lookback, fraction) == (12, 0.50))
    return _publish(pd.DataFrame(rows), study.output / "parameter_sensitivity_surfaces.csv")


def crises_and_regimes(study):
    """Replay the archived historical episode definitions on Option A returns."""
    arms = (FULL, "M5_HRP_VOL18", "M4_INV_VOL_VOL18", "FIXED_BASKET", "V5",
            "GLOBAL_80_20_INDEX", "DOMESTIC_60_40", "CSI_ALL_SHARE", "CSI_300")
    all_returns = {}
    rows = []
    for arm in arms:
        daily = study.canonical(arm).set_index("date")
        all_returns[arm] = daily.loc[~daily["is_initial"], "daily_return"]
        for episode, (start, end) in CRISIS_WINDOWS.items():
            marks = daily.loc[start:end, "nav"]
            if len(marks) < 2:
                raise ValueError(f"No funded endpoints for {episode} in {arm}")
            window = daily.loc[marks.index[1:]].reset_index()
            metrics = study.allocation_metrics(window)
            rows.append({"analysis": "crisis", "arm": arm, "period": episode,
                         **metrics, "start_date": marks.index[0], "end_date": marks.index[-1]})
    returns = pd.DataFrame(all_returns)
    market = study.allocation.context.benchmarks_daily["CSI_ALL_SHARE"].sort_index()
    market_nav = (1 + market).cumprod()
    moving_average = market_nav.rolling(200, min_periods=120).mean().shift(1)
    recent = market_nav.pct_change(126).shift(1)
    mark = market_nav.shift(1)
    volatility = market.rolling(60, min_periods=40).std(ddof=1).shift(1) * np.sqrt(252)
    low, high = volatility.reindex(returns.index).quantile([1 / 3, 2 / 3])
    regimes = {
        "Bull × Low Vol": (recent > 0.08) & (mark >= moving_average) & (volatility <= low),
        "Bull × High Vol": (recent > 0.08) & (mark >= moving_average) & (volatility >= high),
        "Bear × Low Vol": (recent < -0.08) & (mark < moving_average) & (volatility <= low),
        "Bear × High Vol": (recent < -0.08) & (mark < moving_average) & (volatility >= high),
    }
    for regime, conditions in regimes.items():
        sample = returns.loc[conditions.reindex(returns.index, fill_value=False)]
        for arm in arms:
            if len(sample) < 3:
                rows.append({"analysis": "regime", "arm": arm, "period": regime, "sessions": len(sample),
                             "status": "insufficient observations"})
                continue
            metrics = _performance(sample[arm], study.allocation.mmf_returns.reindex(sample.index))
            rows.append({"analysis": "regime", "arm": arm, "period": regime, "sessions": len(sample),
                         "cagr": metrics["net_cagr"], "excess_sharpe": metrics["excess_sharpe"],
                         "annualized_volatility": sample[arm].std(ddof=1) * np.sqrt(252),
                         "mean_excess_return_vs_csi": (sample[arm] - sample["CSI_ALL_SHARE"]).mean(),
                         "start_date": sample.index.min(), "end_date": sample.index.max(),
                         "volatility_low_boundary": low, "volatility_high_boundary": high, "status": "measured"})
    return _publish(pd.DataFrame(rows), study.output / "crises_and_regimes.csv")


def finish(study):
    files = (
        "ablation_ladder_and_loco.csv", "loao_foreign_assets.csv", "cost_sweep_and_breakeven.csv",
        "capacity_aum_scaling.csv", "accounting_vintage_rf_and_ridge.csv", "crises_and_regimes.csv",
        "parameter_sensitivity_surfaces.csv",
    )
    require_files(*(study.output / filename for filename in files))
    result = {
        "stage": "05_robustness", "option_a_config_sha256": study.settings.config_sha256,
        "seed": study.options["seed"], "allocation_sleeve": "broad_screened",
        "cost_study": "Multipliers scale commission and slippage. Dated stamp duty is fixed unless the scenario removes it.",
        "capacity_study": "Dynamic ADV thresholds use actual funded closing NAV known one session ahead of execution.",
        "filing_sensitivity": "The statutory exercise gates each input row. The vendor-flag exclusion is a lineage diagnostic.",
        "regimes": "Lagged trend and volatility measures use retrospective volatility terciles.",
        "outputs": {filename: len(pd.read_csv(study.output / filename)) for filename in files},
    }
    atomic_text(study.output / "run_manifest.json", json.dumps(result, indent=2) + "\n")
    return result
