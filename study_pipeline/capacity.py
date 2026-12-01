# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Sequential funded capacity replay using the original order ledger."""

from copy import deepcopy

import numpy as np
import pandas as pd

from portfolio_execution.equity_simulator.books import book_frame
from portfolio_execution.equity_simulator.core.cache import get_cache_context, initialize_cache
from portfolio_execution.equity_simulator.core.portfolio import _calendar_and_codes, _industry_end, _load_cost_schedule, _security_dates, _terminal_events
from portfolio_execution.equity_simulator.execution import _execution_settings, _simulate_one
from portfolio_execution.equity_simulator.reference import _open_reference, _reference_arrays
from portfolio_execution.grouped_books.pipeline import _execution_arrays
from portfolio_execution.stock_book import _effective_industries, _ranked_scores, _select_targets, _verify_funded


def target_adv(study, date):
    """Formation-observed 20-session ADV on the broad eligible universe."""
    return study.raw.read(date, columns=["ts_code", "adv_cny"], eligible_only=True)


class AdaptiveReference:
    """Drift ideal reference units between scheduled funded NAV decisions."""

    def __init__(self, study, market, config, schedule, scores):
        self.study, self.market, self.config, self.scores = study, market, config, scores
        self.calendar, self.codes = _calendar_and_codes(market)
        self.arrays = _reference_arrays(market, (len(self.calendar), len(self.codes)))
        self.delist = _security_dates(market, self.codes)
        self.schedule = schedule.set_index("formation_date")
        self.by_execution = schedule.set_index("execution_date", drop=False).to_dict("index")
        self.position = self.calendar.get_loc(schedule["formation_date"].iloc[0])
        size = len(self.codes)
        self.state = dict(
            units=np.zeros(size), last_close=np.zeros(size), nominal_targets=np.zeros(size),
            sector=np.full(size, "UNKNOWN", dtype=object), terminal_done=np.zeros(size, dtype=bool),
            terminal_carry=np.zeros(size), cash=1.0, previous_date=self.calendar[max(self.position - 1, 0)],
        )
        self.cash_rate = float(config["portfolio"].get("cash_annual_rate", 0.0))
        self.terminal_policy = config["portfolio"].get("terminal_policy", "zero_on_delist")
        self.skip_policy = config["portfolio"].get("skipped_rebalance_policy", "reconcile_last_targets_sells_only")
        self.targets = None
        self.targets_by_formation = []
        self.audit = []

    def _formation_targets(self, signal, execution, nav):
        holdings = int(self.config["v5"]["target_holdings"])
        cap = int(np.floor(float(self.config["v5"]["industry_weight_cap"]) * holdings + 1e-12))
        participation = float(self.config["portfolio"]["liquidity_participation_cap"])
        floor = nav / (holdings * participation)
        if not np.isfinite(floor) or floor <= 0 or participation != 0.01:
            raise AssertionError("NAV-scaled capacity requires positive NAV and 1% participation")
        universe = target_adv(self.study, signal)
        scores = self.scores.read(signal)
        industries = _effective_industries(self.market["membership"], signal)
        ranked = _ranked_scores(scores, signal, industries, self.codes)
        candidates = ranked.merge(universe, on="ts_code", validate="one_to_one")
        candidates = candidates.loc[candidates["adv_cny"].ge(floor)]
        targets = _select_targets(candidates, signal, execution, holdings, cap)
        targets = targets.merge(universe, on="ts_code", validate="one_to_one")
        if not targets["adv_cny"].ge(floor).all():
            raise AssertionError("A selected stock fails its current funded NAV threshold")
        self.targets = targets
        self.targets_by_formation.append(targets)
        self.audit.append({
            "formation_date": signal, "execution_date": execution,
            "funded_nav_at_signal_cny": nav, "dynamic_adv_floor_cny": floor,
            "candidates_after_floor": len(candidates), "target_stocks": len(targets),
            "target_cash_weight": 1.0 - float(targets["target_weight"].sum()),
        })
        return targets

    def __call__(self, signal, funded_nav, *, columns):
        """Use funded NAV only at the preceding observed signal close."""
        date = self.calendar[self.position]
        if date != signal:
            raise AssertionError(f"Dynamic reference expected {date} but received {signal}. Start a fresh sequential replay.")
        state = self.state
        previous_marks = state["last_close"]
        open_marks = self.arrays["mark_open"][self.position]
        exact_open = self.arrays["open"][self.position]
        close_marks = self.arrays["mark_close"][self.position]
        opening = np.where(np.isfinite(open_marks) & (open_marks > 0), open_marks, previous_marks)
        opening = np.where(np.isfinite(exact_open) & (exact_open > 0), exact_open, opening)
        closing = np.where(np.isfinite(close_marks) & (close_marks > 0), close_marks, opening)
        terminal = (~pd.isna(self.delist)) & (self.delist <= date.to_datetime64())
        newly_terminal = terminal & ~state["terminal_done"]
        if self.terminal_policy == "zero_on_delist":
            state["units"][newly_terminal] = 0.0
        else:
            freeze = newly_terminal & (state["units"] > 0)
            state["terminal_carry"][freeze] = np.where(previous_marks[freeze] > 0, previous_marks[freeze], opening[freeze])
            frozen = state["terminal_carry"] > 0
            opening[frozen] = closing[frozen] = state["terminal_carry"][frozen]
        state["terminal_done"] |= terminal
        state["cash"] *= (1 + self.cash_rate) ** ((date - state["previous_date"]).days / 365.0)
        _open_reference(state, self.by_execution.get(date), self.targets, self.codes, opening,
                        state["terminal_done"], self.skip_policy)
        values = state["units"] * closing
        ref_nav = state["cash"] + float(values.sum())
        if not np.isfinite(ref_nav) or ref_nav <= 0:
            raise AssertionError("Dynamic ideal reference has invalid NAV")
        weights = values / ref_nav
        if date in self.schedule.index and bool(self.schedule.at[date, "success"]):
            targets = self._formation_targets(date, self.schedule.at[date, "execution_date"], funded_nav)
            selected = self.codes.get_indexer(targets["ts_code"].astype(str))
            weights = np.zeros(len(self.codes))
            weights[selected] = targets["target_weight"].to_numpy()
            state["sector"][selected] = targets["index_code"].astype(str).to_numpy()
        rows = book_frame({
            "signal_date": date, "ts_code": self.codes[index],
            "index_code": str(state["sector"][index]), "reference_weight": float(weights[index]),
        } for index in np.flatnonzero(weights > 0))
        state["last_close"] = closing
        state["previous_date"] = date
        self.position += 1
        return rows.loc[:, columns]


def dynamic_replay(study, market, config, baseline_book, scores, destination):
    config = deepcopy(config)
    config.pop("_cache", None)
    config["paths"]["cache"] = str(destination / "engine_cache")
    config["runtime"]["resume_checkpoints"] = False
    config["portfolio"]["detail_portfolios"] = []
    initialize_cache(config)
    cache = get_cache_context(config, "capacity_replay")
    schedule = baseline_book["schedule"].sort_values("formation_date", ignore_index=True)
    reference = AdaptiveReference(study, market, config, schedule, scores)
    calendar = reference.calendar
    first = calendar.get_loc(schedule["formation_date"].iloc[0])
    end = min(_industry_end(market), pd.Timestamp(config["run"]["end_date"]))
    last = calendar.searchsorted(end, side="right") - 1
    signals = calendar[first:last]
    records = pd.DataFrame({"signal_date": signals, "execution_date": calendar[first + 1:last + 1]})
    formations = records["signal_date"].where(records["signal_date"].isin(schedule["formation_date"]))
    records["rf_formation_date"] = formations.ffill()
    records["monthly_rebalance"] = formations.notna()
    records["rf_available"] = records["rf_formation_date"].map(schedule.set_index("formation_date")["success"])
    records["portfolio"] = "RF_BASE"
    records["exposure_multiplier"] = 1.0
    records["raw_exposure_multiplier"] = 1.0
    records["exposure_changed"] = np.arange(len(records)) == 0
    records["forecast_ready"] = False
    records["volatility_forecast_annual"] = np.nan
    records["downside_var_loss"] = np.nan
    records[["cap_vol", "cap_downside", "cap_both"]] = 1.0
    # The funded ledger consumes only the causal book callback for this variant.
    ledgers = _simulate_one(
        "RF_BASE", market, {"read_funded_book": reference}, records, config, _execution_settings(config),
        _execution_arrays(market), _load_cost_schedule(config), _terminal_events(market, config), cache,
    )
    daily = ledgers["daily"].sort_values("trade_date", ignore_index=True)
    _verify_funded(daily, schedule, config)
    audit = pd.DataFrame(reference.audit)
    targets = pd.concat(reference.targets_by_formation, ignore_index=True)
    if not audit["formation_date"].equals(schedule.loc[schedule["success"], "formation_date"].reset_index(drop=True)):
        raise AssertionError("A scheduled dynamic formation failed to reach the funded book")
    destination.mkdir(parents=True, exist_ok=True)
    audit.to_csv(destination / "formation_capacity_audit.csv", index=False)
    targets.to_parquet(destination / "targets.parquet", index=False)
    daily.to_parquet(destination / "daily.parquet", index=False)
    return daily, targets["adv_cny"]
