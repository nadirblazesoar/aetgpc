# free signals: https://194-242-56-10.sslip.io/m/gh
"""Assemble validated, deterministic JFE-grade booktabs tables from Option A CSV exports."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import pandas as pd

from .common import atomic_text, require_files


STOCK_LABELS = {
    "ORIGINAL_RF2": "Baseline RF",
    "ORIGINAL_RF_RF": "Baseline Screened RF",
    "EXPANDED_RF2": "Expanded RF",
    "EXPANDED_RF_RF": "Expanded Screened RF",
    "EXPANDED_RIDGE_CV": "Expanded Ridge (CV)",
    "EXPANDED_RIDGE_FIXED": "Expanded Ridge (fixed)",
    "EXPANDED_XGB": "Expanded XGB",
    "EXPANDED_RF_REG": "Expanded RF regressor",
    "STYLE_MATCHED": "Style-matched control",
    "CSI_ALL_SHARE": "CSI All Share",
}

ALLOCATION_LABELS = {
    "CSI_ALL_SHARE": "CSI All Share",
    "CSI_300": "CSI 300",
    "DOMESTIC_60_40": "Domestic 60/40",
    "GLOBAL_80_20_INDEX": "Passive global 80/20",
    "GLOBAL_EQUAL_6": "Global equal-weight",
    "CNY_MMF_003003": "ChinaAMC MMF (003003)",
    "V5": "A-share sleeve (V5)",
    "EQUITY_80_MMF": "80% A-shares / 20% MMF",
    "FIXED_BASKET": "Fixed satellites (80/20)",
    "TREND_SLOTS": "Fixed-slot trend",
    "SLOTS_MMF_MATCHED": "Fixed-slot MMF match",
    "TREND_EQUAL": "Equal-weight trend",
    "TREND_INV_VOL": "Inverse-volatility trend",
    "NORMALIZED_MMF_MATCHED": "Shared-budget MMF match",
    "TIMED_MMF": "Timed MMF",
    "TIMED_TREND": "Timed trend",
    "TIMED_MMF_MATCHED": "Timed MMF match",
    "FIXED_MATCHED": "Exposure-matched fixed",
    "FIXED_MATCHED_VOL18": "Matched fixed, 18% cap",
    "TIMED_EW_TREND_VOL18": "Timed equal-weight, 18% cap",
    "M4_INV_VOL_VOL18": "Timed inverse vol., 18% cap",
    "M4_INV_VOL_VOL20": "Timed inverse vol., 20% cap",
    "M5_SAT_MIN_VAR_VOL18": "Satellite min. var., 18% cap",
    "M5_SAT_MIN_VAR_VOL20": "Satellite min. var., 20% cap",
    "M5_HRP_VOL18": "HRP satellites, 18% cap",
    "M5_HRP_VOL20": "HRP satellites, 20% cap",
    "M5_CORE_MIN_VAR_VOL18": "Core min. variance, 18% cap",
    "M5_CORE_MIN_VAR_VOL20": "Core min. variance, 20% cap",
    "DEVELOPMENT_SELECTED": "Dev.-selected grid (CFG 104)",
    "ANNUAL_WALK_FORWARD": "Annual walk-forward",
    "TIMED_TREND_OOS": "Timed trend (2018--2026 OOS)",
    "FIXED_MATCHED_OOS": "Matched fixed (2013--2017 cal.)",
    "M4_INV_VOL_VOL18_OOS": "Timed inv. vol., 18% cap (OOS)",
    "FIXED_MATCHED_VOL18_OOS": "Matched fixed, 18% cap (cal.)",
}

CANONICAL_ALLOCATION_ORDER = (
    "CSI_ALL_SHARE",
    "CSI_300",
    "DOMESTIC_60_40",
    "GLOBAL_80_20_INDEX",
    "GLOBAL_EQUAL_6",
    "V5",
    "EQUITY_80_MMF",
    "FIXED_BASKET",
    "TREND_SLOTS",
    "SLOTS_MMF_MATCHED",
    "TREND_EQUAL",
    "TREND_INV_VOL",
    "NORMALIZED_MMF_MATCHED",
    "TIMED_MMF",
    "TIMED_TREND",
    "TIMED_MMF_MATCHED",
    "FIXED_MATCHED",
    "FIXED_MATCHED_VOL18",
    "TIMED_EW_TREND_VOL18",
    "M4_INV_VOL_VOL18",
    "M5_CORE_MIN_VAR_VOL18",
)

CH4_MODEL_LABELS = {
    "CAPM": "CAPM",
    "CH3": "CH-3",
    "CH4": "CH-4",
    "CH4_REV": "CH-4 + REV",
    "CH4_REV_ILLIQ": "CH-4 + REV + ILLIQ",
}

VINTAGE_LABELS = {
    "as_used": "As-used vendor filings",
    "statutory_lag": "Statutory filing-lag gate",
    "delay_1": "1-month announcement delay",
    "delay_3": "3-month announcement delay",
    "update_flag_0": "Unrevised vendor rows (flag = 0)",
    "baseline_40": "Baseline 40 factors (no additions)",
}

SIGNAL_LABELS = {
    "positive": "Positive return (2013--2026)",
    "positive_hurdle_window": "Positive return (2014--2026)",
    "excess_mmf": "Excess over MMF (2014--2026)",
}

POLICY_LABELS = {
    "archived_no_tax": "Archived (outage, no stamp duty)",
    "continuous_no_tax": "Continuous refit (no stamp duty)",
    "option_a": "Option A (continuous + dated duty)",
}

METRIC_LABELS = {
    "net_cagr": "Net CAGR",
    "excess_sharpe": "Excess-MMF Sharpe",
}

SAMPLE_LABELS = {
    "full": "Full (2013--2026)",
    "development": "Dev. (2013--2019)",
    "holdout": "Holdout (2020--2026)",
}

FOREIGN_ASSET_LABELS = {
    "IVV": "IVV (U.S. large-cap equity)",
    "BIL": "BIL (U.S. 1--3m Treasury bills)",
    "IEF": "IEF (U.S. 7--10y Treasuries)",
    "GLD": "GLD (Gold bullion)",
    "AQMIX": "AQMIX (Managed futures)",
}

SIZING_LABELS = {
    "INV_VOL": "Inv. vol.",
    "HRP": "HRP",
    "MIN_VAR": "Sat. min. var.",
    "CORE_MIN_VAR": "Core min. var.",
}

REGIME_LABELS = {
    "Bull × Low Vol": "Post-rally (lagged bull) × Low vol.",
    "Bull × High Vol": "Post-rally (lagged bull) × High vol.",
    "Bear × Low Vol": "Post-selloff (lagged bear) × Low vol.",
    "Bear × High Vol": "Post-selloff (lagged bear) × High vol.",
}

ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}", "–": "--", "—": "---", "−": "-",
    "·": r" \textperiodcentered{} ",
    "×": r"\(\times\)", "Δ": r"\(\Delta\)", "α": r"\(\alpha\)", "β": r"\(\beta\)",
    "γ": r"\(\gamma\)", "ρ": r"\(\rho\)", "≤": r"\(\leq\)", "≥": r"\(\geq\)",
    "→": r"\(\rightarrow\)", "’": "'", "“": "``", "”": "''", "…": r"\ldots{}",
    "<": r"\(<\)", ">": r"\(>\)",
    "²": r"\textsuperscript{2}", "³": r"\textsuperscript{3}", "⁻": r"\textsuperscript{$-$}",
}
NA = r"\textit{N/A}"
END_ROW = r" \\"


@dataclass(frozen=True)
class Column:
    key: str
    title: str
    style: str = "number"
    optional: bool = False
    p_key: str | None = None


def escape(value) -> str:
    content = str(value).strip()
    if not content or content.casefold() in {"nan", "none", "<na>", "nat"}:
        raise ValueError(f"Missing LaTeX cell: {value!r}")
    return "".join(ESCAPES.get(char, char) for char in content)


def _numeric(value, style):
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"Non-finite numeric cell: {value!r}")
    if style == "probability" and not 0 <= number <= 1:
        raise ValueError(f"Probability must be between zero and one: {number}")
    formats = {
        "number": (1, ".3f", 3, False),
        "test": (1, ".2f", 2, False),
        "precise": (1, ".4f", 4, False),
        "delta4": (1, "+.4f", 4, True),
        "percent": (100, ".2f", 2, False),
        "percent1": (100, ".1f", 1, False),
        "points": (100, "+.2f", 2, True),
        "signed3": (1, "+.3f", 3, True),
        "probability": (1, ".3f", 3, False),
        "count": (1, ".0f", 0, False),
        "comma": (1, ",.0f", 0, False),
        "one_dec": (1, ".1f", 1, False),
        "millions": (1e-6, ".1f", 1, False),
    }
    scale, spec, decimals, signed = formats[style]
    if style == "probability" and 0 < number < 0.001:
        return r"\(<.001\)"
    scaled = number * scale
    if abs(round(scaled, decimals)) == 0:
        scaled = 0.0
    formatted = format(scaled, spec)
    if formatted.startswith("-"):
        return r"\(-\)" + formatted[1:]
    if signed and formatted.startswith("+") and scaled == 0.0:
        return formatted[1:]
    return formatted


def _stars(value):
    p = float(value)
    if not isfinite(p) or p < 0 or p > 1:
        raise ValueError(f"Invalid significance p-value: {value!r}")
    return r"\textsuperscript{" + "*" * sum(p < level for level in (0.10, 0.05, 0.01)) + "}" if p < 0.10 else ""


def _cell(row, column):
    value = row[column.key]
    if pd.isna(value):
        if column.optional:
            return NA
        raise ValueError(f"Required table cell {column.key} is missing")
    formatted = escape(value) if column.style == "text" else _numeric(value, column.style)
    if column.p_key is not None and pd.notna(row[column.p_key]):
        formatted += _stars(row[column.p_key])
    return formatted


def render(headings, rows, *, groups=(), spec=None, multipage=False, size=r"\small", tabcolsep="3pt",
           breaks=()):
    if not rows:
        raise ValueError("A manuscript table has no data rows")
    width = len(headings)
    for row in rows:
        if len(row) != width or any(not cell.strip() for cell in row):
            raise ValueError(f"Expected {width} nonempty cells in row {row!r}")
    labels = " & ".join(escape(label) for label in headings) + END_ROW
    group_lines = []
    if groups:
        if sum(span for _, span in groups) != width:
            raise ValueError("Table group headings do not span all data columns")
        offset = 1
        rules = []
        cells = []
        for title, span in groups:
            if title:
                cells.append(rf"\multicolumn{{{span}}}{{c}}{{{escape(title)}}}")
                if span > 1:
                    rules.append(rf"\cmidrule(lr){{{offset}-{offset + span - 1}}}")
            else:
                cells.append(rf"\multicolumn{{{span}}}{{c}}{{}}" if span > 1 else "")
            offset += span
        group_lines = [" & ".join(cells) + END_ROW, "".join(rules)]
    body_lines = []
    break_set = set(breaks)
    for idx, row in enumerate(rows):
        if idx in break_set:
            body_lines.append(r"\addlinespace")
        body_lines.append(" & ".join(row) + END_ROW)
    if multipage:
        lines = [rf"\begingroup{size}\setlength{{\tabcolsep}}{{{tabcolsep}}}",
                 rf"\begin{{longtable}}{{@{{}}{spec}@{{}}}}",
                 r"\toprule", *group_lines, labels, r"\midrule\endfirsthead",
                 r"\toprule", *group_lines, labels, r"\midrule\endhead",
                 r"\bottomrule\endfoot"]
        end = [r"\end{longtable}", r"\endgroup", ""]
    else:
        spec = spec or "X" + "r" * (width - 1)
        lines = [rf"\begingroup{size}\setlength{{\tabcolsep}}{{{tabcolsep}}}",
                 r"\noindent",
                 rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}{spec}@{{}}}}",
                 r"\toprule", *group_lines, labels, r"\midrule"]
        end = [r"\bottomrule", r"\end{tabularx}", r"\endgroup", ""]
    return "\n".join([*lines, *body_lines, *end])


def _table(frame, columns, **kwargs):
    if frame.empty:
        raise ValueError("Expected manuscript table rows, found an empty frame")
    required = {column.key for column in columns} | {c.p_key for c in columns if c.p_key}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing columns for manuscript table: {sorted(missing)}")
    return render([c.title for c in columns],
                  [[_cell(row, column) for column in columns] for row in frame.to_dict("records")],
                  **kwargs)


def _read(settings, stage, name):
    path = settings.resolve_stage_file(stage, f"{name}.csv")
    require_files(path)
    return pd.read_csv(path, keep_default_na=False, na_values=["", "NaN", "nan", "NaT"])


def _require(frame, column, expected):
    missing = set(expected).difference(frame[column].unique())
    if missing:
        raise ValueError(f"Expected {column} rows missing: {sorted(missing)}")


def _ordered(frame, key, order):
    _require(frame, key, order)
    return frame.set_index(key, verify_integrity=True).loc[list(order)].reset_index()


def _canonical(frame, sleeve="broad_screened"):
    return frame.loc[frame["sleeve"].eq(sleeve) &
                     frame["signal_variant"].eq("positive") & frame["fx_mode"].eq("observed")].copy()


def _name_pairs(frame, labels):
    def label(code):
        return labels.get(code, str(code).replace("_", " "))
    return frame["arm"].map(label) + " vs. " + frame["comparator"].map(label)


def _panel(title, body):
    return rf"\par\smallskip\noindent\textit{{{escape(title)}}}\par\nobreak\smallskip" + "\n" + body


def _significance_note(*, include_ci=True):
    tail = " CI denotes a 95\\% paired circular block-bootstrap interval." if include_ci else ""
    return ("\n" + r"\par\smallskip{\footnotesize Newey--West HAC $p$-values determine significance stars: "
            r"$^*p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$." + tail + "}" + "\n")


def _data_summary(settings):
    annual = _read(settings, "01_stock", "universe_summary_annual")
    _require(annual, "universe", ["BROAD", "LIQUID_HALF"])
    broad = annual.loc[annual["universe"].eq("BROAD")].set_index("year", verify_integrity=True)
    liquid = annual.loc[annual["universe"].eq("LIQUID_HALF")].set_index("year", verify_integrity=True)
    years = sorted(broad.index)
    rows = []
    for yr in years:
        b, l = broad.loc[yr], liquid.loc[yr]
        rows.append([
            _numeric(yr, "count"),
            _numeric(b["formations"], "count"),
            _numeric(b["mean_eligible"], "comma"),
            _numeric(b["median_adv_cny"], "millions"),
            _numeric(l["mean_eligible"], "comma"),
            _numeric(l["median_adv_cny"], "millions"),
        ])
    first = render(
        ["Year", "Formations", "Mean names", "Median ADV (CNY m)", "Mean names", "Median ADV (CNY m)"],
        rows,
        groups=[("", 2), ("Broad eligible universe", 2), ("Liquid Half (top 50% ADV)", 2)],
        spec="lrrrrr",
        size=r"\footnotesize",
        tabcolsep="4pt",
    )
    foreign = _read(settings, "03_allocation", "global_assets_summary")
    _require(foreign, "asset", ("IVV", "BIL", "IEF", "GLD", "AQMIX"))
    _require(foreign, "currency", ("CNY", "USD"))
    asset_order = ("IVV", "BIL", "IEF", "GLD", "AQMIX")
    cny = foreign.loc[foreign["currency"].eq("CNY")].set_index("asset", verify_integrity=True)
    usd = foreign.loc[foreign["currency"].eq("USD")].set_index("asset", verify_integrity=True)
    f_rows = []
    for code in asset_order:
        rc, ru = cny.loc[code], usd.loc[code]
        f_rows.append([
            escape(FOREIGN_ASSET_LABELS[code]),
            _numeric(rc["cagr"], "percent"),
            _numeric(rc["annualized_volatility"], "percent"),
            _numeric(rc["correlation_with_v5"], "number"),
            _numeric(ru["cagr"], "percent"),
            _numeric(ru["annualized_volatility"], "percent"),
            _numeric(ru["correlation_with_v5"], "number"),
        ])
    second = render(
        ["Foreign asset", "CAGR (%)", "Vol. (%)", "Corr. V5", "CAGR (%)", "Vol. (%)", "Corr. V5"],
        f_rows,
        groups=[("", 1), ("CNY terms (observed FX)", 3), ("USD local terms", 3)],
        spec="Xrrrrrr",
        size=r"\footnotesize",
        tabcolsep="3.5pt",
    )
    return _panel("Panel A. Annual A-share formation universes (2012--2026)", first) + _panel(
        "Panel B. Foreign satellite assets (March 2013--September 2026)", second
    )


def _stock_table(settings):
    stock = _read(settings, "01_stock", "funded_summary").set_index(["universe", "arm"], verify_integrity=True)
    forecast = _read(settings, "01_stock", "forecast_summary").set_index(["universe", "arm"], verify_integrity=True)
    arms = list(STOCK_LABELS)
    stock_columns = [
        Column("net_cagr", "Net CAGR (%)", "percent"),
        Column("volatility", "Vol. (%)", "percent"),
        Column("excess_sharpe", "Excess SR"),
        Column("max_drawdown", "Max DD (%)", "percent"),
        Column("turnover", "Turnover (%)", "percent", optional=True),
    ]
    forecasts = [
        Column("mean_rank_ic", "Rank IC"),
        Column("rank_ic_hac_t", "HAC t", "test"),
        Column("mean_top30_minus_rest", "Top-30% spread", "percent"),
    ]
    panels = []
    for title, universe in (
        ("Panel A. Broad eligible universe (ADV ≥ CNY 8.33m)", "BROAD"),
        ("Panel B. Liquid Half (top 50% of eligible names by formation ADV)", "LIQUID_HALF"),
    ):
        rows = []
        for arm in arms:
            row = [escape(STOCK_LABELS[arm])]
            if arm in {"CSI_ALL_SHARE", "STYLE_MATCHED"}:
                row.extend([NA] * len(forecasts))
            else:
                row.extend(_cell(forecast.loc[(universe, arm)], column) for column in forecasts)
            portfolio = stock.loc[(universe, arm)]
            row.extend(_cell(portfolio, column) for column in stock_columns)
            rows.append(row)
        headings = ["Model", *(c.title for c in forecasts), *(c.title for c in stock_columns)]
        body = render(headings, rows, spec="Xrrrrrrrr", size=r"\footnotesize", tabcolsep="2.5pt", breaks=(4, 8))
        panels.append(_panel(title, body))
    return "\n".join(panels) + (
        "\n" + r"\par\smallskip{\footnotesize Top-30\% spread is the equal-weight monthly return difference (pp) "
        r"between the highest-scoring 30\% of names and the remaining 70\%. Funded portfolios run from 1 March 2012 "
        r"through 17 September 2026 (3,537 sessions) under Option A (continuous refit, 3 bp commission, 10 bp slippage, "
        r"and dated 10/5 bp sell stamp duty). Excess SR uses daily returns over ChinaAMC 003003 MMF marks.}" + "\n"
    )


def _allocation_table(settings, sleeve="broad_screened"):
    frame = _canonical(_read(settings, "03_allocation", "summary_overall"), sleeve=sleeve)
    frame = _ordered(frame, "arm", CANONICAL_ALLOCATION_ORDER)
    frame["label"] = frame["arm"].map(ALLOCATION_LABELS)
    return _table(frame, [
        Column("label", "Portfolio", "text"),
        Column("cagr", "CAGR (%)", "percent"),
        Column("annualized_volatility", "Vol. (%)", "percent"),
        Column("sharpe_excess_mmf", "Excess-MMF SR"),
        Column("max_drawdown", "Max DD (%)", "percent"),
        Column("annualized_turnover", "Overlay TO (%)", "percent"),
    ], size=r"\footnotesize", tabcolsep="3.5pt", breaks=(5, 13, 18))


def _allocation_liquid(settings):
    return _allocation_table(settings, sleeve="liquid_half_screened")


def _optimization(settings):
    frame = _canonical(_read(settings, "03_allocation", "summary_overall"))
    indexed = frame.set_index("arm", verify_integrity=True)
    rows = []
    for cap in (18, 20):
        baseline = indexed.loc[f"M4_INV_VOL_VOL{cap}"]
        variants = []
        if cap == 18:
            variants.append(("TIMED_EW_TREND_VOL18", "Timed equal-weight satellites"))
        variants.extend([
            (f"M4_INV_VOL_VOL{cap}", "Inverse volatility"),
            (f"M5_SAT_MIN_VAR_VOL{cap}", "Satellite minimum variance"),
            (f"M5_HRP_VOL{cap}", "Hierarchical risk parity (HRP)"),
            (f"M5_CORE_MIN_VAR_VOL{cap}", "Core-aware minimum variance"),
        ])
        for arm_id, label in variants:
            arm = indexed.loc[arm_id]
            rows.append({
                **arm.to_dict(),
                "cap": cap,
                "label": label,
                "delta_cagr": arm["cagr"] - baseline["cagr"],
                "delta_sr": arm["sharpe_excess_mmf"] - baseline["sharpe_excess_mmf"],
                "delta_dd": arm["max_drawdown"] - baseline["max_drawdown"],
            })
    return _table(pd.DataFrame(rows), [
        Column("label", "Satellite sizing method", "text"),
        Column("cap", "Cap (%)", "count"),
        Column("cagr", "CAGR (%)", "percent"),
        Column("max_drawdown", "Max DD (%)", "percent"),
        Column("sharpe_excess_mmf", "Excess SR"),
        Column("delta_cagr", "Δ CAGR (pp)", "points"),
        Column("delta_sr", "Δ SR", "signed3"),
        Column("annualized_turnover", "TO (%)", "percent"),
    ], size=r"\footnotesize", tabcolsep="2.5pt", breaks=(5,))


def _timing(settings):
    frame = _canonical(_read(settings, "03_allocation", "exposure_matched_timing"))
    _require(frame, "comparison", ("timing_vs_exposure", "timing_with_same_cap",
                                    "timing_vs_exposure_oos", "timing_with_same_cap_oos"))
    frame["pair"] = _name_pairs(frame, ALLOCATION_LABELS)
    frame["window"] = frame["start_date"].astype(str).str[:4] + "–" + frame["end_date"].astype(str).str[:4]
    return _table(frame, [
        Column("pair", "Strategy vs. matched control", "text"),
        Column("window", "Sample", "text"),
        Column("pre_cap_equity_target", "Pre-cap eq. (%)", "percent"),
        Column("pre_cap_equity_target_comparator", "Control eq. (%)", "percent"),
        Column("delta_cagr", "Δ CAGR (pp)", "points"),
        Column("delta_sharpe_excess_mmf", "Δ Excess SR", "signed3"),
        Column("delta_max_drawdown", "Δ Max DD (pp)", "points"),
    ], spec="Xlrrrrr", size=r"\footnotesize", tabcolsep="2.2pt", breaks=(6,)) + (
        "\n" + r"\par\smallskip{\footnotesize Pre-cap eq.\ and Control eq.\ report mean monthly target A-share "
        r"weights prior to volatility-cap scaling. For the 2018--2026 out-of-sample rows, the fixed control uses the "
        r"strictly causal 2013--2017 development mean timed equity target (73.79\%) to avoid look-ahead bias; positive "
        r"\(\Delta\) Max DD denotes a shallower drawdown.}" + "\n"
    )


def _capacity(settings):
    frame = _read(settings, "05_robustness", "capacity_aum_scaling")
    frame["model"] = frame["arm"].map(STOCK_LABELS)
    frame["floor"] = frame["rule"].map({"fixed": "Fixed", "nav_scaled": "NAV-scaled"})
    for _, group in frame.groupby(["arm", "rule"]):
        _require(group, "initial_aum_cny", (10e6, 100e6, 500e6))
    _require(frame, "arm", ("EXPANDED_RF2", "EXPANDED_RF_RF"))
    _require(frame, "rule", ("fixed", "nav_scaled"))
    return _table(frame, [
        Column("model", "Model", "text"),
        Column("floor", "ADV rule", "text"),
        Column("initial_aum_cny", "AUM (m)", "millions"),
        Column("median_target_adv_cny", "Med. ADV", "millions", optional=True),
        Column("net_cagr", "CAGR (%)", "percent"),
        Column("excess_sharpe", "Excess SR", optional=True),
        Column("mean_cash_weight", "Cash (%)", "percent1"),
        Column("mean_holdings", "Names", "one_dec"),
        Column("partially_filled_buys", "Partial buys", "comma"),
        Column("unfilled_buys", "Zero-fill buys", "comma"),
    ], spec="Xlrrrrrrrr", size=r"\scriptsize", tabcolsep="2.2pt", breaks=(3, 6, 9)) + (
        "\n" + r"\par\smallskip{\footnotesize Med.\ ADV is the median 20-session ADV (CNY millions) of selected "
        r"target names. Every daily order is capped at 1\% of trailing ADV. Under the Fixed rule, partial fills rise "
        r"monotonically with AUM while zero-fill buys fall because small-AUM residual cash falls below a 100-share "
        r"board lot more frequently.}" + "\n"
    )


def _costs(settings):
    frame = _read(settings, "05_robustness", "cost_sweep_and_breakeven")
    _require(frame, "analysis", ("stock_sweep", "overlay_fee_grid", "break_even"))
    stock = frame.loc[frame["analysis"].eq("stock_sweep")].copy()
    sc_order = ("0x", "0.5x", "1x no tax", "1x Option A", "1.5x", "2x", "3x", "4x")
    sc_labels = {
        "0x": "0× friction (no stamp duty)",
        "0.5x": "0.5× comm./slippage + statutory duty",
        "1x no tax": "1× comm./slippage (no stamp duty)",
        "1x Option A": "1× Option A (baseline + statutory duty)",
        "1.5x": "1.5× comm./slippage + statutory duty",
        "2x": "2× comm./slippage + statutory duty",
        "3x": "3× comm./slippage + statutory duty",
        "4x": "4× comm./slippage + statutory duty",
    }
    s_scr = stock.loc[stock["arm"].eq("EXPANDED_RF_RF")].set_index("scenario", verify_integrity=True)
    s_sng = stock.loc[stock["arm"].eq("EXPANDED_RF2")].set_index("scenario", verify_integrity=True)
    sweep_rows = []
    for sc in sc_order:
        r1, r2 = s_scr.loc[sc], s_sng.loc[sc]
        sweep_rows.append([
            escape(sc_labels[sc]),
            _numeric(r1["net_cagr"], "percent"),
            _numeric(r1["excess_sharpe"], "number"),
            _numeric(r2["net_cagr"], "percent"),
            _numeric(r2["excess_sharpe"], "number"),
        ])
    stock_table = render(
        ["Cost scenario", "CAGR (%)", "Excess SR", "CAGR (%)", "Excess SR"],
        sweep_rows,
        groups=[("", 1), ("Expanded Screened RF", 2), ("Expanded RF (single)", 2)],
        spec="Xrrrr",
        size=r"\footnotesize",
        tabcolsep="3.5pt",
    )
    crossings = frame.loc[frame["analysis"].eq("break_even")].copy()
    all_labels = {**STOCK_LABELS, **ALLOCATION_LABELS}
    crossings["portfolio"] = crossings["arm"].map(all_labels).fillna(crossings["arm"])
    crossings["bench"] = crossings["benchmark"].map(all_labels).fillna(crossings["benchmark"])
    crossings["metric_label"] = crossings["metric"].map(METRIC_LABELS).fillna(crossings["metric"])
    crossing_table = _table(crossings, [
        Column("portfolio", "Portfolio", "text"),
        Column("bench", "Benchmark", "text"),
        Column("metric_label", "Criterion", "text"),
        Column("break_even_bps_per_side", "Break-even (bp/side)", "one_dec", optional=True),
        Column("cost_multiplier", "Baseline mult.", "one_dec", optional=True),
    ], spec="XXlrr", size=r"\footnotesize", tabcolsep="3pt", breaks=(6,))
    return _panel("Panel A. Funded stock ledger execution-cost sweep (Broad universe)", stock_table) + _panel(
        "Panel B. Replayed break-even single-side transaction costs (above statutory stamp duty)", crossing_table
    )


def _ablation(settings):
    frame = _read(settings, "05_robustness", "ablation_ladder_and_loco")
    loao = _read(settings, "05_robustness", "loao_foreign_assets")
    _require(frame, "analysis", ("ladder", "loco"))
    base = [
        Column("label", "Strategy or ablation step", "text"),
        Column("cagr", "CAGR (%)", "percent"),
        Column("annualized_volatility", "Vol. (%)", "percent"),
        Column("excess_sharpe", "Excess SR"),
        Column("max_drawdown", "Max DD (%)", "percent"),
    ]
    ladder = _table(frame.loc[frame["analysis"].eq("ladder")].sort_values("stage_order"), base,
                    size=r"\footnotesize", tabcolsep="3pt", breaks=(4,))
    loco_df = frame.loc[frame["analysis"].eq("loco")].sort_values("stage_order").copy()
    loco = _table(loco_df, [
        *base,
        Column("delta_excess_sharpe", "Δ SR", "signed3"),
        Column("delta_max_drawdown", "Δ Max DD (pp)", "points"),
    ], size=r"\footnotesize", tabcolsep="2.5pt", breaks=(1,))
    loao_df = loao.copy()
    loao_df["label"] = loao_df["omitted_asset"].map(
        lambda a: "Full 5-asset foreign sleeve" if a == "None" else f"Omit {FOREIGN_ASSET_LABELS.get(a, a)}"
    )
    loao_tbl = _table(loao_df, [
        Column("label", "Foreign sleeve specification", "text"),
        Column("cagr", "CAGR (%)", "percent"),
        Column("excess_sharpe", "Excess SR"),
        Column("max_drawdown", "Max DD (%)", "percent"),
        Column("delta_cagr", "Δ CAGR (pp)", "points"),
        Column("delta_excess_sharpe", "Δ SR", "signed3"),
    ], size=r"\footnotesize", tabcolsep="2.5pt", breaks=(1,))
    return (_panel("Panel A. Progressive build-up ladder (passive market to full overlay)", ladder)
            + _panel("Panel B. Leave-one-component-out (LOCO) from Core min. variance, 18% cap", loco)
            + _panel("Panel C. Leave-one-foreign-asset-out (LOAO) from Core min. variance, 18% cap", loao_tbl))


def _allocation_reconciliation(settings):
    frame = _read(settings, "03_allocation", "reconciliation_option_a_vs_v53_archived")
    keep = ("cagr", "sharpe_zero", "max_drawdown")
    sub = frame.loc[frame["metric"].isin(keep)].copy()
    arms = list(dict.fromkeys(sub["arm"]))
    rows = []
    for arm in arms:
        g = sub.loc[sub["arm"].eq(arm)].set_index("metric", verify_integrity=True)
        max_err = frame.loc[frame["arm"].eq(arm), "archived_absolute_error"].max()
        rows.append([
            escape(ALLOCATION_LABELS.get(arm, arm)),
            _numeric(g.loc["cagr", "archived_reference"], "percent"),
            _numeric(g.loc["cagr", "option_a"], "percent"),
            _numeric(g.loc["sharpe_zero", "archived_reference"], "number"),
            _numeric(g.loc["sharpe_zero", "option_a"], "number"),
            _numeric(g.loc["max_drawdown", "archived_reference"], "percent"),
            _numeric(g.loc["max_drawdown", "option_a"], "percent"),
            f"{max_err:.1e}",
        ])
    return render(
        ["Portfolio", "Arch.", "Opt. A", "Arch.", "Opt. A", "Arch.", "Opt. A", "Max replay err."],
        rows,
        groups=[("", 1), ("CAGR (%)", 2), ("Zero-rate SR", 2), ("Max DD (%)", 2), ("", 1)],
        spec="Xrrrrrrr",
        size=r"\scriptsize",
        tabcolsep="2.2pt",
    ) + (
        "\n" + r"\par\smallskip{\footnotesize Max replay err.\ is the maximum absolute discrepancy across all "
        r"six tracked metrics between the archived v5.3 summary and the exact unadjusted replay prior to switching "
        r"to Option A (continuous refit, dated stamp duty, and ChinaAMC 003003 cash marks).}" + "\n"
    )


def _stock_pairs(settings):
    frame = _read(settings, "04_inference", "stock_paired_inference")
    _require(frame, "universe", ("BROAD", "LIQUID_HALF"))
    _require(frame, "metric", ("rank_ic", "d10_minus_d1", "top120_gross_excess", "funded_net_monthly_return"))
    titles = {
        "rank_ic": "Rank IC",
        "d10_minus_d1": "Top minus bottom decile (pp/mo)",
        "top120_gross_excess": "Top-120 gross excess return (pp/mo)",
        "funded_net_monthly_return": "Funded net return (pp/mo)",
    }
    columns = [
        Column("pair", "Model vs. control", "text"),
        Column("observations", "Mo.", "count"),
        Column("mean_difference", "Diff.", p_key="hac_pval"),
        Column("hac_tstat", "HAC t", "test"),
        Column("hac_pval", "p", "probability"),
        Column("holm_hac_pval", "Holm p", "probability"),
        Column("bh_fdr_qval", "BH q", "probability"),
        Column("boot_ci95_low", "CI low"),
        Column("boot_ci95_high", "CI high"),
    ]
    frame["pair"] = _name_pairs(frame.rename(columns={"strategy": "arm"}), STOCK_LABELS)
    panels = []
    for label, universe, u_title in [("A", "BROAD", "Broad"), ("B", "LIQUID_HALF", "Liquid Half")]:
        for idx, (metric, label_metric) in enumerate(titles.items(), 1):
            part = frame.loc[frame["universe"].eq(universe) & frame["metric"].eq(metric)].copy()
            if metric != "rank_ic":
                part = part.assign(**{name: 100 * part[name]
                                      for name in ("mean_difference", "boot_ci95_low", "boot_ci95_high")})
            panels.append(_panel(f"Panel {label}{idx}. {u_title} -- {label_metric}",
                                 _table(part, columns, size=r"\footnotesize", tabcolsep="2.2pt")))
    return "\n".join(panels) + _significance_note()


def _allocation_pairs(settings):
    sharpe = _read(settings, "04_inference", "allocation_sharpe_tests")
    monthly = _read(settings, "04_inference", "allocation_monthly_tests")
    panels = []
    for heading, source, gap, stat, style in [
        ("Panel A. Full-sample Ledoit--Wolf excess-MMF Sharpe ratio differences", sharpe, "delta_sharpe", "hac_zstat", "signed3"),
        ("Panel B. Full-sample paired monthly return gaps (pp/mo)", monthly, "mean_difference", "hac_tstat", "points"),
    ]:
        wanted = source["period"].eq("full")
        if "featured_comparison" in source:
            wanted &= source["featured_comparison"].eq(True)
        panel = source.loc[wanted].copy()
        panel["pair"] = _name_pairs(panel.rename(columns={"strategy": "arm"}), ALLOCATION_LABELS)
        panels.append(_panel(heading, _table(panel, [
            Column("pair", "Portfolio vs. control", "text"),
            Column(gap, "Diff.", style, p_key="hac_pval"),
            Column(stat, "HAC stat.", "test"),
            Column("hac_pval", "p", "probability"),
            Column("holm_hac_pval", "Holm p", "probability"),
            Column("bh_fdr_qval", "BH q", "probability"),
            Column("boot_ci95_low", "CI low", "number" if style == "signed3" else "percent"),
            Column("boot_ci95_high", "CI high", "number" if style == "signed3" else "percent"),
        ], size=r"\footnotesize", tabcolsep="2.2pt")))
    return "\n".join(panels) + _significance_note() + (
        r"\par\smallskip{\footnotesize Holm $p$-values and Benjamini--Hochberg $q$-values adjust across the full "
        r"187-pair benchmark comparison family saved in the Stage 04 inference outputs.}" + "\n"
    )


def _factor_summary(settings):
    """Compact main-text table: full CH-4 + REV + ILLIQ regressions for Broad & Liquid Half."""
    frame = _read(settings, "02_attribution", "ch4_factor_regressions")
    sub = frame.loc[frame["model"].eq("CH4_REV_ILLIQ")].copy()
    arm_order = ("EXPANDED_RF_RF", "EXPANDED_RF2", "EXPANDED_XGB", "EXPANDED_RIDGE_CV", "STYLE_MATCHED")
    sub["label"] = sub["arm"].map(STOCK_LABELS)
    cols = [
        Column("label", "Funded sleeve", "text"),
        Column("alpha_annualized", "Ann. α (%)", "percent", p_key="alpha_hac_p"),
        Column("alpha_hac_t", "HAC t", "test"),
        Column("adjusted_r2", "Adj. R²"),
        Column("beta_MKT", "MKT", "test"),
        Column("beta_SMB", "SMB", "test"),
        Column("beta_VMG", "VMG", "test"),
        Column("beta_PMO", "PMO", "test"),
        Column("beta_REV", "REV", "test"),
        Column("beta_ILLIQ", "ILLIQ", "test"),
    ]
    panels = []
    for title, universe in (
        ("Panel A. Broad eligible universe (CH-4 + REV + ILLIQ, 162 months)", "BROAD"),
        ("Panel B. Liquid Half universe (CH-4 + REV + ILLIQ, 162 months)", "LIQUID_HALF"),
    ):
        part = _ordered(sub.loc[sub["universe"].eq(universe)], "arm", arm_order)
        panels.append(_panel(title, _table(part, cols, spec="Xrrrrrrrrr", size=r"\footnotesize", tabcolsep="2.2pt")))
    return "\n".join(panels) + _significance_note(include_ci=False)


def _factor_regressions(settings):
    frame = _read(settings, "02_attribution", "ch4_factor_regressions")
    _require(frame, "universe", ("BROAD", "LIQUID_HALF"))
    _require(frame, "arm", ("EXPANDED_RF_RF", "EXPANDED_RF2", "EXPANDED_RIDGE_CV", "EXPANDED_XGB", "STYLE_MATCHED"))
    frame["label"] = frame["arm"].map(STOCK_LABELS)
    frame["model_label"] = frame["model"].map(CH4_MODEL_LABELS).fillna(frame["model"])
    frame["beta_SMB"] = frame["beta_SMB"].combine_first(frame["beta_SMB_CH3"])
    panels = []
    for title, universe in (("Panel A. Broad eligible", "BROAD"), ("Panel B. Liquid Half", "LIQUID_HALF")):
        part = frame.loc[frame["universe"].eq(universe)]
        spec = [
            Column("label", "Funded sleeve", "text"),
            Column("model_label", "Model", "text"),
            Column("alpha_annualized", "Ann. α (%)", "percent", p_key="alpha_hac_p"),
            Column("alpha_hac_t", "HAC t", "test"),
            Column("alpha_hac_p", "HAC p", "probability"),
            Column("adjusted_r2", "Adj. R²"),
            Column("beta_MKT", "MKT", "test", True),
            Column("beta_SMB", "SMB", "test", True),
            Column("beta_VMG", "VMG", "test", True),
            Column("beta_PMO", "PMO", "test", True),
            Column("beta_REV", "REV", "test", True),
            Column("beta_ILLIQ", "ILLIQ", "test", True),
        ]
        panels.append(_panel(title + " (162 monthly observations, 2013-03 to 2026-08)",
                             _table(part, spec, spec="Xlrrrrrrrrrr", size=r"\scriptsize", tabcolsep="1.8pt",
                                    breaks=(5, 10, 15, 20))))
    return "\n".join(panels) + _significance_note(include_ci=False)


def _brinson(settings):
    frame = _read(settings, "02_attribution", "brinson_stock_attribution")
    _require(frame, "universe", ("BROAD", "LIQUID_HALF"))
    metrics = ("gross_return", "benchmark_return", "gross_active_return",
               "industry_allocation", "selection", "interaction")
    if not frame["reconciliation_error"].abs().le(1e-10).all():
        raise ValueError("Brinson monthly attribution did not reconcile to gross active return")
    frame = frame.loc[frame["complete_month"]]
    summary = frame.groupby(["universe", "arm"], sort=True)[list(metrics)].mean().reset_index()
    summary["label"] = summary["arm"].map(STOCK_LABELS).fillna(summary["arm"])
    summary["ann_active"] = summary["gross_active_return"] * 12.0
    arm_order = ("EXPANDED_RF_RF", "EXPANDED_RF2", "EXPANDED_XGB", "EXPANDED_RIDGE_CV", "STYLE_MATCHED")
    panels = []
    for title, universe in (
        ("Panel A. Broad eligible universe", "BROAD"),
        ("Panel B. Liquid Half universe", "LIQUID_HALF"),
    ):
        part = _ordered(summary.loc[summary["universe"].eq(universe)], "arm", arm_order)
        panels.append(_panel(title, _table(part, [
            Column("label", "Funded sleeve", "text"),
            Column("industry_allocation", "Allocation (pp/mo)", "points"),
            Column("selection", "Selection (pp/mo)", "points"),
            Column("interaction", "Interaction (pp/mo)", "points"),
            Column("gross_active_return", "Gross active (pp/mo)", "points"),
            Column("ann_active", "Ann. active (%)", "points"),
        ], spec="Xrrrrr", size=r"\footnotesize", tabcolsep="3pt")))
    return "\n".join(panels) + (
        "\n" + r"\par\smallskip{\footnotesize Monthly mean linked overnight-plus-intraday Brinson--Fachler "
        r"contributions across complete months versus the cap-weighted eligible universe (maximum monthly "
        r"reconciliation error \(\leq 2.7\times 10^{-15}\)). Ann.\ active multiplies mean monthly gross active "
        r"return by 12.}" + "\n"
    )


def _factor_catalog(settings):
    frame = _read(settings, "02_attribution", "factor_catalog_53_complete").sort_values("feature_id").copy()
    expected = {f"F{index:02d}" for index in range(1, 55)} - {"F41"}
    if frame["feature_id"].duplicated().any() or set(frame["feature_id"]) != expected:
        raise ValueError("Factor catalog must contain the 53 active feature IDs exactly once")
    frame["clean_name"] = frame["name"].str.replace("_", " ")
    frame["clean_group"] = frame["group"].str.replace("_", " ")
    return _table(frame, [
        Column("feature_id", "ID", "text"),
        Column("clean_name", "Factor", "text"),
        Column("clean_group", "Group", "text"),
        Column("formula", "Formula", "text"),
        Column("coverage", "Cov. (%)", "percent1"),
        Column("mean_rank_ic", "Rank IC"),
        Column("annualized_icir", "ICIR", "test", True),
        Column("nw_tstat_ic", "HAC t", "test", True),
        Column("bh_fdr_qval_ic", "BH q", "probability", True),
        Column("selection_rate", "RF1 (%)", "percent1", True),
        Column("mean_oob_auc_drop", "OOB drop", "precise", True),
    ], spec=r"lp{.15\linewidth}p{.09\linewidth}p{.27\linewidth}rrrrrrr", multipage=True, size=r"\scriptsize", tabcolsep="1.8pt")


def _f52(settings):
    frame = _read(settings, "02_attribution", "f52_structural_break_audit").copy()
    _require(frame, "era", ("pre", "post"))
    frame["split_label"] = frame["era"].map({
        "pre": "Pre-Dec. 2020 (2012-02 to 2020-12)",
        "post": "Post-Dec. 2020 (2021-01 to 2026-08)",
    })
    return _table(frame, [
        Column("split_label", "Sample era", "text"),
        Column("coverage", "Coverage (%)", "percent"),
        Column("mean_rank_ic", "Rank IC", "precise", True),
        Column("nw_tstat_ic", "HAC t", "test", True),
        Column("admitted_refits", "Admitted", "count"),
        Column("selected_refits", "Selected", "count"),
        Column("selection_rate", "RF1 rate (%)", "percent", True),
        Column("mean_oob_auc_drop", "OOB drop", "precise", True),
    ], size=r"\footnotesize", tabcolsep="2.5pt")


def _multiple_testing(settings):
    ratios = _read(settings, "04_inference", "psr_dsr_fixed")
    rc_spa = _read(settings, "04_inference", "white_rc_hansen_spa_grid")
    oos = _read(settings, "04_inference", "oos_walkforward_and_cscv_pbo")
    _require(oos, "analysis", ("grid_generalization", "cscv_pbo"))

    display_arms = ("M5_CORE_MIN_VAR_VOL18", "TIMED_EW_TREND_VOL18")
    r_sub = ratios.loc[ratios["strategy"].isin(display_arms)].copy()
    _require(r_sub, "strategy", display_arms)
    psr_rows = []
    for period in ("full", "holdout"):
        for arm in display_arms:
            g = r_sub.loc[r_sub["strategy"].eq(arm) & r_sub["period"].eq(period)].set_index("benchmark", verify_integrity=True)
            row0 = g.loc["CSI_ALL_SHARE"]
            psr_rows.append([
                escape(ALLOCATION_LABELS[arm]),
                escape(SAMPLE_LABELS[period]),
                _numeric(row0["annualized_sharpe"], "number"),
                _numeric(g.loc["CSI_ALL_SHARE", "psr_vs_benchmark"], "probability"),
                _numeric(g.loc["V5", "psr_vs_benchmark"], "probability"),
                _numeric(g.loc["FIXED_BASKET", "psr_vs_benchmark"], "probability"),
                _numeric(row0["psr_vs_zero"], "probability"),
                _numeric(row0["dsr_conservative"], "probability"),
                _numeric(row0["n_eff"], "number"),
            ])
    psr = render(
        ["Portfolio", "Sample", "SR", "vs. CSI", "vs. V5", "vs. Fixed", "PSR > 0", "Null DSR", "Eff. trials"],
        psr_rows,
        groups=[("", 3), ("Benchmark PSR", 3), ("Zero-null DSR", 3)],
        spec="Xlrrrrrrr",
        size=r"\footnotesize",
        tabcolsep="2.4pt",
        breaks=(2,),
    )

    rc_rows = []
    bench_order = ("CSI_ALL_SHARE", "GLOBAL_80_20_INDEX", "V5", "FIXED_BASKET")
    for fam, fam_label in (("canonical", "Canonical (22)"), ("grid_192", "Overlay grid (192)")):
        for bench in bench_order:
            g = rc_spa.loc[rc_spa["family"].eq(fam) & rc_spa["benchmark"].eq(bench)]
            idx = g.set_index(["period", "loss"], verify_integrity=True)
            rc_rows.append([
                escape(ALLOCATION_LABELS[bench]),
                escape(fam_label),
                _numeric(idx.loc[("full", "mean_excess_return"), "white_rc_pvalue"], "probability"),
                _numeric(idx.loc[("full", "mean_excess_return"), "hansen_spa_pvalue"], "probability"),
                _numeric(idx.loc[("full", "sharpe_difference"), "white_rc_pvalue"], "probability"),
                _numeric(idx.loc[("full", "sharpe_difference"), "hansen_spa_pvalue"], "probability"),
                _numeric(idx.loc[("holdout", "sharpe_difference"), "white_rc_pvalue"], "probability"),
                _numeric(idx.loc[("holdout", "sharpe_difference"), "hansen_spa_pvalue"], "probability"),
            ])
    testing = render(
        ["Benchmark", "Candidate family", "RC p", "SPA p", "RC p", "SPA p", "RC p", "SPA p"],
        rc_rows,
        groups=[("", 2), ("Full: Mean ret.", 2), ("Full: Sharpe", 2), ("Holdout: Sharpe", 2)],
        spec="Xlrrrrrr",
        size=r"\footnotesize",
        tabcolsep="2.5pt",
        breaks=(4,),
    )

    gen = oos.loc[oos["analysis"].eq("grid_generalization")].iloc[0]
    pbo = oos.loc[oos["analysis"].eq("cscv_pbo")].iloc[0]
    diag_rows = [
        ["192-grid dev. (2013--2019) vs. holdout (2020--2026) Sharpe rank correlation",
         r"\(\rho = " + _numeric(gen["grid_rank_spearman"], "number") + r"\)",
         r"\(p = " + _numeric(gen["grid_rank_spearman_pvalue"], "probability") + r"\)"],
        ["CSCV probability of backtest overfitting (16 blocks, 205 sessions/block)",
         r"PBO = " + _numeric(pbo["cscv_pbo"], "percent") + r"\%",
         _numeric(pbo["cscv_splits"], "comma") + " balanced splits; mean OOS pct. " + _numeric(pbo["cscv_mean_oos_rank_percentile"], "percent1") + r"\%"],
    ]
    summary = render(["Overfitting diagnostic (192-configuration overlay grid)", "Estimate", "Inference / detail"],
                     diag_rows, spec="Xll", size=r"\footnotesize", tabcolsep="3pt")
    return (_panel("Panel A. Benchmark PSR and zero-null Deflated Sharpe Ratio (DSR)", psr)
            + _panel("Panel B. White's Reality Check (RC) and Hansen's Superior Predictive Ability (SPA)", testing)
            + _panel("Panel C. Out-of-sample rank persistence and Combinatorially Symmetric Cross-Validation (CSCV)", summary)
            + "\n" + r"\par\smallskip{\footnotesize In Panel A, \(N_{\text{eff}}\) is the eigenvalue participation "
            r"ratio across the 192-configuration overlay grid; because every grid portfolio shares the dominant V5 "
            r"A-share sleeve, \(N_{\text{eff}} \approx 1.05\) and zero-null DSR applies minimal deflation, making "
            r"Panel B (RC/SPA against V5 and Fixed satellites) and Panel C (CSCV PBO) the binding data-mining tests.}" + "\n")


def _decode_cfg(cid, row):
    cap = "uncapped" if pd.isna(row["volatility_cap"]) else f"{int(round(row['volatility_cap'] * 100))}% cap"
    sizing = SIZING_LABELS.get(row["sizing"], row["sizing"])
    return (f"{cid}: {sizing}, {cap}, "
            f"{int(row['ewma_com'])}d EWMA, {int(row['equity_short_months'])}/{int(row['equity_long_months'])}m eq., "
            f"{int(row['foreign_lookback_months'])}m for.")


def _oos(settings):
    source = _read(settings, "04_inference", "oos_walkforward_and_cscv_pbo")
    cfgs = _read(settings, "04_inference", "overlay_grid_configurations").set_index("config_id", verify_integrity=True)
    fixed = source.loc[source["analysis"].eq("fixed_split")].copy()
    wf = source.loc[source["analysis"].eq("walk_forward")].copy()

    order = (
        "CSI_ALL_SHARE", "CSI_300", "DOMESTIC_60_40", "GLOBAL_80_20_INDEX", "GLOBAL_EQUAL_6",
        "V5", "EQUITY_80_MMF", "FIXED_BASKET", "FIXED_MATCHED", "FIXED_MATCHED_VOL18",
        "TIMED_TREND", "M4_INV_VOL_VOL18", "TIMED_EW_TREND_VOL18",
        "M5_HRP_VOL18", "M5_SAT_MIN_VAR_VOL18", "M5_CORE_MIN_VAR_VOL18",
        "DEVELOPMENT_SELECTED", "ANNUAL_WALK_FORWARD",
    )
    dev_idx = fixed.loc[fixed["period"].eq("development")].set_index("arm", verify_integrity=True)
    hld_idx = fixed.loc[fixed["period"].eq("holdout")].set_index("arm", verify_integrity=True)
    wf_idx = wf.set_index("arm", verify_integrity=True)

    rows = []
    for arm in order:
        def fmt(tbl, col, style):
            if arm not in tbl.index or pd.isna(tbl.loc[arm, col]):
                return NA
            return _numeric(tbl.loc[arm, col], style)
        rows.append([
            escape(ALLOCATION_LABELS.get(arm, arm)),
            fmt(dev_idx, "sharpe_excess_mmf", "number"),
            fmt(dev_idx, "cagr", "percent"),
            fmt(dev_idx, "max_drawdown", "percent"),
            fmt(hld_idx, "sharpe_excess_mmf", "number"),
            fmt(hld_idx, "cagr", "percent"),
            fmt(hld_idx, "max_drawdown", "percent"),
            fmt(wf_idx, "sharpe_excess_mmf", "number"),
            fmt(wf_idx, "cagr", "percent"),
            fmt(wf_idx, "max_drawdown", "percent"),
        ])
    first = render(
        ["Portfolio", "SR", "CAGR", "DD", "SR", "CAGR", "DD", "SR", "CAGR", "DD"],
        rows,
        groups=[("", 1), ("Dev. (2013--2019)", 3), ("Holdout (2020--2026)", 3), ("Walk-forward (2017--2026)", 3)],
        spec="Xrrrrrrrrr",
        size=r"\scriptsize",
        tabcolsep="2pt",
        breaks=(5, 10, 16),
    )

    walk = source.loc[source["analysis"].eq("annual_selection")].copy()
    walk["decoded"] = walk["config_id"].map(lambda cid: _decode_cfg(cid, cfgs.loc[cid]))
    second = _table(walk, [
        Column("period", "Test year", "text"),
        Column("decoded", "Selected configuration (from 192-grid)", "text"),
        Column("selection_exclusive_cutoff", "Data cutoff", "text"),
        Column("selected_development_sharpe", "IS Sharpe"),
    ], spec="lXlr", size=r"\footnotesize", tabcolsep="2.8pt")

    return (_panel("Panel A. Development, holdout, and walk-forward portfolio performance (CAGR and Max DD in %)", first)
            + _panel("Panel B. Annual expanding-window configuration selections", second))


def _sensitivity(settings):
    allocation = _read(settings, "03_allocation", "summary_overall")
    allocation = allocation.loc[allocation["sleeve"].eq("broad_screened") &
                                allocation["fx_mode"].eq("observed")].copy()
    sensitivity_arms = ("FIXED_BASKET", "TREND_EQUAL", "TREND_INV_VOL", "TIMED_TREND", "M4_INV_VOL_VOL18")
    allocation = allocation.loc[allocation["arm"].isin(sensitivity_arms)].copy()
    _require(allocation, "arm", sensitivity_arms)
    allocation["label"] = allocation["arm"].map(ALLOCATION_LABELS)
    allocation["hurdle_label"] = allocation["signal_variant"].map(SIGNAL_LABELS).fillna(allocation["signal_variant"])
    signal_table = _table(allocation.sort_values(["signal_variant", "arm"]), [
        Column("label", "Portfolio", "text"),
        Column("hurdle_label", "Trend hurdle & window", "text"),
        Column("cagr", "CAGR (%)", "percent"),
        Column("sharpe_excess_mmf", "Excess SR"),
        Column("max_drawdown", "Max DD (%)", "percent"),
    ], spec="XXrrr", size=r"\footnotesize", tabcolsep="2.8pt", breaks=(5, 10))

    costs = _read(settings, "05_robustness", "cost_sweep_and_breakeven")
    fees = costs.loc[costs["analysis"].eq("overlay_fee_grid")].copy()
    grid_vals = sorted(fees["foreign_overlay_bps_per_side"].unique())
    idx = fees.set_index(["foreign_overlay_bps_per_side", "v5_resize_bps_per_side"], verify_integrity=True)
    fee_rows = []
    for ov in grid_vals:
        row = [f"{int(ov)} bp"]
        for rz in grid_vals:
            r = idx.loc[(ov, rz)]
            row.append(f"{_numeric(r['net_cagr'], 'percent')} / {_numeric(r['excess_sharpe'], 'number')}")
        fee_rows.append(row)
    fee_table = render(
        ["Overlay \\ Resize", *(f"{int(rz)} bp" for rz in grid_vals)],
        fee_rows,
        spec="l" + "r" * len(grid_vals),
        size=r"\scriptsize",
        tabcolsep="3pt",
    )
    return (_panel("Panel A. Foreign trend-hurdle sensitivity", signal_table)
            + _panel("Panel B. Core min. variance (18% cap) sensitivity to overlay and A-share resize fees: Net CAGR (%) / Excess SR", fee_table))


def _parameter_sensitivity(settings):
    frame = _read(settings, "05_robustness", "parameter_sensitivity_surfaces")
    rows = []
    breaks = []

    def add_family(family, label_fn, *, stock_cols=False):
        part = frame.loc[frame["parameter_family"].eq(family)]
        if rows:
            breaks.append(len(rows))
        for r in part.to_dict("records"):
            mark = " (base)" if r.get("is_baseline") else ""
            rows.append([
                escape(family),
                escape(label_fn(r) + mark),
                _numeric(r["stock_net_cagr"], "percent") if stock_cols else NA,
                _numeric(r["stock_excess_sharpe"], "number") if stock_cols else NA,
                _numeric(r["allocation_cagr"], "percent"),
                _numeric(r["allocation_excess_sharpe"], "number"),
                _numeric(r["allocation_max_drawdown"], "percent"),
            ])

    add_family("Top-N", lambda r: f"N = {int(r['target_holdings'])}", stock_cols=True)
    add_family("Industry cap", lambda r: "Uncapped" if float(r["industry_weight_cap"]) >= 0.99 else f"{int(round(float(r['industry_weight_cap']) * 100))}%", stock_cols=True)
    add_family("Volatility cap", lambda r: "Uncapped" if str(r["volatility_cap"]) == "uncapped" else f"{int(round(float(r['volatility_cap']) * 100))}%")
    add_family("EWMA center of mass", lambda r: f"{int(float(r['ewma_com']))} sessions")
    add_family("Foreign trend lookback", lambda r: f"{int(float(r['satellite_lookback_months']))} months")
    add_family("V5 timing lookbacks", lambda r: f"{int(float(r['v5_short_lookback']))}m / {int(float(r['v5_long_lookback']))}m")

    return render(
        ["Parameter family", "Value", "Stock CAGR", "Stock SR", "Alloc. CAGR", "Alloc. SR", "Alloc. DD"],
        rows,
        spec="Xlrrrrr",
        size=r"\scriptsize",
        tabcolsep="2.5pt",
        breaks=breaks,
    ) + (
        "\n" + r"\par\smallskip{\footnotesize Stock parameters vary holdings count and industry cap on the Broad "
        r"Expanded Screened RF ledger and feed the resulting sleeve into Core min.\ variance (18\% cap). Overlay "
        r"lookback sweeps align to a common 18-month warmup start date.}" + "\n"
    )


def _stock_reconciliation(settings):
    frame = _read(settings, "01_stock", "option_a_vs_archived_reconciliation").copy()
    _require(frame, "policy", ("archived_no_tax", "continuous_no_tax", "option_a"))
    frame["model"] = frame["arm"].map(STOCK_LABELS)
    frame["policy_label"] = frame["policy"].map(POLICY_LABELS)
    return _table(frame, [
        Column("model", "Stock model", "text"),
        Column("policy_label", "Replay policy", "text"),
        Column("net_cagr", "Net CAGR (%)", "percent"),
        Column("excess_sharpe", "Excess SR"),
        Column("max_drawdown", "Max DD (%)", "percent"),
        Column("delta_net_cagr", "Δ CAGR (pp)", "points"),
    ], spec="Xlrrrr", size=r"\footnotesize", tabcolsep="2.8pt", breaks=(3, 6, 9))


def _crises(settings):
    """Compact main-text crisis matrix (8 historical episodes × 6 key portfolios)."""
    frame = _read(settings, "05_robustness", "crises_and_regimes")
    windows = frame.loc[frame["analysis"].eq("crisis")].copy()
    if windows["period"].nunique() != 8:
        raise ValueError("Expected eight historical crisis windows")
    episodes = list(dict.fromkeys(windows["period"]))
    arms = ("CSI_ALL_SHARE", "CSI_300", "V5", "FIXED_BASKET", "M4_INV_VOL_VOL18", "M5_CORE_MIN_VAR_VOL18")
    short_heads = ["CSI All", "CSI 300", "V5 sleeve", "Fixed sat.", "Inv. vol. 18%", "Core MV 18%"]
    idx = windows.set_index(["period", "arm"], verify_integrity=True)

    panels = []
    for title, col in (
        ("Panel A. Cumulative marked return (%) across historical stress episodes", "total_return"),
        ("Panel B. Maximum drawdown (%) within each stress episode", "max_drawdown"),
    ):
        rows = []
        for ep in episodes:
            sess = int(idx.loc[(ep, "V5"), "sessions"])
            rows.append([escape(ep), _numeric(sess, "count"),
                         *(_numeric(idx.loc[(ep, a), col], "percent") for a in arms)])
        panels.append(_panel(title, render(["Historical stress episode", "Sess.", *short_heads],
                                           rows, spec="Xrrrrrrr", size=r"\scriptsize", tabcolsep="2.2pt")))
    return "\n".join(panels)


def _crises_full(settings):
    """Appendix table: all 9 portfolios across crises + lagged-regime diagnostics."""
    frame = _read(settings, "05_robustness", "crises_and_regimes")
    windows = frame.loc[frame["analysis"].eq("crisis")].copy()
    episodes = list(dict.fromkeys(windows["period"]))
    arms = ("CSI_ALL_SHARE", "CSI_300", "DOMESTIC_60_40", "GLOBAL_80_20_INDEX",
            "V5", "FIXED_BASKET", "M4_INV_VOL_VOL18", "M5_HRP_VOL18", "M5_CORE_MIN_VAR_VOL18")
    heads = ["CSI All", "CSI 300", "Dom 60/40", "Glob 80/20", "V5", "Fixed", "IV 18%", "HRP 18%", "Core MV"]
    idx = windows.set_index(["period", "arm"], verify_integrity=True)
    c_rows = []
    for ep in episodes:
        c_rows.append([escape(ep), *(_numeric(idx.loc[(ep, a), "total_return"], "percent") for a in arms)])
    panel_a = _panel("Panel A. Cumulative return (%) across all nine portfolios",
                     render(["Crisis episode", *heads], c_rows, spec="Xrrrrrrrrr", size=r"\scriptsize", tabcolsep="1.8pt"))

    reg = frame.loc[frame["analysis"].eq("regime")].copy()
    r_idx = reg.set_index(["period", "arm"], verify_integrity=True)
    reg_order = ("Bull × Low Vol", "Bull × High Vol", "Bear × Low Vol", "Bear × High Vol")
    key_arms = ("CSI_ALL_SHARE", "V5", "FIXED_BASKET", "M4_INV_VOL_VOL18", "M5_CORE_MIN_VAR_VOL18")
    r_heads = ["CSI All", "V5 sleeve", "Fixed sat.", "Inv. vol. 18%", "Core MV 18%"]
    r_rows = []
    for rp in reg_order:
        sess = int(r_idx.loc[(rp, "V5"), "sessions"])
        r_rows.append([escape(REGIME_LABELS[rp]), _numeric(sess, "count"),
                       *(_numeric(r_idx.loc[(rp, a), "cagr"], "percent") for a in key_arms)])
    panel_b = _panel("Panel B. Conditional annualized return (%) by strictly lagged market state",
                     render(["Lagged market regime (t − 1)", "Sess.", *r_heads],
                            r_rows, spec="Xrrrrrr", size=r"\scriptsize", tabcolsep="2.4pt"))
    return panel_a + panel_b + (
        "\n" + r"\par\smallskip{\footnotesize Panel B defines market states strictly from lagged (\(t-1\)) "
        r"CSI All Share 126-session return (\(\pm 8\%\)), 200-session moving average, and 60-session volatility "
        r"terciles. Because states are lagged, ``Post-selloff (lagged bear) \(\times\) High vol.'' captures "
        r"post-crash rebound sessions following severe drawdowns (e.g., late 2015, Feb.\ 2024, and Sep.\ 2024).}" + "\n"
    )


def _accounting_vintage(settings):
    frame = _read(settings, "05_robustness", "accounting_vintage_rf_and_ridge").copy()
    _require(frame, "vintage_variant", ("as_used", "statutory_lag", "delay_1", "delay_3", "update_flag_0", "baseline_40"))
    frame["model"] = frame["arm"].map(STOCK_LABELS).fillna(frame["arm"])
    frame["v_label"] = frame["vintage_variant"].map(VINTAGE_LABELS)
    panel_a = _panel(
        "Panel A. Cross-sectional Rank IC under filing-lag and vendor-flag stress tests",
        _table(frame, [
            Column("model", "Stock model", "text"),
            Column("v_label", "Accounting vintage rule", "text"),
            Column("formations", "Form.", "count"),
            Column("mean_rank_ic", "Rank IC", "precise"),
            Column("mean_rank_ic_vs_baseline_40", "Δ vs. base 40", "delta4", optional=True),
            Column("mean_rank_ic_vs_as_used", "Δ vs. as used", "delta4", optional=True),
        ], spec="Xlrrrr", size=r"\footnotesize", tabcolsep="2.8pt", breaks=(6,)),
    )

    inv = _read(settings, "05_robustness", "accounting_vintage_inventory").copy()
    inv["src"] = inv["source"].map({"income": "Income statement", "balancesheet": "Balance sheet", "cashflow": "Cash-flow statement"})
    panel_b = _panel(
        "Panel B. Archived Tushare consolidated-statement overwrite inventory (study period)",
        _table(inv, [
            Column("src", "Statement table", "text"),
            Column("study_period_rows", "Study rows", "comma"),
            Column("study_period_update_flag_0", "Flag = 0", "comma"),
            Column("study_period_update_flag_1", "Flag = 1 (revised)", "comma"),
            Column("update_flag_1_rate", "Revised share (%)", "percent"),
            Column("study_period_repeated_company_periods", "Repeated vintages", "count"),
        ], spec="Xrrrrr", size=r"\footnotesize", tabcolsep="2.8pt"),
    )

    orig = _read(settings, "05_robustness", "original_release_summary").copy()
    panel_c = _panel(
        "Panel C. Manual original-release audit across eight exchange filing episodes (27 fields)",
        _table(orig, [
            Column("case", "Company & fiscal period", "text"),
            Column("fields_compared", "Fields", "count"),
            Column("first_release_match", "Matched 1st rel.", "count"),
            Column("first_release_retained", "Retained 1st rel.", "count"),
            Column("corrected_value_gated", "Corrected (gated)", "count"),
            Column("first_value_delayed", "1st value delayed", "count"),
        ], spec="Xrrrrr", size=r"\footnotesize", tabcolsep="2.8pt"),
    )
    return panel_a + panel_b + panel_c


def _foreign_attribution(settings):
    fx = _read(settings, "03_allocation", "foreign_fx_subperiods")
    euler = _read(settings, "03_allocation", "sleeve_fx_euler_attribution")

    port = fx.loc[
        fx["sleeve"].eq("broad_screened") & fx["signal_variant"].eq("positive")
        & fx["arm"].eq("FIXED_BASKET") & fx["comparator"].eq("EQUITY_80_MMF")
    ].copy()
    e_fb = euler.loc[
        euler["sleeve"].eq("broad_screened") & euler["signal_variant"].eq("positive")
        & euler["fx_mode"].eq("observed") & euler["arm"].eq("FIXED_BASKET")
    ]
    v5_risk = {p: float(e_fb.loc[e_fb["period"].eq(p) & e_fb["component"].eq("V5"), "pct_risk_contribution"].iloc[0])
               for p in ("full", "2013–2017", "2018–2021", "2022–2026")}
    p_rows = []
    for p, p_lbl in (("full", "Full (2013--2026)"), ("2013–2017", "2013--2017"),
                     ("2018–2021", "2018--2021"), ("2022–2026", "2022--2026")):
        for mode, m_lbl in (("observed", "Observed FX"), ("constant", "Constant FX")):
            r = port.loc[port["period"].eq(p) & port["fx_mode"].eq(mode)].iloc[0]
            risk_txt = _numeric(v5_risk[p], "percent") if mode == "observed" else NA
            p_rows.append([
                escape(p_lbl),
                escape(m_lbl),
                _numeric(r["months"], "count"),
                _numeric(r["mean_monthly_gap"], "points"),
                f"[{_numeric(r['interval_low'], 'percent')}, {_numeric(r['interval_high'], 'percent')}]",
                _numeric(r["cagr_gap"], "points"),
                risk_txt,
            ])
    panel_a = _panel(
        "Panel A. Fixed satellites minus 80/20 MMF control and Euler risk share of V5 sleeve",
        render(
            ["Subperiod", "FX mode", "Mo.", "Mean gap (pp/mo)", "95% CI (pp/mo)", "CAGR gap (pp)", "V5 risk share (%)"],
            p_rows,
            spec="Xlrrlrr",
            size=r"\footnotesize",
            tabcolsep="2.4pt",
            breaks=(2, 4, 6),
        ),
    )

    sub = fx.loc[
        fx["sleeve"].eq("broad_screened") & fx["signal_variant"].eq("positive")
        & fx["period"].ne("full") & fx["comparator"].eq("CNY_MMF_003003")
        & fx["asset"].isin(("IVV", "BIL", "IEF", "GLD", "AQMIX"))
    ].copy()
    idx = sub.set_index(["asset", "fx_mode", "period"], verify_integrity=True)
    a_rows = []
    for asset in ("IVV", "BIL", "IEF", "GLD", "AQMIX"):
        for mode, m_lbl in (("observed", "Observed"), ("constant", "Constant")):
            row = [escape(asset), escape(m_lbl)]
            for per in ("2013–2017", "2018–2021", "2022–2026"):
                r = idx.loc[(asset, mode, per)]
                row.append(f"{_numeric(r['mean_monthly_gap'], 'points')} [{_numeric(r['interval_low'], 'percent')}, {_numeric(r['interval_high'], 'percent')}]")
            a_rows.append(row)
    panel_b = _panel(
        "Panel B. Individual foreign assets minus ChinaAMC 003003 MMF: monthly gap and 95% bootstrap CI (pp/mo)",
        render(
            ["Asset", "FX", "2013--2017 (58 mo.)", "2018--2021 (48 mo.)", "2022--2026 (56 mo.)"],
            a_rows,
            spec="Xlrrr",
            size=r"\scriptsize",
            tabcolsep="2.8pt",
            breaks=(2, 4, 6, 8),
        ),
    )
    return panel_a + panel_b


def _multiasset_regressions(settings):
    frame = _read(settings, "03_allocation", "multiasset_factor_regressions")
    sub = frame.loc[
        frame["sleeve"].eq("broad_screened") & frame["signal_variant"].eq("positive")
        & frame["fx_mode"].eq("observed") & frame["period"].eq("full")
    ].copy()
    arm_order = ("V5", "FIXED_BASKET", "M4_INV_VOL_VOL18", "TIMED_EW_TREND_VOL18", "M5_HRP_VOL18", "M5_CORE_MIN_VAR_VOL18")
    model_order = ("domestic_capm", "multiasset_5_factor", "henriksson_merton")
    model_labels = {
        "domestic_capm": "Domestic CAPM",
        "multiasset_5_factor": "5-factor (CN + global)",
        "henriksson_merton": "Henriksson--Merton",
    }
    rows = []
    breaks = []
    for i, arm in enumerate(arm_order):
        if i > 0:
            breaks.append(len(rows))
        for m in model_order:
            r = sub.loc[sub["arm"].eq(arm) & sub["model"].eq(m)].iloc[0]
            rows.append([
                escape(ALLOCATION_LABELS[arm]),
                escape(model_labels[m]),
                _numeric(r["alpha_annualized"], "percent") + _stars(r["alpha_hac_pval"]),
                _numeric(r["alpha_hac_tstat"], "test"),
                _numeric(r["adjusted_r_squared"], "number"),
                _numeric(r["beta_market"], "test"),
                NA if pd.isna(r["beta_IVV"]) else _numeric(r["beta_IVV"], "test"),
                NA if pd.isna(r["beta_GLD"]) else _numeric(r["beta_GLD"], "test"),
                NA if pd.isna(r["beta_downside_put"]) else f"{_numeric(r['beta_downside_put'], 'test')} ({_numeric(r['t_downside_put'], 'test')})",
            ])
    return render(
        ["Portfolio", "Model", "Ann. α (%)", "HAC t", "Adj. R²", "MKT β", "IVV β", "GLD β", "HM γ (t)"],
        rows,
        spec="Xlrrrrrrr",
        size=r"\scriptsize",
        tabcolsep="2pt",
        breaks=breaks,
    ) + _significance_note(include_ci=False) + (
        r"\par\smallskip{\footnotesize Domestic CAPM and Henriksson--Merton use 162 complete months (2013-03 to "
        r"2026-08); the 5-factor model uses 161 jointly complete foreign-asset months and also includes IEF and AQMIX "
        r"(loadings statistically insignificant across all portfolios). HM \(\gamma\) is the downside-put timing slope "
        r"with its Newey--West \(t\)-statistic in parentheses.}" + "\n"
    )


TABLES = {
    "data_summary.tex": _data_summary,
    "stock.tex": _stock_table,
    "stock_pairs.tex": _stock_pairs,
    "allocation.tex": _allocation_table,
    "allocation_liquid.tex": _allocation_liquid,
    "allocation_pairs.tex": _allocation_pairs,
    "matched_equity_timing.tex": _timing,
    "optimization.tex": _optimization,
    "ch4_factor_summary.tex": _factor_summary,
    "ch4_factor_regressions.tex": _factor_regressions,
    "brinson.tex": _brinson,
    "multiasset_regressions.tex": _multiasset_regressions,
    "multiple_testing.tex": _multiple_testing,
    "oos_generalization.tex": _oos,
    "ablation.tex": _ablation,
    "capacity.tex": _capacity,
    "cost_breakeven.tex": _costs,
    "sensitivity.tex": _sensitivity,
    "parameter_sensitivity.tex": _parameter_sensitivity,
    "stress.tex": _crises,
    "stress_full.tex": _crises_full,
    "accounting_vintage.tex": _accounting_vintage,
    "foreign_fx_attribution.tex": _foreign_attribution,
    "option_a_vs_archived_stock.tex": _stock_reconciliation,
    "option_a_vs_archived_allocation.tex": _allocation_reconciliation,
    "factor_catalog.tex": _factor_catalog,
    "f52_audit.tex": _f52,
}


def build_tables(settings, names=None, output_dir: Path | None = None) -> list[Path]:
    output = Path(output_dir) if output_dir is not None else settings.tables_output
    rendered = {name: TABLES[name](settings) for name in names or TABLES}
    paths = []
    for name, content in rendered.items():
        path = output / name
        atomic_text(path, content)
        paths.append(path)
    return paths
