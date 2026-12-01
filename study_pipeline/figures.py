"""Deterministic JFE-grade manuscript figures backed by Option A stage exports."""

from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")

from matplotlib import dates as mdates, gridspec, pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator, MultipleLocator, NullLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy import stats

from .common import require_files


INK = "#272b30"
BLUE = "#0072b2"
ORANGE = "#d55e00"
GREEN = "#00856a"
PURPLE = "#7a4a93"
GRAY = "#7d8892"
GRID = "#dce2e7"
SHADE = "#e9edf1"

STYLE = {
    "font.family": "DejaVu Serif",
    "font.size": 8.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRAY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.constrained_layout.use": True,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "pdf.compression": 9,
}

CRISES = (
    ("2015-06-12", "2015-09-15", "2015"),
    ("2018-01-24", "2018-12-28", "2018"),
    ("2020-02-19", "2020-03-23", "2020"),
    ("2024-01-02", "2024-02-07", "2024"),
)
STOCK_ARMS = {
    "EXPANDED_RF_RF": ("Expanded Screened RF", INK, "o", "-"),
    "EXPANDED_RIDGE_CV": ("Expanded Ridge (CV)", BLUE, "s", "--"),
    "EXPANDED_XGB": ("Expanded XGB", ORANGE, "^", ":"),
}
LOCO_CLEAN_LABELS = {
    "LOCO_EQUAL_SATELLITES": "Equal satellite weights",
    "LOCO_NO_TREND_FILTER": "Remove trend filter",
    "LOCO_NO_GLOBAL_SATELLITES": "Remove foreign assets",
    "LOCO_NO_V5_TIMING_80": "Fix V5 target at 80%",
    "LOCO_NO_V5_TIMING_MATCHED": "Fix V5 at timed mean",
    "LOCO_NO_VOL_TARGET": "Remove 18% vol. cap",
    "LOCO_NO_RF1_SCREENING": "Remove RF1 screening",
    "LOCO_NO_EXPANDED_FACTORS": "Remove expanded factors",
}


def _read(settings, stage, filename):
    fallback = "portfolio_daily_canonical.parquet" if filename == "portfolio_daily_all.parquet" else None
    path = settings.resolve_stage_file(stage, filename, fallback_filename=fallback)
    require_files(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _nonempty(frame, label):
    if frame.empty:
        raise ValueError(f"No observations for {label}")
    return frame


def _check(frame, columns, label):
    if not np.isfinite(frame.loc[:, columns].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite figure inputs for {label}: {columns}")


def _canonical(data):
    return data.loc[
        data["sleeve"].eq("broad_screened")
        & data["fx_mode"].eq("observed")
        & data["signal_variant"].eq("positive")
    ].copy()


def _decorate(axis, grid="y"):
    axis.grid(axis=grid, linewidth=0.55, color=GRID)
    axis.tick_params(direction="out", width=0.7, length=3)


def _calendar(axis, dates):
    axis.set_xlim(pd.Timestamp(min(dates)), pd.Timestamp(max(dates)))
    axis.xaxis.set_major_locator(mdates.YearLocator(2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _shade(axis, episodes, *, label_top=False):
    for first, last, tag in episodes:
        t0, t1 = pd.Timestamp(first), pd.Timestamp(last)
        axis.axvspan(t0, t1, color=SHADE, lw=0, zorder=0)
        if label_top and tag:
            mid = t0 + (t1 - t0) / 2
            axis.text(mid, 0.975, tag, transform=axis.get_xaxis_transform(),
                      ha="center", va="top", fontsize=6.8, color="#55606b")


def _axis_pct(axis, which="y", decimals=0):
    getattr(axis, f"{which}axis").set_major_formatter(PercentFormatter(xmax=1, decimals=decimals))


def _timeline(axis, milestones, details, heading):
    axis.set_axis_off()
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(heading, loc="left", fontsize=10.0, fontweight="bold", pad=4)
    x = np.linspace(0.115, 0.885, len(milestones))
    for left, right in zip(x[:-1], x[1:]):
        axis.annotate("", xy=(right - 0.018, 0.57), xytext=(left + 0.018, 0.57),
                      arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.1})
    for position, (label, subtitle) in zip(x, milestones):
        axis.scatter(position, 0.57, s=24, color=BLUE, zorder=3)
        axis.text(position, 0.69, label, ha="center", va="bottom", fontweight="bold", fontsize=8.4)
        axis.text(position, 0.45, subtitle, ha="center", va="top", fontsize=7.8)
    axis.text(0.0, 0.07, details, fontsize=7.8, va="bottom", color="#444c54")


def architecture(_settings):
    fig, axes = plt.subplots(2, 1, figsize=(7.15, 3.85))
    _timeline(
        axes[0],
        [("Months $m-25 \\ldots m-2$", "24 mature\ntraining cohorts"),
         ("Formation close $d_m$", "Admit features, refit,\nand score at close"),
         ("Entry open $d_m + 1$", "Execute funded\ntarget book"),
         ("Exit open $d_{m+1} + 1$", "Measure 1-month\nforward outcome")],
        "Consolidated accounting filings enter on the first session after the later of recorded announcement and actual filing dates.",
        "A   Monthly stock-selection and 1-month outcome clock",
    )
    _timeline(
        axes[1],
        [("Latest U.S. close", "Lagged adjusted levels\n(AQMIX: extra session)"),
         ("SAFE 09:15 parity", "Latest published\nCNY/USD for signals"),
         ("Shanghai close", "Trend signal, timing,\nand lagged covariance"),
         ("Next reset mark", "First Shanghai close\nafter next U.S. close")],
        "Federal Reserve H.10 noon New York spot rates supply retrospective daily FX valuation marks.",
        "B   Cross-market information and multi-asset allocation clock",
    )
    return fig


def factor_importance(settings):
    factors = _read(settings, "02_attribution", "factor_catalog_53_complete.csv")
    audit = _read(settings, "02_attribution", "f52_structural_break_audit.csv")
    defined = factors.loc[factors["mean_rank_ic"].notna()].copy()

    # Top 12 by |Rank IC| plus 3 highlighted expanded accounting predictors (including F52)
    top12 = defined.loc[defined["mean_rank_ic"].abs().nlargest(12).index]
    highlights_ids = ["F47", "F49", "F52"]
    highlights = defined.loc[defined["feature_id"].isin(highlights_ids)].copy()
    highlights["_ord"] = highlights["feature_id"].map({fid: i for i, fid in enumerate(highlights_ids)})
    highlights = highlights.sort_values("_ord").drop(columns="_ord")

    # Display order bottom-to-top: highlights at bottom, then divider, then top 12 ascending |IC|
    combined = pd.concat([highlights.iloc[::-1], top12.iloc[::-1]], ignore_index=True)
    _check(combined, ["mean_rank_ic", "bh_fdr_qval_ic"], "univariate IC")

    y = np.arange(len(combined), dtype=float)
    # Add generous visual gap between the 3 expanded highlights (0,1,2) and top-12 linear factors (3..14)
    y[3:] += 1.15

    fig, (ic, importance) = plt.subplots(
        1, 2, figsize=(7.15, 5.55), sharey=True, gridspec_kw={"width_ratios": [1.22, 1]}
    )
    colors = np.where(combined["bh_fdr_qval_ic"] < 0.05, BLUE, GRAY)
    ic.barh(y, combined["mean_rank_ic"], height=0.70, color=colors)
    labels = combined["feature_id"] + "  " + combined["name"].str.replace("_", " ")
    ic.set_yticks(y, labels, fontsize=7.8)
    ic.axvline(0, color=INK, lw=0.65)
    ic.set_xlabel("Mean monthly Rank IC")
    ic.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ic.set_title("A   Linear cross-sectional association", loc="left", fontsize=9.2)
    ic.legend(handles=[
        plt.Line2D([], [], color=BLUE, lw=5, label="BH $q < 0.05$"),
        plt.Line2D([], [], color=GRAY, lw=5, label="BH $q \\geq 0.05$"),
    ], loc="upper center", bbox_to_anchor=(0.50, -0.12), ncol=2, fontsize=7.5)

    has_oob = combined["mean_oob_auc_drop"].notna()
    bar_colors = np.where(combined["feature_id"].eq("F52"), ORANGE, GREEN)
    importance.barh(y[has_oob], combined.loc[has_oob, "mean_oob_auc_drop"], height=0.70, color=bar_colors[has_oob])
    importance.axvline(0, color=INK, lw=0.65)
    importance.set_xlabel("RF1 OOB AUC drop")
    importance.set_title("B   RF1 permutation importance", loc="left", fontsize=9.2)
    importance.legend(handles=[
        plt.Line2D([], [], color=GREEN, lw=5, label="Other predictors"),
        plt.Line2D([], [], color=ORANGE, lw=5, label="F52 R&D intensity"),
    ], loc="upper center", bbox_to_anchor=(0.50, -0.12), ncol=2, fontsize=7.5)

    sep_y = 3.07
    for axis in (ic, importance):
        axis.axhline(sep_y, color=GRAY, ls="--", lw=0.75)
        _decorate(axis, "x")
    ic.text(-0.104, sep_y - 0.16, "Expanded accounting highlights", fontsize=6.9, style="italic",
            color="#4b5560", va="top", ha="left")
    ic.text(-0.104, sep_y + 0.16, "Top 12 predictors by |Rank IC|", fontsize=6.9, style="italic",
            color="#4b5560", va="bottom", ha="left")

    post = _nonempty(audit.loc[audit["era"].eq("post")], "post-Dec-2020 F52")
    coverage = float(post.iloc[0]["coverage"])
    fig.suptitle(
        f"Linear Rank IC vs. RF1 Permutation Importance (F52 post-Dec 2020 coverage: {coverage:.1%})",
        fontsize=9.3,
    )
    return fig


def decile_curves(settings):
    data = _read(settings, "01_stock", "score_deciles.csv")
    data = data.loc[data["sample"].eq("resolved")]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.05), sharey=True)
    for axis, universe, title in zip(axes, ("BROAD", "LIQUID_HALF"),
                                    ("A   Broad eligible universe", "B   Liquid Half (top 50% ADV)")):
        for arm, (label, color, marker, style) in STOCK_ARMS.items():
            rows = _nonempty(data.loc[data["universe"].eq(universe) & data["arm"].eq(arm)], arm)
            values = rows.groupby("decile")["mean_return"].mean().reindex(range(1, 11))
            if not np.isfinite(values).all():
                raise ValueError(f"Expected all ten deciles for {arm} in {universe}")
            axis.plot(values.index, values, marker=marker, markersize=3.2, lw=1.2,
                      linestyle=style, color=color, label=label)
        axis.axhline(0, color=GRAY, lw=0.6)
        axis.set_xticks(range(1, 11))
        axis.set_xlabel("Score decile (1 = lowest)")
        axis.set_title(title, loc="left")
        _axis_pct(axis, decimals=1)
        _decorate(axis)
    axes[0].set_ylabel("Mean monthly forward return")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="upper left", fontsize=7.4)
    return fig


def allocation_nav(settings):
    data = _canonical(_read(settings, "03_allocation", "portfolio_daily_all.parquet"))
    data["date"] = pd.to_datetime(data["date"])
    fig, (nav, dd) = plt.subplots(2, 1, figsize=(7.15, 4.65), sharex=True,
                                 gridspec_kw={"height_ratios": [1.18, 1]})
    arms = (
        ("V5", "A-share sleeve (V5)", INK, "-"),
        ("FIXED_BASKET", "Fixed satellites (80/20)", BLUE, "--"),
        ("TIMED_TREND", "Timed trend", ORANGE, ":"),
        ("M5_CORE_MIN_VAR_VOL18", "Core min. variance, 18% cap", GREEN, "-."),
    )
    for arm, label, color, style in arms:
        rows = _nonempty(data.loc[data["arm"].eq(arm)].sort_values("date"), arm)
        _check(rows, ["nav", "drawdown"], arm)
        if (rows["nav"] <= 0).any() or rows["date"].duplicated().any():
            raise ValueError(f"Invalid daily marks for {arm}")
        nav.plot(rows["date"], rows["nav"] / rows["nav"].iloc[0], label=label,
                 color=color, lw=1.25, ls=style)
        dd.plot(rows["date"], rows["drawdown"], color=color, lw=0.88, ls=style)
    _shade(nav, CRISES, label_top=True)
    _shade(dd, CRISES, label_top=False)
    for axis in (nav, dd):
        _decorate(axis)
    nav.set_yscale("log", base=2)
    nav.yaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16]))
    nav.yaxis.set_major_formatter(FixedFormatter(["1×", "2×", "4×", "8×", "16×"]))
    nav.yaxis.set_minor_locator(NullLocator())
    nav.set_ylim(0.85, 29)
    nav.set_ylabel("CNY wealth index (log scale)")
    nav.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), ncol=2, fontsize=7.3)
    dd.set_ylabel("Drawdown")
    _axis_pct(dd)
    _calendar(dd, data["date"])
    return fig


def volatility_scaling(settings):
    data = _canonical(_read(settings, "03_allocation", "targets_all.parquet"))
    arm = "M4_INV_VOL_VOL18"
    data = _nonempty(data.loc[data["arm"].eq(arm)].sort_values("date"), arm)
    model = ["pre_scale_v5_weight", "V5", "volatility_scale"]
    _check(data, model, arm)
    if (data[model].lt(-1e-12) | data[model].gt(1 + 1e-12)).any().any():
        raise ValueError("A target exposure or risk multiplier falls outside [0, 1]")
    dates = pd.to_datetime(data["date"])
    fig, (weights, scaler, volatility) = plt.subplots(3, 1, figsize=(7.15, 5.35), sharex=True)
    weights.step(dates, data["pre_scale_v5_weight"], where="post", color=GRAY,
                 lw=1.2, label="Pre-cap A-share weight", ls="--")
    weights.step(dates, data["V5"], where="post", color=BLUE, lw=1.2,
                 label="Post-cap A-share weight")
    scaler.step(dates, data["volatility_scale"], where="post", color=ORANGE, lw=1.2)
    forecast = data["pre_scale_annualized_volatility"]
    if forecast.notna().sum() == 0 or forecast.dropna().lt(0).any():
        raise ValueError("The volatility scaling figure needs nonnegative, available forecasts")
    volatility.step(dates, forecast, where="post", color=GREEN, lw=1.1, label="Pre-cap EWMA forecast")
    volatility.axhline(0.18, color=GRAY, ls="--", lw=0.85, label="18% volatility cap")
    for axis in (weights, volatility):
        axis.legend(loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0, ncol=2, fontsize=7.5)
    weights.set_ylabel("A-share target")
    scaler.set_ylabel("Risk multiplier")
    volatility.set_ylabel("Annualized vol.")
    stress_pair = (
        ("2015-06-12", "2015-09-15", "2015 crash"),
        ("2024-01-02", "2024-02-07", "2024 quake"),
    )
    scaler.set_ylim(0.32, 1.14)
    scaler.yaxis.set_major_locator(FixedLocator([0.4, 0.6, 0.8, 1.0]))
    for idx, axis in enumerate((weights, scaler, volatility)):
        _decorate(axis)
        _axis_pct(axis)
        _shade(axis, stress_pair, label_top=(idx == 1))
    _calendar(volatility, dates)
    return fig


def foreign_gap(settings):
    data = _read(settings, "03_allocation", "foreign_fx_subperiods.csv")
    assets = ["IVV", "BIL", "IEF", "GLD", "AQMIX"]
    data = _nonempty(data.loc[
        data["asset"].isin(assets) & data["comparator"].eq("CNY_MMF_003003")
        & data["sleeve"].eq("broad_screened") & data["signal_variant"].eq("positive")
        & data["period"].ne("full")
    ], "foreign assets versus MMF")
    periods = sorted(data["period"].unique())
    if len(periods) != 3:
        raise ValueError(f"Expected three FX attribution periods; found {periods}")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 3.1), sharex=True, sharey=True)
    for axis, period in zip(axes, periods):
        for mode, color, marker, offset, label in (
            ("observed", BLUE, "o", -0.12, "Observed FX"),
            ("constant", ORANGE, "s", 0.12, "Constant FX"),
        ):
            rows = data.loc[data["period"].eq(period) & data["fx_mode"].eq(mode)].set_index("asset")
            rows = rows.loc[assets]
            cols = ["mean_monthly_gap", "interval_low", "interval_high"]
            _check(rows, cols, f"{period} {mode}")
            y = np.arange(len(assets))[::-1] + offset
            mean = rows["mean_monthly_gap"]
            axis.hlines(y, rows["interval_low"], rows["interval_high"], color=color, lw=1.1)
            axis.plot(mean, y, color=color, marker=marker, linestyle="none", markersize=4,
                      label=label)
        axis.set_title(str(period))
        axis.axvline(0, color=GRAY, lw=0.75)
        axis.set_yticks(np.arange(len(assets))[::-1], assets)
        axis.xaxis.set_major_locator(MultipleLocator(0.01))
        _axis_pct(axis, "x", decimals=0)
        _decorate(axis, "x")
    axes[1].set_xlabel("Mean monthly gap vs. ChinaAMC 003003 (95% block-bootstrap interval)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, fontsize=7.5)
    return fig


def robustness_summary(settings):
    ablation = _read(settings, "05_robustness", "ablation_ladder_and_loco.csv")
    costs = _read(settings, "05_robustness", "cost_sweep_and_breakeven.csv")
    capacity = _read(settings, "05_robustness", "capacity_aum_scaling.csv")
    primary = settings.options["primary_stock_arm"]

    fig = plt.figure(figsize=(7.15, 7.9))
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.65, 1.0, 1.05], hspace=0.38)
    top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.10)
    loco_sr = fig.add_subplot(top[0])
    loco_dd = fig.add_subplot(top[1], sharey=loco_sr)
    cost = fig.add_subplot(outer[1])
    aum = fig.add_subplot(outer[2])

    # Panel A: Clean side-by-side LOCO panels (no inverted dual x-axis!)
    rows = _nonempty(ablation.loc[ablation["analysis"].eq("loco") &
                                  ablation["arm"].str.startswith("LOCO_")], "LOCO variants")
    _check(rows, ["delta_excess_sharpe", "delta_max_drawdown"], "LOCO variants")
    y = np.arange(len(rows))[::-1]
    labels = rows["arm"].map(lambda a: LOCO_CLEAN_LABELS.get(a, a.removeprefix("LOCO_").replace("_", " ").capitalize()))

    loco_sr.barh(y, rows["delta_excess_sharpe"], height=0.62, color=BLUE)
    loco_sr.axvline(0, lw=0.75, color=INK)
    loco_sr.set_yticks(y, labels, fontsize=7.8)
    loco_sr.xaxis.set_major_locator(FixedLocator([-0.12, -0.08, -0.04, 0.00]))
    loco_sr.set_xlabel("Excess-Sharpe change")
    loco_sr.set_title("A1   LOCO: Excess-Sharpe change", loc="left", fontsize=9.0)
    _decorate(loco_sr, "x")

    loco_dd.barh(y, rows["delta_max_drawdown"], height=0.62, color=ORANGE)
    loco_dd.axvline(0, lw=0.75, color=INK)
    loco_dd.tick_params(axis="y", labelleft=False)
    loco_dd.xaxis.set_major_locator(FixedLocator([-0.12, -0.08, -0.04, 0.00]))
    loco_dd.set_xlabel("Max DD change (negative = deeper)")
    _axis_pct(loco_dd, "x", decimals=0)
    loco_dd.set_title("A2   LOCO: Max drawdown change", loc="left", fontsize=9.0)
    _decorate(loco_dd, "x")

    # Panel B: Stock execution cost sensitivity (separate 0x no-tax from taxed curve!)
    stock = _nonempty(costs.loc[costs["analysis"].eq("stock_sweep") & costs["arm"].eq(primary)]
                      .sort_values("cost_multiplier"), "stock fee sweep")
    _check(stock, ["cost_multiplier", "net_cagr"], "stock fee sweep")
    taxed_curve = stock.loc[stock["stamp_duty_applied"].eq(True)].sort_values("cost_multiplier")
    zero_fr = stock.loc[stock["scenario"].eq("0x")]
    one_notax = stock.loc[stock["scenario"].eq("1x no tax")]
    one_opta = stock.loc[stock["scenario"].eq("1x Option A")]

    cost.plot(taxed_curve["cost_multiplier"], taxed_curve["net_cagr"], "o-",
              color=BLUE, markersize=4, lw=1.25, label="Funded sweep (with dated stamp duty)")
    cost.scatter(zero_fr["cost_multiplier"], zero_fr["net_cagr"],
                 marker="o", facecolors="none", edgecolors=BLUE, linewidths=1.2, s=30,
                 label="0× friction (no stamp duty)", zorder=4)
    cost.scatter(one_notax["cost_multiplier"], one_notax["net_cagr"],
                 marker="s", color=GRAY, s=26, label="1× without stamp duty", zorder=4)
    cost.scatter(one_opta["cost_multiplier"], one_opta["net_cagr"],
                 marker="D", color=ORANGE, s=30, label="1× Option A baseline", zorder=5)
    be_csi = costs.loc[costs["analysis"].eq("break_even") & costs["arm"].eq(primary)
                       & costs["benchmark"].eq("CSI_ALL_SHARE") & costs["metric"].eq("net_cagr")].iloc[0]
    be_sty = costs.loc[costs["analysis"].eq("break_even") & costs["arm"].eq(primary)
                       & costs["benchmark"].eq("STYLE_MATCHED") & costs["metric"].eq("net_cagr")].iloc[0]
    cost.text(
        0.02, 0.06,
        f"Break-even above statutory duty:\n"
        f"{be_csi['break_even_bps_per_side']:.1f} bp/side ({be_csi['cost_multiplier']:.1f}×) vs. CSI All Share; "
        f"{be_sty['break_even_bps_per_side']:.1f} bp/side ({be_sty['cost_multiplier']:.1f}×) vs. Style-matched",
        transform=cost.transAxes, ha="left", va="bottom", fontsize=6.9, color="#444c54",
    )
    cost.set_ylim(0.155, 0.292)
    cost.set_title("B   Stock execution-cost sensitivity (Expanded Screened RF)", loc="left", fontsize=9.0)
    cost.set_xlabel("Commission and slippage multiplier (1× = 13 bp/side)")
    cost.set_ylabel("Net CAGR")
    cost.legend(loc="upper right", fontsize=6.9)
    _axis_pct(cost, decimals=1)
    _decorate(cost)

    # Panel C: Funded capacity
    adv = aum.twinx()
    adv.spines["top"].set_visible(False)
    for rule, color, marker, label in (
        ("fixed", BLUE, "o", "Fixed ADV floor"),
        ("nav_scaled", ORANGE, "s", "NAV-scaled ADV floor"),
    ):
        cap = _nonempty(capacity.loc[capacity["arm"].eq(primary) & capacity["rule"].eq(rule)]
                        .sort_values("initial_aum_cny"), rule)
        _check(cap, ["initial_aum_cny", "net_cagr"], rule)
        x = cap["initial_aum_cny"] / 1e6
        aum.plot(x, cap["net_cagr"], marker=marker, color=color, label=label, markersize=4.2, lw=1.3)
        adv.plot(x, cap["median_target_adv_cny"] / 1e6, marker=marker, color=color, lw=0.95,
                 ls=":", markersize=3.2)
    aum.set_xscale("log")
    aum.set_xticks([10, 100, 500], ["10", "100", "500"])
    aum.set_title("C   Funded capacity scaling and liquidity shift", loc="left", fontsize=9.0)
    aum.set_xlabel("Initial AUM (CNY millions, log scale)")
    aum.set_ylabel("Net CAGR (solid)")
    adv.set_ylabel("Median target ADV (CNY m, dotted)")
    _axis_pct(aum, decimals=0)
    _decorate(aum)
    aum.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), borderaxespad=0, ncols=2, fontsize=7.2)
    return fig


def multiple_testing_oos(settings):
    """Figure 8: 192-grid dev-vs-holdout scatter and exact 12,870-split CSCV PBO logit distribution."""
    oos = _read(settings, "04_inference", "oos_walkforward_and_cscv_pbo.csv")
    cfgs = _read(settings, "04_inference", "overlay_grid_configurations.csv").set_index("config_id")
    grid_ret = _read(settings, "04_inference", "overlay_grid_daily_returns.parquet")
    daily = _canonical(_read(settings, "03_allocation", "portfolio_daily_all.parquet"))

    ranks = oos.loc[oos["analysis"].eq("grid_rank")]
    dev_sr = ranks.loc[ranks["period"].eq("development")].set_index("config_id")["sharpe_excess_mmf"]
    hld_sr = ranks.loc[ranks["period"].eq("holdout")].set_index("config_id")["sharpe_excess_mmf"]
    joined = pd.DataFrame({"dev": dev_sr, "holdout": hld_sr}).join(cfgs, how="inner")
    if len(joined) != 192:
        raise ValueError(f"Expected 192 overlay grid points, found {len(joined)}")

    gen = oos.loc[oos["analysis"].eq("grid_generalization")].iloc[0]
    pbo_row = oos.loc[oos["analysis"].eq("cscv_pbo")].iloc[0]
    fixed_hold = oos.loc[oos["analysis"].eq("fixed_split") & oos["period"].eq("holdout")].set_index("arm")
    fb_hold = float(fixed_hold.loc["FIXED_BASKET", "sharpe_excess_mmf"])
    v5_hold = float(fixed_hold.loc["V5", "sharpe_excess_mmf"])
    sel_id = str(gen["config_id"])
    struct_id = str(cfgs.index[cfgs["is_structural"]].item())

    # Exact 12,870-split CSCV logit computation matching src/inference.py
    mmf = daily.loc[daily["arm"].eq("CNY_MMF_003003") & ~daily["is_initial"]].set_index("date")["daily_return"]
    mmf.index = pd.to_datetime(mmf.index)
    grid_ret.index = pd.to_datetime(grid_ret.index)
    grid_excess = grid_ret.sub(mmf.reindex(grid_ret.index), axis=0)
    if not np.isfinite(grid_excess.to_numpy()).all():
        raise ValueError("Grid excess returns contain non-finite entries for CSCV plot")
    blocks = 16
    usable = len(grid_excess) // blocks * blocks
    removed = len(grid_excess) - usable
    matrix = grid_excess.iloc[removed:].to_numpy()
    block_n = usable // blocks
    panel = matrix.reshape(blocks, block_n, matrix.shape[1])
    sums = panel.sum(axis=1)
    sq_sums = np.square(panel).sum(axis=1)
    idx = np.array(list(combinations(range(blocks), blocks // 2)))
    flags = np.zeros((len(idx), blocks), dtype=bool)
    np.put_along_axis(flags, idx, True, axis=1)
    comp = ~flags
    n = block_n * (blocks // 2)

    def _ann_sr(mean, sq):
        var = (sq - np.square(mean)) * (n / (n - 1))
        return np.sqrt(252.0) * mean / np.sqrt(np.maximum(var, 1e-18))

    s_in = _ann_sr((flags @ sums) / n, (flags @ sq_sums) / n)
    s_out = _ann_sr((comp @ sums) / n, (comp @ sq_sums) / n)
    winner = s_in.argmax(axis=1)
    out_rank = stats.rankdata(s_out, method="average", axis=1)[np.arange(len(winner)), winner]
    pct = out_rank / (matrix.shape[1] + 1)
    logits = np.log(pct / (1.0 - pct))
    pbo_calc = float((logits <= 0).mean())
    if abs(pbo_calc - float(pbo_row["cscv_pbo"])) > 1e-10:
        raise AssertionError(f"Figure 8 CSCV PBO mismatch: {pbo_calc} vs {pbo_row['cscv_pbo']}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.65), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Dev vs Holdout scatter
    capped = joined["volatility_cap"].notna()
    sel_clean = sel_id.replace("_", " ")
    struct_clean = struct_id.replace("_", " ")
    ax1.scatter(joined.loc[~capped, "dev"], joined.loc[~capped, "holdout"],
                color=GRAY, alpha=0.65, s=16, marker="o", label="Uncapped (48)")
    ax1.scatter(joined.loc[capped, "dev"], joined.loc[capped, "holdout"],
                color=BLUE, alpha=0.60, s=16, marker="o", label="Vol-capped 16–20% (144)")
    ax1.scatter(joined.loc[sel_id, "dev"], joined.loc[sel_id, "holdout"],
                color=ORANGE, s=50, marker="D", edgecolor=INK, lw=0.6, zorder=5,
                label=f"Dev.-selected ({sel_clean})")
    ax1.scatter(joined.loc[struct_id, "dev"], joined.loc[struct_id, "holdout"],
                color=GREEN, s=50, marker="s", edgecolor=INK, lw=0.6, zorder=5,
                label=f"Core MV 18% ({struct_clean})")

    ax1.axhline(fb_hold, color=INK, ls="--", lw=1.0, zorder=3)
    ax1.text(1.065, fb_hold + 0.008, f"Fixed satellites ({fb_hold:.3f})", fontsize=6.8, color=INK, va="bottom")
    ax1.axhline(v5_hold, color=PURPLE, ls=":", lw=1.05, zorder=3)
    ax1.text(1.065, v5_hold + 0.008, f"A-share sleeve V5 ({v5_hold:.3f})", fontsize=6.8, color=PURPLE, va="bottom")

    ax1.text(0.97, 0.05,
             f"Spearman $\\rho = {gen['grid_rank_spearman']:.3f}$ ($p = {gen['grid_rank_spearman_pvalue']:.3f}$)",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.0,
             bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": GRID, "alpha": 0.92})
    ax1.set_xlim(1.05, 1.49)
    ax1.set_ylim(0.42, 0.785)
    ax1.set_xlabel("Development Excess-MMF Sharpe (2013–2019)")
    ax1.set_ylabel("Holdout Excess-MMF Sharpe (2020–2026)")
    ax1.set_title("A   192-grid dev. vs. holdout Sharpe", loc="left", fontsize=9.0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=6.6,
               handletextpad=0.35, columnspacing=0.9)
    _decorate(ax1, "both")

    # Panel B: CSCV OOS logit histogram (true density across all 12,870 splits, 0.0 exact bin edge)
    bins = np.linspace(-5.5, 5.5, 23)
    bw = bins[1] - bins[0]
    neg = logits[logits <= 0]
    pos = logits[logits > 0]
    ax2.hist(neg, bins=bins[bins <= 0.0 + 1e-9], weights=np.full(len(neg), 1.0 / (len(logits) * bw)),
             color=ORANGE, alpha=0.75, edgecolor="white", lw=0.5,
             label=f"Overfit ($\\lambda \\leq 0$): {pbo_calc:.1%}")
    ax2.hist(pos, bins=bins[bins >= 0.0 - 1e-9], weights=np.full(len(pos), 1.0 / (len(logits) * bw)),
             color=BLUE, alpha=0.75, edgecolor="white", lw=0.5,
             label=f"Above median ($\\lambda > 0$): {1 - pbo_calc:.1%}")
    ax2.axvline(0.0, color=INK, ls="--", lw=1.0)
    ax2.set_xlim(-5.5, 5.5)
    ax2.set_ylim(0.0, 0.63)
    ax2.set_xlabel("CSCV OOS relative rank logit $\\lambda = \\ln(\\bar{\\omega}/(1-\\bar{\\omega}))$")
    ax2.set_ylabel("Density")
    ax2.set_title("B   CSCV backtest-overfitting distribution", loc="left", fontsize=9.0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2, fontsize=6.6,
               handletextpad=0.4, columnspacing=0.8)
    ax2.text(0.97, 0.94,
             f"12,870 splits (16 blocks)\nPBO = {pbo_calc:.1%}\nMean OOS pct. = {pbo_row['cscv_mean_oos_rank_percentile']:.1%}",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.0,
             bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": GRID, "alpha": 0.92})
    _decorate(ax2, "y")
    return fig


FIGURES = {
    "fig1_causal_architecture.pdf": architecture,
    "fig2_factor_ic_and_importance.pdf": factor_importance,
    "fig3_score_deciles_broad_vs_liquid.pdf": decile_curves,
    "fig4_allocation_nav_drawdown.pdf": allocation_nav,
    "fig5_volatility_scaling_and_timing.pdf": volatility_scaling,
    "fig6_foreign_mmf_gap.pdf": foreign_gap,
    "fig7_robustness_cost_capacity_ablation.pdf": robustness_summary,
    "fig8_multiple_testing_oos_pbo.pdf": multiple_testing_oos,
}


def build_figures(settings, names=None, output_dir: Path | None = None, *, save_png: bool = False, png_dpi: int = 200) -> list[Path]:
    output = Path(output_dir) if output_dir is not None else settings.figures_output
    output.mkdir(parents=True, exist_ok=True)
    saved = []
    with plt.rc_context(STYLE):
        for name in names or FIGURES:
            figure = FIGURES[name](settings)
            path = output / name
            with NamedTemporaryFile(dir=output, suffix=".pdf", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                figure.savefig(temporary, metadata={"CreationDate": None, "ModDate": None})
                temporary.replace(path)
                if save_png:
                    png_path = path.with_suffix(".png")
                    figure.savefig(png_path, dpi=png_dpi)
                saved.append(path)
            finally:
                temporary.unlink(missing_ok=True)
                plt.close(figure)
    return saved
