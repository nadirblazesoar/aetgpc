# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Domestic factor portfolios, funded regressions, and exact Brinson attribution."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from portfolio_execution.equity_simulator.core.cache import atomic_json
from evaluation.drawdown.attribution import date_effective_industry
from evaluation.paper_analysis.common import benjamini_hochberg_qvalues, newey_west_tstat
from stock_selection.model import EXPANDED_IDS, KEYS

from .stock import RIDGE_CV, SCREENED, SINGLE, STYLE, UNIVERSES, XGB, _json, _rank_ic


FACTOR_FIELDS = ('F01', 'F26', 'F33', 'F35')
ATTRIBUTION_ARMS = (SCREENED, SINGLE, RIDGE_CV, XGB, STYLE)
FAC_MODELS = {
    'CAPM': ('MKT',),
    'CH3': ('MKT', 'SMB_CH3', 'VMG'),
    'CH4': ('MKT', 'SMB', 'VMG', 'PMO'),
    'CH4_REV': ('MKT', 'SMB', 'VMG', 'PMO', 'REV'),
    'CH4_REV_ILLIQ': ('MKT', 'SMB', 'VMG', 'PMO', 'REV', 'ILLIQ'),
}
COMPONENTS = ('industry_allocation', 'selection', 'interaction')
CASH = 'CASH_CNY'


def _formation_caps(study, date):
    folder = study.context.path('feature_run') / 'feature_panel_raw' / f'month={date:%Y-%m}'
    return pd.read_parquet(folder / 'part.parquet', columns=[*KEYS, 'market_cap_cny'])


def _double_sort(rows, field):
    sample = rows.loc[rows[field].notna()].copy()
    low, high = sample[field].quantile([0.30, 0.70])
    median = rows.cap.median()
    size = np.where(sample.cap.le(median), 'small', 'large')
    signal = np.select([sample[field].le(low), sample[field].gt(high)], ['low', 'high'], default='mid')
    weighted = sample['realized_return'] * sample['cap']
    cells = pd.DataFrame({'size': size, 'signal': signal, 'cap': sample.cap, 'pnl': weighted})
    cells = cells.loc[cells.pnl.notna()]
    cells = cells.groupby(['size', 'signal'])[['cap', 'pnl']].sum()
    returns = cells.pnl.div(cells.cap).unstack().reindex(index=['small', 'large'], columns=['low', 'mid', 'high'])
    if returns.isna().any().any():
        return np.nan, np.nan
    smb = returns.loc['small'].mean() - returns.loc['large'].mean()
    spread = returns['high'].mean() - returns['low'].mean()
    return smb, spread


def _monthly_market(study):
    market = study.benchmark['market_return'].dropna()
    months = market.index.to_period('M')
    returns = market.groupby(months).agg(lambda daily: (1.0 + daily).prod() - 1)
    cash = study.wealth.reindex(study.wealth.index.union(market.index)).ffill().reindex(market.index)
    # Do not carry the final available MMF mark beyond its archive endpoint.
    cash.loc[cash.index > study.wealth.index[-1]] = np.nan
    cash = cash.groupby(months).agg(lambda marks: marks.iloc[-1]).pct_change(fill_method=None)
    return pd.DataFrame({'market_return': returns, 'mmf_return': cash, 'MKT': returns - cash})


def build_china_factors(study, market, output):
    monthly = _monthly_market(study)
    calendar = market['calendar']
    sessions = pd.Series(calendar, index=calendar.to_period('M'))
    rows = []
    for date in study.windows:
        month = date.to_period('M') + 1
        if month not in sessions.index:
            continue
        raw = study.raw.read(date, [*KEYS, *FACTOR_FIELDS, 'exclude_already_delisted', 'exclude_missing_same_day_quote'])
        stock = raw.merge(_formation_caps(study, date), on=KEYS, validate='one_to_one')
        stock = stock.loc[stock.market_cap_cny.gt(0) & ~stock.exclude_already_delisted
                          & ~stock.exclude_missing_same_day_quote & stock.index_code.notna()]
        stock = stock.rename(columns={'market_cap_cny': 'cap'}).copy()
        index = market['codes'].get_indexer(stock.ts_code)
        start = calendar.get_loc(date)
        end = calendar.get_loc(sessions.loc[month].iloc[-1])
        opening = market['close_hfq'][start, index]
        closing = market['close_hfq'][end, index]
        # Match the funded zero-recovery convention for a known terminal event.
        delisting = market['delisting_dates'].reindex(stock.ts_code).reset_index(drop=True)
        terminal = delisting.gt(date) & delisting.le(calendar[end])
        closing = np.where(terminal, 0.0, closing)
        stock['realized_return'] = np.divide(closing, opening, out=np.full(len(stock), np.nan),
                                             where=(index >= 0) & np.isfinite(opening) & (opening > 0)) - 1.0
        equity = stock.assign(realized_return=stock.realized_return.where(np.isfinite(stock.realized_return)))
        # The cap cutoff uses formation information before filtering outcome coverage.
        ranked = stock.sort_values(['cap', 'ts_code'], kind='stable')
        bottom = ranked.iloc[:int(np.floor(0.30 * len(ranked)))].ts_code
        filtered = equity.loc[~equity.ts_code.isin(bottom)]
        smb_value, vmg = _double_sort(filtered, 'F01')
        smb_turnover, turnover = _double_sort(filtered, 'F33')
        smb_full_value, _ = _double_sort(equity, 'F01')
        smb_full_turnover, _ = _double_sort(equity, 'F33')
        _, reversal = _double_sort(filtered, 'F26')
        _, traded_value = _double_sort(filtered, 'F35')
        rows.append({'month': str(month), 'formation_date': date, **monthly.loc[month].to_dict(),
                     'SMB_CH3': smb_value, 'SMB': (smb_value + smb_turnover) / 2,
                     'SMB_ALL': (smb_full_value + smb_full_turnover) / 2,
                     'VMG': vmg, 'PMO': -turnover, 'REV': -reversal, 'ILLIQ': -traded_value,
                     'formation_stock_count': len(ranked), 'shell_filtered_count': len(ranked) - len(bottom),
                     'full_resolved_stocks': int(equity.realized_return.count()),
                     'shell_filtered_resolved_stocks': int(filtered.realized_return.count())})
    factors = pd.DataFrame(rows)
    factors.to_csv(output / 'china_factors_monthly.csv', index=False)
    applied = factors.loc[factors['MKT'].notna()]
    correlations = applied[['MKT', 'SMB', 'SMB_CH3', 'SMB_ALL', 'VMG', 'PMO', 'REV', 'ILLIQ']].corr()
    correlations.to_csv(output / 'china_factor_correlations.csv')
    values = {'mean_VMG': float(applied.VMG.mean()), 'mean_PMO': float(applied.PMO.mean()),
              'corr_MKT_SMB': float(correlations.loc['MKT', 'SMB'])}
    comparisons = (('mean_VMG', 'positive', values['mean_VMG'] > 0),
                   ('mean_PMO', 'positive', values['mean_PMO'] > 0),
                   ('corr_MKT_SMB', 'negative', values['corr_MKT_SMB'] < 0))
    pd.DataFrame([{'measure': field, 'observed': values[field], 'reference_sign': sign, 'sign_matches': matches}
                  for field, sign, matches in comparisons]).to_csv(output / 'china_factor_sign_audit.csv', index=False)
    return factors


def build_factor_regressions(study, factors, output):
    funded = pd.read_csv(study.output / 'funded_monthly.csv', dtype={'month': str})
    funded = funded.loc[funded.complete_month & funded.arm.isin(ATTRIBUTION_ARMS)]
    rows = []
    all_factors = list(dict.fromkeys(field for spec in FAC_MODELS.values() for field in spec))
    for (universe, arm), returns in funded.groupby(['universe', 'arm']):
        merged = returns[['month', 'net_return']].merge(factors, on='month', validate='one_to_one')
        merged['net_excess'] = merged.net_return - merged.mmf_return
        # Match months across the five nested models.
        sample = merged.dropna(subset=['net_excess', *all_factors]).sort_values('month')
        if len(sample) < 24:
            raise ValueError(f'{universe} {arm} has too few matched stock-factor months.')
        for name, spec in FAC_MODELS.items():
            x = sm.add_constant(sample[list(spec)], has_constant='add')
            fit = sm.OLS(sample.net_excess, x).fit(cov_type='HAC', cov_kwds={'maxlags': 6}, use_t=True)
            rows.append({'universe': universe, 'arm': arm, 'model': name, 'observations': int(fit.nobs),
                         'start_month': sample.month.iloc[0], 'end_month': sample.month.iloc[-1],
                         'alpha_monthly': fit.params['const'], 'alpha_annualized': 12 * fit.params['const'],
                         'alpha_hac_t': fit.tvalues['const'], 'alpha_hac_p': fit.pvalues['const'],
                         'adjusted_r2': fit.rsquared_adj,
                         **{f'beta_{factor}': fit.params[factor] for factor in spec},
                         **{f'hac_t_{factor}': fit.tvalues[factor] for factor in spec}})
    result = pd.DataFrame(rows)
    result.to_csv(output / 'ch4_factor_regressions.csv', index=False)
    return result


def _ledger_months(study, key, ledger):
    path = study.output / 'portfolios' / key / f'{ledger}_manifest.json'
    return {pd.Period(p.split('/')[-1].removesuffix('.parquet'), freq='M'): p for p in _json(path, workspace=study.context.workspace)['paths']}


def _benchmark_leg_groups(study, market, date, block, universe):
    candidates = study.raw.read(date, [*KEYS, 'adv_cny'], eligible_only=True)
    if universe == 'LIQUID_HALF':
        candidates = candidates.sort_values(['adv_cny', 'ts_code'], ascending=[False, True]).head((len(candidates) + 1) // 2)
    pool = candidates.merge(_formation_caps(study, date), on=KEYS, validate='one_to_one')
    valid = pool.market_cap_cny.gt(0) & pool.ts_code.isin(market['codes'])
    pool = pool.loc[valid].reset_index(drop=True)
    calendar = market['calendar']
    sessions = calendar.get_indexer(block.index)
    ids = market['codes'].get_indexer(pool.ts_code)
    initial_marks = market['close_hfq'][calendar.get_loc(date), ids]
    valid_marks = np.isfinite(initial_marks) & (initial_marks > 0)
    pool = pool.loc[valid_marks]
    if pool.empty or (sessions < 1).any():
        raise ValueError(f'No usable {universe} benchmark book around {date.date()}.')
    ids = ids[valid_marks]
    units = pool.market_cap_cny.to_numpy() / initial_marks[valid_marks]
    previous, opened, close = (market[field][start[:, None], ids[None, :]].astype(float) for field, start in
                                [('close_hfq', sessions - 1), ('mark_open_hfq', sessions), ('close_hfq', sessions)])
    opened = np.where(np.isfinite(opened) & (opened > 0), opened, previous)
    close = np.where(np.isfinite(close) & (close > 0), close, opened)
    terminal_dates = market['delisting_dates'].reindex(pool.ts_code).to_numpy(dtype='datetime64[ns]')
    date_grid = block.index.to_numpy()[:, None]
    prior_grid = calendar[sessions - 1].to_numpy()[:, None]
    terminated = terminal_dates[None, :] <= date_grid
    previously_terminated = terminal_dates[None, :] <= prior_grid
    previous = np.where(previously_terminated, 0, previous)
    opened = np.where(terminated, 0, opened)
    close = np.where(terminated, 0, close)
    legs = {}
    for name, start, end, attribution_dates in (
        ('overnight', previous, opened, calendar[sessions - 1]), ('intraday', opened, close, block.index),
    ):
        block_dates = np.repeat(block.index.to_numpy(), len(pool))
        stocks = pd.DataFrame({'trade_date': block_dates, 'classification_date': np.repeat(attribution_dates, len(pool)),
                               'ts_code': np.tile(pool.ts_code.to_numpy(), len(block_dates) // len(pool)),
                               'capital': (start * units).ravel(), 'pnl': ((end - start) * units).ravel()})
        stocks = stocks.loc[stocks.capital.gt(0)].copy()
        stocks['sector'] = date_effective_industry(stocks, market['membership'], date_col='classification_date')
        legs[name] = stocks.groupby(['trade_date', 'sector'])[['capital', 'pnl']].sum()
    return legs


def _brinson_leg(actual, reference, date, actual_capital, actual_pnl):
    grid = actual.add_prefix('p_').join(reference.add_prefix('b_'), how='outer').fillna(0.0)
    p, b = grid.p_capital, grid.b_capital
    previous_pnl, benchmark_pnl = grid.p_pnl, grid.b_pnl
    if abs(previous_pnl.sum() - actual_pnl) > 1e-8 * actual_capital:
        raise AssertionError(f'{date.date()}: position legs fail to reconcile to funded gross P&L.')
    if abs(p.sum() - actual_capital) > 1e-8 * actual_capital or b.sum() <= 0:
        raise AssertionError(f'{date.date()}: Brinson weights do not cover both portfolios.')
    if previous_pnl.loc[p.le(0)].abs().max() > 1e-10 * actual_capital or benchmark_pnl.loc[b.le(0)].abs().max() > 1e-10 * b.sum():
        raise AssertionError(f'{date.date()}: nonzero P&L for a sector with no opening capital.')
    wp, wb = p / p.sum(), b / b.sum()
    benchmark_return = benchmark_pnl.sum() / b.sum()
    r_b = benchmark_pnl.div(b.where(b.gt(0))).fillna(benchmark_return)
    # The reference industry return makes selection zero when the portfolio has no holding.
    r_p = previous_pnl.div(p.where(p.gt(0))).fillna(r_b)
    portfolio_return = actual_pnl / actual_capital
    effects = {
        'industry_allocation': ((wp - wb) * (r_b - benchmark_return)).sum(),
        'selection': (wb * (r_p - r_b)).sum(),
        'interaction': ((wp - wb) * (r_p - r_b)).sum(),
    }
    if abs(sum(effects.values()) - (portfolio_return - benchmark_return)) > 1e-10:
        raise AssertionError(f'{date.date()}: Brinson–Fachler leg does not close.')
    return portfolio_return, benchmark_return, effects


def _monthly_brinson(block, reference, stock, holdings, market):
    stock = stock.copy()
    stock['open_value'] = (stock.end_value - stock.intraday_pnl).clip(lower=0)
    stock['pre_open_pnl'] = stock.overnight_pnl + stock.terminal_pnl
    positions = market['calendar'].get_indexer(stock.trade_date)
    if (positions < 1).any():
        raise ValueError('Actual holdings have no prior Shanghai session for attribution.')
    stock['prior_session'] = market['calendar'][positions - 1]
    stock['overnight_sector'] = date_effective_industry(stock, market['membership'], date_col='prior_session')
    stock['intraday_sector'] = date_effective_industry(stock, market['membership'])
    # The stock P&L ledger prices previous-close and same-open holdings; verify
    # its end-of-day capital using the independently saved realized holdings.
    held = holdings.groupby('trade_date').market_value.sum().reindex(block.index, fill_value=0)
    ends = stock.groupby('trade_date').end_value.sum().reindex(block.index, fill_value=0)
    np.testing.assert_allclose(held, ends, atol=1e-7, rtol=1e-12)
    pieces = {}
    for name, sector, capital, pnl in (
        ('overnight', 'overnight_sector', 'begin_value', 'pre_open_pnl'),
        ('intraday', 'intraday_sector', 'open_value', 'intraday_pnl'),
    ):
        frame = stock.groupby(['trade_date', sector])[[capital, pnl]].sum().reset_index(level=1)
        pieces[name] = frame.rename(columns={sector: 'sector', capital: 'capital', pnl: 'pnl'}).set_index('sector', append=True)
    daily = []
    for date, row in block.iterrows():
        pre_pnl = row.overnight_pnl + row.terminal_pnl + row.cash_interest
        values = []
        for name, capital, pnl, cash_pnl in (
            ('overnight', row.nav_start, pre_pnl, row.cash_interest),
            ('intraday', row.nav_start + pre_pnl, row.intraday_pnl, 0.0),
        ):
            actual = pieces[name]
            actual = actual.loc[date].copy() if date in actual.index.get_level_values(0) else actual.iloc[:0].droplevel(0).copy()
            # For the second leg, add booked transaction costs back to the
            # cash account so the funded portfolio return is the same-fill gross return.
            actual.loc[CASH] = [capital - actual.capital.sum(), cash_pnl]
            reference_day = reference[name].loc[date]
            values.append(_brinson_leg(actual, reference_day, date, capital, pnl))
        (p_on, b_on, a_on), (p_in, b_in, a_in) = values
        gross = (1 + p_on) * (1 + p_in) - 1
        benchmark = (1 + b_on) * (1 + b_in) - 1
        if not np.isclose(gross, row.gross_addback_return, rtol=0, atol=1e-10):
            raise AssertionError(f'{date.date()}: linked Brinson gross return differs from the stock ledger.')
        daily.append({'gross_return': gross, 'benchmark_return': benchmark,
                      **{part: a_on[part] * (1 + b_in) + a_in[part] * (1 + p_on) for part in COMPONENTS}})
    returns = pd.DataFrame(daily)
    p_previous = (1 + returns.gross_return).cumprod().shift(fill_value=1)
    b_after = (1 + returns.benchmark_return.iloc[::-1]).cumprod().shift(fill_value=1).iloc[::-1]
    linked = returns[list(COMPONENTS)].mul(p_previous * b_after, axis=0).sum().to_dict()
    gross = (1 + returns.gross_return).prod() - 1
    benchmark = (1 + returns.benchmark_return).prod() - 1
    active = gross - benchmark
    error = sum(linked.values()) - active
    if abs(error) > 1e-10:
        raise AssertionError(f'{block.index[0]:%Y-%m}: linked monthly Brinson active return does not close.')
    return {**linked, 'gross_return': gross, 'benchmark_return': benchmark,
            'gross_active_return': active, 'reconciliation_error': error,
            'net_return': (1 + block.net_return).prod() - 1}


def build_brinson(study, market, output):
    rows = []
    formations = {date.to_period('M') + 1: date for date in study.windows}
    for universe in UNIVERSES:
        dailies, stock_ledgers, holdings = {}, {}, {}
        for arm in ATTRIBUTION_ARMS:
            key = f'{universe}_{arm}'
            dailies[arm] = pd.read_parquet(study.output / 'daily' / f'{key}.parquet').set_index('trade_date')
            stock_ledgers[arm] = _ledger_months(study, key, 'stock_pnl')
            holdings[arm] = _ledger_months(study, key, 'holdings')
        primary = dailies[SCREENED]
        for month, calendar in primary.groupby(primary.index.to_period('M')):
            reference = _benchmark_leg_groups(study, market, formations[month], calendar, universe)
            for arm in ATTRIBUTION_ARMS:
                block = dailies[arm].reindex(calendar.index)
                stock = pd.read_parquet(stock_ledgers[arm][month])
                held = pd.read_parquet(holdings[arm][month], columns=['trade_date', 'market_value'])
                rows.append({'universe': universe, 'arm': arm, 'month': str(month),
                             'benchmark': 'formation_cap_weighted_eligible_universe', 'sessions': len(block),
                             'complete_month': month != pd.Timestamp(study.options['funded_end']).to_period('M'),
                             **_monthly_brinson(block, reference, stock, held, market)})
    report = pd.DataFrame(rows)
    report.to_csv(output / 'brinson_stock_attribution.csv', index=False)
    summary = report.loc[report.complete_month].groupby(['universe', 'arm'], as_index=False).agg(
        months=('month', 'count'), **{component: (component, lambda x: 12 * x.mean())
                                    for component in (*COMPONENTS, 'gross_active_return')},
        max_absolute_reconciliation_error=('reconciliation_error', lambda values: values.abs().max()),
    )
    summary.to_csv(output / 'brinson_stock_attribution_summary.csv', index=False)
    return report


def _ic_summary(rows):
    mean, _, tstat, pval = newey_west_tstat(rows['rank_ic'], lags=6)
    sd = rows['rank_ic'].std(ddof=1)
    observed, applicable = rows.observed.sum(), rows.applicable.sum()
    return {'formations': int(rows.rank_ic.count()), 'eligible': int(rows.eligible.sum()),
            'observed': int(observed), 'applicable': int(applicable),
            'coverage': observed / applicable if applicable else np.nan,
            'mean_rank_ic': mean, 'annualized_icir': np.sqrt(12) * mean / sd if sd > 0 else np.nan,
            'nw_tstat_ic': tstat, 'nw_pval_ic': pval}


def _rf1_summary(importance, n_formations):
    return {'admitted_refits': len(importance), 'selected_refits': int(importance.selected.sum()),
            'selection_rate': importance.selected.sum() / n_formations,
            'selection_rate_given_admitted': importance.selected.mean(),
            'mean_oob_auc_drop': importance.importance_mean.mean()}


def build_factor_catalog(study, output):
    feature_dir = study.context.path('feature_run')
    dictionary = pd.read_csv(feature_dir / 'feature_dictionary_v5_54.csv').set_index('feature_id', verify_integrity=True)
    archived = pd.read_parquet(study.source / 'models/feature_importance.parquet')
    repaired = pd.read_parquet(study.output / 'repaired_rf1_importance.parquet')
    importance = pd.concat([archived, repaired], ignore_index=True)
    importance = importance.loc[importance.arm.eq(SCREENED)].copy()
    importance['formation_date'] = pd.to_datetime(importance.formation_date)
    records = []
    fields = [*KEYS, *EXPANDED_IDS, *(f'{f}__applicable' for f in EXPANDED_IDS)]
    cutoff = pd.Timestamp(study.options['funded_end']) + pd.Timedelta(hours=16)
    for date in study.windows:
        raw = study.raw.read(date, fields, eligible_only=True)
        observed = study.outcomes.read(date, [*KEYS, 'forward_return', 'label_available_at'])
        data = raw.merge(observed, on=KEYS, validate='one_to_one')
        usable_return = data['forward_return'].notna() & data.label_available_at.le(cutoff)
        for factor in EXPANDED_IDS:
            applicable = data[f'{factor}__applicable']
            observed = applicable & np.isfinite(data[factor])
            observed_outcome = observed & usable_return
            records.append({'formation_date': date, 'feature_id': factor, 'eligible': len(raw),
                            'observed': int(observed.sum()), 'applicable': int(applicable.sum()),
                            'rank_ic': _rank_ic(data.loc[observed_outcome, factor], data.loc[observed_outcome, 'forward_return'])})
    monthly = pd.DataFrame(records)
    monthly.to_csv(output / 'factor_ic_monthly.csv', index=False)
    rows = []
    for factor, series in monthly.groupby('feature_id', sort=True):
        meta = dictionary.loc[factor]
        importance_rows = importance.loc[importance.factor.eq(factor)]
        formula = meta['runtime_formula'] if pd.notna(meta['runtime_formula']) else meta['formula']
        rows.append({'feature_id': factor, 'name': meta['name'], 'group': meta['group'],
                     'formula': formula, **_ic_summary(series), **_rf1_summary(importance_rows, len(study.windows))})
    catalog = pd.DataFrame(rows)
    catalog['bh_fdr_qval_ic'] = benjamini_hochberg_qvalues(catalog.nw_pval_ic)
    if len(catalog) != 53 or set(catalog.feature_id) != set(EXPANDED_IDS):
        raise AssertionError('The factor catalog must list each enabled predictor exactly once.')
    catalog.to_csv(output / 'factor_catalog_53_complete.csv', index=False)
    f52 = monthly.loc[monthly.feature_id.eq('F52')]
    brk = pd.Timestamp('2021-01-01')
    eras = []
    for era, sample in (('pre', f52.loc[f52.formation_date.lt(brk)]), ('post', f52.loc[f52.formation_date.ge(brk)])):
        rf1 = importance.loc[importance.factor.eq('F52') & importance.formation_date.isin(sample.formation_date)]
        eras.append({'era': era, 'start_formation': sample.formation_date.min(), 'end_formation': sample.formation_date.max(),
                     'first_observed_formation': sample.loc[sample.observed.gt(0), 'formation_date'].min(),
                     'scheduled_formations': len(sample), **_ic_summary(sample), **_rf1_summary(rf1, len(sample))})
    audit = pd.DataFrame(eras)
    audit.to_csv(output / 'f52_structural_break_audit.csv', index=False)
    pd.read_csv(feature_dir / 'F52_coverage_by_year_industry.csv').to_csv(output / 'f52_year_industry_frozen.csv', index=False)
    return catalog, audit


def finish_attribution_manifest(study, output):
    atomic_json(output / 'run_manifest.json', {
        'stock_manifest': str(study.output / 'run_manifest.json'), 'regression_hac_lags': 6,
        'factor_design': 'Monthly value-weighted 2x3 independent sorts, 30% smallest caps excluded from CH-4-style factors.',
        'premium_proxy': 'PMO uses Formation F33, mean 21-session turnover.',
        'brinson_benchmark': 'Value-weighted formation universe for Broad and Liquid Half, using dated CITIC L1 membership.',
        'brinson_linking': 'Overnight/open and intraday holding weights, linked geometrically over each month.',
        'brinson_tolerance': 1e-10, 'f52_break': '2021-01-01',
    })
