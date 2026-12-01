# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Continuous stock forecasts, matched target books, and funded Option A replay."""
from __future__ import annotations

from copy import deepcopy
from functools import cached_property, lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from portfolio_execution.equity_simulator.alpha import load_market_data
from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest
from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from portfolio_execution import stock_book as portfolio
from stock_selection import model
from stock_selection.config import relocate_market_config
from evaluation.supplementary.refit import _replacement_windows
from evaluation.supplementary.stock_selection import STYLES, _match_styles
from evaluation.paper_analysis.common import newey_west_tstat
from release_workspace import read_archived_json

from .common import load_settings


SCREENED = 'EXPANDED_RF_RF'
SINGLE = 'EXPANDED_RF2'
STYLE = 'STYLE_MATCHED'
RIDGE_CV = 'EXPANDED_RIDGE_CV'
RIDGE_FIXED = 'EXPANDED_RIDGE_FIXED'
XGB = 'EXPANDED_XGB'
RF_REG = 'EXPANDED_RF_REG'
COMPARATORS = (RIDGE_CV, RIDGE_FIXED, XGB, RF_REG)
UNIVERSES = ('BROAD', 'LIQUID_HALF')
RIDGE_ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
DECILES = tuple(f'd{i}' for i in range(1, 11))


def _json(path, workspace=None):
    if workspace is not None:
        return read_archived_json(workspace, path)
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _panel(path, workspace=None):
    return MonthlyPanel.from_manifest(_json(path, workspace=workspace))


def read_mmf(path):
    source = pd.read_csv(path, parse_dates=['date']).set_index('date', verify_integrity=True).sort_index()
    wealth = source['wealth_per_100_cny'].astype(float)
    if wealth.empty or not np.isfinite(wealth).all() or (wealth <= 0).any():
        raise ValueError('Money-market wealth must have positive finite levels.')
    return wealth


def mmf_returns(wealth, dates):
    dates = pd.DatetimeIndex(dates)
    levels = wealth.reindex(wealth.index.union(dates)).ffill().reindex(dates)
    return levels.pct_change(fill_method=None).rename('mmf_return')


def funded_metrics(daily, wealth):
    daily = daily.set_index('trade_date', verify_integrity=True).sort_index()
    returns = daily['net_return']
    if not np.isfinite(returns).all() or returns.empty or (returns <= -1).any():
        raise ValueError('Funded statistics require a complete positive wealth path.')
    path = (1 + returns).cumprod()
    excess = returns.sub(mmf_returns(wealth, returns.index)).dropna()
    return {
        'sessions': len(returns), 'start_date': returns.index.min().strftime('%Y-%m-%d'),
        'end_date': returns.index.max().strftime('%Y-%m-%d'),
        'net_cagr': path.iloc[-1] ** (252 / len(path)) - 1,
        'volatility': returns.std(ddof=1) * np.sqrt(252),
        'zero_rate_sharpe': _sharpe(returns), 'excess_sharpe': _sharpe(excess),
        'excess_sessions': len(excess), 'excess_start_date': excess.index.min().strftime('%Y-%m-%d') if len(excess) else None,
        'max_drawdown': (path / path.cummax().clip(lower=1) - 1).min(),
        'turnover': daily['turnover_one_way'].mean() * 252,
        'mean_cash_weight': daily['cash_weight'].mean(), 'mean_holdings': daily['stock_count'].mean(),
        'unfilled_buys': daily['unfilled_buy_count'].sum(min_count=1),
        'unfilled_sells': daily['unfilled_sell_count'].sum(min_count=1),
        'total_cost_cny': daily['costs_cash'].sum(min_count=1),
        'stamp_duty_cny': daily['tax_cny'].sum(min_count=1),
    }


def _sharpe(returns):
    sd = returns.std(ddof=1)
    return returns.mean() * np.sqrt(252) / sd if sd > 0 else np.nan


def _select_design(data, admitted):
    return data[model._columns(admitted)].to_numpy(dtype=np.float64)


def _ridge_fit(x, y, alpha):
    """Match the archived penalty convention on standardized mean loss."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1
    z = (x - mean) / scale
    covariance = z.T @ z / len(z)
    covariance.flat[::len(covariance) + 1] += alpha
    beta = np.linalg.solve(covariance, z.T @ (y - y.mean()) / len(y)) / scale
    return y.mean() - mean @ beta, beta


def _training_arrays(cohorts, admitted, *, ranks, regression=False):
    xs, ys = [], []
    for frame, design, outcome in cohorts:
        ranks_in_cohort = outcome['observed_subset_rank']
        target = ranks_in_cohort / ranks_in_cohort.notna().sum() if regression else outcome['label']
        valid = target.notna().to_numpy()
        xs.append(_select_design(design if ranks else frame, admitted)[valid])
        ys.append(target.loc[valid].to_numpy(dtype=float))
    return np.concatenate(xs), np.concatenate(ys)


class StockStudy:
    def __init__(self, context=None):
        self.context = context or load_settings()
        self.source = self.context.path('stock_run')
        self.output = self.context.stage('01_stock')
        self.options = self.context.options
        self.archive_config = _json(self.source / 'config.json', workspace=self.context.workspace)
        self.settings = model._settings(self.archive_config)
        if self.settings['random_state'] != self.options['seed']:
            raise ValueError('Option A seed disagrees with the archived RF seed.')
        self.config = self.cost_config()
        self.raw = _panel(self.source / 'eligible_panel/manifest.json', workspace=self.context.workspace)
        self.prepared = _panel(self.source / 'models/prepared_panel_manifest.json', workspace=self.context.workspace)
        self.labels = _panel(self.source / 'models/labels_and_outcomes_manifest.json', workspace=self.context.workspace)
        self.outcomes = _panel(self.source / 'market_relative_outcomes/manifest.json', workspace=self.context.workspace)
        self.refits = pd.read_csv(self.source / 'models/refit_audit.csv', parse_dates=['formation_date'])
        self.life = model._indexed_cohorts(pd.read_csv(self.source / 'models/label_cohort_quality.csv'))
        self.wealth = read_mmf(self.context.path('mmf_wealth'))
        self.benchmark = pd.read_parquet(self.source / 'benchmark.parquet').set_index('trade_date', verify_integrity=True)

    def cost_config(self, *, multiplier=1.0, stamp_duty=True, output=None, uniform_bps=None):
        cfg = deepcopy(self.archive_config)
        endpoint = self.options['funded_end']
        cfg['run']['end_date'] = endpoint
        cfg['portfolio']['save_daily_holdings'] = True
        cfg['v5'].update(target_holdings=self.options['target_holdings'],
                         industry_weight_cap=self.options['industry_count_cap'] / self.options['target_holdings'],
                         liquidity_min_adv_cny=self.options['broad_adv_cny'])
        destination = Path(output) if output is not None else self.output
        cfg['paths']['cache'] = str(destination / 'execution_cache')
        base_schedule = self.context.path('cost_schedule')
        if multiplier < 0 or (uniform_bps is not None and uniform_bps < 0):
            raise ValueError('Transaction-cost assumptions must be nonnegative.')
        if multiplier == 1 and stamp_duty and uniform_bps is None:
            schedule = base_schedule
        else:
            frame = pd.read_csv(base_schedule)
            bps = frame.columns.drop('effective_date')
            frame[bps] = frame[bps] * multiplier
            if uniform_bps is not None:
                frame[bps] = 0.0
                frame['commission_bps_per_side'] = uniform_bps
            if not stamp_duty:
                frame['sell_tax_bps'] = 0.0
            destination.mkdir(parents=True, exist_ok=True)
            schedule = destination / 'cost_schedule.csv'
            frame.to_csv(schedule, index=False)
        cfg['costs']['schedule_path'] = str(schedule)
        return cfg

    @cached_property
    def windows(self):
        reference = self.refits.loc[self.refits['arm'].eq(SCREENED)]
        repaired = dict((date, window) for date, window, _, _ in _replacement_windows(self.life, reference, self.settings))
        windows = {}
        valid = reference.loc[reference['reason'].isna()]
        for fit in valid.itertuples(index=False):
            date = fit.formation_date
            window, reason, _ = model._training_window(self.life, date, self.settings['training_months'],
                                                        self.settings['exploratory_cohort_coverage'])
            archived_dates = list(pd.to_datetime(json.loads(fit.train_months_json)))
            if reason or window.formation_date.tolist() != archived_dates:
                raise AssertionError(f'Causal window differs from the archived fit on {date.date()}: {reason}')
            windows[date] = window
        windows.update(repaired)
        expected = pd.period_range('2012-02', '2026-08', freq='M')
        if len(valid) != 151 or len(repaired) != 24 or not pd.DatetimeIndex(sorted(windows)).to_period('M').equals(expected):
            raise AssertionError('Stock fits do not match the frozen 151 plus 24 formation calendar.')
        for date, window in windows.items():
            if len(window) != 24 or not window['label_available_at'].lt(date).all():
                raise AssertionError(f'Training label release is not strictly before {date.date()}.')
        return dict(sorted(windows.items()))

    @cached_property
    def repair_dates(self):
        dates = self.refits.loc[self.refits.arm.eq(SCREENED) & self.refits.reason.eq('cohort_gate_failure'), 'formation_date']
        return set(dates)

    @cached_property
    def market(self):
        return self.load_market()

    def load_market(self, directory=None):
        directory = Path(directory) if directory is not None else self.output / 'market'
        directory.mkdir(parents=True, exist_ok=True)
        frozen = _json(Path(self.archive_config['v5']['v4_reference_run']) / 'config_frozen.json')
        market_config = relocate_market_config(frozen, self.context.workspace)
        return load_market_data(market_config, directory)

    def read_scores(self, arm):
        return _panel(self.output / 'scores' / arm / 'manifest.json', workspace=self.context.workspace)

    def read_book(self, universe, arm):
        directory = self.output / 'targets' / f'{universe}_{arm}'
        schedule = pd.read_csv(directory / 'formation_schedule.csv', parse_dates=portfolio.SCHEDULE_KEYS,
                               float_precision='round_trip')
        return {'targets': _panel(directory / 'manifest.json', workspace=self.context.workspace), 'schedule': schedule, 'audit': schedule}

    def replay(self, books, output, cfg=None):
        return portfolio.run_portfolios(books, self.market, cfg or self.config, Path(output))

    def summarize_funded(self, daily, universe, arm):
        return {'universe': universe, 'arm': arm, **funded_metrics(daily, self.wealth)}

    @lru_cache(maxsize=32)
    def _rf_training(self, date):
        return model._training_partition(self.prepared, self.labels, self.life.loc[date.to_period('M')])

    def rf_fit(self, date, window, arm, prepared=None):
        pool, screen = model.ARMS[arm]
        if prepared is None:
            samples = [self._rf_training(d) for d in window['formation_date']]
            current = self.prepared.read(date, eligible_only=True)
        else:
            samples = [model._training_partition(prepared, self.labels, row) for _, row in window.iterrows()]
            current = prepared.read(date, eligible_only=True)
        training = pd.concat([sample[0] for sample in samples], ignore_index=True)
        selected, audit = self._admit(arm, date, pool, (part[1:] for part in samples))
        scores, _, importance = model._score_fit(training, current, selected, screen, self.settings)
        return scores, audit, importance.assign(formation_date=date, arm=arm)

    def _admit(self, arm, date, pool, counts):
        observed, applicable = np.asarray(list(counts)).sum(axis=0)
        factors, audit = model._admission_rows(arm, date, pool, observed, applicable,
                                               self.settings['minimum_training_factor_coverage'])
        if len(factors) < self.settings['minimum_admitted_factors']:
            raise ValueError(f'No admitted predictors for {arm} on {date.date()}.')
        return factors, audit

    def _make_comparator_month(self, date, features):
        if features is None:
            frame = self.prepared.read(date, eligible_only=True)
        elif callable(features):
            frame = features(date)
        else:
            frame = features.read(date, eligible_only=True)
        frame = frame.sort_values('ts_code').reset_index(drop=True)
        outcome = self.labels.read(date).sort_values('ts_code').reset_index(drop=True)
        if not frame[model.KEYS].astype(str).equals(outcome[model.KEYS].astype(str)):
            raise ValueError(f'Prepared and outcome keys differ for {date.date()}.')
        design = frame[model._columns(model.EXPANDED_IDS)].copy()
        design[list(model.EXPANDED_IDS)] = frame[list(model.EXPANDED_IDS)].rank(pct=True).sub(0.5)
        flags = [[f'{f}__{flag}' for f in model.EXPANDED_IDS] for flag in ('observed', 'applicable')]
        counts = tuple(frame[cols].sum().to_numpy() for cols in flags)
        return frame, design, outcome, counts

    @lru_cache(maxsize=33)
    def _comparator_month(self, date):
        return self._make_comparator_month(date, None)

    def _ridge_validation(self, arm, date, window, cohorts):
        criteria = {alpha: [] for alpha in RIDGE_ALPHAS}
        # Last six cohorts are six validation folds. Rebuild the coverage gate and
        # standardization from data available before each historical validation date.
        for j in range(len(window) - 6, len(window)):
            validation = window.iloc[j]['formation_date']
            train_indices = np.flatnonzero(window['label_available_at'].lt(validation).to_numpy()
                                            & window['formation_date'].lt(validation).to_numpy())
            train = [cohorts[i] for i in train_indices]
            admitted, _ = self._admit(arm, validation, model.EXPANDED_IDS, (c[3] for c in train))
            x, y = _training_arrays([c[:3] for c in train], admitted, ranks=True)
            _, design, outcomes, _ = cohorts[j]
            valid = outcomes['forward_return'].notna()
            dx = _select_design(design.loc[valid], admitted)
            realized = outcomes.loc[valid, 'forward_return'].reset_index(drop=True)
            for alpha in RIDGE_ALPHAS:
                offset, coeff = _ridge_fit(x, y, alpha)
                criteria[alpha].append(_rank_ic(pd.Series(offset + dx @ coeff), realized))
        means = {alpha: np.nanmean(values) for alpha, values in criteria.items()}
        if not all(np.isfinite(list(means.values()))):
            raise ValueError(f'Undefined causal ridge validation on {date.date()}.')
        return max(RIDGE_ALPHAS, key=means.get)

    def comparator(self, date, window, arm, features=None):
        load = self._comparator_month if features is None else lambda d: self._make_comparator_month(d, features)
        cohorts = [load(d) for d in window['formation_date']]
        return self._fit_comparator(date, window, arm, cohorts, load(date))

    def _fit_comparator(self, date, window, arm, cohorts, current):
        admitted, audit = self._admit(arm, date, model.EXPANDED_IDS, (c[3] for c in cohorts))
        frame, design, _, _ = current
        scores = frame[model.KEYS].copy()
        ridge = arm in (RIDGE_FIXED, RIDGE_CV)
        x, y = _training_arrays([c[:3] for c in cohorts], admitted, ranks=ridge, regression=arm == RF_REG)
        target = _select_design(design if ridge else frame, admitted)
        alpha = np.nan
        if ridge:
            with threadpool_limits(limits=1, user_api='blas'):
                alpha = 0.01 if arm == RIDGE_FIXED else self._ridge_validation(arm, date, window, cohorts)
                offset, coeff = _ridge_fit(x, y, alpha)
                predicted = offset + target @ coeff
            # The target builder accepts unit-interval scores. For Ridge, use a
            # monotone logit transform, preserving ranks and out-of-range predictions.
            from scipy.special import expit
            values = expit(predicted)
        elif arm == XGB:
            from xgboost import XGBClassifier
            estimator = XGBClassifier(max_depth=4, min_child_weight=50, subsample=0.8,
                                      colsample_bytree=0.5, learning_rate=0.05, n_estimators=300,
                                      reg_lambda=1.0, random_state=self.options['seed'], n_jobs=1,
                                      tree_method='hist', objective='binary:logistic', eval_metric='logloss')
            values = estimator.fit(x, y.astype(int)).predict_proba(target)[:, 1]
        elif arm == RF_REG:
            estimator = RandomForestRegressor(n_estimators=self.settings['n_trees_rf2'],
                                               max_depth=self.settings['max_depth'],
                                               min_samples_leaf=self.settings['min_samples_leaf'],
                                               max_features=self.settings['max_features'],
                                               random_state=self.options['seed'], n_jobs=1)
            values = estimator.fit(x, y).predict(target)
        else:
            raise KeyError(arm)
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise AssertionError(f'Invalid score for {arm} at {date.date()}.')
        return scores.assign(score=values), alpha, audit


def _rank_ic(left, right):
    return left.rank().corr(right.rank()) if len(left) >= 3 and left.nunique() >= 2 and right.nunique() >= 2 else np.nan


def _save_panel(directory, records, columns):
    paths, counts = {}, {}
    for date, frame in records:
        paths[date] = write_month_partition(directory, date, frame)
        counts[date] = len(frame)
    panel = MonthlyPanel(paths, counts, columns=columns)
    atomic_json(directory / 'manifest.json', panel.manifest())
    return panel


def _score_package_versions():
    versions = {name: version(name) for name in ('pandas', 'scipy', 'pyarrow', 'xgboost')}
    return {**versions, 'numpy': np.__version__, 'scikit-learn': sklearn.__version__}


def _require_archived_score_runtime(study, versions):
    pinned = _json(study.source / 'environment.json')['packages']
    differences = [f'{name} {versions[name]} (expected {pinned[name]})'
                   for name in ('numpy', 'scikit-learn') if versions[name] != pinned[name]]
    if differences:
        raise RuntimeError(
            'The exact archived RF parity check requires the original forecasting packages. '
            + ', '.join(differences)
            + '. Install the pinned versions from requirements.txt (kernel: Python (China A-Share ML)), restart the kernel, and run this notebook from the top.'
        )


def _prepare_score_directory(output):
    root = output / 'scores'
    marker = root / 'checkpoint_format.json'
    if not marker.is_file():
        if root.exists():
            archive = Path(mkdtemp(prefix='scores_before_kernel_fix_', dir=output))
            root.replace(archive / 'scores')
            print(f'Preserved scores from the earlier run in {archive.relative_to(output)}', flush=True)
        atomic_json(marker, {'format': 1})
    return root


def _score_fit_metadata(directory, date, identity):
    metadata_path = directory / f'month={date:%Y-%m}' / 'fit_checkpoint.json'
    score_path = metadata_path.with_name('part.parquet')
    if not metadata_path.is_file() or not score_path.is_file():
        return None
    try:
        saved = _json(metadata_path)
        if saved['identity'] != identity or saved['score_sha256'] != file_digest(score_path):
            return None
        admission = pd.DataFrame(saved['admission'])
        importance = pd.DataFrame(saved['importance'])
        for frame in (admission, importance):
            if not frame.empty:
                frame['formation_date'] = pd.to_datetime(frame['formation_date'])
        return score_path, saved['audit'], admission, importance
    except (KeyError, ValueError):
        return None


def _write_score_fit_metadata(path, identity, audit, admission, importance):
    def records(frame):
        return json.loads(frame.to_json(orient='records', date_format='iso', double_precision=15))

    atomic_json(path.with_name('fit_checkpoint.json'), {
        'identity': identity, 'score_sha256': file_digest(path), 'audit': audit,
        'admission': records(admission), 'importance': records(importance),
    })


def build_stock_scores(study):
    package_versions = _score_package_versions()
    _require_archived_score_runtime(study, package_versions)
    archives = {arm: _panel(study.source / 'models/predictions' / arm / 'manifest.json', workspace=study.context.workspace) for arm in model.ARMS}
    repaired_root = study.context.path('further_evaluation') / 'refit/repaired_scores'
    root = _prepare_score_directory(study.output)
    inputs = {date for window in study.windows.values() for date in window.formation_date}
    prepared_hashes = {date: file_digest(study.prepared.paths[date]) for date in inputs | set(study.windows)}
    label_hashes = {date: file_digest(study.labels.paths[date]) for date in inputs}
    implementation = ''.join(file_digest(path) for path in (
        Path(__file__), study.context.root / 'stock_selection/model.py',
        study.context.root / 'portfolio_execution/equity_simulator/core/models.py',
    )) + json.dumps(package_versions, sort_keys=True)
    results, audit_rows, admissions, importance = {}, [], [], []
    all_arms = (*model.ARMS, *COMPARATORS)
    # Exercise the screened archive parity before spending time on the other arms.
    for arm in (SCREENED, *(name for name in all_arms if name != SCREENED)):
        directory = root / arm
        paths, counts, resumed = {}, {}, 0
        print(f'Preparing 175 stock score partitions for {arm}', flush=True)
        for date, window in study.windows.items():
            audit = {'arm': arm, 'formation_date': date.date().isoformat(),
                     'latest_training_label_available_at': str(window.label_available_at.max()),
                     'training_formations': ','.join(window.formation_date.dt.strftime('%Y-%m-%d')),
                     'ridge_alpha': None, 'screened_repair_max_abs_diff': None}
            if arm in archives and date not in study.repair_dates:
                paths[date] = archives[arm].paths[date]
                count = archives[arm].row_counts[date]
                if count <= 0:
                    raise AssertionError(f'Missing archived scores for {arm} at {date.date()}.')
                counts[date] = count
                audit_rows.append({**audit, 'origin': 'cached_non_outage', 'scored_stocks': count})
                continue

            fingerprint = model._training_fingerprint(window, date, prepared_hashes, label_hashes, study.settings)
            parity_path = repaired_root / f'month={date:%Y-%m}' / 'part.parquet'
            baseline_hash = file_digest(parity_path) if arm == SCREENED else ''
            identity = sha256((implementation + arm + fingerprint + baseline_hash).encode()).hexdigest()
            checkpoint = _score_fit_metadata(directory, date, identity)
            if checkpoint is None:
                imp = pd.DataFrame()
                if arm in archives:
                    with threadpool_limits(limits=1):
                        scores, admission, imp = study.rf_fit(date, window, arm)
                    audit['origin'] = 'repaired_outage'
                else:
                    scores, alpha, admission = study.comparator(date, window, arm)
                    audit['origin'] = 'causal_refit'
                    audit['ridge_alpha'] = float(alpha) if np.isfinite(alpha) else None
                if arm == SCREENED:
                    baseline = pd.read_parquet(parity_path).sort_values('ts_code', ignore_index=True)
                    actual = scores.sort_values('ts_code', ignore_index=True)
                    pd.testing.assert_frame_equal(actual[model.KEYS], baseline[model.KEYS], check_dtype=False)
                    parity = float(actual.score.sub(baseline.score).abs().max())
                    if not np.isfinite(parity) or parity >= 1e-12:
                        raise AssertionError(f'Repaired screened RF score mismatch on {date.date()}: {parity}')
                    audit['screened_repair_max_abs_diff'] = parity
                if not len(scores) or not scores.formation_date.eq(date).all():
                    raise AssertionError(f'Missing current scores for {arm} at {date.date()}.')
                audit['scored_stocks'] = len(scores)
                path = write_month_partition(directory, date, scores[model.SCORE_COLUMNS])
                _write_score_fit_metadata(path, identity, audit, admission, imp)
            else:
                path, audit, admission, imp = checkpoint
                resumed += 1
            paths[date], counts[date] = path, audit['scored_stocks']
            audit_rows.append(audit)
            admissions.append(admission)
            if not imp.empty:
                importance.append(imp)
        panel = MonthlyPanel(paths, counts, columns=model.SCORE_COLUMNS)
        atomic_json(directory / 'manifest.json', panel.manifest())
        results[arm] = panel
        if resumed:
            print(f'{arm}: reused {resumed} verified fit checkpoints', flush=True)
    pd.DataFrame(audit_rows).to_csv(study.output / 'fit_audit.csv', index=False)
    pd.concat(admissions, ignore_index=True).to_parquet(study.output / 'refit_admission.parquet', index=False)
    pd.concat(importance, ignore_index=True).to_parquet(study.output / 'repaired_rf1_importance.parquet', index=False)
    return {arm: results[arm] for arm in all_arms}


def build_stock_books(study, scores=None):
    scores = scores or {arm: study.read_scores(arm) for arm in (*model.ARMS, *COMPARATORS)}
    paths, counts, style_pairs, universe_rows = {}, {}, [], []
    calendar = study.market['calendar']
    screen_cache = {}
    for date in study.windows:
        relevant = study.raw.read(date, [*model.KEYS, *STYLES], eligible_only=True)
        if not relevant.adv_cny.ge(study.options['broad_adv_cny'] - 1e-9).all():
            raise AssertionError(f'Frozen Broad formation violates the ADV floor at {date.date()}.')
        liquid = relevant.sort_values(['adv_cny', 'ts_code'], ascending=[False, True]).head((len(relevant) + 1) // 2)
        screen_cache[date] = frozenset(liquid.ts_code)
        for universe, candidates in zip(UNIVERSES, (relevant, liquid), strict=True):
            arm_key = f'{universe}_{STYLE}'
            execution = calendar[calendar.get_loc(date) + 1]
            ranked = scores[SCREENED].read(date)
            ranked = ranked[ranked.ts_code.isin(candidates.ts_code)].sort_values(['score', 'ts_code'], ascending=[False, True])
            if len(ranked) != len(candidates):
                raise AssertionError(f'Forecasts and {universe} candidates disagree on {date.date()}.')
            target = portfolio._select_targets(ranked, date, execution, study.options['target_holdings'],
                                               study.options['industry_count_cap'])
            matched_scores, pairs = _match_styles(candidates, target, date)
            style_pairs.append(pairs.assign(universe=universe))
            style_folder = STYLE if universe == 'BROAD' else arm_key
            path = write_month_partition(study.output / 'scores' / style_folder, date, matched_scores[model.SCORE_COLUMNS])
            paths.setdefault(arm_key, {})[date] = path
            counts.setdefault(arm_key, {})[date] = len(matched_scores)
            universe_rows.append({'formation_date': date, 'year': date.year, 'universe': universe,
                                  'eligible': len(candidates), 'median_adv_cny': candidates.adv_cny.median()})
    all_scores = {}
    for arm, panel in scores.items():
        all_scores[f'BROAD_{arm}'] = panel
        def liquid_records():
            for date in panel.months:
                month = panel.read(date)
                yield date, month.loc[month.ts_code.isin(screen_cache[date])]
        key = f'LIQUID_HALF_{arm}'
        all_scores[key] = _save_panel(study.output / 'scores' / key, liquid_records(), model.SCORE_COLUMNS)
    for key in paths:
        panel = MonthlyPanel(paths[key], counts[key], model.SCORE_COLUMNS)
        all_scores[key] = panel
        directory = STYLE if key == f'BROAD_{STYLE}' else key
        atomic_json(study.output / 'scores' / directory / 'manifest.json', panel.manifest())
    books = portfolio.build_targets(all_scores, study.market, study.config, study.output)
    pd.concat(style_pairs, ignore_index=True).to_parquet(study.output / 'style_pairs.parquet', index=False)
    sizes = pd.DataFrame(universe_rows)
    sizes.to_csv(study.output / 'universe_summary_monthly.csv', index=False)
    sizes.groupby(['year', 'universe'], as_index=False).agg(
        formations=('formation_date', 'count'), mean_eligible=('eligible', 'mean'),
        median_adv_cny=('median_adv_cny', 'median'),
    ).to_csv(study.output / 'universe_summary_annual.csv', index=False)
    for key, book in books.items():
        schedule = book['schedule']
        if not schedule.target_stocks.eq(study.options['target_holdings']).all():
            raise AssertionError(f'Option A book underfilled: {key}.')
        if not schedule.max_names_per_industry.eq(study.options['industry_count_cap']).all():
            raise AssertionError(f'Industry cap changed for {key}.')
    return all_scores, books


def _universe_arm(key):
    universe = 'LIQUID_HALF' if key.startswith('LIQUID_HALF_') else 'BROAD'
    return universe, key.removeprefix(f'{universe}_')


def forecast_metrics(scores, outcome, targets, *, style=False):
    joined = scores.merge(outcome, on=model.KEYS, how='inner', validate='one_to_one')
    if joined.empty:
        return {}
    picked = joined.loc[joined.ts_code.isin(targets.ts_code)]
    base = {'resolved_stocks': len(joined), 'gross_target_return': picked.forward_return.mean(),
            'gross_universe_return': joined.forward_return.mean(), 'target_outcome_coverage': len(picked) / len(targets)}
    base['top120_gross_excess'] = base['gross_target_return'] - base['gross_universe_return']
    if style:
        return base
    by_industry = [(len(g), _rank_ic(g.score, g.forward_return)) for _, g in joined.groupby('index_code', observed=True)]
    valid_industry = [(n, ic) for n, ic in by_industry if np.isfinite(ic)]
    counts, ic = zip(*valid_industry) if valid_industry else ([], [])
    label = joined.label.notna()
    tails = joined.loc[label]
    ordered = joined.sort_values(['score', 'ts_code'], ascending=[False, True], kind='stable')
    decile = {name: ordered.loc[index, 'forward_return'].mean()
              for name, index in zip(reversed(DECILES), np.array_split(ordered.index.to_numpy(), len(DECILES)))
              if len(index)}
    n_top = int(np.floor(0.30 * len(ordered)))
    return {
        **base, 'rank_ic': _rank_ic(joined.score, joined.forward_return),
        'within_industry_rank_ic_equal': np.mean(ic) if len(ic) else np.nan,
        'within_industry_rank_ic_stock_weighted': np.average(ic, weights=counts) if len(ic) else np.nan,
        'tail_auc': roc_auc_score(tails.label.astype(int), tails.score) if tails.label.nunique() == 2 else np.nan,
        'extreme_label_stocks': len(tails), 'd10_minus_d1': decile.get('d10', np.nan) - decile.get('d1', np.nan),
        'top30_minus_rest': (ordered.forward_return.iloc[:n_top].mean() - ordered.forward_return.iloc[n_top:].mean()
                             if n_top else np.nan),
        **decile,
    }


def build_forecast_reports(study, all_scores, books):
    main_cutoff = pd.Timestamp(study.options['funded_end']) + pd.Timedelta(hours=16)
    rows, diagnostics, exposures = [], [], []
    for i, date in enumerate(study.windows):
        outcomes = study.outcomes.read(date, [*model.KEYS, 'forward_return', 'label', 'label_available_at',
                                             'target_exit_at', 'return_status'])
        resolved = outcomes.forward_return.notna() & outcomes.label_available_at.ge(outcomes.target_exit_at)
        main = outcomes.loc[resolved & outcomes.label_available_at.le(main_cutoff)]
        archived_complete = outcomes.loc[resolved]
        raw = study.raw.read(date, [*model.KEYS, *STYLES], eligible_only=True)
        for key, panel in all_scores.items():
            universe, arm = _universe_arm(key)
            scores = panel.read(date)
            target = books[key]['targets'].read(date)
            base = {'universe': universe, 'arm': arm, 'formation_date': date, 'scored_stocks': len(scores),
                    'complete_funded_horizon': not main.empty}
            stats = forecast_metrics(scores, main, target, style=arm == STYLE)
            rows.append({**base, **stats})
            if arm != STYLE:
                for diagnostic, observed in (
                    ('resolved', archived_complete),
                    ('exact_open', archived_complete.loc[archived_complete.return_status.eq('exact_adjusted_open_proxy')]),
                ):
                    result = forecast_metrics(scores, observed, target)
                    for d, col in enumerate(DECILES, 1):
                        diagnostics.append({**base, 'sample': diagnostic, 'decile': d, 'mean_return': result.get(col, np.nan)})
            selected = target.merge(raw, on=model.KEYS, validate='one_to_one')
            exposures.append({**base, 'target_stocks': len(target), 'target_industries': target.index_code.nunique(),
                              'largest_industry_weight': target.groupby('index_code').target_weight.sum().max(),
                              'median_adv_cny': selected.adv_cny.median(),
                              **{f'mean_{label}': selected[field].mean() for field, label in STYLES.items()}})
        if i % 24 == 0:
            print(f'Forecast reports through {date.date()}', flush=True)
    forecasts = pd.DataFrame(rows)
    forecasts.to_csv(study.output / 'forecast_monthly.csv', index=False)
    forecasts.groupby(['universe', 'arm'], as_index=False).agg(
        score_formations=('scored_stocks', 'count'), evaluated_formations=('rank_ic', 'count'),
        auc_formations=('tail_auc', 'count'), mean_rank_ic=('rank_ic', 'mean'),
        rank_ic_hac_t=('rank_ic', lambda values: newey_west_tstat(values, lags=6)[2]),
        rank_ic_hac_p=('rank_ic', lambda values: newey_west_tstat(values, lags=6)[3]),
        mean_within_industry_rank_ic_equal=('within_industry_rank_ic_equal', 'mean'),
        mean_within_industry_rank_ic_stock_weighted=('within_industry_rank_ic_stock_weighted', 'mean'),
        mean_tail_auc=('tail_auc', 'mean'), mean_top30_minus_rest=('top30_minus_rest', 'mean'),
        mean_d10_minus_d1=('d10_minus_d1', 'mean'), mean_top120_gross_excess=('top120_gross_excess', 'mean'),
    ).to_csv(study.output / 'forecast_summary.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(study.output / 'score_deciles.csv', index=False)
    pd.DataFrame(exposures).to_csv(study.output / 'target_exposure_summary.csv', index=False)
    archived = pd.read_csv(study.source / 'evaluation/predictive_by_formation.csv', parse_dates=['formation_date'])
    archive = archived.loc[archived.arm.eq(SCREENED) & archived.scored_stocks.gt(0)]
    joined = archive.merge(forecasts.loc[forecasts.arm.eq(SCREENED) & forecasts.universe.eq('BROAD')],
                           on='formation_date', suffixes=('_archived', '_option_a'), validate='one_to_one')
    joined['archive_excluded_reason'] = np.select(
        [~joined.complete_horizon, joined.rank_ic_archived.notna() & joined.extreme_label_auc.isna()],
        ['outcome_after_funded_cutoff', 'cohort_gate_suppressed_binary_tails'], default='included',
    )
    repaired = forecasts.loc[forecasts.universe.eq('BROAD') & forecasts.arm.eq(SCREENED)]
    counts = (archive.rank_ic.count(), archive.extreme_label_auc.count(), repaired.scored_stocks.count(),
              repaired.rank_ic.count(), repaired.tail_auc.count())
    if counts != (150, 149, 175, 174, 173):
        raise AssertionError(f'Unexpected AUC and Rank IC coverage under frozen labels: {counts}.')
    joined.to_csv(study.output / 'forecast_coverage_audit.csv', index=False)
    return forecasts


def _verify_stamp_duty(daily):
    sell = daily.loc[daily.sold_notional_cny.gt(0)]
    expected = np.where(sell.trade_date.lt(pd.Timestamp('2023-08-28')), 0.001, 0.0005)
    if not np.allclose(sell.tax_cny.div(sell.sold_notional_cny), expected, atol=1e-12, rtol=0):
        raise AssertionError('Daily sell stamp duty disagrees with the dated statutory schedule.')
    if daily.loc[daily.sold_notional_cny.eq(0), 'tax_cny'].abs().gt(1e-9).any():
        raise AssertionError('Buy-only sessions paid stamp duty.')


def run_funded_books(study, books):
    outputs = study.replay(books, study.output)
    root = study.output / 'daily'
    root.mkdir(exist_ok=True)
    summary, monthly = [], []
    for key, result in outputs.items():
        daily = result['daily']
        _verify_stamp_duty(daily)
        daily.to_parquet(root / f'{key}.parquet', index=False)
        universe, arm = _universe_arm(key)
        summary.append(study.summarize_funded(daily, universe, arm))
        dates = daily.trade_date.dt.to_period('M')
        mmf = mmf_returns(study.wealth, daily.trade_date).to_numpy()
        months = daily.assign(month=dates.astype(str), mmf_return=mmf).groupby('month', as_index=False).agg(
            net_return=('net_return', lambda x: (1 + x).prod() - 1),
            gross_return=('gross_addback_return', lambda x: (1 + x).prod() - 1),
            mmf_return=('mmf_return', lambda x: (1 + x).prod() - 1 if x.notna().all() else np.nan),
            sessions=('trade_date', 'count'),
        )
        months['complete_month'] = months['month'].ne(pd.Timestamp(study.options['funded_end']).strftime('%Y-%m'))
        monthly.append(months.assign(universe=universe, arm=arm))
    template = next(iter(outputs.values()))['daily']['trade_date']
    benchmark = study.benchmark['market_return'].reindex(template).reset_index(drop=True)
    benchmark_daily = pd.DataFrame({'trade_date': template, 'net_return': benchmark, 'gross_addback_return': benchmark,
                                    'nav': (1.0 + benchmark).cumprod(), 'cash_weight': 0.0})
    report_daily = benchmark_daily.assign(turnover_one_way=np.nan, stock_count=np.nan, unfilled_buy_count=np.nan,
                                         unfilled_sell_count=np.nan, costs_cash=np.nan, tax_cny=np.nan)
    for universe in UNIVERSES:
        benchmark_daily.to_parquet(root / f'{universe}_CSI_ALL_SHARE.parquet', index=False)
        summary.append(study.summarize_funded(report_daily, universe, 'CSI_ALL_SHARE'))
    pd.DataFrame(summary).to_csv(study.output / 'funded_summary.csv', index=False)
    pd.concat(monthly, ignore_index=True).to_csv(study.output / 'funded_monthly.csv', index=False)
    return outputs


def reconcile_stock_archive(study, books, funded):
    root = study.output / 'reconciliation'
    archived = {arm: _panel(study.source / 'models/predictions' / arm / 'manifest.json') for arm in model.ARMS}
    archive_dir = root / 'archived_no_tax'
    archive_cfg = study.cost_config(stamp_duty=False, output=archive_dir)
    archived_books = portfolio.build_targets(archived, study.market, archive_cfg, archive_dir)
    archive_replay = study.replay(archived_books, archive_dir, archive_cfg)
    continuous_dir = root / 'continuous_no_tax'
    continuous_cfg = study.cost_config(stamp_duty=False, output=continuous_dir)
    continuous_replay = study.replay({arm: books[f'BROAD_{arm}'] for arm in model.ARMS}, continuous_dir, continuous_cfg)
    reports = []
    for arm in model.ARMS:
        frozen = pd.read_parquet(study.source / 'portfolios' / arm / 'daily.parquet')
        legacy = archive_replay[arm]['daily']
        pd.testing.assert_series_equal(frozen.trade_date, legacy.trade_date)
        for column in ('net_return', 'nav', 'turnover_one_way', 'cash_weight'):
            np.testing.assert_allclose(frozen[column], legacy[column], rtol=1e-10, atol=1e-12,
                                       err_msg=f'Archived zero-tax parity failed for {arm} {column}')
        metrics = {}
        for policy, data in (('archived_no_tax', legacy), ('continuous_no_tax', continuous_replay[arm]['daily']),
                             ('option_a', funded[f'BROAD_{arm}']['daily'])):
            metrics[policy] = study.summarize_funded(data, 'BROAD', arm)
        for policy, stats in metrics.items():
            archived_stats = metrics['archived_no_tax']
            reports.append({'policy': policy, **stats, 'delta_net_cagr': stats['net_cagr'] - archived_stats['net_cagr'],
                            'delta_excess_sharpe': stats['excess_sharpe'] - archived_stats['excess_sharpe'],
                            'delta_max_drawdown': stats['max_drawdown'] - archived_stats['max_drawdown']})
    result = pd.DataFrame(reports)
    result.to_csv(study.output / 'option_a_vs_archived_reconciliation.csv', index=False)
    return result


def finish_stock_manifest(study):
    pinned = [study.source / 'config.json', study.source / 'models/refit_audit.csv', study.source / 'benchmark.parquet',
              study.context.path('mmf_wealth'), study.context.path('cost_schedule')]
    atomic_json(study.output / 'run_manifest.json', {
        'policy': 'option_a', 'formations': len(study.windows), 'cached_rf_formations': 151, 'repaired_rf_formations': 24,
        'stock_source': str(study.source), 'dated_cost_schedule': str(study.context.path('cost_schedule')),
        'funded_end': study.options['funded_end'], 'seed': study.options['seed'], 'universes': list(UNIVERSES),
        'score_package_versions': _score_package_versions(),
        'arms': [*model.ARMS, *COMPARATORS, STYLE], 'files_sha256': {str(p): file_digest(p) for p in pinned},
        'auc_coverage': {'archived': 149, 'option_a': 173, 'forecast_formations_option_a': 175,
                         'funded_cutoff_evaluated_option_a': 174, 'preserved_cohort_labels': True},
        'excess_sharpe_sample': 'Stock sessions with two observable adjacent ChinaAMC MMF marks.',
    })
