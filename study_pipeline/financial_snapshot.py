# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Frozen F42–F54 financial formulas and release-state machinery.

The pure definitions below are transcribed from the archived feature run
rf54_revision.ipynb (20261115T155655Z_f1da5d). Notebook I/O and cache orchestration
are excluded. Stage 5 changes filing availability while retaining these formulas.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
NEW_FINANCIAL_IDS = tuple(f"F{i:02d}" for i in range(42, 55))
INDUSTRIAL_ONLY_NEW = {42, 43, 44, 46, 48, 50, 51, 52, 53, 54}


class _MissingComponent(Exception):
    def __init__(self, reason='missing_component'):
        super().__init__(reason)
        self.reason = reason


class _InvalidComponent(Exception):
    def __init__(self, reason, records):
        super().__init__(reason)
        self.reason = reason
        self.records = list(records)


def _records(components, company_type):
    records = []
    seen = set()
    for component in components:
        for record in component[1]:
            key = (record['source_file'], int(record['source_row']))
            if key not in seen:
                seen.add(key)
                records.append(record)
    if any(str(record.get('comp_type', 'UNKNOWN')) != company_type or
           str(record.get('report_type', '1')) != '1' for record in records):
        raise _MissingComponent('inconsistent_vintage')
    return records


def _stock(states, table, field, quarter):
    record = states[table].get(quarter)
    if record is None:
        raise _MissingComponent()
    if record.get(f'{field}__source_conflict', False):
        raise _InvalidComponent('inconsistent_vintage', [record])
    value = record.get(field, np.nan)
    if not pd.isna(value) and np.isfinite(value):
        return float(value), [record]
    raise _MissingComponent('rd_not_disclosed' if field == 'rd_exp' else 'missing_component')


def _ttm(states, table, field, quarter):
    periods = [quarter]
    if quarter.quarter != 4:
        periods = [pd.Period(year=quarter.year - 1, quarter=4, freq='Q-DEC'), quarter, quarter - 4]
    if any(period not in states[table] for period in periods):
        raise _MissingComponent()
    components = [_stock(states, table, field, period) for period in periods]
    records = [component[1][0] for component in components]
    values = [component[0] for component in components]
    is_capex = field == 'c_pay_acq_const_fiolta'
    if is_capex and any(amount < 0 for amount in values):
        raise _InvalidComponent('negative_capex_source_value', records)
    value = values[0] if quarter.quarter == 4 else values[0] + values[1] - values[2]
    if not np.isfinite(value):
        raise _InvalidComponent('nonfinite_component', records)
    if is_capex and value < 0:
        raise _InvalidComponent('negative_capex_ttm', records)
    return float(value), records


def _average_balance(states, field, quarter):
    current = _stock(states, 'balancesheet', field, quarter)
    prior = _stock(states, 'balancesheet', field, quarter - 4)
    records = current[1] + prior[1]
    if current[0] <= 0 or prior[0] <= 0:
        raise _InvalidComponent('denominator_guard', records)
    return (current[0] + prior[0]) / 2, records


def _ratio(numerator, denominator, records, positive=True):
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        raise _InvalidComponent('nonfinite_component', records)
    if (denominator <= 0) if positive else (abs(denominator) <= 1):
        raise _InvalidComponent('denominator_guard', records)
    return numerator / denominator


def _growth(current, prior, records, signed=False, floor=1.0):
    if signed:
        if not np.isfinite(prior) or abs(prior) <= floor:
            raise _InvalidComponent('denominator_guard', records)
        return (current - prior) / abs(prior)
    return _ratio(current, prior, records) - 1


def _roe(states, quarter):
    profit = _ttm(states, 'income', 'n_income_attr_p', quarter)
    equity = _average_balance(states, 'total_hldr_eqy_exc_min_int', quarter)
    records = profit[1] + equity[1]
    return _ratio(profit[0], equity[0], records), records


def _gross_margin(states, quarter):
    revenue = _ttm(states, 'income', 'revenue', quarter)
    cost = _ttm(states, 'income', 'oper_cost', quarter)
    records = revenue[1] + cost[1]
    return _ratio(revenue[0] - cost[0], revenue[0], records), records


def _asset_turnover(states, quarter):
    revenue = _ttm(states, 'income', 'revenue', quarter)
    assets = _average_balance(states, 'total_assets', quarter)
    records = revenue[1] + assets[1]
    return _ratio(revenue[0], assets[0], records), records


def _signed_yoy(states, table, field, quarter, floor):
    current = _ttm(states, table, field, quarter)
    prior = _ttm(states, table, field, quarter - 4)
    records = current[1] + prior[1]
    return _growth(current[0], prior[0], records, signed=True, floor=floor), records


def _evaluate_new(identifier, states, quarter, company_type, floor):
    if identifier in {44, 45, 46}:
        table_field = {
            44: ('income', 'revenue'), 45: ('income', 'n_income_attr_p'),
            46: ('cashflow', 'n_cashflow_act')}[identifier]
        table, field = table_field
        if identifier == 44:
            current = _ttm(states, table, field, quarter)
            prior = _ttm(states, table, field, quarter - 4)
            lag = _ttm(states, table, field, quarter - 1)
            lag_prior = _ttm(states, table, field, quarter - 5)
            records_now = current[1] + prior[1]
            records_lag = lag[1] + lag_prior[1]
            yoy_now = _growth(current[0], prior[0], records_now)
            yoy_lag = _growth(lag[0], lag_prior[0], records_lag)
        else:
            yoy_now, records_now = _signed_yoy(states, table, field, quarter, floor)
            yoy_lag, records_lag = _signed_yoy(states, table, field, quarter - 1, floor)
        components = [(yoy_now, records_now), (yoy_lag, records_lag)]
        records = _records(components, company_type)
        return yoy_now - yoy_lag, records
    if identifier == 47:
        current = _roe(states, quarter)
        previous = _roe(states, quarter - 1)
        records = _records([current, previous], company_type)
        return current[0] - previous[0], records
    if identifier == 48:
        current = _gross_margin(states, quarter)
        previous = _gross_margin(states, quarter - 1)
        records = _records([current, previous], company_type)
        return current[0] - previous[0], records
    if identifier in {49, 50}:
        helper = _roe if identifier == 49 else _gross_margin
        try:
            observations = [helper(states, quarter - offset) for offset in range(8)]
        except _MissingComponent as exc:
            raise _MissingComponent('insufficient_consecutive_history') from exc
        records = _records(observations, company_type)
        values = np.array([item[0] for item in observations], dtype=float)
        if len(values) != 8 or not np.isfinite(values).all():
            raise _InvalidComponent('insufficient_consecutive_history', records)
        return float(np.std(values, ddof=1)), records
    if identifier == 52:
        rd = _ttm(states, 'income', 'rd_exp', quarter)
        revenue = _ttm(states, 'income', 'revenue', quarter)
        records = _records([rd, revenue], company_type)
        return _ratio(rd[0], revenue[0], records), records
    if identifier == 53:
        current = _asset_turnover(states, quarter)
        previous = _asset_turnover(states, quarter - 1)
        records = _records([current, previous], company_type)
        return current[0] - previous[0], records
    if identifier == 54:
        sales_now = _ttm(states, 'income', 'revenue', quarter)
        sales_prior = _ttm(states, 'income', 'revenue', quarter - 4)
        assets_now = _stock(states, 'balancesheet', 'total_assets', quarter)
        assets_prior = _stock(states, 'balancesheet', 'total_assets', quarter - 4)
        sales_records = sales_now[1] + sales_prior[1]
        asset_records = assets_now[1] + assets_prior[1]
        sales_growth = _growth(sales_now[0], sales_prior[0], sales_records)
        asset_growth = _growth(assets_now[0], assets_prior[0], asset_records)
        records = _records([(sales_growth, sales_records), (asset_growth, asset_records)], company_type)
        return sales_growth - asset_growth, records
    raise ValueError(identifier)


def _family_ratio(numerator, read_denominator, company_type):
    value, numerator_records = numerator
    try:
        denominator = read_denominator()
        records = _records([numerator, denominator], company_type)
        return _ratio(value, denominator[0], records), None, records
    except _MissingComponent as exc:
        return np.nan, exc.reason, numerator_records
    except _InvalidComponent as exc:
        return np.nan, exc.reason, numerator_records + exc.records


def _evaluate_fcf_family(states, quarter, company_type):
    capex = _ttm(states, 'cashflow', 'c_pay_acq_const_fiolta', quarter)
    capex_records = _records([capex], company_type)
    try:
        ocf = _ttm(states, 'cashflow', 'n_cashflow_act', quarter)
        fcf_records = _records([capex, ocf], company_type)
        fcf = (ocf[0] - capex[0], fcf_records)
        result = {
            42: (fcf[0], None, fcf_records),
            43: _family_ratio(fcf, lambda: _ttm(states, 'income', 'revenue', quarter), company_type),
        }
    except _MissingComponent as exc:
        result = {identifier: (np.nan, exc.reason, capex_records) for identifier in (42, 43)}
    except _InvalidComponent as exc:
        result = {identifier: (np.nan, exc.reason, capex_records + exc.records) for identifier in (42, 43)}
    result[51] = _family_ratio(capex, lambda: _average_balance(states, 'total_assets', quarter), company_type)
    return result


def _source_ids(records):
    values = []
    for record in records:
        source = Path(record['source_file'])
        try:
            source = source.relative_to(WORKSPACE)
        except ValueError:
            pass
        values.append(f'{source}#{int(record["source_row"])}')
    return ';'.join(dict.fromkeys(values))


def _empty_new_snapshot():
    n = len(NEW_FINANCIAL_IDS)
    values = np.full(n, np.nan)
    applicable = np.ones(n, dtype=bool)
    anchors = np.full(n, np.datetime64('NaT'), dtype='datetime64[ns]')
    availability = anchors.copy()
    reasons = np.full(n, 'not_yet_released', dtype=object)
    source_ids = np.full(n, '', dtype=object)
    return values, applicable, anchors, availability, reasons, source_ids


def _new_snapshot(states, date, cfg):
    values, applicable, anchors, availability, reasons, source_ids = _empty_new_snapshot()
    all_records = [record for state in states.values() for record in state.values()]
    current_records = [record for record in all_records if record['end_date'] <= date]
    company_type = 'UNKNOWN'
    type_reason = 'unknown_company_type'
    if current_records:
        newest_end = max(record['end_date'] for record in current_records)
        latest_types = {str(record.get('comp_type', 'UNKNOWN')) for record in current_records
                        if record['end_date'] == newest_end}
        if len(latest_types) == 1:
            company_type = next(iter(latest_types))
        elif len(latest_types) > 1:
            type_reason = 'inconsistent_vintage'
    quarters = sorted(set(quarter for state in states.values() for quarter in state), reverse=True)
    max_age = int(cfg['accounting'].get('max_fiscal_period_age_calendar_days', 550))
    floor = float(cfg['accounting'].get('growth_denominator_floor_cny', 1.0))
    positions = {int(feature[1:]): index for index, feature in enumerate(NEW_FINANCIAL_IDS)}
    industrial = company_type == '1'
    structurally_unavailable = company_type in {'2', '3', '4'}
    for identifier in INDUSTRIAL_ONLY_NEW:
        if structurally_unavailable:
            index = positions[identifier]
            applicable[index] = False
            reasons[index] = 'not_applicable'
        elif not industrial and current_records:
            reasons[positions[identifier]] = type_reason
    pending = [identifier for identifier in [44, 45, 46, 47, 48, 49, 50, 52, 53, 54]
               if industrial or identifier not in INDUSTRIAL_ONLY_NEW]
    family_ids = (42, 43, 51)
    family_resolved = not industrial
    for quarter in quarters:
        period_end = quarter.end_time.normalize()
        if period_end > date:
            continue
        if (date - period_end).days > max_age:
            break
        if not family_resolved:
            try:
                family = _evaluate_fcf_family(states, quarter, company_type)
            except _MissingComponent as exc:
                for identifier in family_ids:
                    index = positions[identifier]
                    if reasons[index] in {'not_yet_released', 'missing_component'}:
                        reasons[index] = exc.reason
            except _InvalidComponent as exc:
                family = {identifier: (np.nan, exc.reason, exc.records) for identifier in family_ids}
                family_resolved = True
            else:
                family_resolved = True
            if family_resolved:
                for identifier, (value, error, records) in family.items():
                    index = positions[identifier]
                    anchors[index] = period_end
                    availability[index] = max(record['available_at'] for record in records)
                    source_ids[index] = _source_ids(records)
                    if error is not None:
                        reasons[index] = error
                    elif np.isfinite(value):
                        values[index] = value
                        reasons[index] = ''
                    else:
                        reasons[index] = 'nonfinite_result'
        for identifier in pending.copy():
            index = positions[identifier]
            try:
                value, records = _evaluate_new(identifier, states, quarter, company_type, floor)
            except _MissingComponent as exc:
                if reasons[index] in {'not_yet_released', 'missing_component'}:
                    reasons[index] = exc.reason
                continue
            except _InvalidComponent as exc:
                value, records, error = np.nan, exc.records, exc.reason
            else:
                error = None
            pending.remove(identifier)
            anchors[index] = period_end
            availability[index] = max(record['available_at'] for record in records)
            source_ids[index] = _source_ids(records)
            if error is not None:
                reasons[index] = error
            elif np.isfinite(value):
                values[index] = value
                reasons[index] = ''
            else:
                reasons[index] = 'nonfinite_result'
        if family_resolved and not pending:
            break
    if current_records and (date - newest_end).days > max_age:
        reasons[applicable & pd.isna(anchors)] = 'stale_report'
    future_ends = [record['end_date'] for record in all_records if record['end_date'] > date]
    next_fiscal_activation = min(future_ends) if future_ends else pd.NaT
    return values, applicable, anchors, availability, reasons, source_ids, company_type, next_fiscal_activation


def _ingest_disclosures(streams, pointers, states, date):
    changed = False
    for table, stream in streams.items():
        pointer = pointers[table]
        while pointer < len(stream) and stream[pointer]['available_at'] <= date:
            record = stream[pointer]
            quarter = record['end_date'].to_period('Q-DEC')
            previous = states[table].get(quarter)
            if previous is not None and previous['available_at'] == record['available_at']:
                previous_disclosure = previous.get('disclosure_date', pd.NaT)
                current_disclosure = record.get('disclosure_date', pd.NaT)
                if pd.isna(previous_disclosure) or pd.isna(current_disclosure) or current_disclosure <= previous_disclosure:
                    raise ValueError(f'Unordered simultaneous financial releases for {table}, {record.get("ts_code")}, {quarter}')
            states[table][quarter] = record
            pointer += 1
            changed = True
        pointers[table] = pointer
    return changed


def _new_financial_block(panel, positions, data, cfg, table_groups, heartbeat_seconds):
    n = len(positions)
    count = len(NEW_FINANCIAL_IDS)
    values = np.full((n, count), np.nan)
    applicable = np.ones((n, count), dtype=bool)
    anchors = np.full((n, count), np.datetime64('NaT'), dtype='datetime64[ns]')
    availability = anchors.copy()
    reasons = np.full((n, count), 'not_yet_released', dtype=object)
    source_ids = np.full((n, count), '', dtype=object)
    base = panel.loc[positions, ['formation_date', 'ts_code', 'market_cap_cny']].reset_index(drop=True)
    max_age = int(cfg['accounting'].get('max_fiscal_period_age_calendar_days', 550))
    last_heartbeat = time.perf_counter()
    for code, local_positions in base.groupby('ts_code', sort=False).indices.items():
        states = {table: {} for table in data['financials']}
        pointers = {table: 0 for table in states}
        streams = {}
        for table, records in data['financials'].items():
            index = table_groups[table].get(code, [])
            sort_columns = ['available_at', 'end_date']
            if 'disclosure_date' in records:
                sort_columns.append('disclosure_date')
            streams[table] = (records.iloc[index].dropna(subset=['available_at']).sort_values(sort_columns).to_dict('records')
                              if len(index) else [])
        snapshot = None
        next_fiscal_activation = pd.NaT
        for position in sorted(local_positions, key=lambda item: base.at[item, 'formation_date']):
            date = base.at[position, 'formation_date']
            changed = snapshot is None or (pd.notna(next_fiscal_activation) and next_fiscal_activation <= date)
            changed = _ingest_disclosures(streams, pointers, states, date) or changed
            if changed:
                snapshot = _new_snapshot(states, date, cfg)
            current, applies, periods, disclosed, missing, sources, company_type, next_fiscal_activation = snapshot
            values[position] = current
            applicable[position] = applies
            anchors[position] = periods
            availability[position] = disclosed
            reasons[position] = missing
            source_ids[position] = sources
            too_old = (np.datetime64(date, 'ns') - periods) > np.timedelta64(max_age, 'D')
            values[position, too_old] = np.nan
            anchors[position, too_old] = np.datetime64('NaT')
            availability[position, too_old] = np.datetime64('NaT')
            reasons[position, too_old] = 'stale_report'
            source_ids[position, too_old] = ''
            fcf_index = NEW_FINANCIAL_IDS.index('F42')
            numerator = values[position, fcf_index]
            market_cap = base.at[position, 'market_cap_cny']
            if np.isfinite(numerator):
                if np.isfinite(market_cap) and market_cap > 0:
                    value = numerator / market_cap
                    if np.isfinite(value):
                        values[position, fcf_index] = value
                    else:
                        values[position, fcf_index] = np.nan
                        reasons[position, fcf_index] = 'nonfinite_result'
                else:
                    values[position, fcf_index] = np.nan
                    reasons[position, fcf_index] = 'denominator_guard'
        if time.perf_counter() - last_heartbeat >= heartbeat_seconds:
            print(f'New financial factors: working on {code}; checkpoint follows this security block', flush=True)
            last_heartbeat = time.perf_counter()
    values[~np.isfinite(values)] = np.nan
    result = {'_row_position': positions}
    for column, feature in enumerate(NEW_FINANCIAL_IDS):
        observed = np.isfinite(values[:, column])
        result[feature] = values[:, column]
        result[feature + '__applicable'] = applicable[:, column]
        result[feature + '__observed'] = observed
        result[feature + '__anchor_period'] = anchors[:, column]
        result[feature + '__available_at'] = availability[:, column]
        result[feature + '__missing_reason'] = np.where(observed, '', reasons[:, column])
        result[feature + '__component_source_row_ids'] = source_ids[:, column]
    return pd.DataFrame(result, copy=False)
