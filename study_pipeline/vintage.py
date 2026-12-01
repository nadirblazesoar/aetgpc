# free signals: https://194-242-56-10.sslip.io/m/gh
"""Archived filing-vintage diagnostics using the identical Option A cohort clock."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile

from portfolio_execution.equity_simulator.core.panels import MonthlyPanel, write_month_partition
from portfolio_execution.equity_simulator.core.portfolio import _calendar_and_codes
from stock_selection import model
from evaluation.supplementary.accounting import _delay_additions, audit_statement_vintages
from release_workspace import archived_path

from .common import atomic_text
from .financial_snapshot import NEW_FINANCIAL_IDS, _new_financial_block
from .stock import RIDGE_CV, StockStudy


STATEMENTS = ("income", "balancesheet", "cashflow")
VARIANTS = ("statutory_lag", "delay_1", "delay_3", "update_flag_0", "baseline_40")
CHECKPOINT_SCHEMA = 1
RESULT_FIELDS = {"arm", "vintage_variant", "formation_date", "rank_ic", "resolved_stocks", "ridge_alpha"}


def _frozen_statements(feature_run):
    tables = {}
    for table in STATEMENTS:
        source = feature_run / f"financial_release_inputs_{table}_54.parquet"
        tables[table] = pd.read_parquet(source)
    return tables


def _lineage_flags(tables, workspace):
    updated, known = set(), set()
    workspace = Path(workspace).resolve()
    for frame in tables.values():
        files = {}
        for path in frame["source_file"].unique():
            resolved = archived_path(workspace, path)
            files[path] = str(resolved.relative_to(workspace) if resolved.is_relative_to(workspace) else resolved)
        locations = frame["source_file"].map(files)
        keys = locations + "#" + frame["source_row"].astype(str)
        updated.update(keys.loc[pd.to_numeric(frame["update_flag"], errors="coerce").eq(1)])
        known.update(keys)
    return known, updated


def _exclude_updated(raw, lineage, known, updated):
    lineage = lineage.set_index("ts_code", verify_integrity=True).reindex(raw["ts_code"]).reset_index(drop=True)
    for factor in NEW_FINANCIAL_IDS:
        column = f"{factor}__component_source_row_ids"
        records = lineage[column].fillna("").str.split(";").explode()
        nonempty = records.ne("")
        if not records.loc[nonempty].map(known.__contains__).all():
            raise ValueError(f"{factor} references a filing absent from the frozen table")
        if (raw[factor].notna() & lineage[column].fillna("").eq("")).any():
            raise ValueError(f"{factor} contains a value without archived filing lineage")
        affected = records.map(updated.__contains__).groupby(level=0).any()
        raw.loc[affected, factor] = np.nan
        raw.loc[affected, f"{factor}__missing_reason"] = "archived_update_flag_1"
    return raw


def _statutory_availability(frame, calendar):
    frame = frame.copy()
    end = frame["end_date"]
    next_bound = end + pd.offsets.MonthEnd(2) + pd.Timedelta(days=1)
    annual = end.dt.month.eq(12)
    next_bound.loc[annual] = pd.to_datetime((end.loc[annual].dt.year + 1).astype(str) + "-05-01")
    positions = calendar.searchsorted(next_bound, side="left")
    valid = positions < len(calendar)
    floor = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    floor.loc[valid] = calendar[positions[valid]]
    observed = frame["available_at"]
    frame["original_available_at"] = observed
    frame["available_at"] = pd.concat([observed, floor], axis=1).max(axis=1, skipna=False)
    # Multiple versions can become eligible on the same statutory date. Use
    # the last one released by the close of that date.
    return (frame.sort_values(["original_available_at", "disclosure_date", "source_row"])
            .drop_duplicates(["ts_code", "end_date", "available_at"], keep="last")
            .reset_index(drop=True))


def _raw_month(stock, formation):
    panel = stock.raw
    columns = model._eligible_columns(panel)
    return (panel.read(formation, columns=columns, eligible_only=True)
            .sort_values("ts_code", kind="stable", ignore_index=True))


def _panel(variant, paths, counts, columns):
    return MonthlyPanel(paths, counts, columns=columns, attrs={"vintage_variant": variant})


def _required_months(stock):
    return sorted(set(stock.windows) |
                  {date for window in stock.windows.values() for date in window["formation_date"]})


def build_vintage_features(study, prepared_root=None):
    """Build notebook-local variants. Keep baseline features and labels fixed."""
    stock = study.stock
    feature_run = study.settings.path("feature_run")
    archive = feature_run / "feature_panel_raw"
    root = prepared_root if prepared_root is not None else study.output / "vintage_prepared"
    release_tables = _frozen_statements(feature_run)
    known, updated = _lineage_flags(release_tables, study.settings.workspace)
    raw_months = stock.raw.months
    required = _required_months(stock)
    # A statutory feature may use an older filing when a newer one is still
    # restricted. Reuse the frozen accounting formulas and recompute its state.
    calendar, _ = _calendar_and_codes(stock.market)
    gated = {table: _statutory_availability(frame, calendar) for table, frame in release_tables.items()}
    groups = {table: frame.groupby("ts_code", sort=False).indices for table, frame in gated.items()}
    base_frames = []
    for date in required:
        caps = pd.read_parquet(archive / f"month={date:%Y-%m}" / "part.parquet",
                               columns=["ts_code", "market_cap_cny"])
        keys = stock.raw.read(date, columns=["formation_date", "ts_code"], eligible_only=True)
        base_frames.append(keys.merge(caps, on="ts_code", validate="one_to_one"))
    base = pd.concat(base_frames, ignore_index=True)
    code_positions = list(base.groupby("ts_code", sort=False).indices.values())
    keep = [column for factor in NEW_FINANCIAL_IDS for column in (
        factor, f"{factor}__applicable", f"{factor}__missing_reason",
    )]
    statutory_parts = []
    for left in range(0, len(code_positions), 32):
        positions = np.concatenate(code_positions[left:left + 32])
        chunk = _new_financial_block(base, positions, {"financials": gated}, stock.config, groups, heartbeat_seconds=120)
        keys = base.iloc[positions][model.KEYS[:2]].reset_index(drop=True)
        for factor in NEW_FINANCIAL_IDS:
            available = chunk[f"{factor}__available_at"]
            if (available.notna() & available.gt(keys["formation_date"])).any():
                raise AssertionError(f"Statutory {factor} contains a filing unavailable at formation")
        statutory_parts.append(pd.concat([keys, chunk[keep]], axis=1))
    statutory = pd.concat(statutory_parts, ignore_index=True)
    statutory_groups = statutory.groupby("formation_date", sort=False).indices
    paths = {variant: {} for variant in VARIANTS}
    counts = {variant: {} for variant in VARIANTS}
    columns = None
    for date in required:
        raw = _raw_month(stock, date)
        feature_file = archive / f"month={date:%Y-%m}" / "part.parquet"
        lineage = pd.read_parquet(feature_file, columns=["ts_code", *(
            f"{factor}__component_source_row_ids" for factor in NEW_FINANCIAL_IDS)])
        prepared = stock.prepared.read(date, eligible_only=True).sort_values("ts_code", ignore_index=True)
        statutory_month = statutory.iloc[statutory_groups[date]].set_index("ts_code", verify_integrity=True)
        statutory_month = statutory_month.reindex(raw["ts_code"]).reset_index(drop=True)
        statutory_raw = raw.copy()
        baseline_raw = raw.copy()
        for factor in NEW_FINANCIAL_IDS:
            for column in (factor, f"{factor}__applicable", f"{factor}__missing_reason"):
                statutory_raw[column] = statutory_month[column]
            baseline_raw[factor] = np.nan
        option_frames = {}
        for variant, feature_frame in (
            ("statutory_lag", statutory_raw),
            ("update_flag_0", _exclude_updated(raw.copy(), lineage, known, updated)),
            ("baseline_40", baseline_raw),
        ):
            option_frames[variant], _ = model._prepare_month(feature_frame, date, stock.config.get("preprocessing", {}))
        for delay in (1, 3):
            position = raw_months.get_loc(date) - delay
            previous = raw_months[position] if position >= 0 else None
            if previous is not None and date.to_period("M") - delay != previous.to_period("M"):
                previous = None
            previous_path = archive / f"month={previous:%Y-%m}" / "part.parquet" if previous is not None else None
            option_frames[f"delay_{delay}"] = _delay_additions(
                prepared.copy(), stock.raw.paths[date], previous_path, date, stock.config,
            )
        for variant, data in option_frames.items():
            if not data[model.KEYS].astype(str).equals(prepared[model.KEYS].astype(str)):
                raise AssertionError(f"The vintage variant {variant} changed the model stock population")
            columns = data.columns.tolist()
            paths[variant][date] = write_month_partition(root / variant, date, data)
            counts[variant][date] = len(data)
    return {variant: _panel(variant, paths[variant], counts[variant], columns) for variant in VARIANTS}


def _checkpoint_root(study, archived):
    """Qualify fit and preparation reuse by their code, configuration, and inputs."""
    stock = study.stock
    feature = study.settings.path("feature_run")
    current = Path(__file__).resolve()
    code = (
        current, current.with_name("financial_snapshot.py"), Path(StockStudy.rf_fit.__code__.co_filename),
        Path(model.__file__), Path(_delay_additions.__code__.co_filename),
    )
    files = {stock.source / "config.json", stock.source / "models/refit_audit.csv",
             stock.source / "models/label_cohort_quality.csv"}
    files.update(feature.glob("financial_release_inputs_*_54.parquet"))
    files.update(feature.glob("feature_panel_raw/month=*/part.parquet"))
    for panel in (stock.raw, stock.prepared, stock.labels, *archived.values()):
        files.update(Path(path) for path in panel.paths.values())
    pinned = []
    for path in sorted(files):
        stat = path.stat()
        pinned.append((str(path), stat.st_size, stat.st_mtime_ns))
    identity = {
        "schema": CHECKPOINT_SCHEMA, "config": study.settings.config_sha256,
        "implementation": [(path.name, sha256(path.read_bytes()).hexdigest()) for path in code],
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy")},
        "frozen_inputs": pinned,
    }
    content = json.dumps(identity, sort_keys=True)
    root = study.output / "vintage_checkpoints" / sha256(content.encode()).hexdigest()[:20]
    if not (root / "identity.json").is_file():
        atomic_text(root / "identity.json", json.dumps(identity, indent=2, sort_keys=True) + "\n")
    return root


def _prepared_panels(study, root):
    manifest = root / "prepared_panels.json"
    dates = pd.DatetimeIndex(_required_months(study.stock))
    if manifest.is_file():
        try:
            records = json.loads(manifest.read_text(encoding="utf-8"))
            panels = {variant: MonthlyPanel.from_manifest(records[variant]) for variant in VARIANTS}
            for panel in panels.values():
                if not panel.months.equals(dates):
                    raise ValueError("Prepared vintage calendar changed")
                for date, path in panel.paths.items():
                    parquet = ParquetFile(path)
                    if parquet.metadata.num_rows != panel.row_counts[date] or parquet.schema_arrow.names != list(panel.columns):
                        raise ValueError(f"Prepared vintage partition schema changed for {date:%Y-%m}")
            return panels
        except (OSError, ValueError, KeyError, TypeError):
            print("A prepared vintage partition could not be validated. Rebuilding the prepared feature panels.", flush=True)
    panels = build_vintage_features(study, prepared_root=root / "prepared")
    atomic_text(manifest, json.dumps({name: panel.manifest() for name, panel in panels.items()}, indent=2) + "\n")
    return panels


def _plain_json(value):
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value.item() if isinstance(value, np.generic) else value


def _checkpoint_payload(row, admission):
    records = [] if admission is None else admission.to_dict("records")
    return {"result": {key: _plain_json(value) for key, value in row.items()},
            "admission": [{key: _plain_json(value) for key, value in record.items()} for record in records]}


def _load_fit(path, date, arm, variant, expect_admission):
    if not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        payload = saved["payload"]
        canonical = json.dumps(payload, sort_keys=True, allow_nan=False)
        if saved["sha256"] != sha256(canonical.encode()).hexdigest():
            raise ValueError("Vintage fit checkpoint checksum changed")
        row = payload["result"]
        if set(row) != RESULT_FIELDS or row["arm"] != arm or row["vintage_variant"] != variant:
            raise ValueError("Vintage fit checkpoint identifies a different model")
        row["formation_date"] = pd.Timestamp(row["formation_date"])
        if row["formation_date"] != date or row["resolved_stocks"] < 0:
            raise ValueError("Vintage fit checkpoint identifies a different formation")
        admission = pd.DataFrame(payload["admission"])
        if bool(len(admission)) != expect_admission:
            raise ValueError("Vintage fit checkpoint admission coverage is incomplete")
        if expect_admission:
            if set(admission.columns) != {*model.ADMISSION_COLUMNS, "vintage_variant"}:
                raise ValueError("Vintage fit checkpoint admission schema changed")
            admission = admission.loc[:, [*model.ADMISSION_COLUMNS, "vintage_variant"]]
            admission["formation_date"] = pd.to_datetime(admission["formation_date"])
            if (not admission["formation_date"].eq(date).all() or not admission["arm"].eq(arm).all()
                    or not admission["vintage_variant"].eq(variant).all() or admission["factor"].duplicated().any()):
                raise ValueError("Vintage fit checkpoint admission keys changed")
        return row, admission if expect_admission else None
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"Recomputing invalid vintage checkpoint {arm}/{variant}/{date:%Y-%m}: {error}", flush=True)
        return None


def _save_fit(path, row, admission):
    payload = _checkpoint_payload(row, admission)
    canonical = json.dumps(payload, sort_keys=True, allow_nan=False)
    wrapper = {"sha256": sha256(canonical.encode()).hexdigest(), "payload": payload}
    atomic_text(path, json.dumps(wrapper, sort_keys=True, allow_nan=False) + "\n")


def evaluate_vintages(study):
    stock = study.stock
    archived = {
        ("EXPANDED_RF2", "as_used"): stock.read_scores("EXPANDED_RF2"),
        ("EXPANDED_RF2", "baseline_40"): stock.read_scores("ORIGINAL_RF2"),
        (RIDGE_CV, "as_used"): stock.read_scores(RIDGE_CV),
    }
    checkpoints = _checkpoint_root(study, archived)
    panels = _prepared_panels(study, checkpoints)
    inventory_file = study.settings.path("further_evaluation") / "accounting" / "vintage_inventory.csv"
    inventory = pd.read_csv(inventory_file) if inventory_file.exists() else audit_statement_vintages(study.settings.workspace)
    inventory["update_flag_1_rate"] = inventory["study_period_update_flag_1"] / inventory["study_period_rows"]
    if inventory["study_period_pre_adjustment_type_5_rows"].ne(0).any():
        raise AssertionError("Vintage source inventory differs from the frozen no-adjustment archive")
    audit_root = study.settings.path("further_evaluation") / "original_release_audit"
    comparisons = pd.read_csv(audit_root / "field_comparisons.csv")
    if len(comparisons) != 27 or comparisons["ts_code"].nunique() != 5 or "000637.SZ" not in set(comparisons["ts_code"]):
        raise AssertionError("The targeted original-release audit does not match the frozen filing cases")
    for name in ("field_comparisons", "summary", "maoming_fcf_reconstruction"):
        source = audit_root / f"{name}.csv"
        atomic_text(study.output / f"original_release_{name}.csv", source.read_text(encoding="utf-8"))
    atomic_text(study.output / "accounting_vintage_inventory.csv", inventory.to_csv(index=False))
    rows, admissions = [], []
    for date, window in stock.windows.items():
        outcomes = None
        reused = 0
        for arm in ("EXPANDED_RF2", RIDGE_CV):
            for variant in ("as_used", *VARIANTS):
                path = checkpoints / "fits" / arm / variant / f"{date:%Y-%m-%d}.json"
                fitted = (arm, variant) not in archived
                completed = _load_fit(path, date, arm, variant, expect_admission=fitted)
                if completed is not None:
                    row, admission = completed
                    reused += 1
                else:
                    alpha, admission = np.nan, None
                    if not fitted:
                        scores = archived[arm, variant].read(date)
                    elif arm == RIDGE_CV:
                        scores, alpha, admission = stock.comparator(date, window, arm, features=panels[variant])
                    else:
                        scores, admission, _ = stock.rf_fit(date, window, arm, prepared=panels[variant])
                    if admission is not None:
                        admission = admission.assign(vintage_variant=variant)
                    if outcomes is None:
                        outcomes = stock.labels.read(date, columns=["ts_code", "forward_return"])
                    joined = scores[["ts_code", "score"]].merge(outcomes, on="ts_code", validate="one_to_one")
                    resolved = joined.loc[np.isfinite(joined["forward_return"]) & np.isfinite(joined["score"])]
                    rank_ic = resolved["score"].rank().corr(resolved["forward_return"].rank())
                    row = {"arm": arm, "vintage_variant": variant, "formation_date": date,
                           "rank_ic": rank_ic, "resolved_stocks": len(resolved), "ridge_alpha": alpha}
                    _save_fit(path, row, admission)
                rows.append(row)
                if admission is not None:
                    admissions.append(admission)
        print(f"Accounting vintages through {date:%Y-%m}. Reused {reused} of {2 * (1 + len(VARIANTS))} results for this formation.",
              flush=True)
    monthly = pd.DataFrame(rows)
    matched = monthly.pivot(index=["arm", "formation_date"], columns="vintage_variant", values="rank_ic").reset_index()
    monthly = monthly.merge(matched[["arm", "formation_date", "baseline_40", "as_used"]],
                            on=["arm", "formation_date"], validate="many_to_one")
    monthly["rank_ic_vs_baseline_40"] = monthly["rank_ic"] - monthly["baseline_40"]
    monthly["rank_ic_vs_as_used"] = monthly["rank_ic"] - monthly["as_used"]
    summary = monthly.groupby(["arm", "vintage_variant"], sort=False).agg(
        formations=("rank_ic", "count"), mean_rank_ic=("rank_ic", "mean"),
        mean_rank_ic_vs_baseline_40=("rank_ic_vs_baseline_40", "mean"),
        mean_rank_ic_vs_as_used=("rank_ic_vs_as_used", "mean"),
        mean_resolved_stocks=("resolved_stocks", "mean"),
    ).reset_index()
    atomic_text(study.output / "accounting_vintage_monthly.csv", monthly.to_csv(index=False))
    atomic_text(study.output / "accounting_vintage_admission.csv", pd.concat(admissions, ignore_index=True).to_csv(index=False))
    atomic_text(study.output / "accounting_vintage_rf_and_ridge.csv", summary.to_csv(index=False))
    return summary
