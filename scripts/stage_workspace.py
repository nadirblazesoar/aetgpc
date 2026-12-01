# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Link private research data and frozen checkpoints into a clean repository checkout."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from release_workspace import (
    ALLOCATION_RUN,
    FEATURE_RUN,
    MARKER,
    MARKET_RUN,
    STOCK_RUN,
    V1_MARKET_CACHE,
    V1_RUN,
    V4_RUN,
)


RAW_INPUTS = (
    "CITIC_L1_Price",
    "stk_factor_pro",
    "industry_constituent_weights",
    "20100101constituents.xlsx",
    "stock_st",
    "income",
    "balancesheet",
    "cashflow",
    "index_daily",
    "上市股票<=20260913.xlsx",
    "退市股票>=20100101.xlsx",
)
SUPPLEMENT = Path("outputs/v5_further_evaluation")
MARKET = Path("outputs/v5_global_assets") / MARKET_RUN


def required_inputs(mode: str) -> list[Path]:
    paths = [
        *map(Path, RAW_INPUTS),
        MARKET,
        Path("outputs/v5_3") / ALLOCATION_RUN,
        Path("outputs/v5_3/fx_source/sw_v52_safe_parity_1994_2025.xlsx"),
        Path("outputs/v5_3/fx_source/sw_v52_safe_parity_2026-01-01_2026-09-17.html"),
        Path("outputs/runs") / V4_RUN,
        Path("change-in-point_RF-RF_v1_output") / V1_RUN,
        Path("change-in-point_RF-RF_v1_cache") / V1_MARKET_CACHE,
        SUPPLEMENT / "allocation",
        SUPPLEMENT / "accounting",
        SUPPLEMENT / "refit",
        SUPPLEMENT / "original_release_audit",
    ]
    if mode != "features":
        paths.append(Path("feature_construction_output") / FEATURE_RUN)
    if mode == "replay":
        paths.append(Path("outputs/v5") / STOCK_RUN)
    else:
        paths.append(Path("v5_further_evaluation/original_release_values.csv"))
    return paths


def stage(source: str | Path, mode: str) -> None:
    source = Path(source).expanduser().resolve()
    if source == ROOT or source.is_relative_to(ROOT):
        raise ValueError("Use a separate private data workspace as the source.")
    marker = ROOT / MARKER
    settings = {"source": str(source), "mode": mode}
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) != settings:
        raise ValueError("Use a fresh checkout to change the source workspace or reproduction mode.")

    paths = required_inputs(mode)
    missing = [path for path in paths if not (source / path).exists()]
    if missing:
        raise FileNotFoundError(
            "Private inputs missing under the source workspace:\n" + "\n".join(map(str, missing))
        )

    links = {}
    for path in paths:
        target = source / path
        if path == MARKET and mode != "replay":
            # Keep frozen foreign/FX snapshots and let notebook 01_03 regenerate the stock-sleeve handoff.
            links.update({
                ROOT / path / item.name: item
                for item in sorted(target.iterdir())
                if item.name not in {"v5_cny_daily.csv", ".DS_Store"}
            })
        elif path == Path("v5_further_evaluation/original_release_values.csv"):
            links[ROOT / "inputs/filer_audit/original_release_values.csv"] = target
        else:
            links[ROOT / path] = target

    for dest, target in links.items():
        if dest.is_symlink() and dest.resolve() == target.resolve():
            continue
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"A different input or output already exists at {dest.relative_to(ROOT)}.")

    for dest, target in links.items():
        if not dest.is_symlink():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(target, target_is_directory=target.is_dir())

    marker.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Staged {len(paths)} private input locations for mode='{mode}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", help="Private workspace/archive matching the layout in DATA.md")
    parser.add_argument("--mode", choices=("replay", "train", "features"), default="replay")
    args = parser.parse_args()
    try:
        stage(args.workspace, args.mode)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
