# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Verify locally reproduced CSV tables, LaTeX exhibits, and vector PDF figures against published results."""

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STAGES = ("01_stock", "02_attribution", "03_allocation", "04_inference", "05_robustness")


def verify(root: Path, *, exhibits_only: bool = False, stage_prefix: str = "") -> bool:
    root = Path(root).resolve()
    ref_root = root / "results"
    out_root = root / "outputs"

    checked_csv = 0
    checked_tex = 0
    checked_pdf = 0
    failures: list[str] = []

    if not exhibits_only:
        for stage in STAGES:
            if stage_prefix and not stage.startswith(stage_prefix):
                continue
            ref_stage = ref_root / "reference" / stage
            out_stage = out_root / "study" / stage
            for expected_path in sorted(ref_stage.glob("*.csv")):
                actual_path = out_stage / expected_path.name
                rel = f"{stage}/{expected_path.name}"
                try:
                    if not actual_path.is_file():
                        raise FileNotFoundError(f"missing {actual_path.relative_to(root)}")
                    expected = pd.read_csv(expected_path, float_precision="round_trip")
                    actual = pd.read_csv(actual_path, float_precision="round_trip")
                    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-8, atol=1e-10)
                    checked_csv += 1
                except (OSError, AssertionError, ValueError) as exc:
                    detail = next((line for line in str(exc).splitlines() if line.strip()), type(exc).__name__)
                    failures.append(f"CSV {rel} — {detail}")

    if not stage_prefix:
        for ref_tex in sorted((ref_root / "tables").glob("*.tex")):
            out_tex = out_root / "tables" / ref_tex.name
            if not out_tex.is_file():
                failures.append(f"TABLE {ref_tex.name} — missing outputs/tables/{ref_tex.name}")
            elif out_tex.read_text(encoding="utf-8") != ref_tex.read_text(encoding="utf-8"):
                failures.append(f"TABLE {ref_tex.name} — content differs from results/tables/{ref_tex.name}")
            else:
                checked_tex += 1

        for ref_pdf in sorted((ref_root / "figures").glob("*.pdf")):
            out_pdf = out_root / "figures" / ref_pdf.name
            if not out_pdf.is_file() or out_pdf.stat().st_size == 0:
                failures.append(f"FIGURE {ref_pdf.name} — missing outputs/figures/{ref_pdf.name}")
            else:
                with out_pdf.open("rb") as handle:
                    if handle.read(5) != b"%PDF-":
                        failures.append(f"FIGURE {ref_pdf.name} — invalid PDF header")
                    else:
                        checked_pdf += 1

    print(
        f"Verified {checked_csv} stage CSVs, {checked_tex} exact LaTeX tables, "
        f"and {checked_pdf} vector PDF figures."
    )
    if failures:
        print(f"{len(failures)} checks failed:")
        for item in failures:
            print(f"  - {item}")
    return not failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exhibits",
        action="store_true",
        help="Verify only outputs/tables/ and outputs/figures/ (zero-data mode).",
    )
    parser.add_argument(
        "--stage",
        default="",
        help="Verify only stage CSVs starting with this prefix (e.g., 01_stock).",
    )
    args = parser.parse_args()
    raise SystemExit(0 if verify(ROOT, exhibits_only=args.exhibits, stage_prefix=args.stage) else 1)
