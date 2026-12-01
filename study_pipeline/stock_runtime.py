# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Run each Notebook 01 stage in a fresh process with the archived packages."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess
import sys


_STAGES = ("check", "scores", "forecasts", "funded", "reconciliation")
_KERNEL = "china-ashare-ml"


def _python_executable() -> str:
    from jupyter_client.kernelspec import KernelSpecManager, NoSuchKernel

    try:
        spec = KernelSpecManager().get_kernel_spec(_KERNEL)
    except NoSuchKernel:
        # A separate kernelspec is optional if the current interpreter is compatible.
        return sys.executable
    executable = shutil.which(spec.argv[0]) if spec.argv else None
    if not executable:
        raise FileNotFoundError(f"The registered {_KERNEL} kernel points to a missing Python executable.")
    return executable


def run_stock_stage(root: Path, stage: str) -> None:
    """Stream stage output back to the notebook without importing its model code there."""
    if stage not in _STAGES:
        raise ValueError(f"Unknown Notebook 01 stage: {stage}")
    command = [_python_executable(), "-E", "-B", "-u", "-m", "study_pipeline.stock_runtime", stage]
    with subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            status = process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                process.terminate()
            raise
    if status:
        raise RuntimeError(f"Notebook 01 stage '{stage}' stopped. See the worker error above.")


def _run_stage(stage: str) -> None:
    from .common import load_settings

    settings = load_settings()
    from . import stock

    study = stock.StockStudy(settings)
    versions = stock._score_package_versions()
    stock._require_archived_score_runtime(study, versions)
    if stage == "check":
        print(f"Notebook 01 worker: {sys.executable} | NumPy {versions['numpy']} | "
              f"scikit-learn {versions['scikit-learn']}")
        return
    if stage == "scores":
        stock.build_stock_scores(study)
        return
    if stage == "forecasts":
        scores, books = stock.build_stock_books(study)
        stock.build_forecast_reports(study, scores, books)
        return

    if stage == "funded":
        arms = (*stock.model.ARMS, *stock.COMPARATORS, stock.STYLE)
        books = {f"{universe}_{arm}": study.read_book(universe, arm)
                 for universe in stock.UNIVERSES for arm in arms}
        stock.run_funded_books(study, books)
        return

    import pandas as pd

    books = {f"BROAD_{arm}": study.read_book("BROAD", arm) for arm in stock.model.ARMS}
    funded = {key: {"daily": pd.read_parquet(study.output / "daily" / f"{key}.parquet")}
              for key in books}
    stock.reconcile_stock_archive(study, books, funded)
    stock.finish_stock_manifest(study)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=_STAGES)
    _run_stage(parser.parse_args().stage)
