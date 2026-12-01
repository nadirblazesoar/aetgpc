# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Path resolution and output helpers shared by the study pipeline notebooks."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


CONFIG_FILE = Path("configs/study_config.json")
STAGES = ("01_stock", "02_attribution", "03_allocation", "04_inference", "05_robustness")


@dataclass(frozen=True)
class Settings:
    root: Path
    workspace: Path
    paths: dict
    options: dict

    def path(self, name: str) -> Path:
        return self.workspace / self.paths[name]

    def stage(self, name: str) -> Path:
        if name not in STAGES:
            raise ValueError(f"Unknown study output stage: {name}")
        return self.root / "outputs" / "study" / name

    def reference_stage(self, name: str) -> Path:
        if name not in STAGES:
            raise ValueError(f"Unknown study reference stage: {name}")
        return self.root / "results" / "reference" / name

    def resolve_stage_file(self, name: str, filename: str, *, fallback_filename: str | None = None) -> Path:
        """Read from local reproduced outputs when present; otherwise fall back to published reference results."""
        live = self.stage(name) / filename
        if live.is_file():
            return live
        reference = self.reference_stage(name) / filename
        if reference.is_file():
            return reference
        if fallback_filename is not None:
            fallback = self.reference_stage(name) / fallback_filename
            if fallback.is_file():
                return fallback
        return live

    @property
    def tables_output(self) -> Path:
        return self.root / "outputs" / "tables"

    @property
    def figures_output(self) -> Path:
        return self.root / "outputs" / "figures"

    @property
    def config_sha256(self) -> str:
        return sha256((self.root / CONFIG_FILE).read_bytes()).hexdigest()


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing configs/study_config.json."""
    base = Path(start).resolve() if start is not None else Path.cwd().resolve()
    for candidate in (base, *base.parents):
        if (candidate / CONFIG_FILE).is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate the repository root containing configs/study_config.json. "
        "Start Jupyter from inside the china-ashare-ml-allocation repository."
    )


def load_settings(root: Path | None = None) -> Settings:
    repo_root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    config = json.loads((repo_root / CONFIG_FILE).read_text(encoding="utf-8"))
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return Settings(repo_root, repo_root, config["paths"], config["options"])


def require_files(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Required inputs are missing:\n" + "\n".join(missing))


def atomic_text(path: Path, content: str) -> None:
    """Replace a generated text file only after the new contents have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
