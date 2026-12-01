"""Shared project paths; relative data paths resolve from the project root."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def find_merged_input(path: str | Path | None = None) -> Path:
    """Find the legacy merged panel, or require an explicit path if ambiguous."""
    if path is not None:
        candidate = project_path(path)
        if not candidate.is_file():
            raise FileNotFoundError(f"Missing merged input: {candidate}")
        return candidate
    folders = [PROJECT_ROOT / "data", PROJECT_ROOT, PROJECT_ROOT / "codes" / "backtest"]
    matches = sorted({
        p.resolve() for folder in folders
        for p in folder.glob("stock_signals_with_forward_returns*.parquet")
        if p.is_file()
    })
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            "Legacy backtests require stock_signals_with_forward_returns*.parquet. "
            "Place it in the project's data folder or supply an explicit input path. "
            "The separate factor/return/universe files are not this merged panel."
        )
    raise FileNotFoundError(f"Multiple merged inputs found: {matches}. Specify one explicitly.")
