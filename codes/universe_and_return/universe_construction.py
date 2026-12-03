"""Build base universes from realized forward-return availability."""

from pathlib import Path

import pandas as pd

__all__ = ["construct_universe_base"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def construct_universe_base(frequency: str = "daily") -> pd.DataFrame:
    """Read daily/monthly returns; flag nonmissing forward_return as True."""
    if frequency not in {"daily", "monthly"}:
        raise ValueError("frequency must be 'daily' or 'monthly'")
    source = PROJECT_ROOT / "data" / "returns" / f"{frequency}_forward_return.parquet"
    returns = pd.read_parquet(source, columns=["ticker", "date", "forward_return"])
    lower = -0.90
    upper = 1.00 if frequency == "daily" else 2.00
    returns["in_universe"] = (
        returns["forward_return"].notna()
        & returns["forward_return"].between(lower, upper)
    )
    return returns[["ticker", "date", "in_universe"]].copy()


def main() -> None:
    """Save both base universes, skipping existing files."""
    output_dir = PROJECT_ROOT / "data" / "universe"
    output_dir.mkdir(parents=True, exist_ok=True)
    for frequency in ("daily", "monthly"):
        path = output_dir / f"universe_base_{frequency}.parquet"
        if path.exists():
            print(f"Skipped existing file: {path.name}", flush=True)
            continue
        universe = construct_universe_base(frequency)
        universe.to_parquet(path, index=False, compression="zstd")
        print(
            f"Saved {path.name}: {len(universe):,} rows; "
            f"{universe['in_universe'].sum():,} True",
            flush=True,
        )


if __name__ == "__main__":
    main()
