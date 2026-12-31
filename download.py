"""Download adjusted daily quotes for the study basket or user-supplied symbols."""

import argparse
import json
import re
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = Path(__file__).resolve().parent / "configs" / "dji.json"
START, END = date(2010, 1, 1), date(2025, 9, 29)


def symbols(items):
    """Support space-separated or comma-separated tickers without silently merging duplicates."""
    result = [s.strip().upper() for group in items for s in group.split(",")]
    if not result or any(not re.fullmatch(r"[A-Z0-9.^=-]+", s) for s in result):
        raise ValueError("Supply one or more valid ticker symbols")
    if len(set(result)) != len(result):
        raise ValueError("Ticker symbols must be unique")
    return sorted(result)


def normalize(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Convert one adjusted OHLC series to the long format read by brag.market."""
    if frame.empty:
        raise ValueError(f"No quotes for {ticker}")
    df = frame.loc[:, ["Close", "High", "Low"]].copy()
    df.columns = ["close", "high", "low"]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[df.close > 0]
    if df.empty or df.index.has_duplicates:
        raise ValueError(f"Missing or duplicate trading dates for {ticker}")
    df.insert(0, "tic", ticker)
    df.insert(0, "date", df.index.strftime("%Y-%m-%d"))
    return df.reset_index(drop=True)


def download(tickers, start, end):
    """Fetch complete symbols only. The provider uses an exclusive end date."""
    import yfinance as yf

    if start > end:
        raise ValueError("Start must be on or before end")
    tables = {}
    pending = list(tickers)
    for attempt in range(3):
        if attempt:
            time.sleep(2**attempt)
        raw = yf.download(
            tickers=pending,
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            interval="1d",
            auto_adjust=True,
            actions=False,
            group_by="ticker",
            multi_level_index=True,
            threads=min(4, len(pending)),
            progress=False,
            ignore_tz=True,
            timeout=25,
        )
        for ticker in pending:
            if raw is None or raw.empty or ticker not in raw.columns.get_level_values(0):
                continue
            if raw[ticker]["Close"].dropna().empty:
                continue
            tables[ticker] = normalize(raw[ticker], ticker)
        pending = [t for t in tickers if t not in tables]
        if not pending:
            break
    if pending:
        raise RuntimeError(
            "No usable quotes for "
            + ", ".join(pending)
            + ". Check symbols, network and provider limits. No file written."
        )
    return pd.concat(tables.values(), ignore_index=True).sort_values(["date", "tic"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tickers",
        "--ticker",
        nargs="+",
        help="For example AAPL MSFT. Defaults to the study basket.",
    )
    parser.add_argument(
        "--start", type=date.fromisoformat, default=START, help="Inclusive YYYY-MM-DD"
    )
    parser.add_argument("--end", type=date.fromisoformat, default=END, help="Inclusive YYYY-MM-DD")
    parser.add_argument(
        "--out", type=Path, help="New CSV file. Defaults to data/dji.csv or data/custom.csv."
    )
    args = parser.parse_args()
    # Custom downloads also work when this script is copied out of the repo.
    basket = json.loads(CONFIG.read_text())["tickers"] if CONFIG.is_file() else []
    if not basket and not args.tickers:
        parser.error("Pass --tickers or provide configs/dji.json for the study basket.")
    tickers = symbols(args.tickers or basket)
    study = tickers == basket and (args.start, args.end) == (START, END)
    output = args.out or Path("data/dji.csv" if study else "data/custom.csv")
    if output.exists():
        parser.error(f"{output} exists. Choose a new --out path.")
    panel = download(tickers, args.start, args.end)
    if study:
        counts = panel.groupby("tic").size()
        # The original study contains 2,769 + 753 + 437 daily marks per stock.
        if not counts.eq(3959).all() or panel.date.nunique() != 3959:
            raise ValueError(
                f"Incomplete or revised study calendar. Counts by ticker: {counts.to_dict()}"
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(output, index=False, mode="x")
    print(f"Saved {len(panel):,} quotes across {len(tickers)} symbols to {output}")
    print(f"Trading dates {panel.date.min()} through {panel.date.max()}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileExistsError) as error:
        raise SystemExit(f"Download failed: {error}") from None
