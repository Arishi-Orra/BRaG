"""Rebuild adjusted daily prices from Yahoo Finance quotes, dividends and splits."""

import argparse
import json
import re
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = Path(__file__).resolve().parent / "configs" / "default.json"
START, END = date(2010, 1, 1), date(2025, 9, 29)
ADJUSTMENT_DATE = date(2025, 10, 17)
FIELDS = ["Close", "High", "Low", "Open"]


def symbols(items):
    """Support space-separated or comma-separated tickers without merging duplicates."""
    result = [s.strip().upper() for group in items for s in group.split(",")]
    if not result or any(not re.fullmatch(r"[A-Z0-9.^=-]+", s) for s in result):
        raise ValueError("Supply one or more valid ticker symbols")
    if len(set(result)) != len(result):
        raise ValueError("Ticker symbols must be unique")
    return sorted(result)


def adjustment_date(end: date, as_of: date | None) -> date:
    """The reference window has a fixed price vintage. Other windows default to their end."""
    if as_of is None:
        return ADJUSTMENT_DATE if end == END else end
    if as_of < end:
        raise ValueError("The adjustment date must be on or after the last output date")
    return as_of


def normalize(frame: pd.DataFrame, ticker: str, end: date = END, as_of: date | None = None):
    """Adjust one ticker in chronological order and truncate to the requested window."""
    cutoff = adjustment_date(end, as_of)
    required = [*FIELDS, "Dividends", "Stock Splits"]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"Missing price or corporate action columns for {ticker}")
    data = frame[required].sort_index()
    dates = data.index.date
    if pd.Index(dates).has_duplicates:
        raise ValueError(f"Duplicate dates for {ticker}")

    # Yahoo's Close already incorporates splits. Restore the share units at
    # the cutoff by undoing only later splits, including reverse splits.
    splits = data["Stock Splits"].fillna(0).to_numpy(dtype=np.float64)
    if not np.isfinite(splits).all() or (splits < 0).any():
        raise ValueError(f"Invalid split ratio for {ticker}")
    units = np.prod(splits[(dates > cutoff) & (splits > 0)])

    # Later prices and dividends are not part of the adjustment calculation.
    data = data.loc[dates <= cutoff]
    valid = data.Close.gt(0) & np.isfinite(data.Close)
    if (data.Dividends.fillna(0).ne(0) & ~valid).any():
        raise ValueError(f"Dividend without a quote for {ticker}")
    data = data.loc[valid]
    if data.empty or data.index[0].date() > end:
        raise ValueError(f"No quotes in the requested window for {ticker}")

    # Both the dividend and the preceding close use the same share units.
    # An ex-date affects strictly earlier prices, never its own closing price.
    close = data.Close.to_numpy(dtype=np.float64)
    dividends = data.Dividends.fillna(0).to_numpy(dtype=np.float64)
    if (
        not np.isfinite(dividends).all()
        or (dividends < 0).any()
        or (dividends[1:] >= close[:-1]).any()
    ):
        raise ValueError(f"Invalid cash distribution for {ticker}")
    daily = 1.0 - dividends[1:] / close[:-1]
    factors = np.ones(len(data), dtype=np.float32)
    factors[:-1] = np.cumprod(daily[::-1].astype(np.float32), dtype=np.float32)[::-1]

    # Precision boundaries are part of the input recipe. Round the quotes
    # and adjusted close to float32, then rescale all four fields in float64.
    prices = (data[FIELDS].to_numpy(dtype=np.float64) * units).astype(np.float32).astype(np.float64)
    adjusted_close = (prices[:, 0] * factors).astype(np.float32).astype(np.float64)
    adjusted = prices * (adjusted_close / prices[:, 0])[:, None]
    if not np.isfinite(adjusted).all() or (adjusted[:, 0] <= 0).any():
        raise ValueError(f"Invalid adjusted prices for {ticker}")

    output = data.index.date <= end
    df = pd.DataFrame(adjusted[output], columns=[name.lower() for name in FIELDS])
    df.insert(0, "tic", ticker)
    df.insert(0, "date", data.index[output].strftime("%Y-%m-%d"))
    return df


def download(tickers, start, end, *, as_of=None):
    """Fetch quotes and corporate actions. The provider's end date is exclusive."""
    import yfinance as yf

    if start > end:
        raise ValueError("Start must be on or before end")
    cutoff = adjustment_date(end, as_of)
    # Request events through the retrieval date to undo subsequent splits.
    fetch_end = max(cutoff, date.today()) + timedelta(days=1)
    tables = {}
    pending = list(tickers)
    for attempt in range(3):
        if attempt:
            time.sleep(2**attempt)
        raw = yf.download(
            tickers=pending,
            start=start.isoformat(),
            end=fetch_end.isoformat(),
            interval="1d",
            auto_adjust=False,
            back_adjust=False,
            repair=False,
            actions=True,
            group_by="ticker",
            multi_level_index=True,
            threads=min(4, len(pending)),
            progress=False,
            ignore_tz=True,
            timeout=30,
        )
        for ticker in pending:
            if raw is None or raw.empty or ticker not in raw.columns.get_level_values(0):
                continue
            if raw[ticker]["Close"].dropna().empty:
                continue
            tables[ticker] = normalize(raw[ticker], ticker, end, cutoff)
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
        help="For example AAPL MSFT. Defaults to the configured basket.",
    )
    parser.add_argument(
        "--start", type=date.fromisoformat, default=START, help="Inclusive YYYY-MM-DD"
    )
    parser.add_argument("--end", type=date.fromisoformat, default=END, help="Inclusive YYYY-MM-DD")
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        help=f"Adjustment cutoff. Defaults to {ADJUSTMENT_DATE} for --end {END}, otherwise --end.",
    )
    parser.add_argument("--out", type=Path, help="New CSV file. Defaults to data/prices.csv.")
    args = parser.parse_args()
    basket = json.loads(CONFIG.read_text())["tickers"] if CONFIG.is_file() else []
    if not basket and not args.tickers:
        parser.error("Pass --tickers or provide configs/default.json for the configured basket.")
    tickers = symbols(args.tickers or basket)
    output = args.out or Path("data/prices.csv")
    if output.exists():
        parser.error(f"{output} exists. Choose a new --out path.")
    cutoff = adjustment_date(args.end, args.as_of)
    panel = download(tickers, args.start, args.end, as_of=cutoff)
    output.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(output, index=False, mode="x")
    print(f"Saved {len(panel):,} quotes across {len(tickers)} symbols to {output}")
    print(f"Trading dates {panel.date.min()} through {panel.date.max()}")
    print(f"Adjustment cutoff {cutoff}, float32 dividend factors")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileExistsError) as error:
        raise SystemExit(f"Download failed: {error}") from None
