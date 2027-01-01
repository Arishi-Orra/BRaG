# Data and configuration

## Price data

Run [download.py](../download.py) from the repository root. It accepts space-separated or comma-separated ticker symbols, inclusive dates and an output path.

```bash
python download.py --tickers AAPL MSFT NVDA --start 2010-01-01 --end 2025-09-29 --out data/custom.csv
```

The downloader leaves existing files untouched. Keep your CSV for replay. Use a fresh path for each download.

### Price adjustment

The default price window ends on September 29, 2025. The adjustment cutoff is October 17, 2025. Use `--as-of YYYY-MM-DD` to set a cutoff on or after the output end date. For other end dates the cutoff defaults to the last requested day.

1. Request daily OHLC quotes, dividends and splits from Yahoo Finance with automatic adjustment disabled. The downloader ignores the provider’s adjusted close.
2. The quote history already reflects splits. The downloader requests actions through the retrieval date to undo splits after the cutoff. Later dividends are excluded.
3. For each dividend, compute `1 - dividend / previous_close` in consistent share units. Multiply the factors in reverse chronological order using float32. A dividend affects only dates before its ex-date.
4. Round the restored quotes and adjusted close to float32. Rescale each OHLC field by the adjusted-to-restored close ratio in float64, then save only the requested dates.

The fixed cutoff defines historical price units. Corporate actions after the last trading day can affect earlier prices. Use point-in-time data if the goal is to reproduce only information available on each trading day.

### CSV format

To use another data source, pass `--data path/to/prices.csv` to both `train` and `evaluate`. Provide one row per trading date and symbol with these columns.

| Column | Content |
| --- | --- |
| `date` | Trading date in YYYY-MM-DD format |
| `tic` | Ticker symbol, preserved as text |
| `close` | Adjusted closing price |
| `high` | Daily high on the same price basis |
| `low` | Daily low on the same price basis |

The downloader also saves `open`. The model reads only the five columns above.

Choose instruments with a common trading calendar and a valid closing price on the first date. The loader rejects duplicate date–ticker pairs. For a missing close later in the series, it carries the last valid price forward for valuation and disables trading in that instrument. It never fills a missing price from a future observation.

## Chronological splits

The default schedule follows the paper. Supply a history spanning all stages, with at least two trading dates in each period. Training excludes the test period before computing features or inferring the ticker list.

| Stage | Training period | Validation period |
| --- | --- | --- |
| PPO expert and expert weighting | 2010–2019 | 2020 |
| Adversarial imitation learning | 2010–2019 | 2020 |
| PPO fine-tuning | 2021–2022 | 2023 |

The final fit uses 2010–2020 for imitation learning and 2021–2023 for fine-tuning. Evaluation uses available trading dates from January 1, 2024 through September 29, 2025.

## Training options

[configs/default.json](../configs/default.json) holds the example tickers, random seed, network settings, optimizer parameters and barrier coefficients. Changing the basket requires training a new policy. Each output dimension corresponds to one specific ticker.

- `expert_episodes` sets the PPO expert training budget.
- `refit_episodes` specifies the number of GAIL and PPO episodes in the final fit.
- `--select` uses the validation periods to choose episode counts within `selection_budget` before refitting.
- `--cache` selects the demonstration directory. Use a new directory after changing the price history or expert settings.
- `--out` names a new directory for the run.

## Execution and verification

The simulator starts in cash. At each decision, the policy proposes integer trades. The execution layer enforces the cash, inventory and order limits and applies the drawdown constraint. It charges transaction fees and marks the portfolio at the next close.

The training directory contains the policy weights and configuration. Evaluation checks the ticker list against the selected checkpoint. The optional `--verify` flag checks the bundled checkpoint, input fingerprints and replay checksums against [the reference manifest](../reference/checksums.json). Use it only with the matching input snapshot.

Run `python -m brag train --help` or `python -m brag evaluate --help` for all command-line options.
