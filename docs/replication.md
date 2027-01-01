# Data and configuration

## Price data

Run [download.py](../download.py) from the repository root. It accepts space-separated or comma-separated ticker symbols, inclusive dates and an output path.

```bash
python download.py --tickers AAPL MSFT NVDA --start 2010-01-01 --end 2025-09-29 --out data/prices.csv
```

The downloader uses adjusted daily prices. It leaves an existing CSV untouched. Keep the input file with your experiment so the same observations are available for replay.

To use another data source, pass `--data path/to/prices.csv` to both `train` and `evaluate`. Provide one row per trading date and symbol with these columns.

| Column | Content |
| --- | --- |
| `date` | Trading date in YYYY-MM-DD format |
| `tic` | Ticker symbol, preserved as text |
| `close` | Adjusted closing price |
| `high` | Daily high on the same price basis |
| `low` | Daily low on the same price basis |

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
