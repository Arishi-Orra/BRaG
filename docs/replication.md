# Replicating the DJI experiment

[Quick start](../README.md) · [Study configuration](../configs/dji.json) · [Reference metrics](../reference/dji_seed45.json)

## What is fixed

The run uses the original checkpoint, seed 45, and hyperparameters from trial 94. The trading universe consists of 30 fixed symbols in alphabetical order, including INTC and NVDA. This is a historical experiment on a fixed basket. Changes in index membership are outside its scope, so survivorship bias is possible.

| Stage | Fit period | Selection period | Budget |
| --- | --- | --- | --- |
| PPO expert | 2010–2019 | 2020 for expert weights | 5 episodes |
| GAIL | 2010–2019 | 2020 | 10 candidate episode counts |
| Return-based PPO | 2021–2022 | 2023 | 10 candidate episode counts |
| GAIL refit | 2010–2020 | Fixed | 5 episodes |
| PPO refit | 2021–2023 | Fixed | 5 episodes |
| Deterministic evaluation | None | 2 Jan 2024 – 29 Sep 2025 | 1 episode, 436 decisions |

The original search screened 200 configurations proposed by Hyperopt TPE with seed 42. Each received one episode per stage. The eight highest-scoring successful configurations advanced to ten episodes per stage. Trial 94 led the successful finalists by 2023 cumulative return. The released recipe starts from that configuration. It omits the asynchronous search and the other markets.

For each training seed, development returns determined the stage lengths. For seed 45 both were five. Run `python -m brag train --select --out runs/selection` to repeat episode selection on the available data. The default command reuses the recorded counts. Both paths reset the RNG before the final fit. The expert policy and its 2020 validation scores stay fixed.

The five frozen test runs had cumulative returns of 46.330%, 38.176%, 28.746%, 54.379% and 33.722% for seeds 42 through 46, respectively. This release highlights the highest observed test return, so its result should be interpreted as a selected case. The five runs share the same calendar.

## Data contract

`download.py` requests daily, adjusted OHLC quotes from [Yahoo Finance](https://finance.yahoo.com/) via [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html). Use a data source that you are permitted to access. Prices and generated trajectories stay local. The downloader accepts inclusive start and end dates and refuses to overwrite a file.

A compatible CSV needs these columns in long format.

| Field | Meaning |
| --- | --- |
| `date` | Trading date in YYYY-MM-DD format |
| `tic` | Ticker in the [study universe](../configs/dji.json) |
| `close` | Positive adjusted close |
| `high`, `low` | Daily high and low on the same adjustment basis |

The reference contains 3,959 dates per symbol, of which 437 are test closes. The final close marks the portfolio after the last decision. Features use each stock's own history. A missing close disables trading and carries forward the most recent valid mark for valuation. Initial marks must be available. Missing highs and lows fall back to the current close. No future price is used to fill a gap.

Dividends, splits, corrections and provider rounding can change adjusted observations even for old dates. Save the exact CSV used in each run privately. A new download can change the model inputs, the projected orders and the return. The scripts never adjust prices to reach a target return.

### What changed on a fresh download

During release testing the downloader returned the same 118,770 ticker-date pairs as the archived snapshot. The adjusted values differed. The original checkpoint returned 53.302% on that download. A separate run of the fixed-count training command on the same download yielded 55.184% cumulative return, a Sharpe ratio of 1.583 and 12.854% maximum drawdown. The refit still proposed a single distinct order vector. It required 79 infeasible-CBF fallbacks. These values describe one data revision and one training run. The bundled checkpoint and the 54.379% reference remain the original experiment.

## From prices to an executed order

1. **Observation.** The actor receives cash, prices, shares and eight feature blocks. For 30 stocks this is a 301-dimensional vector. The simulator also stores the peak portfolio value, quote mask and risk forecast. Training estimates the observation normalizer on GAIL fit dates and stores it as PyTorch buffers.
2. **Experts.** Bollinger bands, cross-sectional momentum, a moving-average crossover, time-series momentum and a PPO agent provide executed trajectories. Nonnegative validation Sharpe ratios determine weights. If every score is nonpositive, all five weights are equal.
3. **Reconstruction.** Project normalized state–action pairs along 200 random directions and average their ordered projections. Compare a replay of the back-projected orders with a replay targeting weighted holdings. Refine the lower-loss trajectory for up to eight sweeps. At each date replay uses historical prices and indicators, then executes a financially feasible integer order. Cash and shares follow from previous trades. The CBF is absent from this reconstruction. The resulting pairs approximate the barycenter. The code checks their full empirical transport cost and a pairwise lower bound.
4. **Imitation.** A PyTorch discriminator draws discounted samples from the reconstructed pairs and the policy's executed pairs. Its positive class is the policy. GAIL uses the negative log probability of that class as the reward.
5. **Fine-tuning.** A new Adam optimizer updates the pretrained actor–critic using portfolio returns. PPO scores the sampled proposal, retaining the dropout mask from the rollout. The barrier penalty uses the proposal likelihood ratio. Both learned-policy stages apply the execution filter, while the five experts use ordinary financial execution.
6. **Evaluation.** Select the most probable integer quantity for each stock. Check financial and predicted barrier feasibility, execute the filtered vector once, and mark the result at the next close. No optimizer runs during evaluation.

## Execution and accounting

An episode starts with 1,000,000 in cash and no shares. The simulator allows up to 100 shares per asset in either direction and charges 0.1% of traded value on each side. It disallows short positions and borrowing. Sale proceeds may fund purchases on the same date. Quotes and execution use the same daily close. Slippage, market impact and execution latency are omitted.

The lower-return forecast uses the previous 20 returns through day `t−1` with one population standard deviation subtracted from the mean. The CBF target is 20% and its decay coefficient is 0.1. If the nearest admissible order problem is infeasible, the fallback maximizes predicted wealth over financially feasible orders with the same share limits. A zero order can still leave existing inventory exposed to a predicted loss.

The integer projection first tries one active constraint at a time. Difficult binary covering problems use HiGHS, with an exact integer-cost dynamic program after five seconds for eligible cases. Joint constraints use SCIP. Tied optimal orders can change later holdings across environments. A numerical solver failure raises an error. Only a financially feasible fallback counts as an infeasible CBF decision.

## Reading the output

| File | Contents |
| --- | --- |
| `evaluation.json` | Input and checkpoint fingerprints, trace checks, performance and constraint statistics |
| `requested.csv` | Integer proposals before execution, one column per asset |
| `filled.csv` | Actual trades in the same order |
| `transitions.csv` | Decision and valuation dates, wealth, peak, fees, drawdown, forecast margins and filter status |
| `performance.svg` | Cumulative return, fallback dates and realized drawdown |

For a retrained model, `selection.json` records the selected episode counts, `refit.json` contains the training history and `config.json` includes the expert weights and reconstruction diagnostics. `pretrained.pt` and `policy.pt` hold the GAIL and final PyTorch states. Reusing a demonstration cache requires matching dates, settings, inputs and checksums. Use `--cache runs/new-cache` if any input changes.

### Metric definitions

- Cumulative return is the change in wealth divided by initial wealth. Annualized return is `(final NAV / initial NAV) ** (252 / N) - 1`, where `N` counts daily returns.
- Sharpe uses the sample standard deviation of daily returns and a zero risk-free rate. Sortino uses the root mean square of the negative part of daily returns over all days. Both are annualized with the square root of 252. Volatility uses the sample standard deviation and the same scaling.
- Maximum drawdown is the largest percentage decline from the running peak. Calmar divides annualized return by maximum drawdown.
- Win ratio counts profitable sale orders using fee-adjusted average inventory cost. Each asset sold on a given day counts once. Open holdings are marked to market.
- `triggers` and `post_cbf` count negative predicted barrier margins before and after projection, using a tolerance of 1e-12. `physical_violations` and `post_financial` refer to financial feasibility. Each count uses daily order vectors.
- `realized_condition` counts failures of the one-step decay inequality using observed next closes. `drawdown_breach_days` counts closes above the 20% drawdown threshold. These events can differ.

## Verifying the reference

Use the bundled weights and an authorized local copy of the original panel.

```bash
python -m brag evaluate --data /path/to/Dow30.csv --verify --out runs/verified
```

The command checks the checkpoint hash, both processed-data fingerprints, all three trace files and the reference metrics. A mismatch exits with an error. For a revised dataset or a refit, omit `--verify` and inspect `matches_reference`. Independently saved weights can contain identical tensors with different file hashes.

### Comparing a refit with the released model

The release check rebuilt both demonstration sets from the study snapshot, then retrained the policy. All ten tensors in the final state dictionary matched exactly on the reference machine. To check a local refit, run the following from the project root.

```python
import torch


def state(path):
    return torch.load(path, map_location="cpu", weights_only=True)["policy"]


original = state("checkpoints/dji_seed45.pt")
refit = state("runs/fit/policy.pt")
torch.testing.assert_close(original, refit, rtol=0, atol=0)
```

The refit demonstration contains 2,768 transitions. For the archived input, its weighted empirical transport objective was 24.052276, with a pairwise lower bound of 24.037017. The development and refit demonstrations are separate. The same 2020 validation weights apply to both.

| Expert | Weight |
| --- | ---: |
| Bollinger bands | 0.156564 |
| Cross-sectional momentum | 0.241109 |
| Moving-average crossover | 0.087539 |
| Time-series momentum | 0.156380 |
| PPO | 0.358408 |

## Compute and reproducibility

The reference environment used Python 3.12 on an Apple Silicon CPU, one numerical thread and the versions in [requirements.txt](../requirements.txt). The fixed-count refit including demonstration generation took about 6.6 minutes on that machine. Evaluation took several minutes, with much of the time spent on a small number of integer solves. Hardware, solver versions and the data revision can change these times. A GPU is unnecessary. The offline tests use synthetic prices and check both optimizer stages, the fallback, portfolio accounting, forecast chronology and the bundled checkpoint.
