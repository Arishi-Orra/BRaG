# BRaG · DJI

**Learning Stock Trading Policies via Barycenter-Based Adversarial Inverse Reinforcement Learning**

[Quick start](#quick-start) · [Training](#training) · [Reproduction guide](docs/replication.md) · [Configuration](configs/dji.json) · [Expected results](reference/dji_seed45.json)

BRaG combines the trades of four rule-based experts and a PPO agent into a single demonstration. A PyTorch policy first learns to imitate that demonstration, then learns from portfolio returns. A control barrier function (CBF) filters orders against a predicted drawdown constraint.

This repository covers the **DJI experiment with seed 45**. It includes the trained policy, training and evaluation code, a ticker-based downloader and offline tests. No market quotes are bundled.

## Quick start

Run from the repository root with Python 3.12 on macOS or Linux. The experiment uses the CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# No market data or network access needed after installation for these tests.
python -m unittest discover -s tests -v

# Fetch the fixed 30-stock basket, then evaluate the bundled policy.
python download.py
python -m brag evaluate --out runs/frozen
```

Open `runs/frozen/performance.svg` for the return and drawdown curves. The same directory contains `evaluation.json` and three CSV files with the requested orders, executed trades and daily ledger. Give each new evaluation a different `--out` directory.

### Download specific tickers

```bash
python download.py --tickers AAPL MSFT NVDA --start 2020-01-01 --end 2024-12-31 --out data/example.csv
```

Both dates are inclusive. The standalone downloader accepts a single ticker or a list. The supplied model requires all 30 symbols in [configs/dji.json](configs/dji.json). Run `python download.py` without arguments for the full experiment. The [data guide](docs/replication.md#data-contract) explains the format and how to use an existing CSV.

## Results

The reference spans **2 January 2024 to 29 September 2025**. Seed 45 had the highest test return of the five archived seeds. This is one selected episode, and it should be reported as such. All metrics below use the same frozen checkpoint and the original 100-share trading limits.

| Price history | Cumulative return | Annualized return | Sharpe | Max drawdown | Win ratio | Calmar | Sortino |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived study snapshot | 54.379% | 28.529% | 1.817 | 10.607% | 88.657% | 2.690 | 2.860 |
| Fresh download during release testing | 53.302% | 28.010% | 1.804 | 10.570% | 88.071% | 2.650 | 2.840 |

Adjusted prices can change retrospectively. The download command retrieves the provider's current revision. The evaluator reports whether the inputs, checkpoint, trades and metrics match the archived run. [Strict verification](docs/replication.md#verifying-the-reference) requires the original price history.

![Archived DJI episode with cumulative return, realized drawdown and infeasible CBF decisions](docs/dji-seed45.svg)

On the archived panel, the actor proposed the same 30-stock vector on all 436 decision dates. The portfolio and risk constraints produced 318 distinct executed vectors. This return measures the **combined policy and execution filter**. It does not demonstrate that the raw actor changed its orders in response to market conditions.

| Diagnostic on the archived panel | Daily decisions |
| --- | ---: |
| Financial violations before / after execution | 436 / 0 |
| Predicted CBF violations before / after execution | 38 / 32 |
| Infeasible CBF problems using the fallback | 32 |
| Realized one-step barrier violations | 7 |
| Realized drawdowns above 20% | 0 |

## Training

```bash
# Rebuild expert demonstrations and refit for the recorded episode counts.
python -m brag train --out runs/fit
python -m brag evaluate --checkpoint runs/fit/policy.pt --out runs/refit-test
```

Training uses the selected hyperparameters from trial 94 and five full episodes per stage. To reselect episode counts on the development years, run `python -m brag train --select --out runs/selected`. Training excludes the test window. Retraining with revised prices or a different numerical environment can produce different weights.

## Reading the implementation

| Paper component | Where to start |
| --- | --- |
| Price features and expert signals | [market.py](brag/market.py) |
| Portfolio dynamics, transaction costs and feasibility | [portfolio.py](brag/portfolio.py) |
| Section 4.2 · Barycenter and chronological replay | [barycenter.py](brag/barycenter.py) |
| Section 4.3 · Discriminator and actor–critic | [networks.py](brag/networks.py) |
| Section 4.4 · Integer CBF projection and fallback | [projection.py](brag/projection.py) |
| Section 4.5 · Rollouts, GAIL, PPO and metrics | [learning.py](brag/learning.py) |
| Selection, refitting and replay verification | [experiment.py](brag/experiment.py) |

See the [reproduction guide](docs/replication.md) for the data splits, expert weights, loss conventions, numerical solver, metric definitions and limitations.

## License

The BRaG source code, documentation and bundled checkpoint are released under the [MIT License](LICENSE). Third-party libraries and market data remain subject to their respective terms.
