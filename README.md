# BRaG

**Learning Stock Trading Policies via Barycenter-Based Adversarial Inverse Reinforcement Learning**

[Installation](#installation) · [Training](#training) · [Evaluation](#evaluation) · [Data and configuration](docs/replication.md)

BRaG learns a trading policy from several expert strategies. It combines their demonstrations using a Wasserstein barycenter, reconstructs a portfolio trajectory, and trains a PyTorch policy through adversarial imitation learning and PPO. A control barrier function filters the proposed trades before execution.

## Installation

From the repository root, create a Python 3.12 environment on macOS or Linux. Training and evaluation run on the CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use synthetic prices and run offline after installation.

## Training

To train from scratch with the [default configuration](configs/default.json), run the following commands from the repository root. The downloader builds daily prices from quotes and corporate actions using float32 dividend factors.

```bash
python download.py --out data/prices.csv
python -m brag train --data data/prices.csv --out runs/fit
```

The training command rebuilds the expert demonstrations and initializes a new policy. The bundled checkpoint is used only for evaluation.

### Custom tickers

Pass symbols to the downloader or [supply your own CSV](docs/replication.md#csv-format). Training records the ticker order in the new checkpoint.

```bash
python download.py --tickers AAPL MSFT NVDA --out data/custom.csv
python -m brag train --data data/custom.csv --out runs/custom
python -m brag evaluate --data data/custom.csv --checkpoint runs/custom/policy.pt --out runs/custom-test
```

### Optional episode selection

To choose the number of training episodes using the validation periods, add `--select`.

```bash
python -m brag train --data data/prices.csv --select --out runs/selected
```

## Evaluation

Use the same tickers for training and evaluation. To evaluate the policy you just trained, run

```bash
python -m brag evaluate --data data/prices.csv --checkpoint runs/fit/policy.pt --out runs/test
```

The bundled [example policy](checkpoints/policy.pt) uses the default basket and the same adjustment method. Use the default CSV from the training instructions to check it against the [reference checksums](reference/checksums.json).

```bash
python -m brag evaluate --data data/prices.csv --verify --out runs/example
```

Use a new output directory for each run. See the [configuration guide](docs/replication.md) for the data format, chronological splits and verification options.

## Implementation

| Component | Source |
| --- | --- |
| Market features and rule-based experts | [market.py](brag/market.py) |
| Portfolio accounting and transaction costs | [portfolio.py](brag/portfolio.py) |
| Wasserstein barycenter and trajectory reconstruction | [barycenter.py](brag/barycenter.py) |
| Actor, critic and discriminator | [networks.py](brag/networks.py) |
| Financial constraints and barrier projection | [projection.py](brag/projection.py) |
| GAIL and PPO training | [learning.py](brag/learning.py) |
| Model selection and evaluation | [experiment.py](brag/experiment.py) |

## License

The code, documentation and bundled policy are available under the [MIT License](LICENSE). Third-party libraries and market data remain subject to their respective terms.
