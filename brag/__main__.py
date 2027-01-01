"""Train or evaluate a BRaG portfolio policy."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

# The original experiment used one CPU thread. Set this before importing BLAS.
for name in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"


def arguments():
    parser = argparse.ArgumentParser(prog="python -m brag", description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train", help="Rebuild demonstrations and fit both stages")
    train.add_argument(
        "--select",
        action="store_true",
        help="Choose the number of episodes on the validation periods",
    )
    train.add_argument(
        "--cache", type=Path, default=Path("runs/cache"), help="Verified demonstration cache"
    )
    evaluate = modes.add_parser("evaluate", help="Backtest a frozen checkpoint on one test episode")
    evaluate.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/policy.pt"),
        help="PyTorch checkpoint (default: bundled policy)",
    )
    evaluate.add_argument(
        "--verify",
        action="store_true",
        help="Require the reference checkpoint, both data fingerprints and all traces",
    )
    for mode, name in [(train, "fit"), (evaluate, "test")]:
        mode.add_argument(
            "--data", type=Path, default=Path("data/prices.csv"), help="Long-format CSV"
        )
        mode.add_argument(
            "--out", type=Path, default=Path("runs") / name, help="New output directory"
        )
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Missing price CSV. Run python download.py or pass --data FILE.")
    if args.out.exists():
        parser.error(f"{args.out} already exists. Supply a new --out path.")
    if args.mode == "evaluate" and not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint {args.checkpoint}")
    return args


def main():
    args = arguments()
    from brag.experiment import evaluate, prepare_examples, train
    from brag.market import ROOT, load_data
    from brag.networks import Settings

    if args.mode == "evaluate":
        report = evaluate(args.checkpoint, args.data, args.out, verify=args.verify)
        print(json.dumps(report["metrics"], indent=2))
        if args.verify:
            print("Reference checks", report["matches_reference"])
        print(f"Evaluation written to {args.out}")
        return

    cfg = json.loads((ROOT / "configs/default.json").read_text())
    seed = cfg["seed"]
    net = Settings(**cfg["settings"])
    dev = load_data(args.data, window=net.window, kappa=net.kappa)
    # Separate demonstrations by ticker universe, without reading holdout rows.
    basket = sha256(json.dumps(dev.tickers).encode()).hexdigest()[:16]
    name = "default" if list(dev.tickers) == cfg["tickers"] else f"basket-{basket}"
    demos = prepare_examples(name, dev, seed, cfg["expert_episodes"], 0, args.cache)
    checkpoint = train(
        name,
        dev,
        demos,
        net,
        seed,
        *cfg["selection_budget"],
        args.out,
        fixed=None if args.select else cfg["refit_episodes"],
    )
    print(f"Saved policy to {checkpoint}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        raise SystemExit(f"BRaG: {error}") from None
