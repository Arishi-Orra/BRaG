"""Exercise release commands and weight compatibility without downloading prices."""

import itertools
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from brag.__main__ import main
from brag.cover import integer_cover
from brag.experiment import digest, prepare_examples, seed_all, train
from brag.learning import barrier, metrics, rollout
from brag.market import INDICATORS, ROOT, load_data, prepare
from brag.networks import ActorCritic, Settings, state_stats
from brag.portfolio import Portfolio
from brag.projection import DrawdownCBF
from brag.report import write_chart
from download import END, START, download, symbols
from tests.projection_check import verify_projection


def synthetic_market():
    """Short, deliberately irregular calendar spanning all development partitions."""
    rows = []
    for year in (2019, 2020, 2021, 2022, 2023):
        for day in range(1, 8):
            for i, tic in enumerate(("AAA", "BBB")):
                price = 20 + i + np.sin(day + i)
                rows.append((f"{year}-01-{day:02d}", tic, price, price + 1, price - 1))
    return pd.DataFrame(rows, columns=["date", "tic", "close", "high", "low"])


class ReleaseTests(unittest.TestCase):
    def test_fixed_checkpoint(self):
        config = json.loads((ROOT / "configs/default.json").read_text())
        ref = json.loads((ROOT / "reference/checksums.json").read_text())
        path = ROOT / "checkpoints/policy.pt"
        self.assertEqual(digest(path), ref["checkpoint_sha256"])
        ck = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("tickers", "settings", "seed"):
            self.assertEqual(ck["config"][key], config[key])
        self.assertEqual(config["refit_episodes"], ck["config"]["episodes"])
        n = len(config["tickers"])
        size = 1 + (2 + len(INDICATORS)) * n
        net = ActorCritic((torch.zeros(size), torch.ones(size)), n, Settings(**config["settings"]))
        net.load_state_dict(ck["policy"], strict=True)
        net.eval()
        action, *_ = net.propose(np.zeros(size), deterministic=True)
        self.assertEqual(action.shape, (n,))
        self.assertTrue((np.abs(action) <= 100).all())

    def test_downloader_contract(self):
        times = pd.DatetimeIndex(["2010-01-04", "2010-01-05"])
        frame = pd.DataFrame({"Close": [10, 11], "High": [11, 12], "Low": [9, 10]}, index=times)
        mock_data = pd.concat({"BBB": frame, "AAA": frame}, axis=1)
        with patch("yfinance.download", return_value=mock_data) as client:
            result = download(symbols(["bbb,aaa"]), START, END)
        self.assertEqual(result.tic.tolist(), ["AAA", "BBB", "AAA", "BBB"])
        self.assertEqual(client.call_args.kwargs["end"], "2025-09-30")
        self.assertTrue(client.call_args.kwargs["auto_adjust"])
        with self.assertRaises(ValueError):
            symbols(["AAPL", "aapl"])
        with patch("time.sleep"), patch("yfinance.download", return_value=mock_data):
            with self.assertRaisesRegex(RuntimeError, "CCC"):
                download(["AAA", "CCC"], START, END)

    def test_holdout_is_excluded_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "prices.csv"
            panel = synthetic_market()
            panel.loc[len(panel)] = ["2024-01-02", "HOLDOUT_ONLY", 999, 999, 999]
            panel.to_csv(source, index=False)
            market = load_data(source, ["AAA", "BBB"])
            self.assertEqual(market.dates[-1], "2023-01-07")
            with self.assertRaises(ValueError):
                load_data(source, ["AAA", "BBB"], include_test=True)

    def test_two_stage_training_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed_all(45)
            path = Path(tmp)
            market = prepare(synthetic_market())
            config = Settings(hidden=8, epochs=1, disc_hidden=8, disc_epochs=1)
            demos = prepare_examples("synthetic", market, 45, 1, 0, path / "cache")
            cached = prepare_examples("synthetic", market, 45, 1, 0, path / "cache")
            np.testing.assert_array_equal(cached[1].actions, demos[1].actions)
            checkpoint = train("synthetic", market, demos, config, 45, 1, 1, path / "fit")
            fixed = train(
                "synthetic", market, demos, config, 45, 1, 1, path / "fixed", fixed=(1, 1)
            )
            policy = ActorCritic(state_stats(market), 2, config)
            policy.load_state_dict(torch.load(checkpoint, weights_only=True)["policy"])
            fixed_state = torch.load(fixed, weights_only=True)["policy"]
            for key, value in policy.state_dict().items():
                torch.testing.assert_close(value, fixed_state[key], rtol=0, atol=0)
            risk = barrier(config)
            trajectory = rollout(market, policy, cbf=risk)
            report = metrics(trajectory, market, risk)
            self.assertEqual(report["decisions"], len(market.dates) - 1)
            self.assertEqual(report["post_financial"], 0)
            chart = path / "result.svg"
            write_chart(trajectory.records, risk.maximum, chart)
            root = ET.parse(chart).getroot()
            self.assertEqual(len(root.findall(".//{*}polyline")), 2)
            self.assertFalse(root.findall(".//{*}circle"))
            self.assertNotIn("infeasible", chart.read_text().lower())
            self.assertEqual(report["infeasible"], report["post_cbf"])

    def test_custom_basket_cli(self):
        """A policy trained with a different basket retains its own ticker order."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = path / "prices.csv"
            frame = synthetic_market()
            extra = frame.iloc[-10:].copy()
            extra["date"] = extra.date.str.replace("2023", "2024")
            panel = pd.concat([frame, extra]).replace({"tic": {"AAA": "0050", "BBB": "NA"}})
            panel.to_csv(data, index=False)
            fit, out = path / "model", path / "test"
            train_args = [
                "brag",
                "train",
                "--data",
                str(data),
                "--out",
                str(fit),
                "--cache",
                str(path / "cache"),
            ]
            with patch.object(sys, "argv", train_args):
                main()
            eval_args = [
                "brag",
                "evaluate",
                "--data",
                str(data),
                "--out",
                str(out),
                "--checkpoint",
                str(fit / "policy.pt"),
            ]
            with patch.object(sys, "argv", eval_args):
                main()
            self.assertEqual(
                json.loads((fit / "config.json").read_text())["tickers"], ["0050", "NA"]
            )
            self.assertEqual(json.loads((out / "evaluation.json").read_text())["data"]["dates"], 5)
            self.assertEqual(list(pd.read_csv(out / "filled.csv").columns), ["date", "0050", "NA"])
            panel.replace({"tic": {"NA": "OTHER"}}).to_csv(data, index=False)
            eval_args[eval_args.index("--out") + 1] = str(path / "invalid")
            with patch.object(sys, "argv", eval_args):
                with self.assertRaisesRegex(ValueError, "CSV tickers"):
                    main()

    def test_binary_cover_matches_exhaustive_search(self):
        rng = np.random.default_rng(45)
        choices = np.array(list(itertools.product([0, 1], repeat=9)))
        for _ in range(50):
            cost = rng.integers(1, 20, size=9)
            gain = rng.uniform(0.1, 9, size=9)
            need = gain.sum() * rng.uniform(0.05, 0.95)
            chosen = integer_cover(cost, gain, need)
            self.assertGreaterEqual(gain @ chosen, need)
            self.assertEqual(cost @ chosen, (choices[choices @ gain >= need] @ cost).min())

    def test_independent_projection_oracle(self):
        p = Portfolio(
            500.0,
            np.array([28.0, 39.0]),
            np.array([0, 5]),
            np.ones(2, bool),
            695.0,
            np.array([-0.08, 0.07]),
        )
        order = np.array([25, 15])
        fill, status = DrawdownCBF().project(p, order)
        verify_projection(
            p.prices, p.lower, p.live, p.cash, p.shares, p.peak, order, fill, status == "infeasible"
        )
