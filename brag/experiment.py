"""Data provenance, chronological selection, refitting and out-of-sample reporting."""

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from brag.barycenter import Demonstrations, generate, make_experts
from brag.learning import barrier, fit, metrics, rollout
from brag.market import ROOT, load_data, split
from brag.networks import ActorCritic, Settings, state_stats
from brag.portfolio import validate_trajectory
from brag.report import write_chart

ARTIFACT_VERSION = 2


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def fingerprint(m):
    # Test prices must not affect training, selection or cache keys.
    h = hashlib.sha256(repr(m.tickers).encode())
    for x in (m.dates, m.prices, m.tradable, m.features, m.lower_returns, m.signals):
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def data_summary(m):
    missing = np.where(~m.tradable)
    return {
        "first": str(m.dates[0]),
        "last": str(m.dates[-1]),
        "dates": len(m.dates),
        "unavailable": [[str(m.dates[i]), str(m.tickers[j])] for i, j in zip(*missing)],
    }


def prepare_examples(name, m, seed, expert_episodes, joint_iterations, cache=Path("runs/cache")):
    """The expert PPO is fitted on 2010–19 only, then frozen for both datasets."""
    cache = Path(cache) / name / f"seed-{seed}-ppo-{expert_episodes}-joint-{joint_iterations}"
    settings = Settings()
    parts = split(m)
    train = parts["gail"]
    refit = m.period("2010-01-01", "2020-12-31")
    signature = {
        "version": ARTIFACT_VERSION,
        "market": name,
        "tickers": list(m.tickers),
        "seed": seed,
        "expert_episodes": expert_episodes,
        "joint_iterations": joint_iterations,
        "pretraining": fingerprint(refit),
        "expert_config": asdict(settings),
    }
    meta = cache / "manifest.json"
    if meta.exists():
        info = json.loads(meta.read_text())
        if info["inputs"] != signature:
            raise ValueError(f"Stale demonstrations in {cache}. Choose a fresh cache directory.")
        result = []
        for stage, data in (("selection", train), ("refit", refit)):
            path = cache / f"{stage}.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != info[stage]["sha256"]:
                raise ValueError(f"Changed demonstration data in {path}")
            with np.load(path, allow_pickle=False) as arr:
                if not np.array_equal(arr["dates"], data.dates[:-1]):
                    raise ValueError("Demonstration dates changed")
                demos = Demonstrations(arr["states"], arr["actions"], info[stage], arr["terminal"])
                validate_trajectory(data, demos.states, demos.actions, demos.terminal)
                result.append(demos)
        return result
    seed_all(seed)
    policy, scores = make_experts(train, parts["expert_validation"], settings, expert_episodes)
    cache.mkdir(parents=True, exist_ok=True)
    info = {"inputs": signature, "weight_validation": data_summary(parts["expert_validation"])}
    result = []
    for stage, data in (("selection", train), ("refit", refit)):
        print(f"{name} seed {seed} generating {stage} expert pairs", flush=True)
        demos = generate(data, policy, scores, seed, joint_iterations=joint_iterations)
        path = cache / f"{stage}.npz"
        np.savez_compressed(
            path,
            dates=data.dates[:-1],
            states=demos.states,
            actions=demos.actions,
            terminal=demos.terminal,
        )
        info[stage] = dict(demos.diagnostics, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        demos.diagnostics = info[stage]
        result.append(demos)
    save_json(meta, info)
    return result


def select(m, examples, cfg, seed, max_gail, max_fine):
    seed_all(seed)
    d = split(m)
    _, _, log = fit(
        d["gail"],
        d["fine"],
        examples,
        cfg,
        max_gail,
        max_fine,
        gail_validation=d["expert_validation"],
        fine_validation=d["validation"],
    )
    return log


def train(name, m, demos, cfg, seed, max_gail, max_fine, output, *, fixed=None):
    """Select update counts without looking at test. Refit from scratch."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    # The public recipe can use the recorded counts, or select them anew
    # using only 2020 and 2023. Either route refits from a fresh RNG state.
    if fixed is None:
        log = select(m, demos[0], cfg, seed, max_gail, max_fine)
    else:
        log = {"selected": list(fixed), "source": "fixed configuration"}
    save_json(out / "selection.json", log)
    seed_all(seed)
    gail = m.period("2010-01-01", "2020-12-31")
    fine = m.period("2021-01-01", "2023-12-31")
    print(f"{name} seed {seed} refit with {log['selected']} full episodes", flush=True)
    pre, final, history = fit(gail, fine, demos[1], cfg, *log["selected"])
    save_json(out / "refit.json", history)
    config = {
        "version": ARTIFACT_VERSION,
        "market": name,
        "seed": seed,
        "settings": asdict(cfg),
        "tickers": list(m.tickers),
        "development": fingerprint(m),
        "validation_splits": {k: data_summary(v) for k, v in split(m).items()},
        "refit": [data_summary(gail), data_summary(fine)],
        "episodes": log["selected"],
        "demonstrations": [d.diagnostics for d in demos],
    }
    save_json(out / "config.json", config)
    for filename, policy in (("pretrained.pt", pre), ("policy.pt", final)):
        torch.save({"policy": policy.state_dict(), "config": config}, out / filename)
    return out / "policy.pt"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(checkpoint, data, out, *, verify=False):
    """Replay a frozen policy. Record input, weight and trace provenance separately."""
    reference = json.loads((ROOT / "reference/dji_seed45.json").read_text())
    config = json.loads((ROOT / "configs/dji.json").read_text())
    checkpoint = Path(checkpoint)
    checksum = digest(checkpoint)
    if (
        checkpoint.resolve() == (ROOT / "checkpoints/dji_seed45.pt").resolve()
        and checksum != reference["checkpoint_sha256"]
    ):
        raise ValueError("Bundled weights failed SHA-256 verification")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = ck["config"]
    if (
        meta.get("version") != ARTIFACT_VERSION
        or meta["market"] != "Dow30"
        or config["tickers"] != meta["tickers"]
    ):
        raise ValueError("Checkpoint and study universe are incompatible")
    cfg = Settings(**meta["settings"])
    seed_all(meta["seed"])
    market = load_data(data, meta["tickers"], include_test=True, window=cfg.window, kappa=cfg.kappa)
    dev = market.period("2010-01-01", "2023-12-31")
    trade = market.period("2024-01-01", "2025-09-29")
    before, after = fingerprint(dev), fingerprint(trade)
    checks = {
        "checkpoint": checksum == reference["checkpoint_sha256"],
        "development": before == reference["development_fingerprint"],
        "test": after == reference["test_fingerprint"],
    }
    if verify and not all(checks.values()):
        raise ValueError(
            f"Strict replay requires the archived inputs and checkpoint. Matches: {checks}"
        )
    if not checks["development"] or not checks["test"]:
        print("Data differ from the study snapshot. This is a new backtest.", flush=True)
    if before != meta["development"]:
        print("The checkpoint was trained on a different data revision.", flush=True)
    # State normalization is part of the checkpoint and is restored by load_state_dict.
    policy = ActorCritic(state_stats(dev), len(market.tickers), cfg)
    policy.load_state_dict(ck["policy"], strict=True)
    cbf = barrier(cfg)
    print(f"Replaying {len(trade.dates) - 1} trading decisions on CPU", flush=True)
    path = rollout(trade, policy, cbf=cbf)
    result = metrics(path, trade, cbf)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    path.records.to_csv(out / "transitions.csv", index=False, lineterminator="\n")
    for label, orders in (("filled", path.fills), ("requested", path.proposals)):
        pd.DataFrame(orders, index=trade.dates[:-1], columns=market.tickers).to_csv(
            out / f"{label}.csv", index_label="date", lineterminator="\n"
        )
    write_chart(path.records, cbf.maximum, out / "performance.svg")
    traces = {file: digest(out / file) for file in reference["trace_sha256"]}
    checks["traces"] = traces == reference["trace_sha256"]
    checks["metrics"] = all(
        result[k] is not None and np.isclose(result[k], v, rtol=1e-10, atol=1e-10)
        for k, v in reference["metrics"].items()
    )
    report = {
        "seed": meta["seed"],
        "market": meta["market"],
        "data": data_summary(trade),
        "development_fingerprint": before,
        "test_fingerprint": after,
        "checkpoint_sha256": checksum,
        "trace_sha256": traces,
        "matches_reference": checks,
        "metrics": result,
    }
    save_json(out / "evaluation.json", report)
    if verify and not all(checks.values()):
        raise ValueError(f"Reference mismatch. Inspect {out / 'evaluation.json'}")
    return report
