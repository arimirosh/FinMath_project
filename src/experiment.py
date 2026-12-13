import argparse
import hashlib
import json
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from model import Config, facts, simulate

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "sp500_fred.csv"
RESULTS_DIR = ROOT / "results"


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, frame):
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def main(results_dir=RESULTS_DIR):
    if not DATA_FILE.exists():
        raise FileNotFoundError("Run 'python src/download_data.py' to get the FRED data first")

    data = DATA_FILE.read_bytes()
    raw = pd.read_csv(BytesIO(data), parse_dates=[0])
    raw.columns = ["date", "close"]
    raw["close"] = pd.to_numeric(raw["close"], errors="coerce")
    raw = raw.dropna()
    train = raw[raw["date"] < "2024-01-01"]
    validation = raw[raw["date"] >= "2024-01-01"]
    train_facts = facts(np.diff(np.log(train["close"])))
    validation_facts = facts(np.diff(np.log(validation["close"])))
    meta = dict(
        source="https://fred.stlouisfed.org/series/SP500",
        instrument="S&P 500 price index, no dividends",
        file_sha256=hashlib.sha256(data).hexdigest(),
        train_start=str(train["date"].iloc[0].date()),
        train_end=str(train["date"].iloc[-1].date()),
        train_n=len(train),
        validation_start=str(validation["date"].iloc[0].date()),
        validation_end=str(validation["date"].iloc[-1].date()),
        validation_n=len(validation),
        train=train_facts,
        validation=validation_facts,
        analysis_plan_sha256=hashlib.sha256((ROOT / "analysis_plan.json").read_bytes()).hexdigest(),
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = results_dir / "data_summary.json"
    if metadata_path.exists():
        saved_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved_meta["file_sha256"] != meta["file_sha256"]:
            raise ValueError("The input CSV differs from these results. Use a new --results-dir.")
    else:
        write_json(metadata_path, meta)

    base = Config(initial_sigma=train_facts["vol"])
    calibration_path = results_dir / "calibration.csv"
    if calibration_path.exists():
        grid = pd.read_csv(calibration_path)
    else:
        rows = []
        for impact in [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]:
            config = replace(base, impact=impact, access="off")
            runs = [simulate(config, seed) for seed in range(1000, 1005)]
            vol = np.mean([run["vol"] for run in runs])
            loss = np.log(vol / train_facts["vol"])**2
            rows.append(dict(impact=impact, mean_vol=vol, loss=loss))
            print(f"Calibration: impact={impact:g}, annual volatility={vol:.4f}", flush=True)
        grid = pd.DataFrame(rows)
        write_csv(calibration_path, grid)
    impact = float(grid.loc[grid["loss"].idxmin(), "impact"])
    base = replace(base, impact=impact)
    config_path = results_dir / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != asdict(base):
            raise ValueError("The baseline differs from these results. Use a new --results-dir.")
    else:
        write_json(config_path, asdict(base))

    configurations = [
        ("off", replace(base, access="off"), 10000),
        ("all", base, 20000),
        ("rich", replace(base, access="rich"), 30000),
    ]
    for index, beta in enumerate([0.01, 0.025, 0.075, 0.10]):
        configurations.append((f"beta_{beta}", replace(base, beta=beta), 40000 + 1000 * index))

    logs_dir = results_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    for name, config, first_seed in configurations:
        path = results_dir / f"{name}.csv"
        if path.exists():
            continue
        rows = []
        for run in range(40):
            log_path = logs_dir / f"{name}_{run:02}.npz"
            rows.append(simulate(config, first_seed + run, log_path))
            if (run + 1) % 10 == 0:
                print(f"{name}: {run + 1}/40", flush=True)
        write_csv(path, pd.DataFrame(rows))
    print(f"Simulation results: {results_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate and run the market simulation.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    main(parser.parse_args().results_dir)
