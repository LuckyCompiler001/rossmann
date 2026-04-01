#!/usr/bin/env python3
"""Quality prober for Rossmann training runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate validation metrics for Rossmann runs.")
    parser.add_argument(
        "--round-index",
        type=int,
        required=True,
        help="Tracking index used to create ./prober_result/round<index>.",
    )
    parser.add_argument(
        "--validation-path",
        type=Path,
        default=BASE_DIR / "artifacts" / "validation_predictions.csv",
        help="CSV containing validation targets and predictions.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "prober_result",
        help="Directory root where per-round metrics will be written.",
    )
    return parser.parse_args()


def load_validation_frame(path: Path) -> pd.DataFrame:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Validation file not found at {path}")
    df = pd.read_csv(path, parse_dates=["Date"])
    required_cols = {"Sales", "Prediction"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Validation frame missing columns: {missing}")
    return df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if len(y_true) == 0:
        raise ValueError("Validation arrays are empty; cannot compute metrics.")

    diff = y_true - y_pred
    rmse = float(np.sqrt(np.mean(np.square(diff))))
    mae = float(np.mean(np.abs(diff)))

    mask = y_true != 0
    if mask.any():
        rmspe = float(np.sqrt(np.mean(np.square(diff[mask] / y_true[mask]))))
        mape = float(np.mean(np.abs(diff[mask] / y_true[mask])))
    else:
        rmspe = float("nan")
        mape = float("nan")

    ss_res = float(np.sum(np.square(diff)))
    ss_tot = float(np.sum(np.square(y_true - np.mean(y_true))))
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else float("nan")

    smape = float(
        np.mean(
            np.where(
                (np.abs(y_true) + np.abs(y_pred)) == 0,
                0.0,
                np.abs(diff) / ((np.abs(y_true) + np.abs(y_pred)) / 2.0),
            )
        )
    )

    return {
        "rmse": rmse,
        "mae": mae,
        "rmspe": rmspe,
        "mape": mape,
        "smape": smape,
        "r2": r2,
    }


def write_metrics(round_index: int, metrics: Dict[str, float], output_dir: Path) -> None:
    round_dir = output_dir / f"round{round_index}"
    round_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = round_dir / "metrics.json"
    payload = {"round_index": round_index, **metrics}
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, sort_keys=True)

    text_lines = [f"Round {round_index} metrics:"]
    for key, value in payload.items():
        if key == "round_index":
            continue
        if isinstance(value, bool):
            text_lines.append(f"- {key}: {value}")
        elif isinstance(value, int):
            text_lines.append(f"- {key}: {value}")
        elif isinstance(value, float):
            text_lines.append(f"- {key}: {value:.6f}")
        else:
            text_lines.append(f"- {key}: {value}")
    (round_dir / "metrics.txt").write_text("\n".join(text_lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    validation_frame = load_validation_frame(args.validation_path)
    y_true = validation_frame["Sales"].to_numpy(dtype=float)
    y_pred = validation_frame["Prediction"].to_numpy(dtype=float)
    metrics = compute_metrics(y_true, y_pred)
    metrics["num_samples"] = int(len(validation_frame))

    output_dir = args.output_dir.expanduser().resolve()
    write_metrics(args.round_index, metrics, output_dir)
    print(f"Stored metrics for round {args.round_index} under {output_dir}/round{args.round_index}")


if __name__ == "__main__":
    main()
