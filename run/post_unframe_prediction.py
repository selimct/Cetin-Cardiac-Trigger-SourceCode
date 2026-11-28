# Copyright (c) 2026 Furkan Selim Cetin <mail@furkancetin.dev>
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Developed at the German Cancer Research Center (DKFZ).

"""Expand 50 Hz live parquet logs back to a 400 Hz grid."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dkfz.live.io import repo_relative_path, resolve_input_paths
from dkfz.live.unframing import unframe_live_dataframe


def comma_list(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def output_path_for(
    input_path: Path,
    *,
    output: Path | None,
    output_dir: Path | None,
    suffix: str,
    multiple_inputs: bool,
) -> Path:
    if output is not None:
        if multiple_inputs:
            raise ValueError("--output can only be used with one input parquet.")
        return output

    name = f"{input_path.stem}{suffix}{input_path.suffix}"
    if output_dir is not None:
        return output_dir / name
    return input_path.with_name(name)


def unframe_prediction_all_events_df(
    df50: pd.DataFrame,
    *,
    factor: int | None = None,
    raw_idx_col: str = "raw_idx",
    block_index_col: str = "frame_idx",
    ecg_cols: tuple[str, ...] | None = None,
    target_cols: tuple[str, ...] | None = None,
    target_reduce: str = "max",
    raw_step: int = 1,
    sample_period_ms: float = 2.5,
    expand_time_ms: bool = True,
) -> pd.DataFrame:
    """Compatibility wrapper for the importable live parquet unframer."""
    return unframe_live_dataframe(
        df50,
        factor=factor,
        raw_idx_col=raw_idx_col,
        ecg_cols=ecg_cols,
        block_index_col=block_index_col,
        target_cols=target_cols,
        target_reduce=target_reduce,
        raw_step=raw_step,
        sample_period_ms=sample_period_ms,
        expand_time_ms=expand_time_ms,
    )


def convert_one(
    input_path: Path,
    output_path: Path,
    *,
    factor: int | None,
    raw_idx_col: str,
    block_index_col: str,
    ecg_cols: tuple[str, ...] | None,
    target_cols: tuple[str, ...] | None,
    target_reduce: str,
    raw_step: int,
    sample_period_ms: float,
    expand_time_ms: bool,
) -> None:
    df50 = pd.read_parquet(input_path)
    df400 = unframe_prediction_all_events_df(
        df50,
        factor=factor,
        raw_idx_col=raw_idx_col,
        block_index_col=block_index_col,
        ecg_cols=ecg_cols,
        target_cols=target_cols,
        target_reduce=target_reduce,
        raw_step=raw_step,
        sample_period_ms=sample_period_ms,
        expand_time_ms=expand_time_ms,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df400.to_parquet(output_path, compression="snappy")
    print(
        f"{repo_relative_path(input_path)}: "
        f"{len(df50):_} rows -> {len(df400):_} rows at "
        f"{repo_relative_path(output_path)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unframe 50 Hz prepped/prediction parquet files to 400 Hz rows."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Parquet files, directories, or glob patterns to convert.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output parquet path. Only valid with one input file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for converted parquets. Defaults beside each input.",
    )
    parser.add_argument(
        "--suffix",
        default="_unframed",
        help="Suffix for default output filenames. Defaults to _unframed.",
    )
    parser.add_argument(
        "--factor",
        type=int,
        default=None,
        help="Raw samples per frame; infer from ECG columns by default (8 at 50 Hz, 4 at 100 Hz).",
    )
    parser.add_argument("--raw-idx-col", default="raw_idx")
    parser.add_argument("--block-index-col", default="frame_idx")
    parser.add_argument(
        "--ecg-cols",
        type=comma_list,
        default=None,
        help="Comma-separated ECG prefixes before _t0.._t7. Defaults to inference.",
    )
    parser.add_argument(
        "--target-cols",
        type=comma_list,
        default=None,
        help="Comma-separated target columns to broadcast. Defaults to known columns present.",
    )
    parser.add_argument(
        "--target-reduce",
        default="max",
        choices=("center", "last", "mean", "max"),
        help="Target reducer contract used by the core unframer.",
    )
    parser.add_argument("--raw-step", type=int, default=1)
    parser.add_argument(
        "--sample-period-ms",
        type=float,
        default=2.5,
        help="400 Hz sample period used when expanding time_ms.",
    )
    parser.add_argument(
        "--repeat-time-ms",
        action="store_true",
        help="Repeat each 50 Hz time_ms instead of expanding to 400 Hz sample times.",
    )
    args = parser.parse_args()

    inputs = resolve_input_paths(args.inputs)
    multiple_inputs = len(inputs) > 1

    for input_path in inputs:
        output_path = output_path_for(
            input_path,
            output=args.output,
            output_dir=args.output_dir,
            suffix=args.suffix,
            multiple_inputs=multiple_inputs,
        )
        convert_one(
            input_path,
            output_path,
            factor=args.factor,
            raw_idx_col=args.raw_idx_col,
            block_index_col=args.block_index_col,
            ecg_cols=args.ecg_cols,
            target_cols=args.target_cols,
            target_reduce=args.target_reduce,
            raw_step=args.raw_step,
            sample_period_ms=args.sample_period_ms,
            expand_time_ms=not args.repeat_time_ms,
        )


if __name__ == "__main__":
    main()
