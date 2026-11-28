#!/usr/bin/env python3
# Copyright (c) 2026 Furkan Selim Cetin <mail@furkancetin.dev>
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Developed at the German Cancer Research Center (DKFZ).

"""Convert whichever PMU ECG, pulse, respiration, and trigger logs are available."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dkfz.core.casting_helpers import (
    cast_columns_to_int16,
    cast_columns_to_uint8,
    subtract_offset_float64,
)
from dkfz.core.frame_to_50hz import trim_to_full_pulse_blocks
from dkfz.core.read_logs import (
    LoggedArrayMS,
    extract_ecg_and_trigger,
    read_log_to_array,
    read_mdh_times,
)
from dkfz.live.triggers import clean_siemens_trigger_pairs


# Internal switch: set this one line to False to ignore RESP completely, including
# excluding it from synchronization with the other available logs.
INCLUDE_RESP = True
LOG_FILE_SUFFIXES = (".ecg", ".puls", ".ext") + (
    (".resp",) if INCLUDE_RESP else ()
)
OUTPUT_COLUMN_ORDER = (
    "raw_idx",
    "time_ms",
    "ecg1_raw",
    "ecg2_raw",
    "ecg3_raw",
    "puls_raw",
    "resp_raw",
    "siemens_tr",
    "ext",
    "ext_siemens",
)
SAMPLE_INTERVAL_MS = 2.5
ECG_LOW_OFFSET = 2048
ECG_HIGH_OFFSET = 10240
ECG_OFFSET_MODES = ("auto", "standard", "swapped")
LOG_MARKERS = (5000, 6000)
EXT_PREAMBLE = np.array([1, 2, 40, 280])


def strip_log_suffix(input_path: str | Path) -> Path:
    """Return a PMU log base path from a base or recognized log path."""
    path = Path(input_path)
    if path.suffix.lower() in LOG_FILE_SUFFIXES:
        path = path.with_suffix("")
    elif path.name.endswith("."):
        path = path.with_name(path.name[:-1])
    return path


def available_log_paths(base_path: str | Path) -> dict[str, Path]:
    """Return existing log paths keyed by suffix without the leading dot."""
    base = strip_log_suffix(base_path)
    return {
        suffix[1:]: path
        for suffix in LOG_FILE_SUFFIXES
        if (path := Path(f"{base}{suffix}")).is_file()
    }


def expand_input_paths(inputs: list[str]) -> list[Path]:
    """Resolve bases, log files, directories, and glob patterns."""
    bases: list[Path] = []
    seen: set[Path] = set()

    def add_base(path: str | Path) -> None:
        base = strip_log_suffix(path)
        if base not in seen:
            seen.add(base)
            bases.append(base)

    for input_arg in inputs:
        if glob.has_magic(input_arg):
            matches = [
                Path(match)
                for match in sorted(glob.glob(input_arg, recursive=True))
            ]
            if not matches:
                raise FileNotFoundError(f"No files matched glob pattern: {input_arg}")
        else:
            matches = [Path(input_arg)]

        for match in matches:
            if match.is_dir():
                log_files = sorted(
                    path
                    for suffix in LOG_FILE_SUFFIXES
                    for path in match.glob(f"*{suffix}")
                )
                if not log_files:
                    raise FileNotFoundError(
                        "No .ecg, .puls, .resp, or .ext files found in "
                        f"directory: {match}"
                    )
                for log_file in log_files:
                    add_base(log_file)
            else:
                add_base(match)

    missing = [base for base in bases if not available_log_paths(base)]
    if missing:
        preview = ", ".join(str(path) for path in missing[:10])
        raise FileNotFoundError(
            "No .ecg, .puls, .resp, or .ext log found for base path(s): "
            f"{preview}"
        )
    return bases


def resolve_ecg_offsets(
    ecg1_raw: np.ndarray,
    ecg2_raw: np.ndarray,
    mode: str = "auto",
) -> tuple[int, int]:
    """Choose the same ECG baseline offsets as prep_read_log_to_parquet."""
    if mode == "standard":
        return ECG_LOW_OFFSET, ECG_HIGH_OFFSET
    if mode == "swapped":
        return ECG_HIGH_OFFSET, ECG_LOW_OFFSET
    if mode != "auto":
        raise ValueError(f"Unknown ECG offset mode: {mode}")
    if len(ecg1_raw) == 0 or len(ecg2_raw) == 0:
        raise ValueError("Cannot infer ECG offsets from empty ECG channels.")

    ecg1_median = float(np.median(ecg1_raw))
    ecg2_median = float(np.median(ecg2_raw))
    if not np.isfinite(ecg1_median) or not np.isfinite(ecg2_median):
        raise ValueError(
            "Cannot infer ECG offsets from non-finite ECG channel medians: "
            f"ecg1={ecg1_median}, ecg2={ecg2_median}"
        )

    standard_score = abs(ecg1_median - ECG_LOW_OFFSET) + abs(
        ecg2_median - ECG_HIGH_OFFSET
    )
    swapped_score = abs(ecg1_median - ECG_HIGH_OFFSET) + abs(
        ecg2_median - ECG_LOW_OFFSET
    )
    offsets = (
        (ECG_LOW_OFFSET, ECG_HIGH_OFFSET)
        if standard_score <= swapped_score
        else (ECG_HIGH_OFFSET, ECG_LOW_OFFSET)
    )
    print(
        "ECG offset mode auto: "
        f"ecg1 median={ecg1_median:.1f}, ecg2 median={ecg2_median:.1f}, "
        f"subtract ecg1={offsets[0]}, ecg2={offsets[1]}"
    )
    return offsets


def _read_times(path: Path) -> tuple[int, int]:
    start_ms, end_ms = read_mdh_times(path)
    if start_ms is None or end_ms is None:
        raise ValueError(f"Missing LogStartMDHTime/LogStopMDHTime in {path}")
    return start_ms, end_ms


def _without_log_markers(values: np.ndarray) -> np.ndarray:
    return values[~np.isin(values, LOG_MARKERS)]


def _read_ext_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return sampled EXT values and preceding-sample Siemens marker flags."""
    values = read_log_to_array(path)
    if len(values) >= len(EXT_PREAMBLE) and np.array_equal(
        values[: len(EXT_PREAMBLE)],
        EXT_PREAMBLE,
    ):
        values = values[len(EXT_PREAMBLE) :]

    is_log_marker = np.isin(values, LOG_MARKERS)
    marker_raw_indices = np.flatnonzero(is_log_marker)
    marker_sample_indices = (
        marker_raw_indices - np.cumsum(is_log_marker)[marker_raw_indices]
    )
    ext_values = values[~is_log_marker]
    ext_siemens = np.zeros(len(ext_values), dtype=np.uint8)

    is_siemens_marker = values[marker_raw_indices] == 5000
    siemens_sample_indices = marker_sample_indices[is_siemens_marker]
    siemens_sample_indices = siemens_sample_indices[
        (siemens_sample_indices >= 0)
        & (siemens_sample_indices < len(ext_siemens))
    ]
    ext_siemens[siemens_sample_indices] = 1
    return ext_values, ext_siemens


def _prune_to_common_samples(
    arrays: dict[str, LoggedArrayMS],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    if not arrays:
        raise ValueError("At least one logged signal is required.")

    times_by_name = {name: arr._make_times() for name, arr in arrays.items()}
    common_times: np.ndarray | None = None
    for times in times_by_name.values():
        common_times = (
            times
            if common_times is None
            else np.intersect1d(common_times, times, assume_unique=False)
        )
    if common_times is None or len(common_times) == 0:
        raise ValueError("The available log files have no common timestamped samples.")

    pruned: dict[str, np.ndarray] = {}
    for name, arr in arrays.items():
        values_by_time = dict(zip(times_by_name[name], arr.data))
        pruned[name] = np.asarray(
            [values_by_time[timestamp] for timestamp in common_times]
        )
    return pruned, common_times


def read_available_logs_to_parquet(
    in_file: str | Path,
    *,
    snap_to_grid: bool = True,
    ecg_offset_mode: str = "auto",
    min_pair_gap_samples: int = 1,
    max_pair_gap_samples: int = 50,
) -> Path:
    """Synchronize available PMU logs and write only available signal columns."""
    base_path = strip_log_suffix(in_file)
    log_paths = available_log_paths(base_path)
    if not log_paths:
        raise FileNotFoundError(
            f"No .ecg, .puls, .resp, or .ext log found for base path: {base_path}"
        )

    arrays: dict[str, LoggedArrayMS] = {}
    if ecg_path := log_paths.get("ecg"):
        ecg_values = read_log_to_array(ecg_path)
        ecg1, ecg2, siemens_tr = extract_ecg_and_trigger(ecg_values)
        ecg_start, ecg_end = _read_times(ecg_path)
        for name, values in (
            ("ecg1_raw", ecg1),
            ("ecg2_raw", ecg2),
            ("siemens_tr", siemens_tr),
        ):
            arrays[name] = LoggedArrayMS(
                data=values,
                start_ms=ecg_start,
                end_ms=ecg_end,
                dt_ms=SAMPLE_INTERVAL_MS,
                snap_to_grid=snap_to_grid,
            )

    if puls_path := log_paths.get("puls"):
        puls_start, puls_end = _read_times(puls_path)
        arrays["puls_raw"] = LoggedArrayMS(
            data=_without_log_markers(read_log_to_array(puls_path)),
            start_ms=puls_start,
            end_ms=puls_end,
            dt_ms=SAMPLE_INTERVAL_MS,
            snap_to_grid=snap_to_grid,
        )

    if resp_path := log_paths.get("resp"):
        resp_start, resp_end = _read_times(resp_path)
        arrays["resp_raw"] = LoggedArrayMS(
            data=_without_log_markers(read_log_to_array(resp_path)),
            start_ms=resp_start,
            end_ms=resp_end,
            dt_ms=SAMPLE_INTERVAL_MS,
            snap_to_grid=snap_to_grid,
        )

    if ext_path := log_paths.get("ext"):
        ext_start, ext_end = _read_times(ext_path)
        ext_values, ext_siemens = _read_ext_data(ext_path)
        for name, values in (("ext", ext_values), ("ext_siemens", ext_siemens)):
            arrays[name] = LoggedArrayMS(
                data=values,
                start_ms=ext_start,
                end_ms=ext_end,
                dt_ms=SAMPLE_INTERVAL_MS,
                snap_to_grid=snap_to_grid,
            )

    values, common_times = _prune_to_common_samples(arrays)

    if "ecg1_raw" in values:
        ecg1_offset, ecg2_offset = resolve_ecg_offsets(
            values["ecg1_raw"],
            values["ecg2_raw"],
            ecg_offset_mode,
        )
        values["ecg1_raw"] = subtract_offset_float64(
            values["ecg1_raw"], ecg1_offset, name="PMU ECG1"
        )
        values["ecg2_raw"] = subtract_offset_float64(
            values["ecg2_raw"], ecg2_offset, name="PMU ECG2"
        )
        values["ecg3_raw"] = values["ecg2_raw"] - values["ecg1_raw"]
    if "puls_raw" in values:
        values["puls_raw"] = subtract_offset_float64(
            values["puls_raw"], 2048, name="PMU pulse"
        )

    row_count = len(common_times)
    frame_data: dict[str, np.ndarray] = {
        "raw_idx": np.arange(row_count, dtype=np.int64),
        "time_ms": common_times - common_times[0],
        **values,
    }
    df = pd.DataFrame(frame_data)

    if "puls_raw" in df.columns:
        df = trim_to_full_pulse_blocks(df, fix_time=False)
        df["time_ms"] = (
            np.arange(len(df), dtype=np.float64) * SAMPLE_INTERVAL_MS
        )

    if "siemens_tr" in df.columns:
        cleaned, stats = clean_siemens_trigger_pairs(
            df["siemens_tr"].to_numpy(),
            min_pair_gap_samples=min_pair_gap_samples,
            max_pair_gap_samples=max_pair_gap_samples,
        )
        df["siemens_tr"] = cleaned
        print(
            "Siemens trigger cleanup: "
            f"events={stats.complete_events}, "
            f"removed_incomplete={stats.removed_incomplete}, "
            f"changed_samples={stats.changed_samples}"
        )

    df = df.loc[
        :,
        [column for column in OUTPUT_COLUMN_ORDER if column in df.columns],
    ]
    raw_columns = [
        column
        for column in (
            "ecg1_raw",
            "ecg2_raw",
            "ecg3_raw",
            "puls_raw",
            "resp_raw",
        )
        if column in df.columns
    ]
    trigger_columns = [
        column
        for column in ("siemens_tr", "ext", "ext_siemens")
        if column in df.columns
    ]
    if len(df):
        df = cast_columns_to_int16(df, raw_columns, copy=False)
        df = cast_columns_to_uint8(df, trigger_columns, copy=False)
    else:
        for column in raw_columns:
            df[column] = df[column].astype(np.int16)
        for column in trigger_columns:
            df[column] = df[column].astype(np.uint8)

    output_path = Path(f"{base_path}.parquet")
    df.to_parquet(output_path, compression="snappy", index=False)
    print(
        f"DataFrame Size: {len(df):_}; columns: {', '.join(df.columns)}"
    )
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert available .ecg, .puls, .resp, and .ext PMU logs to "
            "synchronized sample-level parquet without fabricating missing "
            "channels."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help=(
            "PMU log base path, .ecg/.puls/.resp/.ext file, directory, or glob "
            "pattern."
        ),
    )
    parser.add_argument(
        "--no-snap-to-grid",
        action="store_true",
        help="Do not snap MDH timestamps to the nearest sample grid.",
    )
    parser.add_argument(
        "--ecg-offset-mode",
        choices=ECG_OFFSET_MODES,
        default="auto",
        help=(
            "ECG baseline assignment: auto, standard "
            "(ecg1=2048/ecg2=10240), or swapped."
        ),
    )
    parser.add_argument(
        "--min-pair-gap-samples",
        type=int,
        default=1,
        help="Minimum Siemens marker gap for one complete event.",
    )
    parser.add_argument(
        "--max-pair-gap-samples",
        type=int,
        default=50,
        help="Maximum Siemens marker gap for one complete event.",
    )
    args = parser.parse_args(argv)

    try:
        bases = expand_input_paths(args.inputs)
        for base in bases:
            print(f"Converting available logs for {base} -> {base}.parquet")
            read_available_logs_to_parquet(
                base,
                snap_to_grid=not args.no_snap_to_grid,
                ecg_offset_mode=args.ecg_offset_mode,
                min_pair_gap_samples=args.min_pair_gap_samples,
                max_pair_gap_samples=args.max_pair_gap_samples,
            )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
