# Copyright (c) 2026 Furkan Selim Cetin <mail@furkancetin.dev>
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Developed at the German Cancer Research Center (DKFZ).

"""Copy all-events prediction flags onto the original recording's time rows."""

import argparse
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dkfz.core.utils import add_prediction_column


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording", type=Path, help="Original prediction input parquet"
    )
    parser.add_argument("all_events", type=Path, help="All-events comparison parquet")
    parser.add_argument("output", type=Path, help="Output recording parquet with pred")
    args = parser.parse_args()
    if args.output.resolve() in {args.recording.resolve(), args.all_events.resolve()}:
        parser.error("Output must differ from both input files.")
    result = add_prediction_column(
        args.recording, args.all_events, out_file=args.output
    )
    print(
        f"Wrote {len(result):,} rows with {int(result['pred'].sum()):,} predictions to {args.output}"
    )


if __name__ == "__main__":
    main()
