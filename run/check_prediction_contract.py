# Copyright (c) 2026 Furkan Selim Cetin <mail@furkancetin.dev>
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Developed at the German Cancer Research Center (DKFZ).
"""Validate the trained target contract before building a deployment engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dkfz.live.prediction_contract import prediction_delay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--onnx")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    delay = prediction_delay(cfg)
    # Legacy exports have no target metadata. New delayed exports must have it,
    # even when numerical parity was explicitly skipped during preparation.
    if args.onnx and (delay or "prediction_mode" in cfg):
        from dkfz.live.onnx_export import validate_onnx_prediction_contract

        validate_onnx_prediction_contract(cfg, args.onnx)
    print(
        f"Prediction contract: {cfg.get('prediction_mode', 'current')}; delay={delay}"
    )


if __name__ == "__main__":
    main()
