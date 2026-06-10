# 02-code/eval/nfe.py — 2026-05-01
# Parser: reads {sd15,rf}-*.jsonl files and returns mean NFE per sample.
#
# JSONL row schema (written by t-013 / t-014 inference notebooks):
#   {
#     "sample_idx": int,
#     "model": "sd15" | "rf",
#     "cfg_scale": float,
#     "seed": int,
#     "nfe": int,            # REQUIRED — validated here
#     "latency_s": float,
#     "gen_path": str,
#     ...
#   }
#
# Fair NFE convention (for validation only — nfe.py trusts the JSONL field):
#   SD1.5 Img2Img:    NFE = num_inference_steps * strength   (written by t-013)
#   RF multi-step Euler:  NFE = num_steps                   (written by t-014)
#   RF multi-step Heun:   NFE = num_steps * 2               (written by t-014)
# This module does NOT re-derive NFE — it reads and validates the JSONL field.

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Union


def parse_nfe(
    jsonl_path: Union[str, Path],
    strict: bool = True,
) -> dict:
    """Parse a JSONL inference log and return NFE statistics.

    Parameters
    ----------
    jsonl_path : path to a .jsonl file (one JSON object per line).
    strict     : if True (default), raise ValueError if any row lacks an 'nfe' field.
                 if False, skip rows with missing 'nfe' and emit a warning.

    Returns
    -------
    dict with keys:
        'n_samples'  : int   — number of rows parsed
        'nfe_mean'   : float — mean NFE across all rows
        'nfe_std'    : float — sample std dev (0.0 if all rows have same NFE)
        'nfe_min'    : int
        'nfe_max'    : int
        'nfe_values' : list[int] — raw per-row NFE values (for debugging)
    """
    jsonl_path = Path(jsonl_path).expanduser().resolve()
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    nfe_values: list[int] = []
    skipped = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {lineno} of {jsonl_path}: {e}") from e

            if "nfe" not in row:
                msg = (
                    f"Row {lineno} in {jsonl_path.name} is missing the 'nfe' field. "
                    "The inference notebook (t-013 or t-014) must write 'nfe' for every sample."
                )
                if strict:
                    raise ValueError(msg)
                else:
                    print(f"[nfe.py WARNING] {msg} — skipping row.")
                    skipped += 1
                    continue

            nfe_val = row["nfe"]
            if not isinstance(nfe_val, (int, float)):
                raise TypeError(
                    f"Row {lineno}: 'nfe' must be numeric, got {type(nfe_val).__name__}"
                )
            nfe_values.append(int(nfe_val))

    if len(nfe_values) == 0:
        raise ValueError(f"No valid rows with 'nfe' found in {jsonl_path}")

    if skipped > 0:
        print(f"[nfe.py WARNING] Skipped {skipped} rows without 'nfe'.")

    std = statistics.stdev(nfe_values) if len(nfe_values) > 1 else 0.0

    return {
        "n_samples": len(nfe_values),
        "nfe_mean": statistics.mean(nfe_values),
        "nfe_std": std,
        "nfe_min": min(nfe_values),
        "nfe_max": max(nfe_values),
        "nfe_values": nfe_values,
    }
