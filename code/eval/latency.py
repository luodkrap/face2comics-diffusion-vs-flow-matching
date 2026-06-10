# 02-code/eval/latency.py — 2026-05-01
# Parser: reads {sd15,rf}-*.jsonl and returns mean latency (s/sample) + std.
#
# Latency convention (enforced by inference notebooks t-013 / t-014):
#   - Measured with torch.cuda.synchronize() before and after each sample.
#   - Averaged over all samples; first 3 samples are warm-up and MAY be tagged
#     "warmup": true in the JSONL — this parser filters them out automatically.
#   - Unit: seconds per sample (wall-clock, A100 or T4).
#
# This module does NOT re-measure latency — it only reads from JSONL.

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Union


def parse_latency(
    jsonl_path: Union[str, Path],
    exclude_warmup: bool = True,
    strict: bool = True,
) -> dict:
    """Parse a JSONL inference log and return latency statistics.

    Parameters
    ----------
    jsonl_path     : path to a .jsonl file.
    exclude_warmup : if True (default), rows with "warmup": true are excluded
                     from the statistics. The first 3 rows are also excluded as
                     a fallback safety measure when the 'warmup' field is absent.
    strict         : if True, raise ValueError if any non-warmup row lacks 'latency_s'.

    Returns
    -------
    dict with keys:
        'n_samples'       : int   — number of samples used (excluding warmup)
        'latency_s_mean'  : float — mean latency in seconds per sample
        'latency_s_std'   : float — sample std dev
        'latency_s_min'   : float
        'latency_s_max'   : float
        'n_warmup_excluded': int  — number of warm-up rows dropped
        'latency_values'  : list[float] — raw per-sample latencies
    """
    jsonl_path = Path(jsonl_path).expanduser().resolve()
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    all_rows: list[dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON on line {lineno} of {jsonl_path}: {e}"
                ) from e
            all_rows.append(row)

    # Determine which rows are warm-up
    has_warmup_field = any("warmup" in r for r in all_rows)
    latencies: list[float] = []
    n_warmup = 0

    for idx, row in enumerate(all_rows):
        is_warmup = False
        if has_warmup_field:
            is_warmup = bool(row.get("warmup", False))
        elif exclude_warmup and idx < 3:
            # Fallback: treat first 3 rows as warmup when field is absent
            is_warmup = True

        if is_warmup and exclude_warmup:
            n_warmup += 1
            continue

        if "latency_s" not in row:
            msg = (
                f"Row {idx + 1} in {jsonl_path.name} is missing 'latency_s'. "
                "Inference notebook must write latency for every sample."
            )
            if strict:
                raise ValueError(msg)
            else:
                print(f"[latency.py WARNING] {msg} — skipping row.")
                continue

        val = row["latency_s"]
        if not isinstance(val, (int, float)):
            raise TypeError(
                f"Row {idx + 1}: 'latency_s' must be numeric, got {type(val).__name__}"
            )
        latencies.append(float(val))

    if len(latencies) == 0:
        raise ValueError(
            f"No valid latency rows found in {jsonl_path} after warm-up exclusion."
        )

    std = statistics.stdev(latencies) if len(latencies) > 1 else 0.0

    return {
        "n_samples": len(latencies),
        "latency_s_mean": statistics.mean(latencies),
        "latency_s_std": std,
        "latency_s_min": min(latencies),
        "latency_s_max": max(latencies),
        "n_warmup_excluded": n_warmup,
        "latency_values": latencies,
    }
