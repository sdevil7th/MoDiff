"""Compare paired image timing logs locally without opening models or media."""

import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


WARM_CASES = tuple(f"seed{i}" for i in range(1, 6))
KEYS = ("model", "revision", "device", "dtype", "steps", "res")


def _duration(value):
    return type(value) in (float, int) and 0 < value < math.inf


def _index(rows, *, worker):
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected an array of timing records.")
    result = {row.get("case"): row for row in rows}
    if len(result) != len(rows) or not set(WARM_CASES).issubset(result):
        raise ValueError("Expected distinct cases including seed1 through seed5.")
    keys = [result[name] for name in WARM_CASES]
    for row in keys:
        if (any(not row.get(field) or row[field] != keys[0][field] for field in KEYS)
                or type(row.get("seed")) is not int or type(row.get("steps")) is not int
                or row["steps"] < 1 or type(row.get("res")) is not int or row["res"] < 1
                or not re.fullmatch("[a-f0-9]{40}", str(row["revision"]))):
            raise ValueError("Invalid or changing warm generation settings.")
        if not _duration(row.get("wall")):
            raise ValueError("Missing or invalid wall seconds.")
        if "observed" in row or "clock" in row:
            if (not _duration(row.get("observed")) or not _duration(row.get("clock"))
                    or abs(row["observed"] - row["clock"]) >= 1.0):
                raise ValueError("Expected consistent wall and monotonic observation times.")
        if not re.fullmatch("[a-f0-9]{64}", str(row.get("rgb", ""))):
            raise ValueError("Expected a decoded RGB SHA-256.")
        timing = row.get("runtime", {})
        if (not isinstance(timing, dict) or "clockDiscontinuitySeconds" in timing
                or timing.get("timingExcludedReason") or row.get("attention")):
            raise ValueError("Remove clock discontinuities, probes and reused outputs.")
        if worker:
            if not row.get("id") or not _duration(timing.get("elapsedSeconds")):
                raise ValueError("Missing completed task timing.")
        elif not _duration(row.get("pipeline")) or "id" in row:
            raise ValueError("Missing direct pipeline timing.")
    for key in ("seed", "rgb", "id") if worker else ("seed", "rgb"):
        if len({row[key] for row in keys}) != len(keys):
            raise ValueError(f"Repeated {key} in the warm generation samples.")
    return keys


def compare(direct, modiff):
    """Summarize actual changed seeds. Keep first run, shape and replay separate."""
    baseline = _index(direct, worker=False)
    app = _index(modiff, worker=True)
    for reference, actual in zip(baseline, app):
        for key in (*KEYS, "seed", "promptSha256", "guidance"):
            if reference.get(key) != actual.get(key):
                raise ValueError(f"Mismatched {key} in {actual['case']}.")

    def stats(rows):
        times = [row["wall"] for row in rows]
        return {"median": median(times), "min": min(times), "max": max(times)}

    reference, worker = stats(baseline), stats(app)
    return {
        "directSeconds": reference, "modiffSeconds": worker,
        "medianRatio": worker["median"] / reference["median"],
        "changedPixels": [r["case"] for r, a in zip(baseline, app) if r["rgb"] != a["rgb"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direct", type=Path)
    parser.add_argument("modiff", type=Path)
    parser.add_argument("--max-ratio", type=float, help="Optional machine-specific warm median limit")
    args = parser.parse_args()
    try:
        result = compare(*(json.loads(path.read_text(encoding="utf-8")) for path in (args.direct, args.modiff)))
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if result["changedPixels"] or (args.max_ratio is not None and not result["medianRatio"] <= args.max_ratio):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
