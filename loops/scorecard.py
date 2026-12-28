"""Aggregate audited paired comparisons under docs/evaluation.md."""
import json
import math
from statistics import mean
import sys


TASKS = (
    "longmemeval", "locomo",
    "sgd-revision", "woz-revision",
    "qaconv", "meetingbank",
    "cfq", "smcalflow",
    "flickr8k-audio", "coco-image",
    "hotpotqa", "musique",
    "daily-dialog", "taskmaster",
    "dialogsum", "samsum",
    "gsm8k", "asdiv",
    "latency-imdb", "memory-agnews",
)


def summarize(rows):
    results = {}
    seen = set()
    for row in rows:
        task = row["task"]
        if task not in TASKS or task in seen:
            raise ValueError(f"unknown or duplicate task: {task}")
        seen.add(task)
        gains = row["gains"]
        low, high, guard = row["low"], row["high"], row["guard_delta"]
        if (len(gains) != 3 or any(type(x) not in (float, int) or not math.isfinite(x)
                                   or abs(x) > 1 for x in [*gains, low, high, guard])
                or low > high or type(row["matched"]) is not bool
                or type(row["held_out"]) is not bool):
            raise ValueError(f"invalid comparison: {task}")
        if not (row["matched"] and row["held_out"]):
            continue
        threshold = .10 if task in ("latency-imdb", "memory-agnews") else .03
        results[task] = (mean(gains) >= threshold and min(gains) > 0
                         and low > 0 and guard >= -.01)
    missing = [t for t in TASKS if t not in results]
    wins = sum(results.values())
    return dict(wins=wins, missing=missing, results=results,
                rate=None if missing else wins / len(TASKS))


if __name__ == "__main__":
    print(json.dumps(summarize(json.load(sys.stdin)), indent=2))
