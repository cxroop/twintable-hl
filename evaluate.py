"""Paired public replay. Example: python evaluate.py policy.py --base base.py --count 8

Run only reviewed, trusted Python files. The simulator runs Python in process.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
from sim import TASKS, load, run

LEVELS = ("standard", "shifted")


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def source_id(path):
    data = Path(path).read_bytes()
    if len(data) > 5000:
        raise ValueError("policy exceeds 5000 bytes")
    compile(data.decode("utf-8"), "<policy>", "exec")
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def validate(row, case):
    if (row["task"], row["shift"], row["seed"]) != case:
        raise ValueError("case mismatch")
    if row["passed"] is not (row["reason"] == "ok"):
        raise ValueError("result mismatch")
    if row["passed"] and not (0 <= row["ticks"] <= 3600 and 0 <= row["images"] <= 18):
        raise ValueError("invalid successful trial")
    encode(row)  # Includes a finite-number check for all saved measurements.


def trial(path, case):
    t = time.perf_counter()
    task, shifted, seed = case
    row = run(load(path), task, seed, shifted)
    validate(row, case)
    return {"result": row, "seconds": round(time.perf_counter() - t, 6)}


def public_pair(job):
    paths, case = job
    return [trial(path, case) for path in paths]


def summarize(pairs):
    groups = {}
    seen = set()
    for a, b in pairs:
        x, y = a["result"], b["result"]
        case = (x["task"], x["shift"], x["seed"])
        if case in seen:
            raise ValueError("duplicate pair")
        seen.add(case)
        validate(x, case)
        validate(y, case)
        key = x["task"] + "/" + LEVELS[x["shift"]]
        groups.setdefault(key, []).append((a, b))
    report = {}
    for key, group in sorted(groups.items()):
        n = len(group)
        cell = report[key] = {"n": n, "gains": 0, "losses": 0}
        for a, b in group:
            x, y = a["result"]["passed"], b["result"]["passed"]
            cell["gains"] += int(y and not x)
            cell["losses"] += int(x and not y)
        for i, role in enumerate(("baseline", "candidate")):
            rows = [pair[i]["result"] for pair in group]
            wins = sum(r["passed"] for r in rows)
            failures = Counter("policy error" if r["reason"].startswith("policy ") else r["reason"]
                               for r in rows if not r["passed"])
            stats = cell[role] = dict(wins=wins, rate=wins/n, over_99=wins*100 > n*99,
                                      failures=dict(failures),
                                      seconds=round(sum(pair[i]["seconds"] for pair in group), 3))
            extrema = {}
            for field in ("ticks", "images", "error_mm", "push_mm", "yaw", "angle",
                          "core_deg", "tilt", "lid"):
                vals = []
                for row in rows:
                    value = row.get(field, [])
                    vals.extend(value if isinstance(value, list) else [value])
                if vals:
                    extrema[field] = [min(vals), max(vals)]
            stats["range"] = extrema
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy", type=Path)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--level", choices=LEVELS)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=8, help="trials per cell")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--raw", type=Path, help="new file for paired public JSONL records")
    args = ap.parse_args()
    tasks = [args.task] if args.task else TASKS
    levels = [args.level] if args.level else LEVELS
    n = len(tasks) * len(levels) * args.count
    if args.count < 1 or args.start < 0 or args.start + n > 1000000 or args.workers < 1:
        ap.error("use positive workers/count and public seeds 0..999999")
    paths = (args.base, args.policy)
    sources = [source_id(path) for path in paths]
    seeds = iter(range(args.start, args.start + n))
    jobs = [(paths, (task, level == "shifted", next(seeds)))
            for task in tasks for level in levels for _ in range(args.count)]
    started = time.perf_counter()
    with ProcessPoolExecutor(min(n, args.workers), mp_context=mp.get_context("spawn")) as pool:
        pairs = list(pool.map(public_pair, jobs))
    if sources != [source_id(path) for path in paths]:
        raise ValueError("source changed during replay")
    data = b"".join(map(encode, pairs))
    if args.raw:
        with args.raw.open("xb") as f:
            f.write(data)
    print(json.dumps(dict(start=args.start, pairs=n, baseline=sources[0], candidate=sources[1],
                          raw_sha256=sha256(data).hexdigest(), cells=summarize(pairs),
                          wall_seconds=round(time.perf_counter() - started, 3)), indent=2))


if __name__ == "__main__":
    main()
