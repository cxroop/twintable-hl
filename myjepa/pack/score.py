"""Independent paired test for the reviewed RGB policy. Linux, trusted code only.

Use the same Python and environment as bench.py. Keep DIR private. Example:

    python pack/score.py seal DIR
    python pack/score.py freeze DIR policy.py --seal SEAL_SHA --reviewed POLICY_SHA
    python pack/score.py run DIR --pin LOCK_SHA [--blocks 8]
    python pack/score.py audit DIR --pin LOCK_SHA
    python pack/score.py summary DIR --pin LOCK_SHA --raw RAW_SHA

Keep the printed digests separately. A planned pause needs only another run.
After verified infrastructure interruption only, use run --recover REASON.
Use seal --public for deterministic non-private rehearsal on seeds 1..1280.
Do not publish DIR. Summary discloses only counts, error types and digests.
"""
import argparse
import ast
import collections
import concurrent.futures as futures
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import secrets
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "pack"
IDLE = PACK / "idle.py"
GROUPS = [(t, p) for t in ("jepa", "push", "marker", "buds", "cube") for p in (False, True)]
N, SIZE, WORKERS = 128, 16, 4
COUNT = len(GROUPS) * N // SIZE
RULES = """RGB-only native rgb.sim.run via bench.py. One reviewed, no-argument
policy(), <=5000 UTF-8 bytes including calibration, perception and actions.
No demos, learned weights, task label, hidden state or external solver.
jointed.layout.sample(test), independent 5 mm planar offsets in the extra
groups, cube target follows, no resampling. Each of ten groups requires
>=127/128 successes and strictly more successes than idle. One paired
evaluation, 16 pairs per block, 4 workers, no interim scores. Only missing
sides after confirmed infrastructure interruption may resume twice before
unblinding with all pins and receipts intact. Missing evidence cannot pass.
This evaluates an adapted strategy on this simulator only.
"""


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(value):
    return (json.dumps(value, separators=(",", ":"), sort_keys=True,
                       ensure_ascii=False, allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    require(path.is_file() and not path.is_symlink(), "not a regular input")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_new(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o400)
    return digest(data)


def seal(d, public):
    d.mkdir(mode=0o700)
    groups = []
    for i, (task, shift) in enumerate(GROUPS):
        seeds = [str(i * N + j + 1 if public else (1 << 119) | secrets.randbits(119))
                 for j in range(N)]
        groups.append(dict(task=task, perturb=shift, seeds=seeds))
    data = write_new(d / "sealed.json", encode(groups))
    mode = "public" if public else "private"
    rules = write_new(d / "protocol.md", (RULES + mode + " " + data + "\n").encode())
    print("seal", write_new(d / "seal.json", encode(dict(samples=data, protocol=rules))))


def plan(d, pin):
    require(sha(d / "seal.json") == pin, "seal changed")
    require(json.loads((d / "seal.json").read_bytes()) ==
            dict(samples=sha(d / "sealed.json"), protocol=sha(d / "protocol.md")),
            "protocol or sample changed")
    groups = json.loads((d / "sealed.json").read_bytes())
    jobs = []
    for g, (task, shift) in zip(groups, GROUPS, strict=True):
        require(g["task"] == task and g["perturb"] is shift and len(g["seeds"]) == N,
                "group mismatch")
        jobs.extend((task, shift, int(s)) for s in g["seeds"])
    public = [s for _, _, s in jobs] == list(range(1, len(jobs) + 1))
    require(public or (len({s for _, _, s in jobs}) == len(jobs)
                       and all(s > 0 and s.bit_length() == 120 for _, _, s in jobs)),
            "invalid or repeated seed")
    return jobs, public


def inventory(candidate):
    import bench
    require(bench.ENV == ROOT / "env/myjepa" and Path(bench.__file__).resolve() == PACK / "bench.py",
            "wrong benchmark")
    env = ROOT / "env"
    manifest = ROOT / "docs/environment.json"
    tree = json.loads(manifest.read_bytes())
    paths = [p for t in tree["targets"] for p in [env / t, *(env / t).rglob("*")]]
    require(not any(p.is_symlink() for p in paths), "linked environment")
    require(sorted(str(p.relative_to(env)) for p in paths if p.is_dir()) == tree["directories"]
            and {str(p.relative_to(env)): sha(p) for p in paths if not p.is_dir()} == tree["files"],
            "environment drift")
    for name in ("rgb.sim", "rgb.camera", "jointed.sim", "jointed.layout", "scene"):
        expected = bench.ENV / (name.replace(".", "/") + ".py")
        require(Path(sys.modules[name].__file__).resolve() == expected, "module mismatch")
    require(sys.prefix != sys.base_prefix, "use the benchmark virtual environment")
    lib = Path(sys.prefix) / "lib"
    deps = {str(p.relative_to(lib)): sha(p) for p in lib.rglob("*")
            if p.is_file() and p.suffix != ".pyc"}
    for name in ("numpy", "mujoco", "PIL"):
        require(Path(sys.modules[name].__file__).resolve().is_relative_to(lib), "wrong dependency")
    require(len(candidate.read_bytes()) <= 5000, "policy exceeds byte budget")
    source = ast.parse(candidate.read_bytes().decode("utf-8"))
    policies = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "policy"]
    require(len(policies) == 1, "expected one policy")
    params = policies[0].args
    require(not (params.args or params.posonlyargs or params.kwonlyargs or params.vararg or params.kwarg),
            "policy must take no arguments")
    require(sys.dont_write_bytecode and not sys.flags.optimize, "run Python without -O, with -B")
    settings = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LP_NUM_THREADS",
                                             "LD_LIBRARY_PATH", "PYTHONPATH", "MYJEPA", "PYTHONHASHSEED")}
    files = [Path(__file__).resolve(), PACK / "bench.py", IDLE, manifest, candidate,
             Path(sys.executable).resolve()]
    # Also bind resolved shared libraries loaded by the native runtime on Linux.
    images = {line.split(None, 5)[5].strip() for line in Path("/proc/self/maps").read_text().splitlines()
              if ".so" in line and len(line.split(None, 5)) == 6}
    files.extend(Path(path) for path in sorted(images) if path.startswith("/") and Path(path).is_file())
    return dict(files={str(p): sha(p) for p in files}, settings=settings, python=sys.version,
                dependencies=digest(encode(deps)), prefix=sys.prefix)


def freeze(d, args):
    jobs, public = plan(d, args.seal)
    candidate = args.policy.absolute()
    require(sha(candidate) == args.reviewed and args.reviewed != sha(IDLE), "unreviewed or identical policy")
    lock = dict(seal=args.seal, public=public, jobs=digest(encode(jobs)), block=SIZE, workers=WORKERS,
                policy=str(candidate), inputs=inventory(candidate), nonce=secrets.token_hex(16))
    require(lock["inputs"]["files"][str(candidate)] == args.reviewed, "reviewed file changed")
    with sqlite3.connect(d / "private.sqlite") as db:
        db.execute("CREATE TABLE events (seq INTEGER PRIMARY KEY, kind TEXT, id INTEGER, data BLOB,"
                   " hash TEXT, UNIQUE(kind,id))")
    (d / "pins").touch(exist_ok=False)
    print("lock", write_new(d / "lock.json", encode(lock)))


def verify(d, pin):
    require(sha(d / "lock.json") == pin, "lock mismatch")
    lock = json.loads((d / "lock.json").read_bytes())
    jobs, public = plan(d, lock["seal"])
    require(public == lock["public"] and digest(encode(jobs)) == lock["jobs"], "plan mismatch")
    candidate = Path(lock["policy"])
    require(inventory(candidate) == lock["inputs"], "input drift")
    return jobs, candidate, lock


def capacity(d):
    for path in {d, Path(os.environ["TMPDIR"])}:
        fs = os.statvfs(path)
        require(fs.f_bavail * fs.f_frsize >= 128 * 1024**2 and fs.f_favail > 128, "low capacity")


def run_side(i, job, path, policy_sha):
    import bench
    task, shift, seed = job
    require(sha(path) == policy_sha, "policy changed")
    cfg = bench.case(task, seed, shift)
    start = time.monotonic()
    try:
        result = bench.trial(path, task, seed, shift)
        encode(result)
    except (MemoryError, OSError):
        raise
    except Exception as error:
        # Execution exceptions never earn a retry, and cannot count as a native score.
        result = dict(exception=type(error).__name__)
    return dict(job=[task, shift, str(seed)], side=i % 2, policy=policy_sha, initial=digest(encode(cfg)),
                layout_attempt=cfg["layout_attempt"], tray_attempt=cfg.get("tray_attempt"),
                seconds=time.monotonic() - start, result=result)


def check_side(i, data, jobs, hashes):
    task, shift, seed = jobs[i // 2]
    require(data["job"] == [task, shift, str(seed)] and data["side"] == i % 2
            and data["policy"] == hashes[i % 2], "side mismatch")
    result = data["result"]
    require(set(result) == {"exception"} or
            (type(result["ok"]) is bool and result["ok"] == (not result["errors"])
             and len(result["actions"]) == 64 and isinstance(result["shots"], list)
             and len(result["worst"]) == 4 and result["final"]), "invalid receipt")


class Ledger:
    """Atomic per-side commitments plus an independently synced digest trail."""

    def __init__(self, d, pin, jobs, hashes):
        self.d, self.head, self.jobs, self.hashes = d, pin, jobs, hashes
        self.sides = {}
        self.blocks = self.recoveries = 0
        self.started = False
        self.db = sqlite3.connect((d / "private.sqlite").as_uri() + "?mode=rw", uri=True)
        self.db.execute("PRAGMA synchronous=FULL")
        require(self.db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "corrupt database")
        with (d / "pins").open("r") as trail:
            rows = self.db.execute("SELECT kind,id,data,hash FROM events ORDER BY seq")
            for (kind, i, body, receipt), stamp in zip(rows, trail, strict=True):
                require(self.next_hash(kind, i, body) == receipt == stamp.rstrip(), "receipt drift")
                self.accept(kind, i, json.loads(body))
                self.head = receipt

    def next_hash(self, kind, i, body):
        return digest(encode([self.head, kind, i, digest(body)]))

    def missing(self):
        return [i for i in range(self.blocks * 2 * SIZE, (self.blocks + 1) * 2 * SIZE)
                if i not in self.sides]

    def accept(self, kind, i, data):
        require(self.blocks < COUNT, "extra record")
        if kind == "start":
            require(i == self.blocks and not self.started, "repeat block start")
            self.started = True
        elif kind == "recover":
            require(self.started and self.recoveries < 2 and i == self.recoveries
                    and data["missing"] == self.missing() and data["cause"].strip(),
                    "invalid recovery")
            self.recoveries += 1
        elif kind == "side":
            require(self.started and i in self.missing(), "unplanned side")
            check_side(i, data, self.jobs, self.hashes)
            if (i ^ 1) in self.sides:
                require(data["initial"] == self.sides[i ^ 1]["initial"], "unpaired initial states")
            self.sides[i] = data
        else:
            require(kind == "block" and self.started and i == self.blocks and not self.missing(),
                    "incomplete block")
            self.blocks += 1
            self.started = False

    def append(self, kind, i, data):
        body = encode(data)
        receipt = self.next_hash(kind, i, body)
        self.accept(kind, i, data)
        with self.db:
            self.db.execute("INSERT INTO events(kind,id,data,hash) VALUES(?,?,?,?)",
                            (kind, i, body, receipt))
        with (self.d / "pins").open("a") as trail:
            trail.write(receipt + "\n")
            trail.flush()
            os.fsync(trail.fileno())
        self.head = receipt

    def progress(self):
        print("blocks", self.blocks, "sides", len(self.sides), "recoveries", self.recoveries,
              "raw" if self.blocks == COUNT else "head", self.head, flush=True)


def execute(log, args, candidate):
    capacity(log.d)
    require(log.blocks < COUNT and args.blocks > 0, "run complete or invalid budget")
    if log.started:
        require(args.recover, "interrupted block, verify infrastructure before recovery")
        log.append("recover", log.recoveries, dict(cause=args.recover, missing=log.missing(),
                                                  remaining=1-log.recoveries, at=time.time()))
    else:
        require(not args.recover, "no interrupted block")
    ctx = multiprocessing.get_context("fork")
    with futures.ProcessPoolExecutor(WORKERS, mp_context=ctx) as pool:
        for b in range(log.blocks, min(COUNT, log.blocks + args.blocks)):
            capacity(log.d)
            if not log.started:
                log.append("start", b, dict(at=time.time()))
            pending = {pool.submit(run_side, i, log.jobs[i // 2], (IDLE, candidate)[i % 2],
                                   log.hashes[i % 2]): i for i in log.missing()}
            for future in futures.as_completed(pending):
                log.append("side", pending[future], future.result())
            log.append("block", b, dict(at=time.time()))
            log.progress()


def summary(log, lock, pin):
    rows = []
    for group, (task, shift) in enumerate(GROUPS):
        counts = collections.Counter()
        errors = [collections.Counter(), collections.Counter()]
        for j in range(group * N, group * N + N):
            a, b = [log.sides[2 * j + k]["result"] for k in range(2)]
            for k, r in enumerate((a, b)):
                if "exception" in r:
                    errors[k]["execution_exception"] += 1
                else:
                    errors[k].update(r["errors"])
                    counts[("idle", "candidate")[k]] += r["ok"]
            if "exception" in a or "exception" in b:
                counts["missing"] += 1
            else:
                counts[("both_fail", "gain", "loss", "both_pass")[2*a["ok"] + b["ok"]]] += 1
        keys = ("idle", "candidate", "gain", "loss", "both_fail", "both_pass", "missing")
        rows.append(dict(task=task, shift=shift, n=N, **{k: counts[k] for k in keys},
                         idle_errors=errors[0], candidate_errors=errors[1],
                         passed=not counts["missing"] and counts["candidate"] >= 127
                         and counts["candidate"] > counts["idle"]))
    decision = "accept" if all(r["passed"] for r in rows) else "reject"
    if any(r["missing"] for r in rows):
        decision = "inconclusive"
    return dict(decision="rehearsal" if lock["public"] else decision, groups=rows,
                seal=lock["seal"], lock=pin, raw=log.head, policy=log.hashes[1], idle=log.hashes[0],
                recoveries=log.recoveries, blocks=log.blocks, sides=len(log.sides))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("seal", "freeze", "run", "audit", "summary"):
        p = commands.add_parser(name)
        p.add_argument("dir", type=Path)
        if name == "seal":
            p.add_argument("--public", action="store_true")
        elif name == "freeze":
            p.add_argument("policy", type=Path)
            p.add_argument("--seal", required=True)
            p.add_argument("--reviewed", required=True, help="SHA-256 after manual rules review")
        else:
            p.add_argument("--pin", required=True)
        if name == "run":
            p.add_argument("--blocks", type=int, default=COUNT)
            p.add_argument("--recover", help="document verified infrastructure failure only")
        if name == "summary":
            p.add_argument("--raw", required=True)
    args = parser.parse_args()
    d = args.dir.resolve()
    if args.command == "seal":
        return seal(d, args.public)
    if args.command == "freeze":
        return freeze(d, args)
    with (d / "lock.json").open("rb") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs, candidate, lock = verify(d, args.pin)
        hashes = [lock["inputs"]["files"][str(p)] for p in (IDLE, candidate)]
        log = Ledger(d, args.pin, jobs, hashes)
        if args.command == "run":
            execute(log, args, candidate)
            log.db.close()
            verify(d, args.pin)
            checked = Ledger(d, args.pin, jobs, hashes)
            require(checked.head == log.head, "post-run drift")
            print("post-run verified", checked.head)
        elif args.command == "summary":
            require(log.blocks == COUNT and args.raw == log.head, "need all raw commitments")
            print(encode(summary(log, lock, args.pin)).decode(), end="")
        else:
            log.progress()


if __name__ == "__main__":
    main()
