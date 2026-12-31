"""Verify the frozen source and public examples. No private samples needed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ("letters", "disturbed", "cube", "markers", "bud")
LOCKED = {"SPEC.md", "SCORING.md", "requirements.txt", "base.py", "policy.py",
          "sim.py", "scene.py", "evaluate.py"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def check_lock():
    lines = (ROOT / "LOCK.sha256").read_text().splitlines()
    files = dict(line.split("  ")[::-1] for line in lines)
    require(set(files) == LOCKED and len(lines) == len(LOCKED), "lock entries")
    for name, expected in files.items():
        require(digest(name) == expected, name + " has changed")
    n = (ROOT / "policy.py").stat().st_size
    require(n <= 5000, "controller exceeds 5000 bytes")
    print(f"Verified {len(files)} locked files. Controller size {n} bytes.")


def read(name):
    return json.loads((ROOT / "evidence" / (name + ".json")).read_text())


def check_examples(replay):
    examples = read("examples")
    require(len(examples) == 10, "expected 10 example pairs")
    if replay:
        from sim import run, load
    for index, pair in enumerate(examples):
        task, shifted, seed = TASKS[index // 2], bool(index % 2), 20000 + index
        for role, source in (("idle", "base.py"), ("candidate", "policy.py")):
            row = pair[role]
            require((row["task"], row["shift"], row["seed"]) == (task, shifted, seed),
                    f"example {index} identity")
            require(row["passed"] is (role == "candidate"), f"example {index} result")
            if replay:
                result = run(load(ROOT / source), task, seed, shifted)
                for field in ("passed", "reason", "ticks", "images"):
                    require(result[field] == row[field], f"{role} seed {seed} changed {field}")
    print("Verified 10 public example pairs" + (" with physics replay." if replay else "."))


def check_repair(replay):
    first = read("first-round")
    report = read("repair")
    candidate = (ROOT / "policy.py").read_bytes()
    previous = candidate.replace(b"x,y,44,6,185,-pi/2", b"x,y,44,6,120,-pi/2")
    require(sha256(previous).hexdigest() == first["candidate"]["sha256"], "repair diff")
    require(first["decision"] == "reject" and first["total_wins"] == 1264, "first result")
    require(report["entries"]["C"]["sha256"] == digest("policy.py"), "repair identity")
    cases = report["cases"]
    require(len(cases) == len({(c["public_seed"], c["shift"]) for c in cases}) == 32,
            "stress panel coverage")
    require(sum(c["old"] == "ok" for c in cases) == 10, "original stress results")
    require(all(c["revised"] == "ok" for c in cases), "revised stress results")
    if replay:
        from sim import run, load
        controller = load(ROOT / "policy.py")
        for case in cases:
            seed, shifted = case["public_seed"], case["shift"]
            require(run(controller, "bud", seed, shifted)["passed"], f"failed {seed}/{shifted}")
    print("Verified the one-parameter repair" + (" and replayed 32 stress trials." if replay else "."))


def check_results():
    data = read("results")
    expected = {t + "/" + level for t in TASKS for level in ("standard", "shifted")}
    require(set(data["cells"]) == expected, "held-out cells")
    require(data["pairs"] == 1280 and data["sides"] == 2560, "incomplete paired run")
    for role, source in (("candidate", "policy.py"), ("baseline", "base.py")):
        require(data[role]["sha256"] == digest(source), role + " identity")
        require(data[role]["bytes"] == (ROOT / source).stat().st_size, role + " size")
    wins = 0
    for key, cell in data["cells"].items():
        n = cell["n"]
        a, b = cell["baseline"], cell["candidate"]
        require(n == 128 and 0 <= a["wins"] < b["wins"] <= n, key + " denominator or gain")
        require(b["wins"] >= 127, key + " under threshold")
        require(b["wins"] - a["wins"] == cell["gains"] - cell["losses"], key + " pairs")
        for row in (a, b):
            require(row["wins"] + sum(row["failures"].values()) == n, key + " missing trials")
            require(abs(row["wins"]/n - row["rate"]) < 1e-10, key + " rate")
        wins += b["wins"]
    require(data["numerical_pass"] is True, "reviewer numerical decision")
    print(f"Verified aggregate arithmetic and file identities. {wins}/1280 candidate successes.")
    print("The aggregate check does not re-run the private evaluation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="simulate all ten public pairs")
    parser.add_argument("--stress", action="store_true", help="simulate 32 public earpiece trials")
    args = parser.parse_args()
    check_lock()
    check_examples(args.replay)
    check_repair(args.stress)
    check_results()
