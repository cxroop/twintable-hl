# Five RGB manipulation tasks in 3,135 bytes

**逾期复现 · Late reproduction.** A fresh implementation for [HaochenZhao/myjepa](https://github.com/HaochenZhao/myjepa/tree/e95d4ab2b841a7b1eec80c48d42be0c1657407fc), following [the five-task challenge](https://x.com/Trinkle23897/status/2138333168549929306). The other project at this repository’s root uses a different simulator.

The complete [controller](policy.py) is 3,135 uncompressed UTF-8 bytes. It receives RGB only, with no task name, goal pose, simulator state, seed, learned weights, or demonstration training. It uses known camera geometry and colors, estimates orientation from image moments, and chooses and interpolates bimanual actions. The upstream simulator supplies IK, motor limits, physics, and grading. The [adapter](pack/bench.py) deliberately discards the native task label.

**Scope matters.** A separate evaluator on the same host sealed fresh seeds before development. Each of the five tasks passed 128/128 standard and 128/128 shifted trials, a total of 1,280/1,280. An idle control passed 0/1,280. This is a measured sample result in one simulator. It does not establish 99% population reliability, hardware transfer, or independent certification by the challenge organizer.

| Task | Standard | Extra 5 mm | Wider layout, diagnostic only |
|---|---:|---:|---:|
| JEPA | 128/128 | 128/128 | 2/6 |
| JEPA with two pushes | 128/128 | 128/128 | 2/6 |
| Cube top-layer turn | 128/128 | 128/128 | 3/6 |
| Upright marker insertion | 128/128 | 128/128 | 4/6 |
| Two earbuds and lid closure | 128/128 | 128/128 | 0/6 |

The standard test uses the upstream jointed workcell. The extra group independently shifts each movable object by 5 mm in a random planar direction. The cube goal follows its starting position. Both groups use new seeds. The shift distance and sample count were chosen for this reproduction. The disturbed JEPA task also pushes J twice during approach. The pen and earbuds start upright. See the [test summary](evidence/final.json) and [independent run receipt](evidence/receipt.md). One infrastructure interruption was recovered from saved receipts. No completed side was rerun.

**Where it breaks.** On six public seeds per task, switching from the standard layout to upstream `stress=True` reduced success from 30/30 to [11/30](evidence/stress.jsonl). The wider layout changes several geometry and reach conditions together. Failures included joint limits, missing visual cues, and unsuccessful cube turns. Changing the blue table or hiding the marker holder stripe can also break recognition. The original TwinTable controller cannot plug into this interface, and this controller cannot directly drive [2265](https://github.com/brian-muen/2265/tree/b1e4271737ced929d0bee74a064f362596ab4372) with its 14 joint targets.

## Reproduce from this directory

Linux, Python 3.13, Git, g++ with OpenMP, and uv. The restore script fetches pinned Git objects into temporary storage and extracts only verified environment files. The three unused default policy imports are replaced with stubs which raise if called. No competitor controller, demonstration set, or private test seed is bundled.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python3 pack/restore.py
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r env/myjepa/requirements.txt
. .venv/bin/activate
python pack/bench.py policy.py --seed 1
python pack/bench.py policy.py --seed 106 --shift
python pack/stress.py policy.py dev/b.jsonl
```

The first rollout compiles the upstream sensor. See [score.py](pack/score.py) for a new independently seeded test. Its integrity checks bind the environment, compiled library, interpreter, controller and paired receipts. A different compiler may produce a different camera binary. Record such a rebuild separately. Only run reviewed Python in a trusted environment.

## 中文摘要

这是对 [@Trinkle23897 五项挑战](https://x.com/Trinkle23897/status/2138156935421755597) 的逾期复现。仅用 RGB，自行识别任务，未使用示范数据训练。第三方仿真中，常规和额外平移 5 mm 各五组，每组均为 128/128。换用上游更大摆放范围后，同一批公开开局从 30/30 降到 11/30。结果限定于上述环境和分布，未验证真机，也未取得主办方认证。
