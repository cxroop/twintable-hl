# TwinTable · five tabletop tasks in 3,274 bytes

**逾期复现 / Late reproduction.** 一个只看俯视 RGB 的 Python 控制器，完成 JEPA 排列、受扰复位、转动方块、双笔入杯和耳机入盒关盖。这里的成绩只适用于自建的 MuJoCo 仿真。没有使用示范轨迹训练，也没有进行真机或官方验收。

A single [controller](policy.py) runs five tasks in an independent tabletop simulation. It observes calibrated overhead RGB and remembers the commands it sent. It gets no task name, poses, depth, masks, success signal or random seed. No learned weights, training trajectories or saved solutions. The 3,274 bytes include perception, task selection, grasp planning, interpolation and retries. The environment, scoring and visualization code are separate.

[![Replay of the cube task](evidence/replay.png)](evidence/replay.mp4)

[Watch all five simulations (MP4)](https://raw.githubusercontent.com/cxroop/twintable-hl/main/evidence/replay.mp4) · [Task contract](SPEC.md) · [Scoring](SCORING.md) · [Results](evidence/results.json) · [Ten public examples](evidence/examples.json)

## Held-out simulation results

**1,280 of 1,280 trials passed (100%).** The idle baseline passed 0 of the same 1,280 initial conditions. The five tasks were scored separately under each of two initial-position distributions.

| Task | Standard | Shifted start | Physical test |
| --- | ---: | ---: | --- |
| JEPA row | 128/128 | 128/128 | Both hands, four lifted blocks within 5 mm and 5° |
| Disturbed JEPA | 128/128 | 128/128 | Two displacements, visual recovery and the same final pose checks |
| Quarter turn | 128/128 | 128/128 | Lift, turn the right layer 90°, retract, return the core |
| Markers | 128/128 | 128/128 | Insert one pen at a time and leave both upright on the cup floor |
| Earpiece | 128/128 | 128/128 | Insert with the left hand and close the hinged lid with the right |

Standard trials randomize positions, orientations, block order where relevant, goal location and color gain. The second column of tests adds 12–21 mm of independent translation to each object and goal assembly. Both columns for disturbed JEPA also include **two physical pushes after release**. The controller must observe the displaced blocks, lift them again and recover the row. A shifted start alone cannot pass this task.

The pass rule was fixed per cell at 127/128 or better and an improvement over the idle controller. The idle reference checks whether a scene can pass without manipulation. It serves as a negative control. These are observed fractions on this generator, with 128 trials per cell. They do not establish a 99% population lower bound.

### What this models

* Two Cartesian parallel-jaw grippers with position servos, gravity, friction and contact dynamics. Poses are initialized before a trial. During control only servos and the specified external pushes act on the scene. Objects are never attached to a gripper by code.
* The camera is orthographic and calibrated at 1 mm per pixel, with color-coded objects, a row fiducial and bounded orientation ranges. The policy uses color ratios and a minimum-area rectangle search. It executes smooth motion segments. In both letter scenes it looks again after placing each block. The other tasks use one observation.
* No full robot links or joint-space reachability. The letters are printed blocks, the cube has one hinged layer, and the pens, case and single earpiece have simplified shapes. Pushes replace human intervention. The replay uses the recorded poses in a separate renderer. Housings, trails and the presentation camera are illustrative. Only the finger pads model gripper contacts.
* The method assumes fixed colors and geometry. The extra translations test position changes within this setup. They do not test new objects, new cameras, arbitrary occlusion or transfer to hardware.

## Run it

Tested on Linux, Python 3.12 and EGL. A working OpenGL backend is required. Set `MUJOCO_GL=osmesa` before importing MuJoCo if using a compatible OSMesa installation. Only run trusted policy files. They are ordinary Python programs executed in-process.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c LOCK.sha256
python check.py --replay
python check.py --stress
wc -c policy.py
python sim.py policy.py --task disturbed --seed 8
python sim.py policy.py --task markers --seed 46 --shift
python evaluate.py policy.py --base base.py --start 20000 --count 1 --workers 2
python replay.py policy.py --seed 8 -o local-replay.mp4
```

For 128 fresh public trials in each cell, run the following from the project root. The raw log path must be new. The evaluator assigns a different seed to each pair and reuses its scene for both controllers by resetting to the same seed. It prints per-cell wins, failures, gains, losses, timings and metric ranges. Expect several minutes on a CPU.

```sh
python evaluate.py policy.py --base base.py --start 30000 --count 128 --workers 4 --raw local-results.jsonl > local-results.json
```

The examples at seed 20000 onward are a small public check. A separate evaluator agent sealed a disjoint seed list before each round of development and evaluated one frozen candidate per round. Round two used 1,280 fresh seeds with zero overlap with round one. The task contract, simulator, scorer, baseline, sample sizes and thresholds stayed fixed. The table above reports the second round only. The evaluator and developers worked under the same OS account with separate roles and directories. This is procedural separation, without an external certifier or a security sandbox. The published [lock](LOCK.sha256) identifies both controllers and the exact scoring code. The [aggregate report](evidence/results.json) includes commitments to the run. Held-out cases stay private. A new public run checks reproducibility on the same distribution and may produce different scores.

### First evaluation and repair

The [first evaluation](evidence/first-round.json) failed. The score was 1,264/1,280. The earpiece passed only 120/128 standard and 121/128 shifted starts. One shifted marker did not settle in time. The candidate was rejected, and the baseline was retained. An external SIGTERM interrupted the first evaluation after 714 complete pairs and four extra baseline receipts. The evaluator verified the source lock and the existing receipts before seeing scores, then used the single pre-agreed recovery to compute missing sides only. No completed result was replaced.

## What changed during development

Two agents worked from the same idle controller and [specification](SPEC.md). One estimated orientation from image moments and used cubic motion profiles. The other searched oriented bounding rectangles and used cosine easing. The simulator originally became unstable near vertical wrist rotations. Joint armature was added for both variants. After checking the scoring rules, both ran again on the same 120 public scenes.

[Development results](evidence/development.json) were 119/120 for the first controller and 120/120 for the second. The latter was also shorter, 3,274 versus 3,531 bytes. It passed 40 more shifted pen and recovery trials and was frozen for independent evaluation. That controller failed the first evaluation above. Only the revised controller is distributed as a solution.

![Same shifted pen scene, two development controllers](evidence/pen-comparison.png)

In shifted scene 46 the first controller carried the grip at 155 mm. The second pen contacted the rim at 12.70 s, then the first pen at 14.81 s. The other controller carried the grip at 185 mm and avoided both contacts. The two methods also differ in perception and timing, so this comparison alone does not isolate the effect of height.

### Why the earpiece failed

![Earbud transport in shifted scene 809](evidence/lid-comparison.png)

The failure label was “lid before insertion”. In public shifted scene 809 the first contact between the earpiece and the open lid happened at 3.33 s. The finger struck the lid at 3.36 s. The earpiece fell, and the scorer reported failure only when the other hand started closing the lid at 9.41 s.

The lid stands 130 mm tall. The original 120 mm transport height put the load in its path. A 185 mm transport height leaves about 17 mm of vertical clearance even with the 38 mm stem pointing down. An alternative used the direction of approach to decide when to lift higher. Both passed the same [32 public stress cases](evidence/repair.json), compared with 10/32 for the original. We chose the shorter unconditional change. Only the earpiece transport height changed between the first and second submitted sources. To reconstruct the rejected source for comparison, change `x,y,44,6,185,-pi/2` back to `x,y,44,6,120,-pi/2` in a local copy and verify its hash in the first report.

```sh
python sim.py policy.py --task bud --seed 809 --shift
```

The stress cases deliberately over-represented paths toward the raised lid. They measure a failure mechanism and are excluded from the independent score. The second evaluation was pre-partitioned into 20 blocks of 64 pairs. All blocks completed without an unscheduled recovery.

## Origin

This is a late, unofficial reproduction of [Jiayi Weng's challenge](https://x.com/Trinkle23897/status/2137792253796175998). See the [clarifications](https://x.com/Trinkle23897/status/2138333168549929306), [evaluation examples](https://x.com/Trinkle23897/status/2138156935421755597) and [heuristic learning article](https://trinkle23897.github.io/beating-neural-nets/). The [INTACT-Zero project](https://roboparty.github.io/INTACT-Zero/) provided the task descriptions and visual references. Its videos were used to understand the goals only. There is no claim of an official score, hardware performance or challenge credit.
