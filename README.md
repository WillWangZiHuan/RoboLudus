# RoboLudus

**[Evaluation protocol v2.2 · 实验协议](实验/实验协议.md)** is the sole specification for new benchmark results. It defines the frozen task layouts, Chinese prompt, history policy, scoring and audit checks. The commands below are development examples. Their defaults alone do not establish protocol compliance.

How well can an agent plan a sequence of actions, anticipate a moving object, or keep a physical system under control? This repository contains 20 seeded tasks for a pair of X5 robot arms in NVIDIA Isaac Sim. The agent observes the table through three RGB cameras and receives joint feedback and calibration. An evaluator uses the recorded motion and contacts to score the outcome.

| [Cantilever building](media/cantilever/demo.mp4) | [Grocery packing](media/grocery/demo.mp4) | [Tabletop curling](media/curling/demo.mp4) | [Mirror tracking](media/mirror/demo.mp4) |
|:---:|:---:|:---:|:---:|
| ![Blocks extending beyond a support](media/cantilever/scene.png) | ![Paper bag and groceries](media/grocery/scene.png) | ![Three pucks facing a target](media/curling/scene.png) | ![Mirror and moving light target](media/mirror/scene.png) |

## Tasks

Each task links to a demonstration of its apparatus and robot interaction.

| Family | Tasks | What the evaluator measures |
| --- | --- | --- |
| Trade-off | [tower](media/tower/demo.mp4), [cantilever](media/cantilever/demo.mp4), [jenga](media/jenga/demo.mp4), [rods](media/rods/demo.mp4), [rocker](media/rocker/demo.mp4) | Stable height or overhang after release, legal turns, rods removed with balls retained, cargo remaining on a rocking platform |
| Planning | [wipe](media/wipe/demo.mp4), [grocery](media/grocery/demo.mp4), [sweep](media/sweep/demo.mp4), [pedestal](media/pedestal/demo.mp4), [rollers](media/rollers/demo.mp4) | Cleaning and restoring dishes, packing and lifting a bag, transferring debris, replacing a loaded support, transporting a crate on reusable rollers |
| Anticipation | [domino](media/domino/demo.mp4), [curling](media/curling/demo.mp4), [catch](media/catch/demo.mp4), [train](media/train/demo.mp4), [goalkeeper](media/goalkeeper/demo.mp4) | Chain propagation, puck placement, selective catches, cargo transfers on a moving train, saves |
| Regulation | [carry](media/carry/demo.mp4), [push](media/push/demo.mp4), [mirror](media/mirror/demo.mp4), [bins](media/bins/demo.mp4), [pendulums](media/pendulums/demo.mp4) | Ball retention during transport, time inside a moving frame, reflected light on target, time with both water levels in range, pendulum synchronization |

## Repository layout

| Directory | Contents |
| --- | --- |
| `agentbenchmark/` | Task definitions, simulation, observations and scoring |
| `scripts/` | Commands to build scenes, run policies and score episodes |
| `configs/` | Runtime versions, asset manifests and example settings |
| `examples/demos/` | Runnable action scripts for the 20 tasks |
| `foundation/` | RoboTower control package and the bundled RoboDojo runtime |
| `media/` | Task previews and demonstration videos |
| `tests/` | Automated checks for the benchmark |

## CPU quick start

Use Python 3.11 or later to inspect the rules and export a seeded scene on CPU.

```bash
git clone --depth 1 https://github.com/WillWangZiHuan/RoboLudus.git
cd RoboLudus
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e './foundation/RoboTower[test]' -e '.[dev,model]'
python scripts/run_native.py --task curling --seed 1
python scripts/build_scenes.py --task curling --seed 1 --output outputs/curling
python -m pytest -q
```

The first command after installation prints the public task, seed and interaction budget. The scene export writes the USD scene, its parameters and a file manifest. Use a fresh output directory for each export or episode.

## Run and score a GPU demonstration

Native simulation requires Linux x86-64, Python 3.11, an NVIDIA GPU, CUDA 12.8, Vulkan, FFmpeg and a C++ build toolchain with CMake. A single clone includes the RoboDojo runtime under [foundation/RoboDojo](foundation/RoboDojo). In a dedicated Python 3.11 environment, the installer checks out the public IsaacLab and cuRobo submodules at their pinned revisions, installs Isaac Sim 5.1 and downloads the robot and scene assets. CPU use requires none of these downloads. [Runtime versions](foundation/RoboTower/src/robotower/runtime-lock.json) · [Component and asset notices](THIRD_PARTY_NOTICES.md)

```bash
bash scripts/install_native.sh
# Set this after accepting the NVIDIA Isaac Sim license.
export OMNI_KIT_ACCEPT_EULA=YES
python scripts/run_demo.py --script examples/demos/catch.json --output runs/catch-demo
python scripts/score_experiments.py runs/catch-demo --output runs/catch-score.json
```

To drive the robot from your own policy, launch the native runner. Read the initial JSON observation from standard output, send one JSON command per line on standard input, then read the next observation. For example, `{"op":"wait","physics_steps":25}` advances physics by 0.1 seconds. The default budget is 100 requests. Standalone observations and invalid requests count toward it. Each action includes the next observation.

```bash
python scripts/run_native.py --task curling --seed 1 --output runs/curling-1 --execute --headless
```

Each completed run records its scene, seed, source snapshot, actions, physics trace, camera videos and audit. The scorecard reports the raw task outcome and a versioned score out of 100. For curling, the raw ring score ranges from 0 to 9. The demonstration scorer credits each directly pushed puck for moving more than 2 mm and for reducing its final distance to the target. For formal results, use the evaluator and settings pinned in the [evaluation protocol](实验/实验协议.md). [Scoring implementation](agentbenchmark/normalized_scoring.py) · [Curling rules](agentbenchmark/curling_rules.py)
