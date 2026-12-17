# Third-party components

- RoboTower: vendored foundation, original source revision `90f33d681428a82d2cdaf1c1ef76a6c3bf3ab1a2`; see `foundation/RoboTower/LICENSE` and `foundation/RoboTower/THIRD_PARTY_NOTICES.md`.
- RoboDojo: the simulator runtime (`env/`, `env_cfg/`, `utils/`) from revision `c639beb77097bdc15ac7553260c338bedf450802` is included under [the MIT License](foundation/RoboDojo/LICENSE). The public IsaacLab and cuRobo submodules retain their own licenses. Source revisions are fixed in `foundation/RoboTower/src/robotower/runtime-lock.json`.
- Scene/robot assets: `RoboDojo-Benchmark/RoboDojo` dataset revision `35ab585879d4fa4349b752923c2575ae8e4be599`. The dataset card declares Apache-2.0. The native installer downloads the robot and scene files listed in `configs/assets.json`. The two bundled wood textures are credited in [the visual asset manifest](agentbenchmark/visual_assets/manifest.json).
- NVIDIA Isaac Sim is installed separately under NVIDIA's terms.
