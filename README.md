# RoboLudus

双臂机器人 20 项桌面操作评测。模型通过三路 RGB 图像、标定和本体反馈控制两台 X5 机械臂。每局 100 次交互，另有 6 次历史单图回看。主实验 P1 在模型决策时暂停物理仿真。

[实验协议 2.2](实验/实验协议.md) · [场景清单](configs/p1/manifest.json) · [逐项评分表](examples/scoring.xlsx) · [评分公式](score_revised.py) · [实测量提取](agentbenchmark/measurements.py)

| [悬空叠木](media/cantilever/demo.mp4) | [购物袋装载](media/grocery/demo.mp4) | [桌面冰壶](media/curling/demo.mp4) | [反光追靶](media/mirror/demo.mp4) |
|:---:|:---:|:---:|:---:|
| ![悬空叠木](media/cantilever/scene.png) | ![购物袋装载](media/grocery/scene.png) | ![桌面冰壶](media/curling/scene.png) | ![反光追靶](media/mirror/scene.png) |

## 本地复核

使用 Python 3.11 或更高版本。以下命令可在 CPU 上核验协议、场景、提示、资产和评分，无需模型密钥。

```bash
git clone --depth 1 https://github.com/WillWangZiHuan/RoboLudus.git
cd RoboLudus
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e './foundation/RoboTower[test]' -e '.[dev,model]'
python scripts/p1.py
python scripts/run_p1.py --task mirror
python scripts/build_scenes.py --p1 --output outputs/p1
python scripts/score_p1.py --inputs examples/p1_scores.json
python -m pytest -q
```

场景导出包含 20 份 USD、对应的冻结 JSON 和文件摘要。导出与实跑均使用新目录。省略 `--execute` 时仅打印计划。

## 评分

每题满分 100，分项保留两位小数。20 项等权，满分 2,000。缺项只报告覆盖率和同题子集均分。每题取首个有效终局，复测单列。

| 实测输入与参考分 | 覆盖 | 总分 | 均分 |
|---|---:|---:|---:|
| [GPT-6.2 Astra](examples/p1_scores.json) | 20/20 | 626.88 | 31.34 |
| [GPT-6.3 Astra](examples/p1_astra63.json) | 20/20 | 920.91 | 46.05 |
| [GPT-6.2 Astra 独立复测](examples/p1_retest.json) | 06、13、19 | — | 48.80 |

`sheet_inputs` 对应评分表「逐项打分」的蓝色输入格。保留原始精度，留空表示缺失。用 `python score_revised.py workbook filled.xlsx` 复算已填写的表格。

## P1 实跑

Linux x86-64、独立 Python 3.11 环境、NVIDIA GPU、CUDA 12.8、Vulkan、FFmpeg、CMake 和 C++ 工具链。安装脚本按[运行环境清单](foundation/RoboTower/src/robotower/runtime-lock.json)安装 Isaac Sim 5.1.0.0、IsaacLab 和 cuRobo，下载并校验[仿真资产](configs/assets.json)。参见[组件与资产许可](THIRD_PARTY_NOTICES.md)。

```bash
python3.11 -m venv .venv-native
source .venv-native/bin/activate
bash scripts/install_native.sh
```

接受 NVIDIA Isaac Sim 许可后设置 `OMNI_KIT_ACCEPT_EULA=YES`。在环境中提供完整 HTTPS 接口地址 `ROBOLUDUS_ENDPOINT` 和密钥 `ROBOLUDUS_API_KEY`。接口按部署选择 `responses`、`messages` 或 `chat`。以下命令使用真实模型额度。

```bash
export OMNI_KIT_ACCEPT_EULA=YES
python scripts/run_p1.py --task mirror --api responses --model gpt-6.2-astra \
  --batch p1-astra --attempt 1 --output runs/p1-astra/mirror --execute
python scripts/score_p1.py runs/p1-astra/mirror
```

每局输出 `protocol_manifest.json`、`calls.jsonl`、`native/` 和 `scorecard.json`。复算多题时传入同一部署、同一条件的各局目录。正式比较前按协议第 5、8 节核对部署能力、逐轮回执、文件摘要和有效局位。脚本演示仅供开发。

## 任务

任务名链接到头部相机观测回放，每次环境观测一帧，播放速度与物理时间无关。任务 ID 用于 `--task`。

| 物理因果链 | ID | 决策时钟 | ID |
|---|---|---|---|
| [01 搭高塔](media/tower/demo.mp4) | `tower` | [13 选择性接球](media/catch/demo.mp4) | `catch` |
| [02 悬空叠木](media/cantilever/demo.mp4) | `cantilever` | [14 移动火车装卸](media/train/demo.mp4) | `train` |
| [03 抽积木](media/jenga/demo.mp4) | `jenga` | [15 桌面守门员](media/goalkeeper/demo.mp4) | `goalkeeper` |
| [04 抽杆保球](media/rods/demo.mp4) | `rods` | [16 托球过障碍](media/carry/demo.mp4) | `carry` |
| [05 摇摆装货](media/rocker/demo.mp4) | `rocker` | [17 推滑块持续留框](media/push/demo.mp4) | `push` |
| [06 收拾饭桌](media/wipe/demo.mp4) | `wipe` | [18 反光追靶](media/mirror/demo.mp4) | `mirror` |
| [07 购物袋装载](media/grocery/demo.mp4) | `grocery` | [19 双槽稳水位](media/bins/demo.mp4) | `bins` |
| [08 刷子簸箕清理](media/sweep/demo.mp4) | `sweep` | [20 双摆合拍](media/pendulums/demo.mp4) | `pendulums` |
| [09 四脚平台换一脚](media/pedestal/demo.mp4) | `pedestal` |  |  |
| [10 滚杠接力搬运](media/rollers/demo.mp4) | `rollers` |  |  |
| [11 扶正骨牌](media/domino/demo.mp4) | `domino` |  |  |
| [12 桌面冰壶](media/curling/demo.mp4) | `curling` |  |  |

**18 反光追靶**　镜心固定，使用 18.7 厘米侧柄，时长 18 秒。机器人接触并调镜后，松手仍可计分。光斑中心在靶内按全时计，靶外且仍在屏上时按距离折算，距靶心达到 8 倍半径时为零。[计时公式](agentbenchmark/regulation.py)
