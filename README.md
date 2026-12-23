# RoboLudus

A 20-task benchmark for two X5 robot arms in Isaac Sim. The model receives three camera views, robot state and calibration. Each episode allows 100 interactions and six image recalls. Physics pauses during model decisions.

[Protocol](PROTOCOL.md) · [Scenes](configs/p1/manifest.json) · [Scoring workbook](examples/scoring.xlsx) · [Reference scores](examples/p1_scores.json)

## Quick start

Use Python 3.11 or later. These checks run on CPU without API credentials.

```bash
git clone --depth 1 https://github.com/WillWangZiHuan/RoboLudus.git
cd RoboLudus
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e './foundation/RoboTower[test]' -e '.[dev,model]'
python scripts/p1.py
python scripts/run_p1.py --task mirror
python scripts/score_p1.py --inputs examples/p1_scores.json
```

The scoring example gives **626.88 / 2,000** with a mean of **31.34**. Use `python -m pytest -q` for the test suite. Export all scenes with `python scripts/build_scenes.py --p1 --output outputs/p1`.

## Grocery packing

[Watch the robot unfold the bag, pack a can and lift it](media/grocery/demo.mp4). The paper gussets open under finger contact and hold their shape after release. The five items share a compact base, so their order and orientation matter. Protect the eggs as you build the load.

Opening earns up to 10 points. Each intact item earns 6 points for entering through the mouth, up to 6 for staying inside after release and up to 6 for rising with the bag. A lower lift or a carton sticking out can still earn credit. See the [scoring rules](PROTOCOL.md#grocery-packing).

After installing the native runtime, replay the [fixed robot commands](examples/demos/grocery.json) with `python scripts/run_demo.py --script examples/demos/grocery.json --output runs/grocery-demo`. The demo reports `points_out_of_100` alongside the final count of intact items lifted. It uses no model calls.

## Run an episode

Use a separate Python 3.11 environment on Linux x86-64 with an NVIDIA GPU, CUDA 12.8, Vulkan, FFmpeg, CMake and a C++ compiler. The installer fetches the pinned runtime and assets. Review the [licenses](THIRD_PARTY_NOTICES.md) and accept the Isaac Sim license before enabling it.

```bash
python3.11 -m venv .venv-native
source .venv-native/bin/activate
bash scripts/install_native.sh
export OMNI_KIT_ACCEPT_EULA=YES
```

Set `ROBOLUDUS_ENDPOINT` to the full HTTPS endpoint and `ROBOLUDUS_API_KEY` to your key. Choose `responses`, `messages` or `chat` for your deployment. The command below makes billable calls. Use a new output directory for each attempt.

```bash
python scripts/run_p1.py --task mirror --api responses --model gpt-6.2-astra \
  --batch p1-astra --attempt 1 --output runs/p1-astra/mirror --execute
python scripts/score_p1.py runs/p1-astra/mirror
```

P1 uses the [English system prompt and task rules](agentbenchmark/p1_inputs.json). The [task list](PROTOCOL.md#tasks) links to camera replays. Each run saves a manifest, call receipts, native evidence and a scorecard.

## Score results

Pass one audited directory per task from the same deployment to `scripts/score_p1.py`. For manual scoring, enter full-precision measurements in the blue cells on **Inputs**. Leave missing values blank. Run `python score_revised.py workbook filled.xlsx`.

The examples verify scoring from fixed measurements. They do not measure performance under the English prompt.

| Scoring examples | Tasks | Total | Mean |
|---|---:|---:|---:|
| [GPT-6.2 Astra](examples/p1_scores.json) | 20 | 626.88 | 31.34 |
| [GPT-6.3 Astra](examples/p1_astra63.json) | 20 | 920.91 | 46.05 |
| [GPT-6.2 Astra retest](examples/p1_retest.json) | 06, 13, 19 | — | 48.80 |
