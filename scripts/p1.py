"""Frozen RoboLudus P1 inputs. No simulator or model calls."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "foundation/RoboTower/src")]
from agentbenchmark.stimuli import TEXT
from agentbenchmark.dynamic_registry import NAMES
from agentbenchmark.policy_prompt import SYSTEM, INSTRUCTION, native_tool
from agentbenchmark.protocol import public_task
from scripts.check_seeded_layouts import authored_layout_digest

TITLES = {
    "tower": "Tower building",
    "cantilever": "Cantilever",
    "jenga": "Block extraction",
    "rods": "Rod removal",
    "rocker": "Rocker loading",
    "wipe": "Table cleaning",
    "grocery": "Grocery packing",
    "sweep": "Sweeping",
    "pedestal": "Leg replacement",
    "rollers": "Roller transport",
    "domino": "Domino repair",
    "curling": "Tabletop curling",
    "catch": "Selective catching",
    "train": "Train loading",
    "goalkeeper": "Goalkeeping",
    "carry": "Spoon carry",
    "push": "Slider tracking",
    "mirror": "Mirror tracking",
    "bins": "Water levels",
    "pendulums": "Pendulum sync"
}
ID = "roboludus-eval-2.2"
DIRECTORY = ROOT / "configs/p1"
PROTOCOL = DIRECTORY / "reference/protocol.txt"
SCORER = DIRECTORY / "reference/score_revised.py"
PROTOCOL_SHA = "70e86e0d2aa64d6842fed3fd309698700579c330f8fcb3f6878e84331b7f15c5"
PROMPT_SHA = "c534ccd11fa2daa5b4274a234e046b483e086e4edd6246df3bf9762f83e2baf0"
SCORER_SHA = "24e5aec5f3408c5634e73dcd325da3baf3946f5caddaf069652d65a082bd859f"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def instructions(task):
    schema = native_tool(task)["tools"][0]
    return SYSTEM + TEXT["json_format"] + json.dumps(schema, ensure_ascii=False)


def scene_path(task):
    return DIRECTORY / (task + ".json")


def verify_scene(path, row):
    scene = json.loads(path.read_bytes())
    if (digest(path) != row["scene_sha256"] or scene["task"] != row["task"]
            or scene["parameters"]["seed"] != row["seed"]
            or authored_layout_digest(scene).hex() != row["layout_sha256"]):
        raise ValueError(f"Frozen scene mismatch: {path}")


def verified_plan():
    if digest(PROTOCOL) != PROTOCOL_SHA or sha(SYSTEM) != PROMPT_SHA or INSTRUCTION:
        raise ValueError("Protocol or system prompt mismatch")
    if digest(SCORER) != SCORER_SHA:
        raise ValueError("Scorer mismatch")
    rows = json.loads((DIRECTORY / "manifest.json").read_bytes())
    table = [[cell.strip().strip("`") for cell in line.split("|")[1:-1]]
             for line in PROTOCOL.read_text(encoding="utf-8").splitlines()
             if line.startswith("| ") and line[2:4].isdigit() and line[4:7] == " | "]
    if len(table) != len(rows) or len(rows) != 20 or {r["task"] for r in rows} != set(NAMES):
        raise ValueError("Expected 20 ordered tasks")
    for i, (row, cells) in enumerate(zip(rows, table, strict=True), 1):
        task = row["task"]
        deadline = row["deadline_steps"]
        expected = [f"{i:02}", NAMES[task], task, str(row["seed"]), str(deadline or "—"),
                    {"on_demand":TEXT["on_demand"], "continuous":TEXT["continuous"]}[row["render_mode"]], row["layout_sha256"]]
        if cells != expected or row["index"] != i or row["budget"] != 100 or row["mode"] != "paused":
            raise ValueError(f"Incorrect P1 configuration for {task}")
        verify_scene(scene_path(task), row)
        rules = json.dumps(public_task(task, 100), sort_keys=True, ensure_ascii=False)
        if sha(rules) != row["public_task_sha256"] or sha(instructions(task)) != row["instructions_sha256"]:
            raise ValueError(f"Unexpected public instructions for {task}")
    return {r["task"]:r for r in rows}


def verify_assets():
    entries = json.loads((DIRECTORY / "assets.json").read_bytes())
    for name, expected in entries.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Asset mismatch: {name}")
    return len(entries)


def inventory(run):
    return {str(f.relative_to(run)): dict(bytes=f.stat().st_size, sha256=digest(f))
            for f in sorted(run.rglob('*')) if f.is_file() and f != run / 'protocol_manifest.json'}


if __name__ == "__main__":
    print(f"{ID}: {len(verified_plan())} tasks, {verify_assets()} assets verified")
