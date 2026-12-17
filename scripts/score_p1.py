"""Extract physical measurements and score verified P1 captures."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "foundation/RoboTower/src")]
from scripts import p1
from agentbenchmark import measurements
from agentbenchmark.api_clock import verify_events
from robotower.observation_base import CAMERAS
import score_revised as rubric


def score_values(row, values):
    number = row["index"]
    first, bounds = rubric.MEASUREMENTS[number]
    if isinstance(values, dict):
        keys = [f"B{first + i}" for i in range(len(bounds))]
        if set(values) != set(keys):
            raise ValueError(f"Expected inputs {keys}")
        values = [values[key] for key in keys]
    values = [v.item() if hasattr(v, "item") else v for v in values]
    return dict(index=number, task=row["task"], score=rubric.score_observations(number, values),
                sheet_inputs={f"B{first+i}":v for i,v in enumerate(values)})


def verify_clock(native, row, episode):
    config = dict(mode=row["mode"], deadline_steps=row["deadline_steps"])
    with (native / "events.jsonl").open(encoding="utf-8") as stream:
        events = [e for e in map(json.loads, stream) if e["event"] == "api_clock"]
    if not verify_events(config, events, episode["physics_steps"], episode["status"]):
        raise ValueError("Invalid decision clock")
    step = recalls = 0
    for event in events:
        cmd = event["command"]
        if isinstance(cmd, dict) and cmd.get("op") == "observe" and "history_step" in cmd:
            if not 0 <= cmd["history_step"] <= step or cmd.get("camera") not in CAMERAS:
                raise ValueError("Invalid lookup")
            recalls += 1
        else:
            step += 1
    if recalls > 6 or step != episode["used"] or len(events) > 106:
        raise ValueError("Inconsistent P1 budgets")


def score_episode(path, plan):
    native = rubric.find_native(path)
    read = lambda name: json.loads((native / name).read_bytes())
    launch, episode, audit = read("launch.json"), read("episode.json"), read("run_audit.json")
    task = launch["task"]
    row = plan[task]
    p1.verify_scene(native / "input/task.json", row)
    clock = launch["api_clock"]
    checks = {x["check"] for x in audit["checks"] if x["passed"] is True}
    required = {"native_started", "native_trace", "terminal_episode", "trace_hash",
                "score_recomputed", "api_clock_recomputed", "source_and_assets", "initial_scene_screen",
                "public_replies_and_images", "initial_to_decision_continuity", "runtime_preflight"}
    if (not audit["passed"] or not required <= checks or not all(x["passed"] for x in audit["checks"])
            or not episode["recording_completed"] or episode["unconfirmed_request"]
            or episode["status"] not in ("submitted", "budget_exhausted")
            or not 1 <= episode["used"] <= 100 or episode["budget"] != 100
            or clock["mode"] != "paused" or clock["deadline_steps"] != row["deadline_steps"]
            or clock.get("clock_divisor", 1) != 1 or launch["physics_dt"] != .004
            or launch["runtime_lock"]["robodojo"]["commit"] != "c639beb77097bdc15ac7553260c338bedf450802"
            or not launch["preflight"]["passed"] or not launch["foundation"]["passed"]
            or launch["runtime_lock"]["native_packages"]["isaacsim"] != "5.1.0.0"
            or any(launch[k] != row[k] for k in ("seed", "layout_sha256", "render_mode"))
            or launch["source_sha256"]["input/task.json"] != row["scene_sha256"]
            or p1.sha(json.dumps(launch["public_task"], sort_keys=True, ensure_ascii=False)) != row["public_task_sha256"]
            or (native / "error.json").exists() or (native / "pending_request.json").exists()):
        raise ValueError(f"Incomplete or mismatched P1 capture: {task}")
    verify_clock(native, row, episode)
    meta = read("trace_manifest.json")
    if (meta["dt"] != .004 or meta["source"] != "native_capture"
            or meta["decision_tick"] != episode["physics_steps"]
            or p1.digest(native / "trace.json") != meta["trace_sha256"]):
        raise ValueError("Invalid physics trace")
    if task in ("jenga", "curling", "train", "push"):
        values, evidence = measurements.moving_objects(native)
    else:
        run = rubric.NativeRun(native, ROOT)
        if task in rubric.TRACE_SCORERS:
            _, extract = rubric.TRACE_SCORERS[task]
            values, evidence = extract(run)
        else:
            values, evidence = measurements.measure(run)
    return dict(**score_values(row, values), evidence=evidence, trace_sha256=meta["trace_sha256"],
                contacts_sha256=p1.digest(native / "contacts.jsonl.gz"), scene_sha256=row["scene_sha256"])


def report(cards):
    by_id = {c["index"]:Decimal(str(c["score"])) for c in cards}
    if not cards or len(by_id) != len(cards):
        raise ValueError("Supply one capture per distinct task")
    def avg(scores):
        return float((sum(scores) / len(scores)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
    result = dict(protocol=p1.ID, rubric_sha256=p1.SCORER_SHA, coverage=len(cards),
                  tasks=sorted(cards, key=lambda c:c["index"]))
    if set(by_id) == set(range(1,21)):
        result.update(total=float(sum(by_id.values())), average=avg(by_id.values()),
                      physical_chain=avg([by_id[i] for i in range(1,13)]),
                      decision_clock=avg([by_id[i] for i in range(13,21)]))
    else:
        result.update(subset_average=avg(by_id.values()))
    return result


def score_captures(paths, plan):
    cards = []
    identities = set()
    for path in paths:
        root = path.resolve()
        if root.name == "native" and (root.parent / "protocol_manifest.json").exists():
            root = root.parent
        manifest = root / "protocol_manifest.json"
        meta = None
        if manifest.exists():
            meta = json.loads(manifest.read_bytes())
            if (meta["status"] != "recorded" or meta["protocol"] != p1.ID or meta["condition"] != "P1"
                    or meta["protocol_sha256"] != p1.PROTOCOL_SHA or meta["scorer_sha256"] != p1.SCORER_SHA
                    or meta["assets_sha256"] != p1.digest(p1.DIRECTORY / "assets.json")
                    or meta["files"] != p1.inventory(root)):
                raise ValueError(f"Unverified P1 manifest or files: {root}")
            identities.add(tuple(meta[k] for k in ("provider", "api", "model", "git", "adapter_sha256"))
                           + (tuple(meta["response_models"]),))
        else:
            identities.add(None)
        if len(identities) != 1:
            raise ValueError("Incompatible P1 deployments or evidence")
        card = score_episode(root, plan)
        if meta and (meta["task_config"] != plan[card["task"]] or meta["score"] != card["score"]
                     or meta["sheet_inputs"] != card["sheet_inputs"]):
            raise ValueError("Measurements or task differ from manifest")
        cards.append(card)
    return cards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--inputs", type=Path, help="JSON list of task and sheet_inputs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.inputs) == bool(args.runs):
        parser.error("Supply native directories or --inputs")
    if args.output and any(args.output.resolve().is_relative_to(run.resolve()) for run in args.runs):
        parser.error("Store reports outside the captures")
    plan = p1.verified_plan()
    if args.inputs:
        cards = [score_values(plan[r["task"]], r["sheet_inputs"]) for r in json.loads(args.inputs.read_bytes())]
    else:
        cards = score_captures(args.runs, plan)
    output = json.dumps(report(cards), ensure_ascii=False, allow_nan=False, indent=2, default=lambda v:v.item())
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            print(output, file=out)
    else:
        print(output)


if __name__ == "__main__":
    main()
