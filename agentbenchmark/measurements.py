"""Physical measurements for P1, in the frozen rubric's input order."""
from collections import defaultdict, deque
import gzip
import json
import math

import numpy as np

from .evaluation import Trace
from .geometry import rotation
from .process_credit import process_credit
from .regulation import weighted_seconds

FINGERS = {"link7": 1, "link8": 2}
MOTION_CONTACT_S = .040

def read(path):
    return json.loads(path.read_bytes())


def targets_for(task, bodies, params):
    if task == "jenga":
        return {b.name for b in bodies.values() if b.role in ("material", "tool")}
    if task == "train":
        return set(params["load_cargo"]) | set(params["unload_cargo"])
    if task == "curling":
        return set(params["pucks"])
    if task == "push":
        return {"pusher"}
    raise ValueError(task)


class Evidence:
    def __init__(self, native, on_contact_frame=None):
        from agentbenchmark.export import read_scene

        self.native = native
        self.scene = read_scene(native / "input/task.json")
        self.params = self.scene.parameters
        self.bodies = self.scene.mapping()
        self.task = self.scene.task
        self.targets = targets_for(self.task, self.bodies, self.params)
        self.score = read(native / "score.json")
        self.contacts = self.score["contact_audit"]
        audit = read(native / "run_audit.json")
        if not audit["passed"] or self.contacts["coverage_complete"] is not True:
            raise ValueError(f"{native} has incomplete native audit evidence")
        trace = read(native / "trace.json")
        self.dt = trace["dt"]
        self.decision = round(trace["decision_end"] / self.dt)
        self.trigger = trace["trigger_time"]
        self.frames = trace["frames"]
        self.runs = defaultdict(list)
        self.pinches = defaultdict(list)
        self.loaded = set()
        self.scan_contacts(on_contact_frame)

    def scan_contacts(self, on_contact_frame=None):
        from agentbenchmark.contacts import _supported_materials

        contacts, pinches = {}, {}
        with gzip.open(self.native / "contacts.jsonl.gz", "rt", encoding="utf-8") as stream:
            count = 0
            for tick, line in enumerate(stream):
                row = json.loads(line)
                if row["tick"] != tick or row["monitor_ready"] is not True:
                    raise ValueError(f"Contact clock discontinuity at tick {tick}")
                count += 1
                pairs = row["pairs"]
                if self.task == "rocker":
                    self.loaded |= _supported_materials(pairs, "deck", self.targets)
                if tick > self.decision:
                    continue
                if on_contact_frame is not None:
                    on_contact_frame(self, tick, row)
                masks = {}
                for a, b in pairs:
                    if a.startswith("robot:"):
                        a, b = b, a
                    if a not in self.targets or not b.startswith("robot:"):
                        continue
                    hand, finger = b.rsplit("/", 1)
                    if finger in FINGERS or (self.task == "curling" and finger == "link6"):
                        masks[a, hand] = masks.get((a, hand), 0) | FINGERS.get(finger, 0)
                self.update_runs(contacts, set(masks), tick, self.runs)
                self.update_runs(pinches, {key for key, mask in masks.items() if mask == 3}, tick, self.pinches)
            if count != len(self.frames):
                raise ValueError("Contact and simulation frame counts disagree")
        self.update_runs(contacts, set(), self.decision + 1, self.runs)
        self.update_runs(pinches, set(), self.decision + 1, self.pinches)

    @staticmethod
    def update_runs(active, seen, tick, output):
        for key in active.keys() - seen:
            start = active.pop(key)
            if start > 0:
                output[key].append((start, tick - 1))
        for key in seen - active.keys():
            active[key] = tick

    def qualifying_runs(self, names, cutoff=None):
        limit = self.decision if cutoff is None else min(cutoff, self.decision)
        for (name, hand), runs in self.runs.items():
            if name not in names:
                continue
            for first, last in runs:
                last = min(last, limit)
                if (last - first) * self.dt >= MOTION_CONTACT_S - 1e-9:
                    yield name, hand, first, last

    def pose(self, tick, name):
        return self.frames[tick]["poses"][name]

    def frame(self, tick):
        from agentbenchmark.evaluation import Frame

        return Frame(**self.frames[tick])

    def path(self, name, start=0, end=None, dimensions=3):
        upper = self.decision if end is None else end
        return np.array([row["poses"][name][:dimensions] for row in self.frames[start:upper + 1]])

    def lifted(self, names):
        observations = {}
        for name, hand, first, last in self.qualifying_runs(names):
            for grip_start, grip_end in self.pinches[name, hand]:
                start = max(first, grip_start)
                end = min(last, grip_end)
                if start > end:
                    continue
                origin = self.pose(start, name)[2]
                excursion = max(self.pose(i, name)[2] - origin for i in range(start, end + 1))
                if excursion > observations.get(name, 0.):
                    observations[name] = float(excursion)
        return observations

def clip(value):
    return max(0.0, min(1.0, float(value)))


def contacts(e):
    with gzip.open(e.native / "contacts.jsonl.gz", "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


class FollowupEvidence(Evidence):
    def scan_contacts(self, on_contact_frame=None):
        if self.task != "jenga":
            return super().scan_contacts(on_contact_frame)
        active = {}
        collapse = self.score.get("collapse_tick")
        end = self.decision if collapse is None else min(self.decision, collapse - 1)
        with gzip.open(self.native / "contacts.jsonl.gz", "rb") as source:
            for tick, line in enumerate(source):
                pred, separator, _ = line.partition(b',"events":')
                row = json.loads(pred + b"}" if separator else line)
                if row["tick"] != tick or not row["monitor_ready"]:
                    raise ValueError(f"Discontinuous contact coverage at step {tick}")
                seen = set()
                for name, actor in row["pairs"]:
                    if name.startswith("robot:"):
                        name, actor = actor, name
                    if name in self.targets and actor.startswith("robot:"):
                        hand, finger = actor.rsplit("/", 1)
                        if finger in FINGERS:
                            seen.add((name, hand))
                self.update_runs(active, seen, tick, self.runs)
                if tick == end:
                    break
            else:
                raise ValueError("Jenga decision coverage ended prematurely")
        self.update_runs(active, set(), end + 1, self.runs)


def jenga(e):
    from agentbenchmark.evaluation import clear, connected, stable, tilted
    from agentbenchmark.geometry import rotation

    collapsed = e.score.get("collapse_tick")
    before_fall = len(e.frames) - 1 if collapsed is None else collapsed - 1
    placed = []
    completed_blocks = set()
    phase_start = 0
    names = {name for name in e.targets if name.startswith("jenga_")}
    for candidate in e.score["rounds"]:
        name = candidate["body"]
        if len(placed) == 3 or name in completed_blocks:
            continue
        event = round(candidate["time"] / e.dt)
        first = max(0, event - round(.5 / e.dt))
        last = first + round(1.0 / e.dt)
        if first > e.decision or last > before_fall:
            continue
        slab = [e.frame(i) for i in range(first, last + 1)]
        if (stable(e.bodies[name], slab)
                and all(clear(e.bodies[name], frame) and not tilted(frame.poses[name], 8)
                        and name in connected(e.scene, frame, "table", names) for frame in slab)):
            placed.append({"block": name, "stage": 1.0, "stabilized_at_step": last})
            completed_blocks.add(name)
            phase_start = event

    partial = None
    if len(placed) < 3:
        end = min(e.decision, before_fall)
        highest_full = int(e.params["layers"])
        legal = {name for name in names - completed_blocks if int(name.split("_")[1]) < highest_full}
        for name in sorted(legal):
            origin = np.asarray(e.pose(0, name)[:3])
            axis = rotation(e.pose(0, name)[3:])[:, 0]
            starts = [max(first, phase_start) for (target, _), spans in e.runs.items()
                      if name == target for first, last in spans if last >= phase_start and first <= end]
            if not starts:
                continue
            start = min(starts)
            path = e.path(name, start, end)
            if not len(path):
                continue
            directed = np.abs((path - origin) @ axis)
            size = float(e.bodies[name].parts[0].size[0])
            best = int(np.argmax(directed))
            distance = float(directed[best])
            progress = clip(distance / size)
            if not partial or progress > partial["extraction_fraction"]:
                partial = {
                    "block": name, "extraction_fraction": progress, "directed_distance_m": distance,
                    "required_distance_m": size, "evidence_step": start + best, "stage": .3 * progress,
                }
    rounds = [*placed, *([partial] if partial else [])]
    return 100 * sum(v["stage"] for v in rounds) / 3, {
        "completed_rounds": len(placed), "rounds": rounds, "collapse_step": collapsed,
    }


def neighbors_map(row, bodies):
    from agentbenchmark.challenge_evaluation import canonical
    graph = defaultdict(set)
    for pair in row["pairs"]:
        a, b = (canonical(name, bodies) for name in pair)
        graph[a].add(b)
        graph[b].add(a)
    return graph


def curling(e):
    from agentbenchmark.evaluation import stable
    from agentbenchmark.geometry import corners

    center = e.params["target_center_xy_m"]
    inner, outer = min(e.params["target_radii_m"]), max(e.params["target_radii_m"])
    table = e.bodies["table"]
    lo = np.asarray(table.position[:2]) - np.asarray(table.parts[0].size[:2]) / 2
    hi = np.asarray(table.position[:2]) + np.asarray(table.parts[0].size[:2]) / 2
    puck_results = []
    last = len(e.frames) - 1
    tail = [e.frame(i) for i in range(max(0, last - round(.2 / e.dt)), last + 1)]
    for puck in e.score["pucks"]:
        name = puck["puck"]
        start = e.pose(0, name)
        opening, end = start[:2], e.pose(last, name)
        d0, d = math.dist(opening, center), math.dist(end[:2], center)
        stopped = bool(stable(e.bodies[name], tail))
        finish = corners(e.bodies[name], end)
        landed = bool(finish[:, 2].min() >= -.003 and np.all(finish[:, :2] >= lo - .003)
                      and np.all(finish[:, :2] <= hi + .003))
        moved = float(np.max(np.linalg.norm(e.path(name, end=len(e.frames) - 1, dimensions=2) - start[:2], axis=1)))
        stroked = e.contacts["puck_strokes"].get(name, 0) > 0 and moved > .002
        fraction = .05 if stroked else 0.
        if stroked and landed and stopped and puck["released"]:
            closer = (.4 * clip((d0 - d) / max(d0 - outer, 1e-12)) if d >= outer
                      else .4 + .6 * clip((outer - d) / (outer - inner)))
            fraction = max(closer, fraction)
        puck_results.append({"puck": name, "initial_distance_m": d0, "final_distance_m": d, "on_table": landed,
                             "settled_at_end": stopped, "native_full_second_stable": puck["settled"],
                             "released": puck["released"], "pushed": stroked,
                             "travel_m": moved, "score_fraction": fraction})
    return 100 * sum(p["score_fraction"] for p in puck_results) / len(e.params["pucks"]), {
        "pucks": puck_results, "outer_radius_m": outer, "inner_radius_m": inner,
        "native_ring_points": e.score["score"],
    }


def push(e):
    from agentbenchmark.curling_rules import pusher_gripped
    from agentbenchmark.dynamic_motion import target_position
    from agentbenchmark.geometry import corners

    block = e.bodies["slider"]
    size = np.asarray(e.params["target_size_xy_m"]) / 2
    seat = e.pose(0, "slider")[:2]
    last_grip = -1000
    origin = None
    lawful = pressing = False
    valid = []
    legal_start = None
    for row in contacts(e):
        tick = row["tick"]
        if tick > e.decision:
            break
        frame = e.frame(tick)
        graph = neighbors_map(row, e.bodies)
        hand = any(name.startswith("robot:") for name in graph["slider"])
        rod = "pusher" in graph["slider"]
        ground = bool({"mat", "table"} & graph["slider"])
        if pusher_gripped(row):
            last_grip = tick
        if not rod:
            pressing = False
        position = frame.poses["slider"][:2]
        for event in row.get("events", ()):
            if set(event["actors"]) == {"pusher", "slider"} and event.get("actual_contact"):
                normal = [abs(point["normal_world"][2]) for point in event.get("points", ())]
                if normal:
                    pressing = any(value > .7 for value in normal)
        held_rod = (tick - last_grip) * e.dt <= .04
        if hand:
            lawful = False
            origin = None
        elif rod and held_rod and not pressing and ground:
            if origin is None:
                origin = position
            moved = math.dist(origin, position) > .002
            if moved:
                lawful = True
                if legal_start is None:
                    legal_start = tick
        if not rod and not lawful:
            origin = None
        points = corners(block, frame.poses["slider"])
        center = target_position(e.scene, frame.t)
        inside = bool(np.all(np.abs(points[:, :2] - center) <= size + 1e-8))
        before_departure = math.dist(position, seat) <= .002
        valid.append(lawful and not before_departure and ground and inside and not hand and not pressing)
    seconds = e.dt * sum(a and b for a, b in zip(valid, valid[1:]))
    longest = streak = 0
    for left, right in zip(valid, valid[1:]):
        streak = streak + 1 if left and right else 0
        longest = max(longest, streak)
    return 100 * clip(seconds / 50), {
        "valid_seconds": seconds, "longest_valid_seconds": longest * e.dt,
        "first_verified_push_step": legal_start, "decision_seconds": e.decision * e.dt,
    }


def cantilever(run):
    from agentbenchmark.tradeoff_peaks import body_bounds, contact_groups
    names = {name for name, body in run.bodies.items() if body.role == "material"}
    bounds = {n: body_bounds(run.bodies[n], run.frames)[1][:, 0] for n in names}
    edge = run.parameters["edge_x_m"]
    peak = 0.
    tail = []
    prepared = False
    starts = {}
    width = round(.5 / run.dt)
    tail_start = run.window_start(1.)
    for tick, row in run.contact_rows():
        active = {}
        candidate = 0.
        for group, held, table in contact_groups(row["pairs"], names, run.parameters["support"]):
            if held or table:
                continue
            distance = max(0., max(bounds[n][tick] for n in group) - edge)
            candidate = max(candidate, distance)
            if tick <= run.decision:
                prepared = True
                start, q = starts.get(group, (tick, deque()))
                while q and q[-1][1] >= distance:
                    q.pop()
                q.append((tick, distance))
                while q[0][0] < tick - width:
                    q.popleft()
                if tick - start >= width:
                    peak = max(peak, q[0][1])
                active[group] = (start, q)
        starts = active
        if tick >= tail_start:
            tail.append(candidate)
    end = min(tail)
    return [float(100*max(peak,end)), float(100*end), 23.432, 166.132, int(prepared)], {"peak_min_s":.5,"terminal_window_s":1.}


def rods(run):
    import math
    import numpy as np
    from agentbenchmark.geometry import rotation

    removed = set(run.raw['stable_outside_rods']) - set(run.raw['extracted_off_table'])
    retained = run.parameters['initial_balls'] - len(run.raw['lost'])
    geometry = {}
    first = run.frames[0].poses
    center = np.array(run.parameters['container_center_xy_m'])
    radius = run.parameters['container_outer_radius_m'] + .001
    for name,pose in first.items():
        if not name.startswith('rod_') or name in removed:
            continue
        origin = np.array(pose[:2])
        axis = -rotation(pose[3:])[:2,2]
        axis /= np.linalg.norm(axis)
        relative = origin-center
        along = relative @ axis
        offset = np.linalg.norm(relative-along*axis)
        clearance = run.parameters['shaft_length_m']/2 + math.sqrt(max(0,radius**2-offset**2)) - along
        geometry[name] = origin,axis,clearance
    peak = 0.
    touched = set()
    best = None
    for tick,row in run.contact_rows():
        if tick > run.decision:
            break
        for a,b in row['pairs']:
            if a in geometry and b.startswith('robot:'):
                touched.add(a)
            if b in geometry and a.startswith('robot:'):
                touched.add(b)
        for name in touched:
            origin,axis,clearance = geometry[name]
            position = np.asarray(run.frames[tick].poses[name][:2])
            fraction = float((position-origin) @ axis / clearance)
            if fraction > peak:
                peak,best = fraction,dict(rod=name,tick=tick,clearance_m=float(clearance))
    return [len(removed),retained,min(1.,peak)],dict(removed=sorted(removed),partial_peak=best)



def moving_objects(native):
    e = FollowupEvidence(native)
    if e.task == "train":
        lifts = e.lifted(e.targets)
        prepared = bool(e.contacts.get("lifted_cargo")) or any(v >= .02 for v in lifts.values())
        return [len(set(e.score["completed"])), int(prepared)], {"lift_m": lifts}
    if e.task == "push":
        _, detail = push(e)
        return [detail["valid_seconds"]], detail
    if e.task == "curling":
        _, detail = curling(e)
        values = [100 * detail["outer_radius_m"], 100 * detail["inner_radius_m"]]
        for puck in detail["pucks"]:
            complete = all(puck[k] for k in ("pushed", "settled_at_end", "released", "on_table"))
            values.extend([100 * puck["initial_distance_m"], 100 * puck["final_distance_m"],
                           2 if complete else int(puck["pushed"])])
        return values, detail
    _, detail = jenga(e)
    values = []
    for block in detail["rounds"]:
        returned = "stabilized_at_step" in block
        values.extend([1 if returned else block["extraction_fraction"], int(returned)])
    return values + [0] * (6 - len(values)), detail


def milestone(run):
    trace = Trace(run.frames, run.decision * run.dt, run.dt, "native_capture")
    rows = (r for _, r in run.contact_rows())
    credit = process_credit(run.scene, trace, rows, run.raw, run.audit)
    return credit["evidence"].get("milestone", {})


def roller_distance(run):
    from .challenge_evaluation import support_impulses
    p = run.parameters
    frontier = distance = 0.
    last = {}
    for tick, row in run.contact_rows(with_events=True):
        poses = run.frames[tick].poses
        graph = run.graph(row)
        grounded = {n for n in graph["crate"] if n.startswith("roller_") and n != "roller_dock"
                    and graph[n] & {"roller_dock", "table"} and poses[n][2] < poses["crate"][2] - .015}
        impulses = support_impulses(row, run.frames[tick], "crate", grounded, graph, last)
        advance = clip((poses["crate"][0] - p["start_x"]) / (p["goal_x"] - p["start_x"]))
        if advance > frontier:
            if any(q > .01 * run.dt for q in impulses.values()):
                distance += advance - frontier
            frontier = advance
    return distance


def domino(run):
    p = run.parameters
    prefix = run.raw.get("contact_verified_prefix", 0) if run.audit.get("trigger_contact_observed") else 0
    trigger = run.meta.get("trigger_tick")
    stop = trigger - 1 if trigger is not None else run.decision
    window = run.frames[max(0, stop - round(.5/run.dt)):stop + 1]
    fixed = 0
    for name in p["initially_fallen"]:
        j = p["order"].index(name)
        height = max(run.bodies[name].parts[0].size)
        neighbors = p["order"][max(0,j-1):j] + p["order"][j+1:j+2]
        if j < prefix or (window and all(
                abs(rotation(f.poses[name][3:])[2,2]) >= math.cos(math.radians(10)) and
                all(math.dist(f.poses[name][:2], f.poses[n][:2]) < height for n in neighbors)
                for f in window)):
            fixed += 1
    proof = milestone(run)
    return [fixed, prefix, int(bool(proof))], proof


def measure(run):
    task, raw, audit, p = run.scene.task, run.raw, run.audit, run.parameters
    if task == "cantilever":
        return cantilever(run)
    if task == "rods":
        return rods(run)
    if task == "grocery":
        from .grocery_rules import VERSION
        from .household_evaluation import audit as replay, evaluate
        if p.get("score_protocol") != VERSION:
            raise ValueError("Incompatible grocery task")
        trace = Trace(run.frames, run.decision * run.dt, run.dt, "native_capture")
        observed = replay(run.scene, trace, (row for _, row in run.contact_rows(with_events=True)))
        result = evaluate(run.scene, trace, observed)
        card = result["grocery_score"]
        if (card != raw.get("grocery_score") or result["grocery_evidence"] != raw.get("grocery_evidence")
                or observed["packing_progress"] != audit.get("packing_progress")):
            raise ValueError("Grocery measurements differ from the recorded physics")
        values = [card["sheet_inputs"][f"B{i}"] for i in (47, 48, 49)]
        return values, dict(version=VERSION, revision=card["revision"], stages=card["stages"],
                            **result["grocery_evidence"])
    if task == "sweep":
        delivered = set(raw["disposed"]) & set(audit["pan_transferred_to_bin"])
        pan = set(audit["pan_collected"]) - delivered
        for tick, row in run.contact_rows():
            if tick > run.decision:
                break
            graph = run.graph(row)
            for name in ("brush", "dustpan", "pan"):
                if (name in run.bodies and any(n.startswith("robot:") for n in graph[name]) and
                        run.frames[tick].poses[name][2] - run.frames[0].poses[name][2] > .002):
                    return [len(pan), len(delivered), 1], {"lift_tick": tick}
        return [len(pan), len(delivered), 0], {}
    if task == "rollers":
        return [raw["route_fraction"], int(raw["whole_crate_in_goal"] and raw["released"]),
                roller_distance(run), int(bool(audit["recycled"]))], {"recycled": audit["recycled"]}
    if task == "domino":
        return domino(run)
    if task == "catch":
        released = set(raw["released"])
        green = set(raw["green_kept"]) & released
        red = (set(p["balls"]) - set(p["green"])) & released - set(raw["red_caught"]) - set(raw["red_not_recovered"])
        return [len(green), len(red), int(bool(audit["armed_with_tool"]))], {}
    if task == "goalkeeper":
        hit = any("ball_00" in pair and "paddle" in pair for pair in audit["contact_pair_ticks"])
        saved = hit and raw["returned_to_field"] and not raw["goal_times"]
        return [3 if saved else 2 if hit else int(bool(audit["armed_with_tool"]))], {"hit": hit}
    if task == "bins":
        return [audit["valid_seconds"]], {}
    if task in ("mirror", "pendulums"):
        if task == "mirror" and p["side_grip_x_m"] != .187:
            raise ValueError("Expected the 18.7 cm side grip")
        rows = ((i, run.frames[i], row) for i, row in run.contact_rows())
        _, detail = weighted_seconds(task, p, run.dt, run.decision, rows)
        return [detail["strict_s"], detail["near_equivalent_s"]], detail
    raise ValueError(task)
