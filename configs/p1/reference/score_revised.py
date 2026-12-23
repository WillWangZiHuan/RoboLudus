"""RoboLudus P1 measurement and scoring functions.

Run python scripts/score_p1.py for audited episodes.
Run python score_revised.py workbook filled.xlsx for the scoring workbook.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from decimal import Decimal, ROUND_HALF_UP
import gzip
import json
import math
from pathlib import Path
import sys


VERSION = "RoboLudus P1"
TASK_NAMES = (
    "Tower building", "Cantilever", "Block extraction", "Rod removal", "Rocker loading",
    "Table cleaning", "Grocery packing", "Sweeping", "Leg replacement", "Roller transport",
    "Domino repair", "Tabletop curling", "Selective catching", "Train loading", "Goalkeeping",
    "Spoon carry", "Slider tracking", "Mirror tracking", "Water levels", "Pendulum sync",
)

# Input rows in the workbook's Inputs sheet, with upper bounds and integer flags.
UNBOUNDED = (math.inf, False)
RATIO = (1, False)
FLAG = (1, True)
MEASUREMENTS = {
    1: (5, (UNBOUNDED, UNBOUNDED, UNBOUNDED, FLAG)),
    2: (12, (UNBOUNDED, UNBOUNDED, UNBOUNDED, UNBOUNDED, FLAG)),
    3: (20, (RATIO, FLAG) * 3),
    4: (29, ((12, True), (6, True), RATIO)),
    5: (35, ((12, True), (12, True), FLAG)),
    6: (41, (RATIO, (3, True), FLAG)),
    7: (47, ((5, True), (10, False), (2, True))),
    8: (53, ((12, True), (12, True), FLAG)),
    9: (59, (UNBOUNDED, RATIO, RATIO, FLAG)),
    10: (65, (RATIO, FLAG, RATIO, FLAG)),
    11: (72, ((3, True), (20, True), FLAG)),
    12: (78, (UNBOUNDED,) * 2 + (UNBOUNDED, UNBOUNDED, (2, True)) * 3),
    13: (92, ((4, True), (3, True), FLAG)),
    14: (98, ((6, True), FLAG)),
    15: (103, ((3, True),)),
    16: (107, (RATIO, FLAG, FLAG)),
    17: (113, ((50, False),)),
    18: (117, ((18, False), (18, False))),
    19: (122, ((18, False),)),
    20: (126, ((18, False), (18, False))),
}

WIPE_EDGE_MARGIN_M = .002
WIPE_PATH_REDUCTION_M = .002
WIPE_RESTORE_INCREASE_M = .005
HAND_SUPPORT_SECONDS = .20
HAND_SUPPORT_MIN_NEWTONS = .10
HAND_LINKS = {"link6", "link7", "link8"}


def clip(value):
    return max(0., min(1., float(value)))


def rounded(value):
    return float(Decimal(str(value)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def score_observations(task, values):
    """Score a complete list of measurements in the workbook's order."""
    _, bounds = MEASUREMENTS[task]
    require(len(values) == len(bounds), "Unexpected number of measurements")
    for value, (maximum, integer) in zip(values, bounds, strict=True):
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= maximum
                and (not integer or int(value) == value), "Measurement outside the allowed range or of the wrong type")

    match task:
        case 1:
            peak, end, limit, prep = values
            require(0 <= end <= peak <= limit and limit > 0, "Invalid tower height or geometric limit")
            score = max(5 * prep, (40 * peak + 60 * end) / limit)
        case 2:
            peak, end, reference, limit, prep = values
            require(0 < reference < limit and end <= peak, "Invalid overhang or distance scale")

            def scale(distance):
                if distance <= reference:
                    return .8 * distance / reference
                return .8 + .2 * clip((distance - reference) / (limit - reference))

            score = max(5 * prep, 20 * scale(peak) + 80 * scale(end))
        case 3:
            rounds = zip(values[::2], values[1::2])
            stage_values = []
            for extraction, returned in rounds:
                require(returned <= extraction, "Fully extract a block before replacing it on top")
                stage_values.append(1 if returned else .3 * extraction)
            score = 100 * sum(stage_values) / 3
        case 4:
            rods, balls, partial = values
            score = max(100 * rods / 12, 5 * partial) * balls / 6
        case 5:
            peak, end, prep = values
            require(end <= peak, "Final cargo count exceeds the peak count")
            score = max(5 * prep, (40 * peak + 60 * end) / 12)
        case 6:
            clean, restored, prep = values
            score = max(5 * prep, 60 * clean + 40 * restored / 3)
        case 7:
            entered, retention_and_lift, opening = values
            require(not entered or opening == 2, "Entry requires a verified opening")
            require(retention_and_lift <= 2 * entered, "Retention and lift exceed the entered load")
            score = 5 * int(opening) + 6 * (int(entered) + Decimal(str(retention_and_lift)))
        case 8:
            pan_only, in_bin, prep = values
            require(pan_only + in_bin <= 12, "Count each particle at its highest stage only")
            score = max(5 * prep, 100 * (.35 * pan_only + in_bin) / 12)
        case 9:
            removed_cm, approach, seconds, braced = values
            score = 15 * clip(removed_cm / 12) + 15 * approach + 50 * seconds + 20 * braced
        case 10:
            net, in_target, carried, reused = values
            score = 30 * net + 20 * in_target + 30 * carried + 20 * reused
        case 11:
            repaired, propagated, prep = values
            score = max(5 * prep, 25 * repaired / 3 + 75 * propagated / 20)
        case 12:
            outer, inner = values[:2]
            require(0 < inner < outer, "Invalid curling ring radii")
            fractions = []
            for start, end, released in zip(values[2::3], values[3::3], values[4::3]):
                require(start > outer, "All three pucks must start outside the outer ring")
                if released == 2:
                    fraction = max(.05, .4 * clip((start - end) / (start - outer))
                                   + .6 * clip((outer - end) / (outer - inner)))
                else:
                    fraction = .05 if released else 0.
                fractions.append(fraction)
            score = 100 * sum(fractions) / 3
        case 13:
            green, red, prep = values
            score = max(5 * prep, green / 4 * (70 + 30 * red / 3))
        case 14:
            delivered, prep = values
            score = max(5 * prep, 100 * delivered / 6)
        case 15:
            score = (0, 5, 25, 100)[int(values[0])]
        case 16:
            progress, arrived, prep = values
            score = max(60 * progress, 100 * arrived, 5 * prep)
        case 17:
            score = 100 * values[0] / 50
        case 18 | 20:
            require(sum(values) <= 18.0000001, "Weighted time exceeds 18 seconds")
            score = 100 * sum(values) / 18
        case 19:
            score = 100 * values[0] / 18
    return rounded(score)


def score_workbook(path):
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["Inputs"]
        require(sheet["A62"].value == "Platform braced", "Use the P1 workbook with the platform bracing field")
        require([sheet[f"A{i}"].value for i in range(47, 50)] ==
                ["Intact items entered (E)", "Retention and lift (R)", "Opening stage (S)"],
                "Use the workbook for the folded grocery bag")
        results = []
        for task, (start, bounds) in MEASUREMENTS.items():
            values = [sheet.cell(row, 2).value for row in range(start, start + len(bounds))]
            empty = [value is None or value == "" for value in values]
            score, status = None, "missing"
            if not all(empty):
                if any(empty) or any(type(value) not in (int, float) for value in values):
                    status = "incomplete"
                else:
                    try:
                        score, status = score_observations(task, values), "scored"
                    except ValueError:
                        status = "check input"
            results.append({"id": f"{task:02}", "task": TASK_NAMES[task - 1],
                            "score": score, "status": status})
    finally:
        workbook.close()
    scores = [row["score"] for row in results if row["score"] is not None]
    return {"rules": VERSION, "scored": len(scores), "total": rounded(sum(scores)) if scores else None,
            "average": rounded(sum(scores) / len(scores)) if scores else None, "tasks": results}


def read_json(path):
    return json.loads(path.read_bytes())


def find_native(path):
    for directory in (path, path / "native", path / "data/native"):
        if (directory / "input/task.json").is_file():
            return directory
    raise ValueError("Expected an episode with a native or data/native directory")


class NativeRun:
    def __init__(self, path, source_root):
        import numpy as np

        self.np = np
        self.native = find_native(path)
        live_source = source_root or self.native / "source"
        require((live_source / "agentbenchmark").is_dir(), "Missing agentbenchmark source. Specify --source-root")
        sys.path.insert(0, str(live_source))
        from agentbenchmark.evaluation import Frame
        from agentbenchmark.export import read_scene

        self.scene = read_scene(self.native / "input/task.json")
        self.parameters = self.scene.parameters
        self.bodies = self.scene.mapping()
        self.raw = read_json(self.native / "score.json")
        self.audit = self.raw["contact_audit"]
        episode = read_json(self.native / "episode.json")
        require(episode["status"] in {"submitted", "time_limit", "budget_exhausted"}
                and episode["recording_completed"] and not episode["unconfirmed_request"]
                and read_json(self.native / "run_audit.json")["passed"] and self.audit["coverage_complete"],
                "Missing a valid terminal state or contact audit")
        self.episode = episode
        self.meta = read_json(self.native / "trace_manifest.json")
        self.dt = self.meta["dt"]
        self.decision = self.meta["decision_tick"]
        with (self.native / "physics_frames.jsonl").open(encoding="utf-8") as stream:
            self.frames = [Frame(**json.loads(line)) for line in stream]
        self.end = len(self.frames) - 1
        require(self.meta["source"] == "native_capture" and self.dt > 0 and self.end >= self.decision >= 0
                and len(self.frames) == self.meta["frames"] == self.audit["frames"]
                and np.allclose([frame.t for frame in self.frames], np.arange(self.end + 1) * self.dt,
                                atol=1e-7, rtol=0), "Discontinuous physics timeline or audit mismatch")

    def window_start(self, seconds):
        start = self.end - round(seconds / self.dt)
        require(start >= 0 and self.frames[-1].t - self.frames[start].t >= seconds - 1e-7,
                "Insufficient terminal recording")
        return start

    def contact_rows(self, with_events=False):
        with gzip.open(self.native / "contacts.jsonl.gz", "rb") as stream:
            seen = 0
            for tick, line in enumerate(stream):
                if with_events:
                    row = json.loads(line)
                else:
                    head, separator, _ = line.partition(b',"events":')
                    row = json.loads(head + b"}" if separator else line)
                    if "monitor_ready" not in row:
                        row = json.loads(line)
                require(row["tick"] == tick and row["monitor_ready"] and tick <= self.end,
                        f"Contact record at physics step {tick} is missing")
                seen += 1
                yield tick, row
        require(seen == self.end + 1, "Contact count differs from the physics frame count")

    def graph(self, row):
        from agentbenchmark.challenge_evaluation import canonical

        graph = defaultdict(set)
        for left, right in row["pairs"]:
            left, right = canonical(left, self.bodies), canonical(right, self.bodies)
            graph[left].add(right)
            graph[right].add(left)
        return graph

    def poses(self, body):
        return self.np.asarray([frame.poses[body] for frame in self.frames])


def reachable(graph, start, allowed):
    known = {start}
    frontier = [start]
    while frontier:
        adjacent = (graph.get(frontier.pop(), set()) & allowed) - known
        known.update(adjacent)
        frontier.extend(adjacent)
    return known - {start}


def robot_contact(graph, names):
    return any(actor.startswith("robot:") for name in names for actor in graph.get(name, ()))


def fingers_on(graph, name):
    return {actor for actor in graph.get(name, ()) if actor.startswith("robot:")}


def projected(run, name, identity_vertices):
    np = run.np
    poses = run.poses(name)
    w, x, y, z = poses[:, 3:].T
    matrices = np.stack([
        1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
        2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
        2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y),
    ], axis=1).reshape(-1, 3, 3)
    vertices = np.einsum("nij,kj->nki", matrices, identity_vertices) + poses[:, None, :3]
    return vertices.min(axis=1), vertices.max(axis=1)


def tower(run):
    from agentbenchmark.dynamic_contacts import opposing_fingers
    from agentbenchmark.geometry import corners

    np = run.np
    materials = {name for name, body in run.bodies.items() if body.role == "material"}
    local = {name: corners(run.bodies[name], (0, 0, 0, 1, 0, 0, 0)) for name in materials}
    bounds = {name: projected(run, name, vertices) for name, vertices in local.items()}
    limit = sum(float(np.linalg.norm(v[:, None] - v[None, :], axis=2).max()) for v in local.values())
    lower, upper = np.asarray(run.parameters["build_zone"]["xy_bounds_m"])
    inside = {n: np.all(lo[:, :2] >= lower - 1e-9, axis=1)
                 & np.all(hi[:, :2] <= upper + 1e-9, axis=1)
              for n, (lo, hi) in bounds.items()}
    horizon = math.ceil(.5 / run.dt - 1e-9)
    windows = {}
    prep = False
    peak = 0.
    for tick, row in run.contact_rows():
        if tick > run.decision:
            continue
        graph = run.graph(row)
        grounded = graph["table"] & materials
        remaining = set(grounded)
        current = {}
        while remaining:
            root = remaining.pop()
            group = frozenset({root} | reachable(graph, root, materials))
            remaining.difference_update(group)
            if len(group) < 2 or group <= grounded or robot_contact(graph, group):
                continue
            if not all(inside[name][tick] for name in group):
                continue
            height = max(bounds[name][1][tick, 2] for name in group)
            start, minimum = windows.get(group, (tick, deque()))
            while minimum and minimum[-1][1] >= height:
                minimum.pop()
            minimum.append((tick, height))
            while minimum[0][0] < tick - horizon:
                minimum.popleft()
            current[group] = start, minimum
            if tick - start >= horizon:
                peak = max(peak, float(minimum[0][1]))
        windows = current
        if not prep:
            prep = any(inside[name][tick] and bounds[name][0][tick, 2] > .002
                       and opposing_fingers(fingers_on(graph, name)) for name in materials)
    # The sealed native component report covers the full original terminal
    # window. Reapply its independent support check after dropping the drift veto.
    support = set(run.audit["settled_contact_supported"])
    first = run.window_start(1.)
    terminal, accepted = 0., []
    for component in run.raw["details"]["components"]:
        if set(component["reasons"]) - {"unstable"}:
            continue
        names = set(component["objects"]) & support
        if len(names) < 2 or not any(bounds[n][0][-1, 2] > .002 for n in names):
            continue
        z_top = np.maximum.reduce([bounds[name][1][first:, 2] for name in names])
        height = float(z_top.min())
        if height > terminal:
            terminal, accepted = height, sorted(names)
    peak = max(peak, terminal)
    return [min(peak, limit) * 100, min(terminal, limit) * 100, limit * 100, int(prep)], {
        "process_independent_peak_cm": peak * 100,
        "terminal_independent_height_cm": terminal * 100,
        "terminal_members": accepted,
        "original_max_corner_drift_mm": [
            component["max_corner_drift_m"] * 1000 for component in run.raw["details"]["components"]
            if accepted and set(accepted) <= set(component["objects"])
        ],
    }


def rocker(run):
    from agentbenchmark.dynamic_contacts import opposing_fingers
    from agentbenchmark.geometry import corners

    materials = {name for name, body in run.bodies.items() if body.role == "material"}
    require(len(materials) == 12, "Rocker scoring requires 12 cargo items")
    bounds = {n: projected(run, n, corners(run.bodies[n], (0, 0, 0, 1, 0, 0, 0)))[0]
              for n in materials}
    heights = {n: run.poses(n)[:, 2] for n in materials}
    first = run.window_start(3.)
    fall_plane = run.parameters["fall_plane_z_m"]
    horizon = math.ceil(.5 / run.dt - 1e-9)
    retained = materials.copy()
    start = {}
    peak, prep = 0, False
    for tick, row in run.contact_rows():
        if run.decision < tick < first:
            continue
        graph = run.graph(row)
        supported = reachable(graph, "deck", materials)
        independently_loaded = set()
        if not robot_contact(graph, supported | {"deck"}):
            independently_loaded = {n for n in supported
                                    if bounds[n][tick, 2] > .001 and heights[n][tick] >= fall_plane}
        if tick >= first:
            retained.intersection_update(independently_loaded)
        if tick <= run.decision:
            start = {n: start.get(n, tick) for n in independently_loaded}
            peak = max(peak, sum(tick - begin >= horizon for begin in start.values()))
            if not prep:
                prep = any(heights[n][tick] - heights[n][0] >= .02
                           and opposing_fingers(fingers_on(graph, n)) for n in materials)
    retained.intersection_update(run.raw["retained"])
    return [max(peak, len(retained)), len(retained), int(prep)], {
        "process_peak_items": peak, "terminal_retained_items": sorted(retained),
    }


def wipe(run):
    from agentbenchmark.dynamic_contacts import opposing_fingers
    from agentbenchmark.evaluation import clear, stable
    from agentbenchmark.geometry import corners, rotation

    np, p = run.np, run.parameters
    points = np.asarray(p["stains_xy_m"])
    stains = np.column_stack((points, np.full(len(points), .0002)))
    require(len(stains) > 0 and p["wipe_distance_m"] > WIPE_PATH_REDUCTION_M, "Invalid table cleaning parameters")
    half = np.asarray(p["cloth_half_xy_m"])
    threshold = p["wipe_distance_m"] - WIPE_PATH_REDUCTION_M
    position_limit = p["restore_position_tolerance_m"] + WIPE_RESTORE_INCREASE_M
    target = p["restore_poses"]
    distances = np.zeros(len(stains))
    moved = set()
    held_since = -100000
    for tick, row in run.contact_rows():
        if tick > run.decision:
            continue
        frame = run.frames[tick]
        graph = run.graph(row)
        for name in set(p["items"]) - moved:
            if (robot_contact(graph, {name}) and
                    math.dist(frame.poses[name][:3], target[name][:3]) > p["restore_position_tolerance_m"]):
                moved.add(name)
        if opposing_fingers(fingers_on(graph, "cloth")):
            held_since = tick
        if tick == 0 or (tick - held_since) * run.dt > .04 + 1e-9 or "table" not in graph["cloth"]:
            continue
        pose = frame.poses["cloth"]
        R = rotation(pose[3:])
        travel = math.dist(pose[:2], run.frames[tick - 1].poses["cloth"][:2])
        bottom = pose[2] - .009 * R[2, 2]
        if R[2, 2] > .95 and -.002 <= bottom <= .003 and 0 < travel <= .01:
            local = (stains - pose[:3]) @ R
            covered = np.all(np.abs(local[:, :2]) + p["stain_radius_m"] <= half + WIPE_EDGE_MARGIN_M, axis=1)
            distances[covered] += travel
    clean = distances + 1e-9 >= threshold
    first = run.window_start(1.)
    tail = run.frames[first:]
    offset = math.radians(p["restore_angle_degrees"])
    dropped = {item["target"] for item in run.audit["violations"] if item["rule"] == "dinnerware_dropped"}
    dishes = {}
    prep = False
    for name in p["items"]:
        body, wanted = run.bodies[name], target[name]
        footprint = corners(body, wanted)[:, :2]
        region = np.all((points >= footprint.min(axis=0)) & (points <= footprint.max(axis=0)), axis=1)
        if region.any() and name in moved:
            prep = True
        left = int(np.count_nonzero(region & ~clean))
        poses = [f.poses[name] for f in tail]
        max_position = max(math.dist(q[:3], wanted[:3]) for q in poses)
        if name in p["restore_yaw_free_items"]:
            up = rotation(wanted[3:])[:, 2]
            aligned = all(up @ rotation(q[3:])[:, 2] >= math.cos(offset) for q in poses)
        else:
            aligned = all(abs(np.dot(q[3:], wanted[3:])) >= math.cos(offset / 2) for q in poses)
        restored = (name in moved and name not in dropped and left == 0 and max_position <= position_limit
                    and aligned and all(clear(body, f) for f in tail) and bool(stable(body, tail)))
        dishes[name] = {"restored": bool(restored), "position_error_mm": max_position * 1000,
                        "angle_valid": bool(aligned), "residual_cells_under_original_footprint": left}
    clean_count = int(np.count_nonzero(clean))
    restored_count = sum(d["restored"] for d in dishes.values())
    return [clean_count / len(clean), restored_count, int(prep)], {
        "clean_cells": clean_count, "total_cells": len(clean),
        "previous_clean_cells": len(run.audit["cleaned_cells"]),
        "wipe_path_threshold_mm": threshold * 1000, "cloth_coverage_margin_mm": WIPE_EDGE_MARGIN_M * 1000,
        "restore_tolerance_mm": position_limit * 1000, "dishes": dishes,
    }


def platform_force(row, hand, bodies):
    from agentbenchmark.challenge_evaluation import canonical

    upward = 0.
    for event in row["events"]:
        if not event.get("actual_contact"):
            continue
        left, right = (canonical(name, bodies) for name in event["actors"])
        if left == "platform":
            actor, sign = right, 1
        elif right == "platform":
            actor, sign = left, -1
        else:
            continue
        prefix, _, link = actor.rpartition("/")
        if prefix == hand and link in HAND_LINKS:
            upward += sign * sum(point["impulse_Ns"][2] for point in event["points"])
    return upward


def pedestal(run):
    from agentbenchmark.challenge_evaluation import support_impulses
    from agentbenchmark.dynamic_contacts import opposing_fingers
    from agentbenchmark.evaluation import tilted
    from agentbenchmark.geometry import rotation

    np, p = run.np, run.parameters
    origin_z = run.frames[0].poses["platform"][2]
    collapse = next((i for i, f in enumerate(run.frames)
                     if f.poses["platform"][2] < origin_z - .035 or tilted(f.poses["platform"], 35)),
                    len(run.frames))
    limit = min(run.decision, collapse - 1)
    support_start = run.window_start(1.)
    brace_size = math.ceil(HAND_SUPPORT_SECONDS / run.dt - 1e-9) + 1
    hand_windows = defaultdict(lambda: deque(maxlen=brace_size))
    braced = False
    best_upward = 0.
    from_tick = None
    touched = set()
    feet = {"new_0", "old_0", *p["retained_feet"]}
    last_impulses = {}
    qualified = []
    slot = p["target_foot_xy_m"]
    for tick, row in run.contact_rows(with_events=True):
        if limit < tick < support_start - 20:
            continue
        frame = run.frames[tick]
        platform = frame.poses["platform"]
        graph = run.graph(row)
        cargo = (np.asarray(frame.poses["cargo_0"][:3]) - platform[:3]) @ rotation(platform[3:])
        carries_load = (not tilted(platform, 12) and abs(cargo[0]) <= .115
                        and abs(cargo[1]) <= .057 and .014 <= cargo[2] <= .045
                        and "cargo_0" in graph["platform"])
        if tick <= limit:
            touched.update(n for n in ("old_0", "new_0") if robot_contact(graph, {n}))
            hands = defaultdict(set)
            for actor in fingers_on(graph, "platform"):
                hand, _, link = actor.rpartition("/")
                if link in HAND_LINKS:
                    hands[hand].add(actor)
            for hand in set(hand_windows) | set(hands):
                window = hand_windows[hand]
                if not carries_load or hand not in hands:
                    window.clear()
                    continue
                window.append((platform_force(row, hand, run.bodies) / run.dt,
                               opposing_fingers(hands[hand])))
                if len(window) == brace_size:
                    force = sum(item[0] for item in window) / brace_size
                    best_upward = max(best_upward, force)
                    if force >= HAND_SUPPORT_MIN_NEWTONS or all(item[1] for item in window):
                        braced = True
                        if from_tick is None:
                            from_tick = tick - brace_size + 1
        if tick >= support_start - 20:
            grounded = {"new_0"} if "new_0" in graph["platform"] and "table" in graph["new_0"] else set()
            load = support_impulses(row, frame, "platform", grounded, graph, last_impulses).get("new_0", 0.)
            if tick >= support_start:
                structure = {"platform", "cargo_0"} | (feet & graph["platform"])
                qualified.append(
                    carries_load and load > .01 * run.dt
                    and math.dist(frame.poses["new_0"][:2], slot) <= p["slot_tolerance_m"]
                    and not robot_contact(graph, structure)
                )

    def effective(name, measure):
        if name not in touched:
            return 0.
        end = measure(run.frames[-1].poses[name][:2])
        if collapse < len(run.frames):
            end = min(end, measure(run.frames[limit].poses[name][:2]))
        return max(0., end)

    initial_old = run.frames[0].poses["old_0"][:2]
    initial_new_distance = math.dist(run.frames[0].poses["new_0"][:2], slot)
    removed = effective("old_0", lambda xy: math.dist(xy, initial_old))
    approach = effective("new_0", lambda xy: initial_new_distance - math.dist(xy, slot))
    progress = clip(approach / max(initial_new_distance - p["slot_tolerance_m"], 1e-12))
    seconds = sum(a and b for a, b in zip(qualified, qualified[1:])) * run.dt
    return [removed * 100, progress, min(seconds, 1.), int(braced)], {
        "old_foot_displacement_cm": removed * 100, "new_foot_approach_cm": approach * 100,
        "final_independent_support_s": seconds, "hand_support": braced,
        "hand_support_first_step": from_tick, "maximum_continuous_window_upward_force_N": best_upward,
    }


def carry(run):
    from agentbenchmark.dynamic_contacts import opposing_fingers
    from agentbenchmark.dynamic_evaluation import ball_on_spoon
    from agentbenchmark.geometry import corners

    np, p = run.np, run.parameters
    goal = np.asarray(p["finish_center_xy_m"])
    area = np.asarray(p["finish_inner_xy_m"]) / 2
    ball_radius = p["ball_radius_m"]
    tail = run.frames[run.window_start(p["goal_hold_s"]):]
    in_goal = all(np.all(np.abs(f.poses["ball_00"][:2] - goal) + ball_radius <= area + .001) for f in tail)
    elevated = all(corners(run.bodies["spoon"], f.poses["spoon"])[:, 2].min() > .01 for f in tail)
    in_spoon = all(ball_on_spoon(p, f) for f in tail)
    violations = run.audit["violations"]
    held = "spoon_not_held_at_goal" not in run.audit["missing_success_evidence"]
    arrived = (in_goal and in_spoon and elevated and held and not violations
               and not any(run.raw[key] for key in ("dropped", "left_spoon", "overheight")))

    limit = min(run.decision, min((v["tick"] - 1 for v in violations), default=run.decision))
    origin = math.dist(run.frames[0].poses["ball_00"][:2], goal)
    closest, prep, grasp = origin, False, -100000
    for tick, row in run.contact_rows():
        if tick > limit:
            continue
        graph = run.graph(row)
        if opposing_fingers(fingers_on(graph, "spoon")):
            grasp = tick
        if (tick - grasp) * run.dt > .04 + 1e-9:
            continue
        frame = run.frames[tick]
        ball = frame.poses["ball_00"]
        if ball_radius + .002 < ball[2] <= p["max_ball_height_m"] + .002 and ball_on_spoon(p, frame):
            closest = min(closest, math.dist(ball[:2], goal))
            if "spoon_rest" not in graph["spoon"] and corners(run.bodies["spoon"], frame.poses["spoon"])[:, 2].min() > .01:
                prep = True
    measured = run.audit.get("held_route_fraction", (origin - closest) / max(origin, 1e-12))
    span = float(np.linalg.norm(np.ptp([f.poses["ball_00"][:3] for f in tail], axis=0)))
    return [clip(measured), int(arrived), int(prep)], {
        "goal_hold_s": p["goal_hold_s"], "fully_above_goal": bool(in_goal), "ball_in_spoon": bool(in_spoon),
        "spoon_elevated": bool(elevated), "spoon_held": held, "ball_center_motion_mm": span * 1000,
    }


TRACE_SCORERS = {
    "tower": (1, tower), "rocker": (5, rocker), "wipe": (6, wipe),
    "pedestal": (9, pedestal), "carry": (16, carry),
}


def score_trace(path, source_root=None):
    run = NativeRun(path, source_root)
    require(run.scene.task in TRACE_SCORERS, "Use scripts/score_p1.py for all 20 tasks or provide a measurement workbook")
    number, extractor = TRACE_SCORERS[run.scene.task]
    values, evidence = extractor(run)
    first, _ = MEASUREMENTS[number]
    return {
        "rules": VERSION, "id": f"{number:02}", "task": TASK_NAMES[number - 1],
        "seed": run.parameters["seed"], "interactions": run.episode["used"],
        "score": score_observations(number, values),
        "sheet_inputs": {f"B{first + i}": value for i, value in enumerate(values)},
        "evidence": evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    trace = sub.add_parser("trace", help="Extract measurements and score a native trace")
    trace.add_argument("episode", type=Path)
    trace.add_argument("--source-root", type=Path, help="Directory containing agentbenchmark and robotower")
    workbook = sub.add_parser("workbook", help="Score the completed 20-task workbook")
    workbook.add_argument("xlsx", type=Path)
    args = parser.parse_args()
    try:
        result = (score_trace(args.episode.resolve(), args.source_root)
                  if args.mode == "trace" else score_workbook(args.xlsx))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
