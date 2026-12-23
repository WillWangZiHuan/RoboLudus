"""Score a RoboLudus P1 workbook or a native trace."""
import argparse
import json
from pathlib import Path

from scripts import p1

if p1.digest(p1.SCORER) != p1.SCORER_SHA:
    raise ValueError("P1 scorer checksum mismatch")

from configs.p1.reference import score_revised as reference

NativeRun = reference.NativeRun
TRACE_SCORERS = reference.TRACE_SCORERS
MEASUREMENTS = reference.MEASUREMENTS
TASK_NAMES = tuple(p1.TITLES.values())
VERSION = p1.ID


def score_observations(task, values):
    try:
        return reference.score_observations(task, values)
    except ValueError:
        raise ValueError(f"Invalid measurements for task {task:02}. Check the input ranges and constraints.") from None


def find_native(path):
    try:
        return reference.find_native(path)
    except ValueError:
        raise ValueError(f"No native capture in {path}") from None


def score_workbook(path):
    from openpyxl import load_workbook
    from scripts.score_p1 import report

    plan = p1.verified_plan()
    book = load_workbook(path, read_only=True, data_only=True)
    cards = []
    pending = []
    try:
        if ("Inputs" not in book.sheetnames or book["Inputs"]["A62"].value != "Platform braced"
                or [book["Inputs"][f"A{i}"].value for i in range(47, 50)] !=
                ["Intact items entered (E)", "Retention and lift (R)", "Opening stage (S)"]):
            raise ValueError("Use the P1 template in examples/scoring.xlsx")
        cells = [row[0] for row in book["Inputs"].iter_rows(min_col=2, max_col=2, values_only=True)]
        for task, row in plan.items():
            i = row["index"]
            start, limits = MEASUREMENTS[i]
            values = cells[start-1:start-1+len(limits)]
            empty = [v is None or v == "" for v in values]
            if len(values) != len(limits) or any(empty):
                pending.append(dict(task=task, status="missing" if all(empty) else "incomplete"))
                continue
            score = score_observations(i, values)
            cards.append(dict(index=i, task=task, score=score))
    finally:
        book.close()
    result = report(cards) if cards else dict(protocol=p1.ID, coverage=0, tasks=[])
    return dict(result, pending=pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("workbook", help="Read measured values from Inputs").add_argument("file", type=Path)
    trace = sub.add_parser("trace", help="Score one audited episode")
    trace.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "workbook":
            result = score_workbook(args.file)
        else:
            from scripts.score_p1 import score_captures
            result, = score_captures([args.file], p1.verified_plan())
        print(json.dumps(result, allow_nan=False, indent=2, default=lambda v: v.item()))
    except (OSError, ValueError, KeyError) as error:
        msg = str(error)
        parser.exit(2, (msg if msg.isascii() else "Invalid P1 recording or input file") + "\n")


if __name__ == "__main__":
    main()
