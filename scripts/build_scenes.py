"""Export registered task scenes, parameters and optional geometry previews."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'foundation/RoboTower/src')]


def main():
    from agentbenchmark.dynamic_registry import NAMES, DYNAMIC_NAMES, HOUSEHOLD_NAMES, build
    from agentbenchmark.household_assets import write_household_scene
    from agentbenchmark.dynamic_assets import write_dynamic_scene
    from agentbenchmark.export import write_scene, read_scene
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=list(NAMES))
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--seed', type=int)
    choice.add_argument('--p1', action='store_true', help='Export the verified P1 layouts')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    if args.p1:
        from scripts import p1
        plan = p1.verified_plan()
        p1.verify_assets()
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [args.task] if args.task else list(plan if args.p1 else NAMES)
    for task in tasks:
        scene = read_scene(p1.scene_path(task)) if args.p1 else build(task, args.seed or 0)
        writer = write_household_scene if task in HOUSEHOLD_NAMES else write_dynamic_scene if task in DYNAMIC_NAMES else write_scene
        writer(scene, args.output/f'{task}.usda')
        if args.p1:
            p1.verify_scene(args.output / f'{task}.json', plan[task])
        if args.preview:
            from agentbenchmark.preview import render
            render(scene, args.output/f'{task}.png')
        print(task, flush=True)
    files = {str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(args.output.rglob('*')) if p.is_file()}
    (args.output/'manifest.json').write_text(json.dumps({
        'tasks': tasks, 'seed': {t:plan[t]['seed'] for t in tasks} if args.p1 else (args.seed or 0), 'files': files,
        'native_physics_started': False, 'scope': 'geometry export only'
    }, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
