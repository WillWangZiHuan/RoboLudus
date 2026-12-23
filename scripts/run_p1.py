"""Plan or run one P1 episode with a dedicated model endpoint."""
import argparse
import json
import os
from pathlib import Path
from PIL import Image
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "foundation/RoboTower/src")]
from scripts import p1
from agentbenchmark import p1_dialogue as policy
from agentbenchmark.stimuli import TEXT
from agentbenchmark.api_policy import image_block
from agentbenchmark.observation import model_text
from robotower.policy_io import RobotProcess


def native_command(row, output):
    cmd = [sys.executable, str(ROOT / 'scripts/run_native.py'), '--headless', '--execute',
           '--output', str(output), '--task', row['task'], '--seed', str(row['seed']),
           '--api-clock', row['mode'], '--budget', str(row['budget']), '--render-mode', row['render_mode'],
           '--frozen-scene', str(p1.scene_path(row['task'])), '--layout-sha256', row['layout_sha256']]
    if row['deadline_steps'] is not None:
        cmd.extend(['--deadline-steps', str(row['deadline_steps'])])
    return cmd


def play(robot, row, dialogue, root, exchange, log):
    task = row['task']
    packet = robot.receive()
    frames = {}
    error, lookup, started = None, None, False
    step = recalls = 0
    while lookup or packet['state']['status'] == 'running':
        if not lookup:
            public = json.loads(model_text(packet, task, 100))
            policy.annotate(public, recalls, error, row['deadline_steps'])
            if public['observation_id'] != step:
                raise ValueError('Discontinuous public observation')
            for path in packet['images'].values():
                if not Path(path).resolve().is_relative_to(root):
                    raise ValueError('Image outside native capture')
                with Image.open(path) as image:
                    if image.mode != 'RGB' or image.format != 'PNG' or image.size != (640,480):
                        raise ValueError('Expected original 640 × 480 RGB PNG')
                    image.verify()
            frames[step] = packet['images']
        else:
            public = policy.lookup_status(step, recalls, *lookup)
        paths = [(cam, frames[step][cam]) for cam in policy.CAMERAS]
        if lookup:
            i, cam = lookup
            paths.append((TEXT["history_label"].format(i=i, cam=cam), frames[i][cam]))
        images = [(label, image_block(path, root)['image_url']['url']) for label, path in paths]
        body = dialogue.request(public, images)
        before = policy.balances(step, recalls)
        seq = step + recalls + 1
        if seq > 106:
            raise ValueError('P1 decision limit exceeded')
        reply, sent, received = exchange(body)
        text = dialogue.accept(reply)
        cmd, lookup, error = policy.decide(text, step, recalls, task, started)
        started |= cmd == {'op':'start'}
        receipt = dict(call_id=seq, sent_ns=sent, received_ns=received)
        packet = robot.send(dict(receipt=receipt, command=cmd))
        if lookup:
            recalls += 1
            if packet['event'] != 'history_lookup':
                raise ValueError('Missing history lookup acknowledgement')
        else:
            step += 1
            if packet['state']['interactions'] != step:
                raise ValueError('Unexpected interaction charge')
        record = dict(**receipt, before=before, elapsed_ns=received-sent,
                      feedback=packet.get('feedback'), applied_steps=0, response_model=reply['model'], usage=reply.get('usage'),
                      encrypted_requested=False, encrypted_received=policy.encrypted(reply), encrypted_sent=0,
                      reasoning_content_sent=sum('reasoning_content' in msg for msg in body.get('messages', [])),
                      native_blocks_sent=sum(c.get('type')=='thinking' for m in body.get('messages', [])
                            if m['role']=='assistant' and isinstance(m.get('content'),list) for c in m['content']),
                      block_types=[c['type'] for c in reply.get('content', [])],
                      request_sha256=p1.sha(json.dumps(body, sort_keys=True, ensure_ascii=False)),
                      public_sha256=p1.sha(json.dumps(public, ensure_ascii=False)),
                      images_sha256=[p1.digest(Path(path)) for _,path in paths],
                      command=cmd, error=error or packet.get('feedback', {}).get('error'),
                      **policy.balances(step, recalls))
        print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
    return dict(calls=step+recalls, interactions=step, recalls=recalls, termination=packet['state']['status'])


def _score_started(native):
    """Score a new native capture before its final manifest and inventory exist."""
    from scripts.score_p1 import score_episode

    plan = p1.verified_plan()
    draft = json.loads((native.parent / 'protocol_manifest.json').read_bytes())
    task = draft['task_config']['task']
    if (draft['status'] != 'started' or draft['condition'] != 'P1' or draft['protocol'] != p1.ID
            or draft['protocol_sha256'] != p1.PROTOCOL_SHA or draft['scorer_sha256'] != p1.SCORER_SHA
            or draft['assets_sha256'] != p1.digest(p1.DIRECTORY / 'assets.json')
            or draft['task_config'] != plan[task]):
        raise ValueError('Mismatched P1 settlement manifest')
    # The same native audit, frozen scene, clock and trace checks as public scoring.
    return score_episode(native, {task: plan[task]})


def _settle(native):
    code = ("import json, sys\n"
            "from pathlib import Path\n"
            "from scripts.run_p1 import _score_started\n"
            "card = _score_started(Path(sys.argv[1]))\n"
            "print(json.dumps(card, allow_nan=False, default=lambda v: v.item()))")
    return json.loads(subprocess.check_output(
        [sys.executable, '-c', code, str(native.resolve())], cwd=ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=list(p1.NAMES))
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--api', choices=['responses','messages','chat'], default='responses')
    parser.add_argument('--model')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--batch')
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run with assertions enabled')
    row = p1.verified_plan()[args.task]
    p1.verify_assets()
    manifest = dict(protocol=p1.ID, protocol_sha256=p1.PROTOCOL_SHA, condition='P1', task_config=row,
                    prompt_sha256=p1.PROMPT_SHA, scorer_sha256=p1.SCORER_SHA, physics_dt=.004,
                    assets_sha256=p1.digest(p1.DIRECTORY/'assets.json'), interaction_budget=100,
                    history_recall_budget=6, reasoning_effort='high', encrypted_history=False)
    if not args.execute:
        print(json.dumps(manifest, indent=2))
        return
    import httpx
    url = os.environ.get('ROBOLUDUS_ENDPOINT', '')
    parsed = urlsplit(url)
    if (not args.output or not args.model or not args.batch or args.attempt < 1 or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or not (parsed.scheme == 'https' or parsed.scheme == 'http' and parsed.hostname == '127.0.0.1')):
        parser.error('Specify --output, --model, --batch, positive --attempt and HTTPS ROBOLUDUS_ENDPOINT')
    key = os.environ.pop('ROBOLUDUS_API_KEY')
    if not key:
        parser.error('Empty ROBOLUDUS_API_KEY')
    headers = ({'x-api-key':key, 'anthropic-version':'2023-06-01'} if args.api == 'messages'
               else {'Authorization':f'Bearer {key}'})
    run = args.output.resolve()
    native = run / 'native'
    run.mkdir(parents=True, exist_ok=False)
    manifest.update(batch=args.batch, attempt=args.attempt, parent=None, model=args.model, api=args.api,
                    provider=parsed.hostname, status='started', adapter_sha256=p1.digest(Path(policy.__file__)),
                    git=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip())
    def save():
        temp = run / 'manifest.tmp'
        temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        temp.replace(run / 'protocol_manifest.json')
    save()
    try:
        dialogue = policy.Dialogue(args.api, args.model, args.task, p1.instructions(args.task))
        robot = RobotProcess(native_command(row, native), run/'native.stderr.log', timeout=7200,
                             secret_env='ROBOLUDUS_API_KEY')
        try:
            with httpx.Client(headers=headers, timeout=900) as client, (run/'calls.jsonl').open('x') as log:
                counts = play(robot, row, dialogue, native, lambda body:policy.call(client,url,body), log)
            if robot.process.wait(timeout=7200):
                raise RuntimeError('Native audit failed')
        finally:
            robot.close()
        # Score in a separate process after the policy and simulator have stopped.
        card = _settle(native)
        calls = [json.loads(line) for line in (run/'calls.jsonl').read_text().splitlines()]
        with (native/'events.jsonl').open() as stream:
            events = [e for e in map(json.loads, stream) if e['event']=='api_clock']
        for event, call in zip(events, calls, strict=True):
            for field in ('call_id','command','sent_ns','received_ns','applied_steps'):
                if event[field] != call[field]:
                    raise ValueError(f'Native receipt mismatch: {field}')
        launch = json.loads((native/'launch.json').read_bytes())
        manifest.update(simulator=launch['runtime_lock']['native_packages']['isaacsim'],
                        device=launch['gpu_binding'], source_sha256=p1.sha(json.dumps(launch['source_sha256'],sort_keys=True)),
                        initialization_sha256=p1.digest(native/'initialization.json'),
                        camera_sha256=p1.digest(native/'camera_calibration.json'),
                        initial_public_sha256=calls[0]['public_sha256'], first_request_sha256=calls[0]['request_sha256'],
                        response_models=sorted({c['response_model'] for c in calls}),
                        history={'responses':'explicit public turns','messages':'native tool blocks',
                                 'chat':'native tool calls and reasoning_content'}[args.api],
                        native_history_capability='pending verification', native_audit=True,
                        cost=None, sheet_inputs=card['sheet_inputs'])
        (run/'scorecard.json').write_text(json.dumps(card, indent=2, default=lambda v:v.item())+'\n')
        manifest.update(status='recorded', **counts, score=card['score'])
        print(json.dumps(counts | {'score':card['score']}))
    except BaseException as exc:
        manifest.update(status='interrupted', exception=type(exc).__name__)
        raise
    finally:
        manifest.update(files=p1.inventory(run))
        save()


if __name__ == '__main__':
    main()
