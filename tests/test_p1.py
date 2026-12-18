"""Offline contract checks for the public P1 entry points."""
from io import StringIO
import json

from PIL import Image
import pytest

from agentbenchmark.dynamic_registry import build
from scripts import p1
from scripts.run_p1 import native_command, play, policy
from scripts.score_p1 import report, score_values
from test_policy_boundary import public_packet


def test_release_assets_and_layouts(tmp_path):
    plan = p1.verified_plan()
    assert p1.verify_assets() > 0
    for task, row in plan.items():
        scene = build(task, row['seed']).to_dict()
        assert p1.sha(json.dumps(scene, ensure_ascii=False, indent=2) + '\n') == row['scene_sha256']
        args = native_command(row, tmp_path)
        assert args[args.index('--frozen-scene')+1] == str(p1.scene_path(task))
        assert args[args.index('--api-clock')+1] == 'paused'
        if row['deadline_steps'] is None:
            assert '--deadline-steps' not in args
        else:
            assert int(args[args.index('--deadline-steps')+1]) == row['deadline_steps']
    row = plan['mirror']
    assert row['deadline_steps'] == 4500
    assert json.loads(p1.scene_path('mirror').read_bytes())['parameters']['side_grip_x_m'] == .187
    path = tmp_path / 'scene.json'
    path.write_bytes(p1.scene_path('mirror').read_bytes() + b' ')
    with pytest.raises(ValueError):
        p1.verify_scene(path, row)


@pytest.mark.parametrize('sample,total', [('scores', 626.88), ('astra63', 920.91), ('retest', None)])
def test_reference_cards(sample, total):
    plan = p1.verified_plan()
    rows = json.loads((p1.ROOT / f'examples/p1_{sample}.json').read_bytes())
    cards = [score_values(plan[r['task']], r['sheet_inputs']) for r in rows]
    assert cards == rows
    result = report(cards)
    assert result.get('total') == total
    if total is None:
        assert 'average' not in result and result['coverage'] == 3
    with pytest.raises(ValueError):
        report(cards + cards[:1])


def test_recall_and_errors(tmp_path):
    packet = public_packet('tower', 'ready')
    for camera in policy.CAMERAS:
        path = tmp_path / f'call_00000_{camera}.png'
        Image.new('RGB', (640,480)).save(path)
        packet['images'][camera] = str(path)

    class Robot:
        def receive(self):
            return packet

        def send(self, request):
            nonlocal packet
            seq = request['receipt']['call_id']
            if seq <= 6:
                assert request['command']['history_step'] == 0
                return dict(event='history_lookup')
            if seq == 7:
                assert request['command'] is None
                packet['state'].update(interactions=1, remaining_budget=99)
                packet.update(event='request_error', feedback=dict(executed=False, error='invalid_request'))
                return packet
            assert request['command']['op'] == 'submit'
            return dict(state=dict(interactions=2, status='submitted'))

    def exchange(body):
        seq = len(body['input']) // 2
        assert len(body['input'][-1]['content']) == (8 if 2 <= seq <= 7 else 6)
        observation = json.loads(body['input'][-2]['content'])
        assert observation['remaining_history_recalls'] == max(7-seq, 0)
        cmd = dict(op='observe', history_step=0, camera='cam_head')
        if seq == 8:
            assert observation['feedback']['error'] == 'history_recall_budget_exhausted'
            assert observation['remaining_interactions'] == 99
            cmd = dict(op='submit', reason='done')
        reply = dict(model='test', output=[dict(type='message', content=[
            dict(type='output_text', text=json.dumps(cmd))])])
        return reply, seq*2, seq*2+1

    d = policy.Dialogue('responses', 'test', 'tower', p1.instructions('tower'))
    counts = play(Robot(), p1.verified_plan()['tower'], d, tmp_path, exchange, StringIO())
    assert counts == dict(calls=8, interactions=2, recalls=6, termination='submitted')


def test_history_and_terminal_budget():
    d = policy.Dialogue('responses', 'model', 'tower', p1.instructions('tower'))
    for i in range(100):
        sent = d.request(policy.balances(i, 0), [])
        assert len(sent['input']) == 2*i+2 and not policy.encrypted(sent)
        assert 'include' not in sent and sent['tools'] == []
        assert sent['reasoning'] == dict(effort='high', context='all_turns')
        d.accept(dict(output=[dict(type='reasoning', encrypted_content='secret'),
                              dict(type='message', content=[dict(type='output_text', text='{}')])]))
    assert policy.balances(100, 6)['remaining_interactions'] == 0
    for bad in ('{}{}', '[]', '{"op":"start"}', '{"op":"wait","op":"observe"}'):
        assert policy.decide(bad, 0, 0, 'mirror')[2] == 'invalid_request'


@pytest.mark.parametrize('api', ['messages','chat'])
def test_native_tool_round_trip(api):
    d = policy.Dialogue(api, 'test', 'tower', p1.instructions('tower'))
    args = dict(request=dict(op='observe'))
    image = [('cam_head', 'data:image/png;base64,AAAA')]
    first = d.request({'step':0}, image)
    assert len(first['tools']) == 1
    if api == 'messages':
        reply = dict(content=[dict(type='redacted_thinking', data='secret'),
                              dict(type='tool_use', id='test', name='robot', input=args)])
    else:
        call = dict(id='test', type='function', function=dict(name='robot', arguments=json.dumps(args)))
        msg = dict(role='assistant', content=None, reasoning_content='field', tool_calls=[call])
        reply = dict(choices=[dict(message=msg)])
    assert policy.decide(d.accept(reply),0,0)[0] == args['request']
    second = d.request({'step':1}, image)
    assert not policy.encrypted(second)
    assert json.dumps(second).count('AAAA') == 1
    if api == 'chat':
        assert second['messages'][-2]['tool_call_id'] == 'test'
        assert second['messages'][-3]['reasoning_content'] == 'field'
    else:
        assert second['messages'][-1]['content'][0]['tool_use_id'] == 'test'


def test_incomplete_response_is_not_an_action():
    class Offline:
        def post(self, *args, **kwargs):
            raise TimeoutError

    with pytest.raises(TimeoutError):
        policy.call(Offline(), 'test', dict(stream=False))


def test_tampered_file_is_rejected(tmp_path):
    from scripts.score_p1 import score_captures
    sample = tmp_path / 'sample'
    sample.write_bytes(b'first')
    manifest = dict(protocol=p1.ID, status='recorded', condition='P1',
                    protocol_sha256=p1.PROTOCOL_SHA, scorer_sha256=p1.SCORER_SHA,
                    assets_sha256=p1.digest(p1.DIRECTORY/'assets.json'), files=p1.inventory(tmp_path))
    (tmp_path / 'protocol_manifest.json').write_text(json.dumps(manifest))
    sample.write_bytes(b'other')
    with pytest.raises(ValueError, match='manifest'):
        score_captures([tmp_path], {})


def test_english_task_table_and_workbook():
    from openpyxl import load_workbook
    import score_revised as rubric

    plan = p1.verified_plan()
    doc = (p1.ROOT / 'PROTOCOL.md').read_text(encoding='utf-8')
    workbook = p1.ROOT / 'examples/scoring.xlsx'
    assert rubric.score_workbook(workbook)['coverage'] == 0
    book = load_workbook(workbook, read_only=True)
    try:
        assert book.sheetnames == ['Scores', 'Inputs']
        for task, row in plan.items():
            i = row['index']
            name = p1.TITLES[task]
            deadline = row['deadline_steps'] or '—'
            render = row['render_mode'].replace('_', ' ')
            assert (f"| {i:02} | [{name}](media/{task}/demo.mp4) | `{task}` | "
                    f"{row['seed']} | {deadline} | {render} |") in doc
            first, limits = rubric.MEASUREMENTS[i]
            assert book['Scores'][f'B{i+8}'].value == name
            assert book['Inputs'][f'A{first-1}'].value.split(maxsplit=1) == [f'{i:02}', name]
            assert book['Inputs'][f'B{first+len(limits)}'].data_type == 'f'
    finally:
        book.close()


def test_english_model_inputs_and_scorer():
    from agentbenchmark.stimuli import TEXT
    from agentbenchmark.observation import model_text

    assert len(TEXT['system'].splitlines()) == 8
    assert json.dumps(TEXT, ensure_ascii=False).isascii()
    assert p1.SCORER.read_text(encoding='utf-8').isascii()
    assert TEXT['history_label'].format(i=1, cam='cam_head').isascii()
    for task, row in p1.verified_plan().items():
        assert p1.NAMES[task] == p1.TITLES[task]
        assert p1.scene_path(task).read_text(encoding='utf-8').isascii()
        obs = json.loads(model_text(public_packet(task, 'ready'), task, 100))
        policy.annotate(obs, 0, None, row['deadline_steps'])
        for api in ('responses', 'messages', 'chat'):
            dialogue = policy.Dialogue(api, 'test', task, p1.instructions(task))
            body = dialogue.request(obs, [(cam, 'data:image/png;base64,AAAA') for cam in policy.CAMERAS])
            assert json.dumps(body, ensure_ascii=False).isascii(), (task, api)
