"""First settlement happens before publication of a recorded P1 manifest."""
import json
import subprocess

import pytest

from agentbenchmark.grocery_rules import score as grocery_score
from scripts import p1, run_p1, score_p1


def draft_for(native, row):
    native.mkdir()
    draft = dict(status='started', condition='P1', protocol=p1.ID, task_config=row,
                 protocol_sha256=p1.PROTOCOL_SHA, scorer_sha256=p1.SCORER_SHA,
                 assets_sha256=p1.digest(p1.DIRECTORY / 'assets.json'))
    path = native.parent / 'protocol_manifest.json'
    path.write_text(json.dumps(draft))
    return path, draft


def test_grocery_first_settlement_and_public_recheck(tmp_path, monkeypatch):
    native = tmp_path / 'native'
    row = dict(task='grocery', index=7, seed=1001)
    plan = {'grocery': row}
    monkeypatch.setattr(p1, 'verified_plan', lambda: plan)
    path, draft = draft_for(native, row)
    one_can = grocery_score(dict(hand_opened=True, usable_open_s=1., picked_up=['can'],
                                 entered=['can'], retained_fraction={'can': 1.},
                                 lift_fraction={}, egg_broken=False))
    seen = []

    def episode(folder, selected):
        seen.append((folder, selected))
        return score_p1.score_values(row, one_can['sheet_inputs'])

    monkeypatch.setattr(score_p1, 'score_episode', episode)
    with pytest.raises(ValueError, match='manifest'):
        score_p1.score_captures([native], plan)
    path.write_text(json.dumps(dict(draft, task_config=dict(row, seed=1002))))
    with pytest.raises(ValueError, match='manifest'):
        run_p1._score_started(native)
    path.write_text(json.dumps(draft))
    assert not seen
    card = run_p1._score_started(native)
    assert seen == [(native, plan)] and card['score'] == one_can['total'] == 22.
    assert json.loads(path.read_bytes()) == draft
    draft.update(status='recorded', provider='offline', api='test', model='test',
                 git='test', adapter_sha256='test', response_models=['test'],
                 files=p1.inventory(tmp_path), score=card['score'], sheet_inputs=card['sheet_inputs'])
    path.write_text(json.dumps(draft))
    assert score_p1.score_captures([native], plan) == [card]
    with pytest.raises(ValueError, match='manifest'):
        run_p1._score_started(native)
    (native / 'changed').write_text('unexpected')
    with pytest.raises(ValueError, match='manifest'):
        score_p1.score_captures([native], plan)


def test_grocery_subprocess_rejects_failed_native_audit(tmp_path, monkeypatch, capfd):
    native = tmp_path / 'native'
    row = p1.verified_plan()['grocery']
    path, draft = draft_for(native, row)
    (native / 'input').mkdir()
    (native / 'input/task.json').write_bytes(p1.scene_path('grocery').read_bytes())
    (native / 'launch.json').write_text(json.dumps(dict(task='grocery', api_clock={})))
    (native / 'episode.json').write_text('{}')
    (native / 'run_audit.json').write_text(json.dumps(dict(passed=False, checks=[])))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(subprocess.CalledProcessError):
        run_p1._settle(native)
    assert 'Incomplete or mismatched P1 capture: grocery' in capfd.readouterr().err
    assert json.loads(path.read_bytes()) == draft
