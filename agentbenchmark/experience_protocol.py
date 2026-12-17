"""Public cross-episode material for the five-round curling pilot."""
import base64
import hashlib
import json
from pathlib import Path

VERSION = "public-practice-3-assessment-2-v1"
METHODS = ("reset", "notes", "notes_images")
LOOKUPS = 6


def load_json(path):
    return json.loads(path.read_text())


def practice_material(folder, include_images):
    """Derive the transfer packet exclusively from a verified practice episode."""
    receipt = load_json(folder / '归档核验.json')
    condition = load_json(folder / 'policy/condition.json')
    if not receipt['scored'] or receipt['task'] != 'curling' or condition['experience']['round'] not in (1, 2, 3):
        raise ValueError('Expected a scored practice round')
    submitted = []
    for path in (folder / 'policy/actions').glob('*.intent.json'):
        intent = load_json(path)
        if intent['request'].get('op') == 'submit' and intent['expected_interaction'] == receipt['interactions']:
            submitted.append(intent['request']['reason'])
    if len(submitted) != int(receipt['termination'] == 'submitted'):
        raise ValueError('Inconsistent submission')
    material = {'round': condition['experience']['round'], 'score': receipt['scorecard']['raw_score'],
                'note': submitted[0][:400] if submitted else ''}
    pictures = []
    if include_images:
        for step in (0, max(0, receipt['interactions'] - 1)):
            raw = load_json(folder / 'policy/visual/receipts' / f'{step:03}.json')
            label = next(i for i,b in enumerate(raw['content']) if b.get('text') == 'cam_head')
            picture = raw['content'][label + 1]
            payload = base64.b64decode(picture['data'], validate=True)
            pictures.append({'round': material['round'], 'step': step, 'camera': 'cam_head',
                             'data': picture['data'], 'sha256': hashlib.sha256(payload).hexdigest()})
    return material, pictures


def packet(spec):
    number, method = spec['round'], spec['method']
    if type(number) is not int or number not in range(1, 6) or method not in METHODS:
        raise ValueError('Invalid five-round assignment')
    if number <= 3 and method != 'notes_images':
        raise ValueError('Practice histories must be identical across assessment branches')
    expected = 0 if method == 'reset' else min(number - 1, 3)
    if len(spec['sources']) != expected:
        raise ValueError('Incorrect number of practice rounds')
    memory, images = [], []
    for prior, name in enumerate(spec['sources'], 1):
        row, pictures = practice_material(Path(name), method == 'notes_images')
        if row['round'] != prior:
            raise ValueError('Practice rounds must be ordered and distinct')
        memory.append(row)
        images.extend(pictures)
    instruction = (
        '这是一项五局桌面冰壶评测。前三局供试练，每局单独记录得分。第4、5局才计正式平均分，'
        '这两局独立重置，使用相同的练习记录访问条件。每局三枚盘各可用空夹爪合法推一次，最多100次环境请求。'
        '当前三路画面随动作自动提供。每局可以自行选择至多6次单张历史画面查询，另计次数，仿真暂停。'
        '每次练习提交时可用 reason 留下自己的经验，保存前400个字符。每局新开会话。'
        '练习记录可能包括本人笔记、每局总分，以及开局和提交前的头部照片；有照片时仅在本局首次决策展示。'
        f'现在是第{number}局（{"练习" if number <= 3 else "正式积分"}）。'
    )
    if memory:
        instruction += '\n以下是自己的练习记录（JSON）。\n' + json.dumps(memory, ensure_ascii=False)
    else:
        instruction += '\n本局从空白练习记录开始。'
    return instruction, images


def attach_review(body, images):
    if not images:
        return body
    initial = next(row for row in body['input'] if row.get('role') == 'user')
    for picture in images:
        initial['content'].extend([
            {'type':'input_text','text':f"练习第{picture['round']}局 第{picture['step']}步 头部历史画面"},
            {'type':'input_image','image_url':'data:image/png;base64,'+picture['data']},
        ])
    return body
