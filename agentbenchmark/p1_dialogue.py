"""P1 public observations, one-action parsing and model history."""
import json
import time

from robotower.observation_base import CAMERAS
from .policy_prompt import SYSTEM, native_tool

def balances(step, recalls):
    assert 0 <= step <= 100 and 0 <= recalls <= 6
    return dict(interaction_budget=100,remaining_interactions=100-step,
                history_recall_budget=6,remaining_history_recalls=6-recalls)

def annotate(public, recalls, error, deadline):
    state = public['state']
    step = state['interactions']
    assert state['remaining_budget'] == 100-step
    funds = balances(step, recalls)
    public.update(funds, observation_id=step)
    task = public['calibration']['task']
    if deadline is None:
        task['physics'] = '步长 0.004 秒。本局决策期间物理暂停，按交互上限或主动提交结束，无额外局内截止步。'
    else:
        assert type(deadline) is int and deadline>0
        task['physics'] = f'步长 0.004 秒。本局决策期间物理暂停，局内截止为第 {deadline} 步。'
    task['history_recall'] = '普通 observe 消耗一次交互。按 history_step 和 camera 回看本局已有观测的一张图片，最多成功 6 次。成功回看不消耗环境交互。无效或超额回看消耗一次环境交互。'
    if error:
        assert public['feedback'].get('error')=='invalid_request'
        public['feedback'] = dict(executed=False, error=error, **funds)
    elif public.get('feedback',{}).get('error'):
        public['feedback'].update(funds)
    return public

def lookup_status(step, recalls, index, cam):
    return dict(event='history_lookup', observation_id=step, history_step=index,
                camera=cam, **balances(step,recalls))

def parse(text):
    text = text.strip()
    if text.startswith('```json') and text.endswith('```'):
        text = text[7:-3]
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError('duplicate key')
        return dict(pairs)
    try:
        cmd = json.loads(text, object_pairs_hook=unique)
        json.dumps(cmd, allow_nan=False)
    except (ValueError, OverflowError, RecursionError):
        return None
    if isinstance(cmd,dict) and set(cmd)=={'request'}:
        cmd=cmd['request']
    return cmd if isinstance(cmd,dict) else None

def decide(text, step, recalls, task=None, started=False):
    cmd = parse(text)
    if cmd == {'op':'start'} and task in ('catch','goalkeeper') and not started:
        return cmd, None, None
    if not cmd or cmd.get('op') not in ('move','act','gripper','wait','observe','submit'):
        return None, None, 'invalid_request'
    if cmd['op']=='submit' and (not isinstance(cmd.get('reason'),str) or not cmd['reason'].strip()):
        return None, None, 'invalid_request'
    if cmd['op']=='observe' and ('camera' in cmd or 'history_step' in cmd):
        if (set(cmd)!={'op','history_step','camera'} or type(cmd['history_step']) is not int
                or not isinstance(cmd['camera'],str)):
            return None, None, 'invalid_request'
        index,cam = cmd['history_step'],cmd['camera']
        if recalls>=6:
            return None, None, 'history_recall_budget_exhausted'
        if not 0 <= index <= step:
            return None, None, 'invalid_history_step'
        if cam not in CAMERAS:
            return None, None, 'invalid_camera'
        return cmd, (index,cam), None
    return cmd, None, None


def encrypted(item):
    if isinstance(item, list):
        return sum(encrypted(x) for x in item)
    if not isinstance(item, dict):
        return 0
    return (int(item.get('type') in ('redacted_thinking', 'item_reference') or 'encrypted_content' in item)
            + sum(encrypted(v) for v in item.values()))


class Dialogue:
    """One instance per episode. Prior images are never stored in history."""

    def __init__(self, api, model, task, instructions):
        self.api, self.model, self.instructions = api, model, instructions
        schema = native_tool(task)['tools'][0]
        self.tool = dict(name='robot', description=schema['description'], parameters=schema['inputSchema'])
        self.history = []
        self.pending = []

    def request(self, observation, images):
        text = json.dumps(observation, ensure_ascii=False, allow_nan=False)
        if self.api == 'responses':
            self.history.append(dict(role='user', content=text))
            parts = []
            for label, url in images:
                parts.extend([dict(type='input_text', text=label), dict(type='input_image', image_url=url)])
            body = dict(model=self.model, reasoning=dict(effort='high', context='all_turns'),
                        stream=True, store=False, instructions=self.instructions, tools=[],
                        parallel_tool_calls=False, input=[*self.history, dict(role='user', content=parts)])
        elif self.api == 'messages':
            content = ([dict(type='tool_result', tool_use_id=i, content=text) for i in self.pending]
                       or [dict(type='text', text=text)])
            self.history.append(dict(role='user', content=content))
            parts = list(content)
            for label, url in images:
                parts.extend([dict(type='text', text=label), dict(type='image', source=dict(
                    type='base64', media_type='image/png', data=url.split(',', 1)[1]))])
            tool = dict(name='robot', description=self.tool['description'], input_schema=self.tool['parameters'])
            body = dict(model=self.model, system=SYSTEM, output_config=dict(effort='high'),
                        service_tier='standard_only', max_tokens=8192, stream=False, tools=[tool],
                        tool_choice=dict(type='auto', disable_parallel_tool_use=True),
                        messages=[*self.history[:-1], dict(role='user', content=parts)])
        else:
            self.history.extend([dict(role='tool', tool_call_id=i, content=text) for i in self.pending]
                                or [dict(role='user', content=text)])
            parts = []
            for label, url in images:
                parts.extend([dict(type='text', text=label), dict(type='image_url', image_url=dict(url=url))])
            body = dict(model=self.model, thinking=dict(type='enabled'), reasoning_effort='high',
                        stream=False, tools=[dict(type='function', function=self.tool)],
                        messages=[dict(role='system', content=SYSTEM), *self.history, dict(role='user', content=parts)])
        if encrypted(body):
            raise ValueError('Encrypted history is forbidden')
        return body

    def accept(self, reply):
        if self.api == 'responses':
            texts = [c['text'] for item in reply['output'] if item['type'] == 'message'
                     for c in item['content'] if c['type'] == 'output_text']
            text = texts[0] if len(texts) == 1 else '\n'.join(texts)
            self.history.append(dict(role='assistant', content=text))
            return text if len(texts) == 1 else ''
        if self.api == 'messages':
            blocks = [b for b in reply['content'] if not encrypted(b)]
            calls = [b for b in blocks if b['type'] == 'tool_use']
            self.history.append(dict(role='assistant', content=blocks))
            args = json.dumps(calls[0]['input'], ensure_ascii=False) if calls else ''
            name = calls[0]['name'] if calls else None
        else:
            msg = reply['choices'][0]['message']
            self.history.append({k:msg[k] for k in ('role','content','reasoning_content','tool_calls') if k in msg})
            calls = msg.get('tool_calls') or []
            args = calls[0]['function']['arguments'] if calls else ''
            name = calls[0]['function']['name'] if calls else None
        self.pending = [call['id'] for call in calls]
        if len(calls) != 1 or name != 'robot':
            return ''
        try:
            wrapper = json.loads(args)
        except (TypeError, ValueError):
            return ''
        return args if isinstance(wrapper, dict) and set(wrapper) == {'request'} else ''


def call(client, url, body):
    sent = time.monotonic_ns()
    if body['stream']:
        with client.stream('POST', url, json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith('data:') or line[5:].strip() == '[DONE]':
                    continue
                event = json.loads(line[5:])
                if event.get('type') == 'response.completed':
                    return event['response'], sent, time.monotonic_ns()
            raise RuntimeError('Missing response.completed')
    response = client.post(url, json=body)
    received = time.monotonic_ns()
    response.raise_for_status()
    reply = response.json()
    if reply.get('stop_reason') == 'max_tokens' or any(
            c.get('finish_reason') == 'length' for c in reply.get('choices', [])):
        raise RuntimeError('Incomplete model response')
    return reply, sent, received
