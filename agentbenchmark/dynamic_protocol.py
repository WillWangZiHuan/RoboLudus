"""Public task rules and explicit apparatus start, with no scene-truth reads."""
from .stimuli import TEXT
import json
from robotower.commands import validate_request
from .curling_rules import COMMON_RULES as CURLING_COMMON, RULES as CURLING_STROKES, stroke_mode
from .curling_rules import PER_PUCK_VERSION, PUSH_DISTANCE_VERSION, PUSH_INSTRUCTIONS, PUSH_RULES

RULES = {task: TEXT["rules"][task] for task in ('catch', 'train', 'goalkeeper', 'carry', 'push')}
RULES["curling"] = PUSH_INSTRUCTIONS["hand_only"] + PUSH_RULES


def public_task(task,budget,*,curling_mode=None,curling_score_version=None):
    from robotower.protocol import Episode
    Episode(budget)
    extra = {}
    if task == 'curling':
        mode = stroke_mode(curling_mode)
        extra = {'curling_stroke_mode': mode,
                 'protocol': 'curling-hand-v4' if mode == 'hand_only' else 'curling-strokes-v3'}
        if curling_score_version in (None, PER_PUCK_VERSION):
            extra['rules'] = CURLING_STROKES[mode] + CURLING_COMMON
        elif curling_score_version == PUSH_DISTANCE_VERSION:
            extra.update(score_version=PUSH_DISTANCE_VERSION, rules=PUSH_INSTRUCTIONS[mode] + PUSH_RULES)
        else:
            raise ValueError('Unknown public curling score version')
    return {'protocol':'steadyplay-dynamic-development-v2','task':task,'rules':RULES[task], **extra,
        'budget':budget,'rule_status':'development; physical thresholds require native calibration',
        'interactions':(TEXT['actions_with_start'] if task in ('catch','goalkeeper')
                        else TEXT['actions_without_start'])
            +TEXT["dynamic_actions"],
        'termination':(TEXT["push_end"] if task=='push' else TEXT["dynamic_end"])+TEXT["dynamic_settle"],
        'physics':TEXT["dynamic_physics"],
        'observations':TEXT["dynamic_sensors"]}


def process_request(line,episode,execute,*,task):
    """Start does not inspect grasp truth or report whether the tool is held."""
    episode.begin();submitted=False
    try:
        request=json.loads(line)
        if task in ('catch','goalkeeper') and isinstance(request,dict) and request.get('op')=='start':
            if set(request)!={'op'}:raise ValueError('Unexpected start arguments')
        else:validate_request(request)
        if task=='push' and request.get('op')=='submit':
            raise ValueError('Push runs to the fixed interaction budget')
    except (ValueError,KeyError,TypeError,OverflowError):
        episode.finish();return {'executed':False,'error':'invalid_request'}
    try:
        op=request['op']
        if op in ('move','gripper','wait','act','start'):response=execute(request)
        elif op=='observe':response={}
        elif op=='submit':submitted=True;response={'executed':True}
        else:raise ValueError('Unknown operation')
    except Exception:
        episode.interrupt();raise
    episode.finish(submitted)
    return response
