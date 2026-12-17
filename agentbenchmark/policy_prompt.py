"""Shared sensor-only instruction and task-scoped tools; no solution examples."""
from .stimuli import TEXT
from copy import deepcopy
from robotower.policy_prompt import TOOL as ROBOTOWER_TOOL
from .dynamic_registry import NAMES

VERSION = 'steadyplay-robot-dialogue-v3'
START_TASKS = frozenset({'catch', 'goalkeeper'})
SYSTEM = TEXT["system"]
INSTRUCTION = ''  # P1 starts directly with the initial observation.
def native_tool(task):
    if task not in NAMES:
        raise ValueError('Unknown task')
    tool = deepcopy(ROBOTOWER_TOOL)
    if task in START_TASKS:
        tool['parameters']['properties']['request']['properties']['op']['enum'].append('start')
        tool['description'] += '\nstart: {"request":{"op":"start"}} starts this task apparatus once, costs one interaction, and accepts no other fields. Follow the public task rules before starting. It does not certify a grasp or perform robot motion.'
    return {'type':'namespace','name':'robot_control','description':'Sensor-only robot control',
        'tools':[{'type':'function','name':'robot','inputSchema':tool['parameters'],
        'description':tool['description']+"\nThe tool directly returns public observation text and camera images. No parsing or image-rendering code is needed. Motion planning checks the robot and the declared table only; task objects are not in its collision map. A failed plan does not establish a collision with task objects or prove the task impossible."}]}


def native_action_schema(task):
    """Schema normalization performed by the pinned native client.

    Runtime action validation still enforces all numeric/array bounds.
    """
    def visit(value):
        if isinstance(value,list):return [visit(v) for v in value]
        if not isinstance(value,dict):return value
        result={k:visit(v) for k,v in value.items() if k not in {'minimum','maximum','maxItems'}}
        if result.get('type')=='object':result.setdefault('properties',{})
        return result
    return visit(native_tool(task)['tools'][0]['inputSchema'])
