"""Shared sensor-only instruction and task-scoped tools; no solution examples."""
from copy import deepcopy
from robotower.policy_prompt import TOOL as ROBOTOWER_TOOL
from .dynamic_registry import NAMES

VERSION = 'steadyplay-robot-dialogue-v3'
START_TASKS = frozenset({'catch', 'goalkeeper'})
SYSTEM = '''你正在操作一台双臂机器人。任务目标与规则见观测中的 calibration.task，请自主完成本次任务。
你可以使用三路 RGB 图像、机器人本体反馈，以及提供的相机、机器人和桌面标定资料进行判断。
通过 robot 工具操作，每次调用一条请求，读取图像和反馈后继续。executed 表示命令执行情况；抓放结果结合图像与本体反馈判断。
每轮提供最新三路 RGB，并保留历史动作和文字反馈。历史图片可按观测编号与相机名称回看，画面对应其采集时刻。
每项任务最多 100 次环境交互，释放、撤手与提交也包含在预算内。
按观察、动作、核验的循环推进：抓取后确认目标确实随夹爪移动，放置后确认目标落在预期支撑上。终局状态遵循公开任务规则：要求释放撤手时先完成释放撤手再核验，要求保持握持时保持握持并核验。不要把 executed 或末端到位当作抓取或任务成功。
一次规划或抓取失败不代表任务不可行。在剩余预算内，根据当前图像和本体反馈检查定位、夹爪朝向、开合与接近路径，修正后继续；不要在没有新判断依据时重复同一失败命令。
任务完成、预算将尽，或有具体观测依据表明继续尝试不可行时提交，并说明依据。'''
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
