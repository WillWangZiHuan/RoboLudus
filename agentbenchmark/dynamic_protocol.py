"""Public task rules and explicit apparatus start, with no scene-truth reads."""
import json
from robotower.commands import validate_request
from .curling_rules import COMMON_RULES as CURLING_COMMON, RULES as CURLING_STROKES, stroke_mode
from .curling_rules import PER_PUCK_VERSION, PUSH_DISTANCE_VERSION, PUSH_INSTRUCTIONS, PUSH_RULES

RULES={
 'catch':'先抓住杯子的外侧柄并拿稳，再调用 start 启动逐颗出球。每局七颗（四绿三红），顺序随局随机变化。绿色球要接住并留在杯中，落到桌面或回收区即失败；红色球移杯放过，让其进入回收区。不能直接操作球或滑道、闸门。每保留一颗绿球计 1 分，每误接一颗红球扣 1 分，分数最低为 0；实验进度按七颗球等权，每颗已放出并正确分流的球得 1/7；全部绿球保留、无误接且三颗红球实际进入回收盘才算整局成功。',
 'train':'火车沿轨缓慢绕行。机械臂碰到车身时驱动停止，脱离后从原位置继续。车身接触仍记作干扰。把桌面三件货物装进青绿色空托盘，把橙色托盘中的三件货物卸到浅色接收盘。两组各含方块、圆柱和低矮十字件，抓取难度不同。只能操作货物，不得阻挡火车或移动轨道。允许错过后等下一圈。按最终正确装卸的不同货物数计分，最多六件。',
 'goalkeeper':'先拿住挡板，再调用 start 让小人抬腿踢球。握持挡板拦截射向球门的球，可有一次侧壁反弹。可从门口上方接近；夹爪、机械臂或挡板与门柱、后横梁或球网连续接触超过 0.3 秒判为违规。不得直接用手碰球、操作发球器、压球或封住球门。有效拦截要求挡板接触球后，球向场内离开球门区域；球进入球门即失分；球与挡板连续接触超过 0.3 秒判为困球。',
 'curling':PUSH_INSTRUCTIONS['hand_only'] + PUSH_RULES,
 'carry':'抓住浅勺外侧柄，托住球绕过两块挡板，到达浅色终点标记上方并保持稳定。球必须始终留在勺内，掉出即失败，包括在终点处倒出。不得直接夹球、盖球、用另一只手护球或用其他物体承托运输。球心不得超过桌面上方 13 厘米，避免越过挡板；勺心离开起始托座后须持续握持；终点处仍须握持浅勺、保持离台，并让球在标记上方稳定至少 0.5 秒。',
 'push':'握持推杆把橙色滑块推入缓慢移动的白色目标框。只能推，不能直接抓取、抬起或压住滑块。白线内沿是计分边界，线条没有实体碰撞。从决策阶段首次用握住的推杆碰到滑块起，按滑块整个水平投影在框内且落在垫面上的仿真时间累计得分，每秒 1 分。出框期间不计分，重新完整入框后继续累计；需要持续调整以跟随目标。一直操作到固定步数耗尽，不能提前提交结束；终局额外观察时间不计分。',
}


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
        'interactions':('move、gripper、wait、observe、act、start、submit' if task in ('catch','goalkeeper')
                        else 'move、gripper、wait、observe、act、submit')
            +' 和无效请求各计一次。初始与动作附带观测免费。任务规则要求的释放、撤手和提交包含在预算内。',
        'termination':('固定步数耗尽后结束；提前 submit 计为一次无效请求。' if task=='push' else '可提前提交，或预算耗尽后结束。')+'终局保持控制目标，继续物理观察至少 3 秒；不能继续操作，推滑块该阶段不计分。',
        'physics':'开发验证使用 0.004 秒仿真步长，动作与等待推进物理，请求间暂停。实时推理延迟协议待环境验收后定义。',
        'observations':'三路无标注 RGB、机器人本体反馈与公开标定；不提供物体真值、接触、隐藏摩擦、未来出球序列或运行中分数。'}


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
