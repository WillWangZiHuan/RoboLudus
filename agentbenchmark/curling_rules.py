"""Public stroke conditions and contact checks for paired tabletop curling trials."""
import math
import os



def stroke_mode(mode=None):
    if mode is None:
        mode = os.environ.get('CURLING_STROKE_MODE', 'hand_only')
    if mode not in ('pusher', 'hand', 'hand_only'):
        raise ValueError('CURLING_STROKE_MODE must be hand_only (clear table), hand or pusher (paired table)')
    return mode


RULES = {
    'pusher': '握持推杆依次推出三枚圆盘，禁止手与圆盘直接接触。',
    'hand': '用夹爪直接依次推三枚圆盘，让圆盘沿冰面滑出。禁止用推杆击盘、夹持或抬起圆盘。',
    'hand_only': '用空夹爪依次推三枚圆盘，让圆盘沿冰面滑出。禁止夹持或抬起圆盘。',
}
COMMON_RULES = ('每枚圆盘允许一次连续推击，须在圆心越过红色出手线前脱离；'
                '同一推击的接触间隔最多合并 0.04 秒。允许借侧壁反弹和盘间碰撞。'
                '仅给本局亲自推过的圆盘计分。按终局圆心所在圈得 3、2、1 或 0 分，三枚均得分才算完成。'
                '每次出手后可观察结果并调整。冰面摩擦在同一局内固定。')


PER_PUCK_VERSION = 'task100-v3-curling-per-puck-v1'
PUSH_DISTANCE_VERSION = 'task100-v3-curling-push-distance-v1'

PUSH_INSTRUCTIONS = {
    'hand_only': '用机械臂直接推桌上的三枚圆盘。',
    'hand': '桌面配有推杆，也可以用机械臂直接推盘。',
    'pusher': '桌面配有推杆，也可以用机械臂直接推盘。',
}
PUSH_RULES = ('三枚盘等权，总分 100。机械臂或推具直接接触某枚盘并使盘心水平移动超过 2 毫米，'
              '该盘得 5 分基础分，每枚只计一次。该盘另得 85/3 × (1 − 终局距离 / 开局距离) 分，'
              '括号内的比例限制在 0 到 1。距离均为盘心到靶心的水平距离，终局取最后一帧。'
              '未推出的盘得 0 分。允许重复接触、同时推多枚盘；越过出手线或终局仍在移动均不扣百分制分数。'
              '另行记录的 0 到 9 圈分沿用原物理规则。')


def push_distance_score(scene, trace, rows):
    """Credit a direct push once, then measure progress at the final captured pose."""
    names = scene.parameters['pucks']
    target = scene.parameters['target_center_xy_m']
    if len(set(names)) != 3 or len(names) != 3 or rows is None:
        raise ValueError('Curling requires three distinct pucks and the native contact stream')
    origins = {}
    pushed_at = {}
    previous = trace.frames[0]
    for tick, (frame, row) in enumerate(zip(trace.frames, rows, strict=True)):
        if row['tick'] != tick or row['monitor_ready'] is not True:
            raise ValueError('Incomplete curling contact stream')
        direct = set()
        bumped = set()
        for a, b in row['pairs']:
            for puck, actor in ((a, b), (b, a)):
                if puck in names:
                    if actor.startswith('robot:') or actor == 'pusher':
                        direct.add(puck)
                    elif actor in names:
                        bumped.add(puck)
        for puck in names:
            if puck in pushed_at:
                continue
            here = frame.poses[puck][:2]
            before = previous.poses[puck][:2]
            if puck in direct:
                origins.setdefault(puck, before)
            elif puck in bumped or math.dist(here, before) == 0.:
                # A later independent collision or movement after rest is not this push.
                origins.pop(puck, None)
            if puck in origins:
                travel = math.dist(origins[puck], here)
                if travel > .002 and not math.isclose(travel, .002, rel_tol=0., abs_tol=1e-15):
                    pushed_at[puck] = tick
        previous = frame
    pucks = []
    for name in names:
        initial = math.dist(trace.frames[0].poses[name][:2], target)
        final = math.dist(trace.frames[-1].poses[name][:2], target)
        if initial <= 0 or not math.isfinite(initial) or not math.isfinite(final):
            raise ValueError('Curling requires finite distances and a positive starting distance')
        pushed = name in pushed_at
        approach = min(1., max(0., 1. - final / initial)) if pushed else 0.
        pucks.append(dict(puck=name, pushed=pushed, push_tick=pushed_at.get(name),
                          initial_distance_m=initial, final_distance_m=final,
                          approach_fraction=approach, push_credit=5. if pushed else 0.,
                          approach_credit=(85./3.) * approach))
    count = len(pushed_at)
    approach_sum = sum(p['approach_fraction'] for p in pucks)
    stages = [dict(name='pushed_pucks', weight=15, measured=count, reference=3, points=5.*count),
              dict(name='final_approach', weight=85, measured=approach_sum, reference=3,
                   points=sum(p['approach_credit'] for p in pucks))]
    return dict(version=PUSH_DISTANCE_VERSION, total=round(sum(s['points'] for s in stages), 2),
                maximum=100, stages=stages, per_puck=pucks, completion_credit=0.)


def eligible_pucks(pucks, contacts):
    """Assign puck-specific fouls; missing evidence or an unassigned foul blocks all credit."""
    names = {p['puck'] for p in pucks}
    fouled = set()
    if contacts.get('missing_success_evidence') or contacts.get('coverage_complete') is False:
        return set()
    for violation in contacts['violations']:
        if violation['target'] in names:
            fouled.add(violation['target'])
        elif violation['rule'] == 'tool_not_held_during_interaction' and contacts.get('unheld_tool_pucks'):
            fouled.update(contacts['unheld_tool_pucks'])
        else:
            return set()
    return {p['puck'] for p in pucks if p['puck'] not in fouled
            and contacts['puck_strokes'].get(p['puck']) == 1 and p['released'] and p['settled']}


def robot_contact_normals(row, target):
    """Actual contact normals oriented consistently toward the same target actor."""
    for event in row.get('events', []):
        actors = event.get('actors', [])
        if not event.get('actual_contact') or target not in actors:
            continue
        i = actors.index(target)
        hand = actors[1-i]
        if not hand.startswith('robot:'):
            continue
        for point in event.get('points', []):
            if point['separation_m'] > 0 and not math.hypot(*point['impulse_Ns']):
                continue
            sign = 1 if i == 0 else -1
            yield hand, tuple(sign*x for x in point['normal_world'])


def pusher_gripped(row):
    normals = {}
    for finger,normal in robot_contact_normals(row, 'pusher'):
        if finger.endswith(('/link7','/link8')):
            normals.setdefault(finger,[]).append(normal)
    return any(sum(x*y for x,y in zip(a,b)) < -.5
               for finger,first in normals.items() if finger.endswith('/link7')
               for a in first for b in normals.get(finger[:-1]+'8',[]))


def inspect_hand_stroke(scene, frame, puck, row):
    """Detect carrying and opposing contacts without forbidding two adjacent fingertips."""
    from .geometry import corners
    rink = scene.mapping()['rink']
    surface = rink.position[2] + rink.parts[0].size[2] / 2
    if corners(scene.mapping()[puck], frame.poses[puck])[:, 2].min() > surface + .002:
        return 'puck_lifted_by_hand'
    normals = []
    for hand,(nx,ny,_) in robot_contact_normals(row, puck):
        horizontal = math.hypot(nx, ny)
        if horizontal < .7:
            continue
        direction = (nx / horizontal, ny / horizontal)
        if any(other != hand and x*direction[0]+y*direction[1] < -.5 for other,x,y in normals):
            return 'puck_pinched_by_hand'
        normals.append((hand, *direction))
    return None
