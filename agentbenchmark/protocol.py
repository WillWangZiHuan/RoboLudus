"""Public development rules. This module never reads a scene or evaluator."""
from robotower.protocol import Episode, process_request

VERSION = "steadyplay-development-v1"
TASK_RULES = {
    "tower": "将搭建区周围的材料搬到桌面中央靠近双臂的标记区，搭建尽可能高的独立稳定结构。只计整个水平投影位于搭建区内的连通结构，越界结构不计分。允许双臂协作和临时扶持。终局释放材料并撤手，按静置后的有效结构高度计分。另记录决策阶段的材料最高点（包括区外、夹持或腾空材料），仅作过程指标，不作为主分。",
    "jenga": "从已有塔的最高完整层以下抽出一块，放到塔顶的空位，维持交错层结构和塔的稳定。一次只操作一块；不得用另一只手或工具扶住其余塔块。按合法完成的回合数计分。",
    "cantilever": "从预置固定起始板逐层向外搭建悬挑结构，目标是越过板外缘 12 厘米处的桌面标线。搭建木块保持自由刚体，允许双臂临时扶持。终局释放并撤手，按相对起始板外缘的稳定水平伸出距离计分，不能借助外侧桌面支撑。",
    "rods": "从透明圆筒的交错杆网中抽杆并尽量保住球。把抽出的杆轻放在桌面，允许由其他已放稳的杆承托。正常抓握、相擦和挡杆都可以。掉出桌面或深陷机械臂的杆不计，其他杆仍可得分。深陷按同一部件测量，超过杆身或把手半径的一半并持续至少 40 毫秒，或单步超过该处直径。不得直接操作或承托球。终局分数为完全抽出、仍在桌上稳定受托的不同杆数乘以保球比例；落球累计到终局观察结束，重复抽插不重复计数。",
    "rocker": "将桌上货物装到被动摇摆的平台上，不得直接扶持平台。终局释放并撤手，按仍稳定留在平台上的货物件数计分。",
    "domino": "将 20 张骨牌组成的 S 形链中断点附近的倒牌原地取起并扶正，保持弯道的间距和朝向。不要碰倒或搬走原本站立的好牌。完成后撤手提交；评估端只触发第一张牌，检验连续传播。",
}


def public_task(task, budget, *, curling_mode=None, curling_score_version=None):
    from .challenge_scenes import RULES as CHALLENGE_RULES, REGULATION
    if task in CHALLENGE_RULES:
        Episode(budget)
        timing = ('从初始观测起按固定 18 秒决策物理时长计分；提前提交的剩余时长计零。'
                  if task in REGULATION else '可提前提交，终局另观察三秒以验证独立稳定。')
        return dict(protocol=VERSION,task=task,budget=budget,rules=CHALLENGE_RULES[task],
                    termination=timing,physics='每步 0.004 秒，请求之间暂停。',
                    observations='三路 RGB、关节反馈与公开标定。')
    from .household_protocol import RULES as HOUSEHOLD_RULES, public_task as household_task
    if task in HOUSEHOLD_RULES:return household_task(task,budget)
    from .dynamic_protocol import RULES, public_task as dynamic_task
    if task in RULES:
        return dynamic_task(task,budget,curling_mode=curling_mode,curling_score_version=curling_score_version)
    Episode(budget)  # Same bounded primitives and request counting as the foundation.
    result = {
        "protocol": VERSION,
        "task": task,
        "rules": TASK_RULES[task],
        "budget": budget,
        "rule_status": "development; physical thresholds and formal protocol not frozen",
        "interactions": "move、gripper、wait、observe、act、submit 和无效请求各计一次。初始观测和动作附带观测免费；释放和撤手必须在预算内自行完成。",
        "termination": "可提前提交；预算耗尽也结束决策。终局保持控制目标，继续物理观察至少 3 秒；骨牌随后只触发第一张并观察传播。终局后不能继续动作。",
        "physics": "动作与等待推进物理，请求之间暂停；步长 0.004 秒。",
        "observations": "三路无标注 RGB、理想关节编码器反馈与公开标定；不提供物体真值、接触、隐藏物理参数或运行中评分。",
    }
    if task == "tower":
        from copy import deepcopy
        from .tower_zone import BUILD_ZONE
        result["build_zone"] = deepcopy(BUILD_ZONE)
    return result
