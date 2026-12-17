"""Public development rules. This module never reads a scene or evaluator."""
from .stimuli import TEXT
from robotower.protocol import Episode, process_request

VERSION = "steadyplay-development-v1"
TASK_RULES = {task: TEXT["rules"][task] for task in ('tower', 'jenga', 'cantilever', 'rods', 'rocker', 'domino')}


def public_task(task, budget, *, curling_mode=None, curling_score_version=None):
    from .challenge_scenes import RULES as CHALLENGE_RULES, REGULATION
    if task in CHALLENGE_RULES:
        Episode(budget)
        timing = (TEXT["fixed_window"]
                  if task in REGULATION else TEXT["settle"])
        return dict(protocol=VERSION,task=task,budget=budget,rules=CHALLENGE_RULES[task],
                    termination=timing,physics=TEXT["paused"],
                    observations=TEXT["sensors"])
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
        "interactions": TEXT["actions"],
        "termination": TEXT["end"],
        "physics": TEXT["physics"],
        "observations": TEXT["observations"],
    }
    if task == "tower":
        from copy import deepcopy
        from .tower_zone import BUILD_ZONE
        result["build_zone"] = deepcopy(BUILD_ZONE)
    return result
