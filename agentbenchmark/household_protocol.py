"""Public household instructions; no object truth or changing scores."""
from .stimuli import TEXT
RULES = {task: TEXT["rules"][task] for task in ('wipe', 'grocery', 'sweep')}


def public_task(task,budget):
    from robotower.protocol import Episode
    Episode(budget)
    return {'protocol':'steadyplay-household-development-v1','task':task,'rules':RULES[task],
        'budget':budget,'rule_status':'development; physical thresholds require native calibration',
        'interactions':TEXT["household_actions"],
        'termination':TEXT["household_end"],
        'physics':(TEXT["bag_physics"]
                   if task=='grocery' else TEXT["household_physics"]),
        'observations':TEXT["household_sensors"]}
