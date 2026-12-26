"""Progress score for an audited folded-bag episode, independent of the player."""
from decimal import Context, Decimal, ROUND_HALF_UP, localcontext
from sys import float_info


VERSION = 'folded-grocery-contact-load-v2'
REVISION = 'indirect-opening-supported-stack-v1'
MIN_SUPPORTED_FRACTION = .40
_ITEMS = ('milk', 'can', 'pasta', 'apple', 'eggs')
_FIELDS = frozenset(('hand_opened', 'usable_open_s', 'picked_up', 'entered',
                     'retained_fraction', 'lift_fraction', 'egg_broken'))


def _validate(evidence):
    if type(evidence) is not dict or evidence.keys() - {'supported_partial'} != _FIELDS:
        raise ValueError('Invalid folded-grocery measurements')
    for key in ('hand_opened', 'egg_broken'):
        if type(evidence[key]) is not bool:
            raise ValueError(f'{key} must be a boolean')
    duration = evidence['usable_open_s']
    if type(duration) not in (int, float) or not 0 <= duration <= float_info.max:
        raise ValueError('usable_open_s must be a finite nonnegative duration')
    for key in ('picked_up', 'entered'):
        names = evidence[key]
        if (type(names) is not list or any(type(n) is not str or n not in _ITEMS for n in names)
                or len(set(names)) != len(names)):
            raise ValueError(f'{key} must list each known item at most once')
    if evidence['entered'] and not evidence['hand_opened']:
        raise ValueError('Entry requires a verified hand opening')
    for key in ('retained_fraction', 'lift_fraction'):
        fractions = evidence[key]
        if type(fractions) is not dict:
            raise ValueError(f'{key} must map entered items to fractions')
        for name, value in fractions.items():
            if type(name) is not str or name not in evidence['entered']:
                raise ValueError(f'{key} requires a verified entry for each item')
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f'{key} must contain finite fractions in [0, 1]')
    partial = evidence.get('supported_partial', [])
    if (type(partial) is not list or any(type(n) is not str or
            evidence['retained_fraction'].get(n, 0) < MIN_SUPPORTED_FRACTION for n in partial)
            or len(set(partial)) != len(partial)):
        raise ValueError('Invalid supported partial load')


def _opening(evidence):
    if evidence['entered'] or (evidence['hand_opened'] and evidence['usable_open_s'] >= .5):
        return 2, 'opened'
    if evidence['hand_opened']:
        return 1, 'brief_opening'
    if evidence['picked_up']:
        return 1, 'pickup'
    return 0, 'idle'


def _item(evidence, name):
    """Each item earns up to three units for entry, retention and supported lift."""
    if name == 'eggs' and evidence['egg_broken']:
        return 0, 'broken'
    if name not in evidence['entered']:
        return 0, 'not_entered'
    fraction = Decimal(str(evidence['retained_fraction'].get(name, 0)))
    # Retention is measured after release. A lift before a subsequent loss
    # cannot earn lift credit independently of what remains in the bag.
    retention = min(1, max(0, 4 * fraction - 2))
    if name in evidence.get('supported_partial', ()):
        retention = 1
    if not retention:
        return 1, 'entered'
    lift = Decimal(str(evidence['lift_fraction'].get(name, 0)))
    if lift:
        status = 'lifted' if retention == lift == 1 else 'partial_lift'
    else:
        status = 'retained' if retention == 1 else 'partial_retention'
    return 1 + retention * (1 + lift), status


def score(evidence):
    """Reduce verified measurements to a 100-point card. Round only the final sum."""
    _validate(evidence)
    stages = []
    # Use the decimal values in the JSON measurements even at half-cent ties.
    with localcontext(Context(prec=50, rounding=ROUND_HALF_UP)):
        total = Decimal(0)
        entries = 0
        extra = Decimal(0)
        for name in ('opening', *_ITEMS):
            if name == 'opening':
                measured, status = _opening(evidence)
                opening = measured
                reference, unit = 2, 5
            else:
                measured, status = _item(evidence, name)
                reference, unit = 3, 6
                if measured:
                    entries += 1
                    extra += measured - 1
            points = unit * measured
            total += points
            stages.append(dict(name=name, weight=unit * reference, points=float(points),
                               measured=float(measured), reference=reference, status=status))
        rounded = float(total.quantize(Decimal('.01')))
    return dict(version=VERSION, revision=REVISION, total=rounded, maximum=100, stages=stages, completion_credit=0.,
                sheet_inputs={'B47':entries,'B48':float(extra),'B49':opening})
