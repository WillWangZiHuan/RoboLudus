"""Independent checks of the folded grocery progress rubric."""
from copy import deepcopy
import json
import math

import pytest

from agentbenchmark.grocery_rules import VERSION, score


ITEMS = ['milk', 'can', 'pasta', 'apple', 'eggs']


def evidence(**changes):
    return dict(hand_opened=False, usable_open_s=0., picked_up=[], entered=[],
                retained_fraction={}, lift_fraction={}, egg_broken=False) | changes


def loaded(names, retained=1., lifted=0., **changes):
    return evidence(hand_opened=True, entered=names, retained_fraction=dict.fromkeys(names, retained),
                    lift_fraction=dict.fromkeys(names, lifted), **changes)


@pytest.mark.parametrize('inputs, total, status', [
    ({}, 0, 'idle'),
    ({'usable_open_s': 10.}, 0, 'idle'),
    ({'picked_up': ITEMS}, 5, 'pickup'),
    ({'hand_opened': True, 'usable_open_s': .49999, 'picked_up': ITEMS}, 5, 'brief_opening'),
    ({'hand_opened': True, 'usable_open_s': .5, 'picked_up': ITEMS}, 10, 'opened'),
    ({'hand_opened': True, 'usable_open_s': 100.}, 10, 'opened'),
    ({'hand_opened': True, 'entered': ['can']}, 16, 'opened'),
])
def test_preparation_is_a_floor_and_entry_proves_a_usable_opening(inputs, total, status):
    card = score(evidence(**inputs))
    assert card['total'] == total
    assert card['stages'][0]['status'] == status


@pytest.mark.parametrize('retained, lifted, points, status', [
    (0., 1., 6., 'entered'),
    (.49, .9, 6., 'entered'),
    (.5, 1., 6., 'entered'),
    (.625, 0., 9., 'partial_retention'),
    (.625, .5, 10.5, 'partial_lift'),
    (.625, 1., 12., 'partial_lift'),
    (.75, 0., 12., 'retained'),
    (.88, .5, 15., 'partial_lift'),
    (.75, 1., 18., 'lifted'),
    (1., 1., 18., 'lifted'),
])
def test_credit_for_retention_and_lift_follows_the_same_item(retained, lifted, points, status):
    card = score(loaded(['can'], retained, lifted))
    can = next(s for s in card['stages'] if s['name'] == 'can')
    assert can['status'] == status and can['points'] == points
    assert card['total'] == 10 + points


@pytest.mark.parametrize('count, lifted, expected', [
    (1, 0, 22), (2, 0, 34), (1, 1, 28), (2, 1, 46), (5, 0, 70), (5, 1, 100),
])
def test_scorecards_sum_without_extra_bonuses(count, lifted, expected):
    data = loaded(ITEMS[:count], lifted=lifted, picked_up=ITEMS[:count])
    original = deepcopy(data)
    card = score(data)
    assert data == original
    assert json.loads(json.dumps(card, allow_nan=False)) == card
    assert card['version'] == VERSION == 'folded-grocery-contact-load-v2'
    assert card['total'] == expected and card['completion_credit'] == 0.
    stages = card['stages']
    assert [s['name'] for s in stages] == ['opening', *ITEMS]
    assert sum(s['weight'] for s in stages) == card['maximum'] == 100
    assert sum(s['points'] for s in stages) == expected
    for stage in stages:
        assert stage['points'] == pytest.approx(stage['weight'] * stage['measured'] / stage['reference'])
    data['entered'].reverse()
    data['picked_up'].reverse()
    assert score(data) == card


@pytest.mark.parametrize('name', ITEMS)
def test_supported_partial_requires_a_verified_fraction_and_keeps_the_lift_weight(name):
    data = loaded([name], retained=.40, lifted=.5)
    data['supported_partial'] = [name]
    assert score(data)['total'] == 25.
    if name == 'eggs':
        data['egg_broken'] = True
        assert score(data)['total'] == 10.
    data['retained_fraction'][name] = .399999
    with pytest.raises(ValueError):
        score(data)


def test_dropped_item_after_lift_keeps_entry_only_and_does_not_boost_its_neighbor():
    record = evidence(hand_opened=True, entered=['milk', 'apple'],
                      retained_fraction={'apple': .75}, lift_fraction={'milk': 1.})
    assert score(record)['total'] == 10 + 6 + 12


def test_broken_eggs_lose_only_their_own_credit():
    assert score(evidence(egg_broken=True))['total'] == 0
    assert score(loaded(['eggs'], lifted=1, egg_broken=True))['total'] == 10
    card = score(loaded(ITEMS, lifted=1., egg_broken=True))
    assert card['total'] == 82
    assert card['stages'][-1]['status'] == 'broken'
    assert card['stages'][-1]['points'] == 0


def test_round_once_after_adding_fractions_with_half_up_ties():
    assert score(loaded(['milk'], lifted=.0075))['total'] == 22.05
    assert score(loaded(['milk', 'apple'], lifted=.0005))['total'] == 34.01


@pytest.mark.parametrize('record,entries,extra,opening,total', [
    (evidence(), 0, 0., 0, 0.),
    (evidence(picked_up=['can']), 0, 0., 1, 5.),
    (loaded(['can'], retained=0.), 1, 0., 2, 16.),
    (loaded(['can'], retained=.625, lifted=.5), 1, .75, 2, 20.5),
    (loaded(['can'], lifted=.0075), 1, 1.0075, 2, 22.05),
    (loaded(ITEMS, lifted=1., egg_broken=True), 4, 8., 2, 82.),
    (loaded(ITEMS, lifted=1.), 5, 10., 2, 100.),
])
def test_sheet_inputs_preserve_entry_counts_and_unrounded_progress(record, entries, extra, opening, total):
    card = score(record)
    assert card['sheet_inputs'] == {'B47': entries, 'B48': extra, 'B49': opening}
    assert card['total'] == total


@pytest.mark.parametrize('invalid', [
    None, [], {}, {'hand_opened': True}, evidence(model='other'),
    evidence(hand_opened=1), evidence(egg_broken='false'),
    evidence(picked_up='can'), evidence(picked_up=['can', 'can']), evidence(picked_up=[[]]),
    evidence(picked_up=['glass']), evidence(entered=['can']),
    evidence(hand_opened=True, entered=('can',)), evidence(hand_opened=True, entered=['can', 'can']),
    evidence(hand_opened=True, entered=[True]), evidence(hand_opened=True, entered=['pear']),
    evidence(hand_opened=True, retained_fraction={'eggs': 0.}),
    evidence(hand_opened=True, entered=['can'], lift_fraction={'milk': .2}),
    evidence(retained_fraction=[]), evidence(lift_fraction=None),
])
def test_invalid_or_inconsistent_evidence_is_rejected(invalid):
    with pytest.raises(ValueError):
        score(invalid)


@pytest.mark.parametrize('field', ['usable_open_s', 'retained_fraction', 'lift_fraction'])
@pytest.mark.parametrize('value', [True, False, None, '0.5', math.nan, math.inf, -math.inf, -.00001])
def test_measurements_must_be_finite_nonnegative_numbers(field, value):
    invalid = loaded(['can'])
    invalid[field] = value if field == 'usable_open_s' else {'can': value}
    with pytest.raises(ValueError):
        score(invalid)


@pytest.mark.parametrize('field', ['retained_fraction', 'lift_fraction'])
def test_fractions_above_one_are_rejected_even_when_the_item_is_broken(field):
    invalid = loaded(['eggs'], egg_broken=True)
    invalid[field]['eggs'] = math.nextafter(1., math.inf)
    with pytest.raises(ValueError):
        score(invalid)
