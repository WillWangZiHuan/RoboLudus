"""Synthetic entry and rim-contact boundaries for the current folded sack."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agentbenchmark.evaluation import Trace
from agentbenchmark.folding_sack import PANELS
from agentbenchmark.geometry import corners
from agentbenchmark.household_evaluation import HouseholdState, evaluate
from agentbenchmark.household_scenes import grocery
from agentbenchmark.kraft_bag import SackInterior, mouth
from test_fold_flat_sack import folded_frame
from test_household import frame, grip, rim_grip, row


@pytest.mark.parametrize('degrees,x', [(68., 0.), (69., .01), (76., 0.)])
def test_vertical_drop_on_shared_edge_or_centre_of_nonplanar_rim(degrees, x):
    scene = grocery(1001)
    sack = SackInterior(scene)
    previous = folded_frame(scene, degrees)
    start = len(sack.faces)
    lid = sack.surface(previous)[start:start+len(sack.rim)]
    assert np.ptp(lid[:, :, 2]) > .001
    origin = np.asarray(previous.poses['bag'][:3])
    previous.poses['can'][:3] = origin + [x, 0., .13]
    crossings = 0
    for z in np.linspace(.13, .07, 121)[1:]:
        current = deepcopy(previous)
        current.t += .001
        current.poses['can'][:3] = origin + [x, 0., z]
        crossings += sack.mouth_crossed(previous, current, 'can', lid)
        assert not sack.mouth_crossed(current, previous, 'can', lid)
        previous = current
    assert crossings == 1


def lower_into_bag(scene, name, *, tilt=0., raised=False, dt=.01, angle=76., xy=(.012, .006)):
    """Follow a continuous top entry after a finger opens the front panel."""
    state = HouseholdState(scene, dt)
    frames = [frame(scene)]
    state.update(frames[0], row(0))
    opened = folded_frame(scene, angle)
    if raised:
        for panel in ('bag', *PANELS):
            opened.poses[panel][2] += .08
    origin = np.asarray(opened.poses['bag'][:3])
    q = np.roll(Rotation.from_euler('x', tilt, degrees=True).as_quat(), 1)
    bottom = corners(scene.mapping()[name], [0., 0., 0., *q])[:, 2].min()
    for tick, z in enumerate(np.linspace(.18, scene.parameters['bag_floor_m']-bottom, 21), 1):
        f = deepcopy(opened)
        f.t = tick * dt
        f.poses[name] = [*(origin + [*xy, z]), *q]
        pairs, events = rim_grip(scene, f) if raised else ([], [])
        if tick == 1 and not raised:
            pairs = [('paper_front', 'robot:/robot0/link7')]
        state.update(f, row(tick, pairs, events))
        frames.append(f)
    return state, frames


def test_tilted_carton_inside_real_cap_above_distant_gusset_tip():
    scene = grocery(1001)
    # The reinforced base raises the lowest tip. A partly flexed bag can
    # still clear this tilted carton at the centre of its mouth.
    state, frames = lower_into_bag(scene, 'milk', angle=60., tilt=20.)
    f = frames[-1]
    top = corners(scene.mapping()['milk'], f.poses['milk'])[:, 2].max() - f.poses['bag'][2]
    assert top > mouth(scene, f)[:, 2].min()
    sack = SackInterior(scene)
    assert sack.contains(sack.surface(f), f, 'milk')
    assert state.report()['entered_through_open_mouth'] == ['milk']


def add_support(pairs, events, item, impulse=.01):
    pairs.append((item, 'bag'))
    events.append(dict(actors=[item, 'bag'], event='persists', actual_contact=True,
                       points=[dict(impulse_Ns=[0., 0., impulse])]))


def hold_aloft(state, frames, ticks, contact='pinch', *, decision=True, height=.081):
    """Supply a real rim pinch, a release or a manifold with a speculative rim point."""
    f = deepcopy(frames[-1])
    dz = height - f.poses['bag'][2]
    for name in ('bag', *PANELS, 'can'):
        f.poses[name][2] += dz
    pairs, events = rim_grip(state.scene, f)
    for event in events:
        point, = event['points']
        point.update(separation_m=-.0001, impulse_Ns=[0., 0., .001])
        if contact == 'release':
            event.update(event='lost', actual_contact=False, points=[])
            pairs = []
        elif contact in ('predicted', 'impulse_only', 'overlap_only'):
            # The same manifold contains an upper edge point and a point on
            # the wall, of which only one contributes a physical contact.
            wall = deepcopy(point)
            centre = np.asarray(f.poses[event['actors'][0]][:3]) + [0., 0., .765]
            direction = centre - point['position_world']
            wall['position_world'] = (point['position_world'] + .025*direction/np.linalg.norm(direction)).tolist()
            event['points'].append(wall)
            speculative = point if contact == 'predicted' else wall
            speculative.update(separation_m=.0002, impulse_Ns=[0., 0., 0.])
            if contact == 'impulse_only':
                point['separation_m'] = .0002
            if contact == 'overlap_only':
                point['impulse_Ns'] = [0., 0., 0.]
    if contact == 'no_pairs':
        pairs, events = [], []
    if contact not in ('no_pairs', 'release', 'unsupported'):
        add_support(pairs, events, 'can')
    if contact == 'support_cargo':
        pairs.append(('can', 'robot:/robot1/link7'))
    for i in range(ticks):
        sample = deepcopy(f)
        tick = len(frames)
        sample.t = tick * state.dt
        state.update(sample, row(tick, pairs, [] if contact == 'release' and i else events),
                     decision=decision)
        frames.append(sample)


@pytest.mark.parametrize('release', ['release', 'no_pairs'])
def test_release_does_not_add_forty_ms_to_a_short_lift(release):
    state, frames = lower_into_bag(grocery(1001), 'can', dt=.001)
    hold_aloft(state, frames, 460)
    hold_aloft(state, frames, 40, release)
    report = state.report()
    assert report['item_lift_seconds']['can'] == pytest.approx(.460)
    assert report['longest_lift_seconds'] == pytest.approx(.460)
    assert report['final_lift_seconds'] == 0.
    assert not report['lifted_items']


def test_short_gap_requires_observed_regrasp_and_does_not_extend_terminal_grip():
    scene = grocery(1001)
    state, frames = lower_into_bag(scene, 'can')
    decision_end = frames[-1].t
    hold_aloft(state, frames, 40, decision=False)
    hold_aloft(state, frames, 2, 'release', decision=False)
    hold_aloft(state, frames, 258, decision=False)
    contact = state.report()
    assert contact['item_lift_seconds']['can'] == pytest.approx(3.)
    assert contact['final_lift_seconds'] == pytest.approx(3.)
    trace = Trace(frames, decision_end, state.dt, 'synthetic_fixture')
    assert evaluate(scene, trace, contact)['packed'] == ['can']
    hold_aloft(state, frames, 1, 'release', decision=False)
    result = evaluate(scene, trace, state.report())
    assert not result['lift_verified'] and not result['packed']
    assert result['intact_retained'] == ['can']


@pytest.mark.parametrize('gap,ticks', [('release', 5), ('support_cargo', 1)])
def test_long_gap_or_even_brief_cargo_support_separates_two_lifts(gap, ticks):
    state, frames = lower_into_bag(grocery(1001), 'can')
    hold_aloft(state, frames, 30)
    hold_aloft(state, frames, ticks, gap)
    hold_aloft(state, frames, 20)
    report = state.report()
    assert report['item_lift_seconds']['can'] == pytest.approx(.30)
    assert report['final_lift_seconds'] == pytest.approx(.20)


@pytest.mark.parametrize('kind', ['predicted', 'impulse_only', 'overlap_only'])
def test_only_loaded_or_overlapping_rim_points_establish_a_pinch(kind):
    state, frames = lower_into_bag(grocery(1001), 'can')
    hold_aloft(state, frames, 105, kind)
    report = state.report()
    if kind == 'predicted':
        assert report['longest_lift_seconds'] == 0.
        assert not report['lifted_items'] and not report['item_lift_seconds']
    else:
        assert report['lifted_items'] == ['can']
        assert report['item_lift_seconds']['can'] == pytest.approx(1.05)


@pytest.mark.parametrize('case', [
    'opposed', 'opposed_swapped', 'same_direction', 'speculative',
    'both_deep', 'far_along_edge', 'tall_cargo'])
def test_offset_rim_pinch_accepts_tall_cargo_with_bag_support(case):
    """Two fingertips can press opposite faces at different depths below the rim."""
    scene = grocery(1001)
    cargo = 'milk' if case == 'tall_cargo' else 'can'
    state, frames = lower_into_bag(scene, cargo, dt=.02)
    f = deepcopy(frames[-1])
    bottom = corners(scene.mapping()['bag'], f.poses['bag'])[:, 2].min()
    for name in ('bag', *PANELS, cargo):
        f.poses[name][2] += .097 - bottom
    pairs, events = rim_grip(scene, f)
    panel = pairs[0][0]
    pose = f.poses[panel]
    orient = Rotation.from_quat(np.roll(pose[3:], -1))
    a, b = orient.apply(scene.parameters['rim_edges'][panel])
    along = (b - a) / np.linalg.norm(b - a)
    down = -(a + b) / np.linalg.norm(a + b)
    normal = np.cross(along, down)
    rim = np.asarray(pose[:3]) + (a + b) / 2 + [0., 0., .765]
    depths = (.025, .025) if case == 'both_deep' else (.008, .023)
    if case == 'opposed_swapped':
        depths = depths[::-1]
    offset = .035 if case == 'far_along_edge' else .002
    for i, event in enumerate(events):
        face = normal if i == 0 else -normal
        position = rim + depths[i]*down + i*offset*along + .00075*face
        pressure = -normal if case == 'same_direction' else -face
        point, = event['points']
        point.update(position_world=position.tolist(), normal_world=pressure.tolist(),
                     separation_m=-.0001, impulse_Ns=(.003*pressure).tolist())
    if case == 'speculative':
        events[1]['actual_contact'] = False
        events[1]['points'][0].update(separation_m=.0002, impulse_Ns=[0., 0., 0.])
        pairs.pop()

    # A tall carton can extend above the contact on the outside of the paper.
    add_support(pairs, events, cargo)
    decision_end = frames[-1].t
    for _ in range(150):
        sample = deepcopy(f)
        sample.t = len(frames) * state.dt
        state.update(sample, row(len(frames), pairs, events), decision=False)
        frames.append(sample)
    report = state.report()
    result = evaluate(scene, Trace(frames, decision_end, state.dt, 'synthetic_fixture'), report)
    valid = case in ('opposed', 'opposed_swapped', 'tall_cargo')
    assert report['final_lift_seconds'] == pytest.approx(3. if valid else 0.)
    assert result['intact_retained'] == [cargo]
    assert result['lift_verified'] is valid
    assert result['packed'] == ([cargo] if valid else [])
    assert result['grocery_score']['total'] == (28. if valid else 22.)


def test_empty_bag_lift_cannot_backdate_or_preclude_later_item_credit():
    scene = grocery(1001)
    state, frames = lower_into_bag(scene, 'can', raised=True)
    assert state.report()['entered_through_open_mouth'] == ['can']
    hold_aloft(state, frames, 30)
    report = state.report()
    assert report['final_lift_seconds'] > .5
    assert .3 <= report['item_lift_seconds']['can'] < .5
    decision_end = frames[-1].t
    hold_aloft(state, frames, 300, decision=False)
    report = state.report()
    assert 3.3 <= report['item_lift_seconds']['can'] < report['final_lift_seconds']
    trace = Trace(frames, decision_end, state.dt, 'synthetic_fixture')
    assert evaluate(scene, trace, report)['packed'] == ['can']


def test_volume_inside_outside_and_against_live_gusset():
    scene = grocery(1001)
    sack = SackInterior(scene)
    f = folded_frame(scene, 76.)
    shell = sack.surface(f)
    centre = np.array(f.poses['bag'][:3]) + [0., 0., .05]
    for name in scene.parameters['items']:
        f.poses[name][:3] = centre
        assert sack.volume_fraction(shell, f, name) == 1.
        f.poses[name][:3] = centre + [.25, 0., 0.]
        assert sack.volume_fraction(shell, f, name) == 0.
    # Even a high volume fraction cannot establish a legal top entry.
    f.poses['can'][:3] = centre + [.066, 0., .005]
    assert sack.intersects(sack.paper(f), f, 'can')
    assert .85 < sack.volume_fraction(shell, f, 'can') < 1.
    assert not sack.contains(shell, f, 'can')
    f.poses['can'][0] += .018
    assert .45 < sack.volume_fraction(shell, f, 'can') < .60


@pytest.mark.parametrize('name,angle,tolerance', [
    ('milk', 0., .001), ('can', 0., .006), ('can', 90., .006), ('apple', 0., .012)])
def test_volume_against_analytic_planar_sections(name, angle, tolerance):
    scene = grocery(1001)
    body = scene.mapping()[name]
    if name == 'apple':
        body.parts = body.parts[:1]  # Isolate the sphere for the analytic cap.
    part, = body.parts
    sack = SackInterior(scene)
    f = folded_frame(scene, 90.)
    shell = sack.surface(f)
    cap = np.array(f.poses['bag'][:3]) + [0., 0., scene.parameters['bag_rim_m']]
    orient = Rotation.from_euler('y', angle, degrees=True)
    f.poses[name][3:] = np.roll(orient.as_quat(), 1)
    height = 2 * part.half()[0 if angle else 2]
    for t in np.linspace(0., 1., 41):
        f.poses[name][:3] = cap - orient.apply(part.center) + [0., 0., (.5-t)*height]
        if angle:
            # A cylinder resting on its side has a circular segment below the cap.
            x = 2*t - 1
            expected = .5 + (np.arcsin(x) + x*np.sqrt(1-x*x))/np.pi
        elif part.kind == 'sphere':
            expected = t*t*(3-2*t)
        else:
            expected = t
        fraction = sack.volume_fraction(shell, f, name)
        assert type(fraction) is float and 0. <= fraction <= 1.
        assert fraction == pytest.approx(expected, abs=tolerance)


def test_apple_volume_includes_base_and_counts_overlaps_once():
    scene = grocery(1001)
    body = scene.mapping()['apple']
    sphere, foot = body.parts
    r, = sphere.size
    radius, height = foot.size
    split = foot.center[2] + height/2
    bottom = sphere.center[2] - r
    # The foot covers the entire small spherical cap up to their shared cut.
    assert split-height < bottom < split < sphere.center[2]
    assert radius**2 > r*r - (sphere.center[2]-split)**2

    def volume_below(z):
        h = np.clip(z-bottom, 0., 2*r)
        overlap = split - bottom
        ball = max(0., h*h*(r-h/3) - overlap**2*(r-overlap/3))
        return ball + radius**2*np.clip(z-split+height, 0., height)

    sack = SackInterior(scene)
    duplicate_scene = deepcopy(scene)
    duplicate_scene.mapping()['apple'].parts.append(deepcopy(foot))
    duplicated = SackInterior(duplicate_scene)
    f = folded_frame(scene, 90.)
    shell = sack.surface(f)
    cap = np.array(f.poses['bag'][:3]) + [0., 0., scene.parameters['bag_rim_m']]
    top = sphere.center[2] + r
    for z in [split, *np.linspace(split-height, top, 41)]:
        f.poses['apple'][:3] = cap - [0., 0., z]
        actual = sack.volume_fraction(shell, f, 'apple')
        assert actual == pytest.approx(volume_below(z)/volume_below(top), abs=.015)
        assert duplicated.volume_fraction(shell, f, 'apple') == actual


@pytest.mark.parametrize('degrees,tilt', [(90., 0.), (76., 27.)])
def test_volume_is_repeatable_under_joint_rotation_and_translation(degrees, tilt):
    scene = grocery(1001)
    sack = SackInterior(scene)
    f = folded_frame(scene, degrees)
    f.poses['milk'][:3] = np.array(f.poses['bag'][:3]) + [0., 0., scene.parameters['bag_rim_m']]
    f.poses['milk'][3:] = np.roll(Rotation.from_euler('x', tilt, degrees=True).as_quat(), 1)
    expected = sack.volume_fraction(sack.surface(f), f, 'milk')
    assert .4 < expected < .6
    rot = Rotation.from_euler('xyz', [49., -26., 13.], degrees=True)
    for name in ('bag', *PANELS, 'milk'):
        pose = f.poses[name]
        pose[:3] = rot.apply(pose[:3]) + [.27, -.33, .14]
        q = rot * Rotation.from_quat(np.roll(pose[3:], -1))
        pose[3:] = np.roll(q.as_quat(), 1)
    for instance in (sack, SackInterior(scene)):
        assert instance.volume_fraction(instance.surface(f), f, 'milk') == expected


def move_item(state, frames, name, target, ticks=24):
    """Advance a straight segment in the bag frame."""
    origin = np.asarray(frames[-1].poses['bag'][:3])
    start = np.asarray(frames[-1].poses[name][:3])
    for pos in np.linspace(start, origin+target, ticks+1)[1:]:
        f = deepcopy(frames[-1])
        f.t = len(frames)*state.dt
        f.poses[name][:3] = pos
        state.update(f, row(len(frames)))
        frames.append(f)


def finish_at_rest(state, frames, pairs):
    decision_end = frames[-1].t
    for _ in range(round(3./state.dt)):
        f = deepcopy(frames[-1])
        f.t = len(frames)*state.dt
        state.update(f, row(len(frames), pairs), decision=False)
        frames.append(f)
    trace = Trace(frames, decision_end, state.dt, 'synthetic_fixture')
    return evaluate(state.scene, trace, state.report())


@pytest.mark.parametrize('height,total,native_lift', [
    (.001, 22., False), (.035, 25., False), (.050, 26.29, False),
    (.069, 27.91, False), (.071, 28., True)])
def test_released_can_gets_retention_and_proportional_lift_credit(height, total, native_lift):
    scene = grocery(1001)
    state, frames = lower_into_bag(scene, 'can', dt=.02)
    contact = 'pinch' if height > .001 else 'no_pairs'
    hold_aloft(state, frames, 1, contact, height=height)
    decision_end = frames[-1].t
    hold_aloft(state, frames, 150, contact, height=height, decision=False)
    result = evaluate(scene, Trace(frames, decision_end, state.dt, 'synthetic_fixture'), state.report())
    assert result['intact_retained'] == ['can']
    assert result['packed'] == (['can'] if native_lift else [])
    assert result['lift_verified'] is native_lift
    assert result['grocery_evidence']['retained_fraction'] == {'can': 1.}
    assert result['grocery_score']['total'] == total


@pytest.mark.parametrize('gap', ['release', 'support_cargo', 'overlap_only'])
def test_one_missing_contact_sample_costs_only_its_share_of_a_half_second_lift(gap):
    state, frames = lower_into_bag(grocery(1001), 'can')
    hold_aloft(state, frames, 25)
    hold_aloft(state, frames, 1, gap)
    hold_aloft(state, frames, 24)
    hold_aloft(state, frames, 1, 'release', height=.001)
    result = finish_at_rest(state, frames, [('can', 'bag')])
    assert result['grocery_evidence']['lift_fraction'] == {'can': .98}
    assert result['grocery_score']['total'] == 27.88
    assert not result['lift_verified']


def test_lost_item_keeps_only_entry_even_after_verified_lift():
    state, frames = lower_into_bag(grocery(1001), 'can', dt=.02)
    hold_aloft(state, frames, 60, height=.08)
    assert state.report()['lifted_items'] == ['can']
    # Leave through the top and fall to the table beside the raised bag.
    move_item(state, frames, 'can', [.012, .006, .165])
    move_item(state, frames, 'can', [-.15, .006, .165])
    move_item(state, frames, 'can', [-.15, .006, -.051])
    result = finish_at_rest(state, frames, [('can', 'table')])
    assert not result['intact_retained'] and not result['packed']
    assert result['grocery_evidence']['entered'] == ['can']
    assert not result['grocery_evidence']['retained_fraction']
    assert result['grocery_score']['total'] == 16.


@pytest.mark.parametrize('base,tilt,top', [('pasta', 90., 'milk'), ('can', 0., 'pasta')])
def test_small_protrusion_preserves_retention_and_large_one_reduces_it(base, tilt, top):
    scene = grocery(1001)
    state, frames = lower_into_bag(scene, base, dt=.02, tilt=tilt)
    f = frames[-1]
    start = np.asarray(f.poses[top][:3])-f.poses['bag'][:3]
    move_item(state, frames, top, [*start[:2], .18])
    move_item(state, frames, top, [.012, .006, .18])
    support = corners(scene.mapping()[base], f.poses[base])[:, 2].max() - f.poses['bag'][2]
    height = scene.mapping()[top].parts[0].half()[2]
    move_item(state, frames, top, [.012, .006, support+height])
    protrusion = support + 2*height - mouth(scene, f)[:, 2].max()
    result = finish_at_rest(state, frames, [(base, 'bag'), (top, base)])
    assert result['intact_retained'] == [base]
    fractions = result['grocery_evidence']['retained_fraction']
    assert fractions[base] == 1.
    if base == 'pasta':
        assert .004 < protrusion < .012 and .85 < fractions[top] < .95
        assert result['grocery_score']['total'] == 34.
    else:
        assert .035 < protrusion < .045 and .5 < fractions[top] < .6
        assert result['grocery_score']['total'] == pytest.approx(28 + 24*(fractions[top]-.5), abs=.005)


@pytest.mark.parametrize('x,deep,total', [(.057, False, 22.), (.066, True, 16.)])
def test_light_gusset_contact_is_forgiven_but_deep_piercing_cancels_retention(x, deep, total):
    scene = grocery(1001)
    state, frames = lower_into_bag(scene, 'can', dt=.02)
    move_item(state, frames, 'can', [x, 0., .055])
    f = frames[-1]
    sack = state.sack_interior
    paper = sack.paper(f)
    assert sack.volume_fraction(sack.surface(f), f, 'can') > .9
    assert sack.intersects(paper, f, 'can')
    assert sack.intersects(paper, f, 'can', tolerance=.004) is deep
    result = finish_at_rest(state, frames, [('can', 'paper_right')])
    assert result['grocery_evidence']['entered'] == ['can']
    assert not result['intact_retained']
    assert result['grocery_score']['total'] == total


def test_side_entry_through_glued_wall_cannot_earn_even_partial_credit():
    scene = grocery(1001)
    state, frames = lower_into_bag(scene, 'can', dt=.02, xy=(-.15, .006))
    move_item(state, frames, 'can', [.012, .006, .031])
    sack = state.sack_interior
    assert any(sack.intersects(sack.paper(f), f, 'can', tolerance=.004) for f in frames)
    assert sack.volume_fraction(sack.surface(frames[-1]), frames[-1], 'can') == 1.
    result = finish_at_rest(state, frames, [('can', 'bag')])
    assert not result['grocery_evidence']['entered']
    assert not result['grocery_evidence']['retained_fraction']
    assert result['grocery_score']['total'] == 10.


@pytest.mark.parametrize('spill', [False, True])
def test_tilt_checks_actual_loss_and_restarts_release_window(spill):
    state, frames = lower_into_bag(grocery(1001), 'can', dt=.01)
    upright = frames[-1]
    for _ in range(50):
        state.update(upright, row(state.count))
    progress = state.packing
    assert progress.report()['released_in_bag'] == ['can']
    tilted = deepcopy(upright)
    rot = Rotation.from_euler('x', 46., degrees=True)
    for name in ('bag', *PANELS, 'can'):
        pose = tilted.poses[name]
        pose[:3] = rot.apply(pose[:3]) + [0., 0., .15]
        q = rot * Rotation.from_quat(np.roll(pose[3:], -1))
        pose[3:] = np.roll(q.as_quat(), 1)
    if spill:
        tilted.poses['can'][:3] += rot.apply([0., 0., .20])
    state.update(tilted, row(state.count))
    assert ('can' in progress.inside) == (not spill)
    assert not progress.report()['released_in_bag']
    # Returning directly to the same pose cannot replace a valid re-entry.
    for _ in range(49):
        state.update(upright, row(state.count))
    assert not progress.report()['released_in_bag']
    state.update(upright, row(state.count))
    assert progress.report()['released_in_bag'] == ([] if spill else ['can'])


@pytest.mark.parametrize('mode', ['drop', 'unhandled', 'late', 'no_load', 'reversal', 'after_submit'])
def test_parcel_can_open_the_bag_only_after_a_recent_pickup(monkeypatch, mode):
    from agentbenchmark import kraft_bag
    scene = grocery(1001)
    state = HouseholdState(scene, .01)
    # The load hits the paper before the gussets expand. The can's lower
    # edge has already passed the highest rim point when the gap reaches 43 mm.
    gaps = [.025, .025, .025, .024, .030, .029 if mode == 'reversal' else .037, .048]
    monkeypatch.setattr(kraft_bag, 'opening_depth',
                        lambda *args: gaps[state.count] if state.count < len(gaps) else .12)
    frames = [frame(scene)]
    state.update(frames[0], row(0))
    for tick, z in enumerate([.19, .17, .14, .13, .12, .115, .10, .085, .05, .031], 1):
        f = folded_frame(scene, 90., tick*.01)
        f.poses['can'][:3] = np.asarray(f.poses['bag'][:3]) + [0.,0.,z]
        pairs = grip('can') if tick == 1 and mode != 'unhandled' else []
        events = []
        if tick == 3:
            if mode == 'late':
                state.last_item_contact['can'] = -100
            events.append(dict(actors=['paper_front', 'can'], actual_contact=True,
                               event='found', points=[dict(impulse_Ns=[0.,0.,0. if mode=='no_load' else .02])]))
        state.update(f, row(tick, pairs, events), decision=mode!='after_submit' or tick < 3)
        frames.append(f)
    assert state.opened_by_hand == (mode == 'drop')
    assert bool(state.indirect_openings) == (mode == 'drop')
    if mode == 'drop':
        assert state.indirect_openings == [dict(item='can', tick=6, impact_tick=3)]
        assert finish_at_rest(state, frames, [('can','bag')])['grocery_score']['total'] == 22.


@pytest.mark.parametrize('mode', ['stack', 'rim_only', 'no_force', 'external', 'hand', 'moving'])
def test_supported_partial_load_uses_release_volume_and_measured_forces(mode):
    scene = grocery(1001)
    state, frames = lower_into_bag(scene, 'milk', dt=.02, angle=90.)
    move_item(state, frames, 'can', [-.20, 0., .20])
    move_item(state, frames, 'can', [.012, .006, .20])
    rim = mouth(scene, frames[-1])[:,2].max()
    z = rim + (.022 if mode == 'rim_only' else .002)
    move_item(state, frames, 'can', [.012, .006, z])
    decision_end = frames[-1].t
    pairs, events = [], []
    add_support(pairs, events, 'milk', .04)
    pairs.append(('can', 'milk'))
    if mode != 'no_force':
        events.append(dict(actors=['can','milk'], actual_contact=True,
                           event='persists', points=[dict(impulse_Ns=[0.,0.,.01])]))
    if mode == 'external':
        events.append(dict(actors=['milk','table'], actual_contact=True,
                           event='persists', points=[dict(impulse_Ns=[0.,0.,.01])]))
    if mode == 'hand':
        pairs.extend(grip('can'))
    for i in range(150):
        f = deepcopy(frames[-1])
        if mode == 'moving' and i >= 130:
            f.poses['can'][0] += .0006
        f.t = len(frames)*state.dt
        state.update(f, row(len(frames), pairs, events), decision=False)
        frames.append(f)
    tr = Trace(frames, decision_end, state.dt, 'synthetic_fixture')
    result = evaluate(scene, tr, state.report())
    evidence = result['grocery_evidence']
    if mode == 'stack':
        assert evidence['supported_partial'] == ['can']
        assert .40 <= evidence['retained_fraction']['can'] < .50
        assert result['grocery_score']['total'] == 34.
    else:
        assert 'can' not in evidence['entered']


def test_gripper_still_holding_a_fully_inserted_item_prevents_retention_credit():
    state, frames = lower_into_bag(grocery(1001), 'can', dt=.02)
    result = finish_at_rest(state, frames, grip('can'))
    assert result['grocery_evidence']['entered'] == ['can']
    assert not result['grocery_evidence']['retained_fraction']
    assert result['grocery_score']['total'] == 16.


@pytest.mark.parametrize('crossing_tick,total', [(35, 22.), (36, 10.)])
def test_last_drop_can_finish_only_within_the_terminal_grace_period(crossing_tick, total):
    scene = grocery(1001)
    state = HouseholdState(scene, .01)
    frames = [frame(scene)]
    state.update(frames[0], row(0))
    opened = folded_frame(scene, 76.)
    origin = np.asarray(opened.poses['bag'][:3])
    centre = mouth(scene, opened)[:, 2].mean()
    # Release above the cap at submit. Cross its central vertex exactly
    # 350 or 360 ms later with identical descent and final resting pose.
    for tick in range(301):
        f = deepcopy(opened)
        f.t = len(frames)*state.dt
        z = max(.031, centre + .001*(crossing_tick-tick-.5))
        f.poses['can'][:3] = origin + [0., 0., z]
        pairs = [('paper_front', 'robot:/robot0/link7')] if tick == 0 else []
        state.update(f, row(len(frames), pairs), decision=tick == 0)
        frames.append(f)
    result = evaluate(scene, Trace(frames, state.dt, state.dt, 'synthetic_fixture'), state.report())
    assert not result['intact_retained']
    assert result['grocery_score']['total'] == total


@pytest.mark.parametrize('contact', ['unsupported', 'support_cargo', 'overlap_only'])
def test_height_alone_never_earns_lift_credit(contact):
    state, frames = lower_into_bag(grocery(1001), 'can', dt=.02)
    hold_aloft(state, frames, 30, contact)
    assert not state.report()['packing_progress']['supported_lift_fraction'].get('can', 0.)


def test_support_follows_net_vertical_impulses_through_stacked_items():
    from agentbenchmark.grocery_progress import supported_items, vertical_impulses

    def event(a, b, z):
        return dict(actors=[a, b], event='persists', actual_contact=True,
                    points=[dict(impulse_Ns=[0., 0., z])])

    events = [event('bag', 'can', -.012), event('eggs', 'can', .004),
              event('paper_right', 'apple', -.003), event('milk', 'table', .005),
              dict(event('pasta', 'bag', .005), actual_contact=False)]
    items = {'can', 'eggs', 'apple', 'milk', 'pasta'}
    assert supported_items(vertical_impulses(events, items)) == {'can', 'eggs', 'apple'}
    events.append(event('bag', 'can', .012))
    assert supported_items(vertical_impulses(events, items)) == {'apple'}


def test_load_window_drops_expired_impulses():
    state, _ = lower_into_bag(grocery(1001), 'can', dt=.02)
    packing = state.packing
    events = []
    add_support([], events, 'can')
    packing._weigh({'can'}, .5, events)
    for _ in range(packing.hold_ticks - 1):
        packing._weigh({'can'}, .5, [])
    assert packing.best['can'] == pytest.approx(.5)
    packing._weigh({'can'}, 1., [])
    assert packing.best['can'] == pytest.approx(.5)


@pytest.mark.parametrize('fresh', [0, 1, 2])
def test_sleeping_pad_pairs_do_not_repeat_previous_impulses(fresh):
    state, frames = lower_into_bag(grocery(1001), 'can', dt=.02)
    hold_aloft(state, frames, 1)
    for _ in range(24):
        f = deepcopy(frames[-1])
        f.t = len(frames) * state.dt
        # PhysX can keep a touching pair without a new impulse in this substep.
        pairs, pads = rim_grip(state.scene, f)
        events = pads[:fresh]
        for event, force in zip(events, (.001, -.001)):
            event['points'][0]['impulse_Ns'] = [force, 0., 0.]
        add_support(pairs, events, 'can')
        state.update(f, row(len(frames), pairs, events))
        frames.append(f)
    fraction = state.report()['packing_progress']['supported_lift_fraction']
    assert fraction['can'] == pytest.approx(1. if fresh == 2 else 1/25)


def test_measured_forces_must_belong_to_the_grip_that_passed_geometry():
    state, frames = lower_into_bag(grocery(1001), 'can', dt=.02)
    hold_aloft(state, frames, 1, 'no_pairs')
    f = deepcopy(frames[-1])
    f.t = len(frames) * state.dt
    pairs, pads = rim_grip(state.scene, f)
    for pad, sign in zip(pads, (-1, 1)):
        # The unloaded tips overlap at the rim. Both loads are far apart.
        pt, = pad['points']
        pt.update(impulse_Ns=[0., 0., 0.], separation_m=-.0001)
        xyz = np.asarray(pt['position_world']) + [sign*.025, 0., 0.]
        pad['points'].append(dict(position_world=xyz.tolist(), impulse_Ns=[0., .001*sign, 0.]))
    add_support(pairs, pads, 'can')
    state.update(f, row(len(frames), pairs, pads))
    assert not state.report()['packing_progress']['supported_lift_fraction']['can']


def test_external_load_propagates_only_to_the_stack_it_supports():
    from agentbenchmark.grocery_progress import supported_items

    loads = {'milk': {'table': .040, 'can': -.010},
             'can': {'milk': .010, 'bag': .010, 'eggs': -.005},
             'eggs': {'can': .005}, 'apple': {'paper_back': .010}}
    assert supported_items(loads) == {'apple'}
    loads['milk']['bag'] = loads['milk'].pop('table')
    assert supported_items(loads) == set(loads)


def test_bag_resting_on_an_outside_parcel_cannot_claim_a_lift():
    state, _ = lower_into_bag(grocery(1001), 'can', dt=.02)
    packing = state.packing
    events = []
    add_support([], events, 'can')
    add_support([], events, 'milk', impulse=-.015)  # Milk underneath pushes the floor up.
    for _ in range(packing.hold_ticks):
        packing._weigh({'can'}, 1., events)
    assert packing.best['can'] == 0.
    for _ in range(packing.hold_ticks):
        packing._weigh({'can'}, 1., events[:1])
    assert packing.best['can'] == 1.


def test_provisional_lift_is_separate_and_cannot_survive_a_spill():
    state, _ = lower_into_bag(grocery(1001), 'can', dt=.02)
    packing = state.packing
    packing.partial.add('milk')
    events = []
    add_support([], events, 'can', impulse=.02)
    events.append(dict(actors=['milk','can'], event='persists', actual_contact=True,
                       points=[dict(impulse_Ns=[0.,0.,.01])]))
    for _ in range(packing.hold_ticks):
        packing._weigh({'milk', 'can'}, 1., events, stacked=True)
    report = packing.report()
    assert report['partial_lift_fraction'] == {'milk': 1.}
    assert not report['supported_lift_fraction']
    packing._leave('milk')
    assert not packing.report()['partial_lift_fraction']


def test_later_entry_does_not_turn_past_external_support_into_bag_support():
    state, _ = lower_into_bag(grocery(1001), 'can', dt=.02)
    packing = state.packing
    outside = dict(actors=['can', 'milk'], event='persists', actual_contact=True,
                   points=[dict(impulse_Ns=[0., 0., .005])])
    floor = []
    add_support([], floor, 'milk')
    packing._weigh({'can'}, 1., [outside])
    packing._weigh({'can', 'milk'}, 1., floor)
    assert packing.best['can'] == 0.
    # Once both parcels are inside, the same stack must earn credit.
    for _ in range(packing.hold_ticks):
        packing._weigh({'can', 'milk'}, 1., [outside, *floor])
    assert packing.best['can'] == packing.best['milk'] == 1.
