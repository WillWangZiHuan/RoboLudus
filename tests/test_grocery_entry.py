"""Top entry, transient contacts and reopening on the articulated paper sack."""
from copy import deepcopy

import numpy as np
import pytest

from agentbenchmark.geometry import corners, quat
from agentbenchmark.household_evaluation import HouseholdState, local
from agentbenchmark.household_scenes import build
from agentbenchmark.kraft_bag import mouth, within_mouth
from test_fold_flat_sack import OPEN_DEG, folded_frame
from test_folded_grocery_contacts import finish_at_rest, lower_into_bag, move_item
from test_household import frame, rim_grip, row


@pytest.mark.parametrize('path', ['through', 'side', 'touch_only', 'no_finger'])
def test_tilted_carton_must_finish_a_top_entry_without_crossing_the_wall(path):
    scene = build('grocery', 1001)
    state = HouseholdState(scene, .004)
    state.update(frame(scene), row(0))
    opened = folded_frame(scene, OPEN_DEG)
    rim = mouth(scene, opened)
    origin = np.asarray(opened.poses['bag'][:3])
    sack = state.sack_interior
    n = len(sack.faces)
    cap = sack.surface(opened)[n:n+len(sack.rim)]
    orientation = quat([1., 0., 0.], np.deg2rad(-30.))
    crossed = pierced = overhang = False
    previous_bottom = np.inf
    for tick, z in enumerate(np.linspace(.19, .052, 139), 1):
        f = deepcopy(opened)
        f.t = tick*state.dt
        y = np.interp(z, [.11, .16], [.008, .043])
        if path == 'side' and z < .154:
            # Divert the carton through the side after it has touched the cap.
            y = np.interp(z, [.052, .095, .130, .154], [.008, .10, .10, .043])
        f.poses['milk'] = [*(origin + [0., y, z]), *orientation]
        pts = local(f, 'bag', corners(scene.mapping()['milk'], f.poses['milk']))
        bottom = pts[:, 2].min()
        if previous_bottom > rim[:, 2].max() >= bottom:
            # The high end can project beyond the rim before it passes inside.
            overhang = not within_mouth(pts[:, :2], rim[:, :2])
        previous_bottom = bottom
        touch = tick == 1 and path != 'no_finger'
        state.update(f, row(tick, [('paper_front', 'robot:/robot0/link7')] if touch else []))
        crossed |= sack.intersects(cap, f, 'milk')
        pierced |= sack.intersects(sack.paper(f), f, 'milk')
        if path == 'touch_only' and z < .139:
            break
    assert overhang and crossed
    assert bool(pierced) == (path == 'side')
    assert sack.contains(sack.surface(f), f, 'milk') == (path != 'touch_only')
    assert state.entered == state.ever_entered == ({'milk'} if path == 'through' else set())
    if path == 'through':
        outside = deepcopy(f)
        outside.t += state.dt
        outside.poses['milk'][2] += .20
        state.update(outside, row(tick+1))
        assert state.report()['entered_through_open_mouth'] == []
        assert state.report()['ever_entered_through_open_mouth'] == ['milk']


def test_finger_on_facet_meeting_top_corner_can_pinch_the_edge():
    scene=build('grocery');state=HouseholdState(scene,.004);f=frame(scene,0)
    name,edge=next((n,v) for n,v in state.sack_interior.grip_edges.items() if len(v)==1)
    pos=np.array(f.poses[name][:3])+edge[0]+[0,0,.765]
    pairs=[(name,'robot:/robot0/link'+str(i)) for i in (7,8)]
    events=[dict(event='found',actors=p,colliders=[f'/World/SteadyPlay/{name}/shape_0',p[1]+'/pad'],actual_contact=True,
                 points=[{'position_world':pos.tolist()}]) for p in pairs]
    state.update(f,row(0,pairs,events))
    assert state.last_grasp['bag']==0 and not state.wall_contacts


def test_hand_opened_audit_latches_after_release_without_awarding_entry():
    scene=build('grocery');state=HouseholdState(scene,.004)
    state.update(frame(scene,0),row(0))
    opened=folded_frame(scene, OPEN_DEG, .004)
    name=next(iter(scene.parameters['rim_edges']))
    state.update(opened,row(1,[('robot:/robot1/link7',name)]))
    state.update(frame(scene,.008),row(2))
    report=state.report()
    assert not state.opened_by_hand and report['hand_opened']
    assert not report['entered_through_open_mouth'] and report['final_lift_seconds']==0


def test_touching_an_already_open_rim_cannot_earn_opening_credit(monkeypatch):
    from agentbenchmark import kraft_bag
    scene=build('grocery');state=HouseholdState(scene,.004)
    gaps=iter([.022,.0463,.0465,.0468])
    monkeypatch.setattr(kraft_bag,'opening_depth',lambda rim,width:next(gaps))
    paper=scene.parameters['rim_nodes'][0][0]
    for tick in range(4):
        state.update(frame(scene,tick*.004),row(tick,[] if tick<2 else [(paper,'robot:/robot1/link7')]))
    assert not state.opened_by_hand and not state.report()['hand_opened']


@pytest.mark.parametrize('substeps',[2,4])
def test_inner_contacts_keep_transient_depth_and_count_physical_duration(substeps):
    from agentbenchmark.household_evaluation import timed_report,update_contact_record
    scene=build('grocery');dt=.004/substeps;state=HouseholdState(scene,dt)
    initial=frame(scene,0);update_contact_record(state,initial,row(0),True,substeps)
    top=max(corners(scene.mapping()['eggs'],initial.poses['eggs'])[:,2])+.765
    pair=['eggs','robot:/robot0/link7']
    event={'actual_contact':True,'actors':pair,'points':[{'position_world':[0,0,top],
           'normal_world':[0,0,1],'impulse_Ns':[0,0,.004],'separation_m':-.0013}]}
    for tick in range(1,32):
        f=frame(scene,tick*.004)
        contact=row(tick)
        # Start midway through the first 4 ms tick and stop midway through
        # the last. Thirty control intervals of contact are exactly 120 ms.
        samples=[];events=[]
        for index in range(substeps):
            n=substeps*(tick-1)+index+1
            touching=1<n<=30*substeps+1
            if touching:events.append(event)
            sample={'time_s':n*dt,'event_end':len(events),'pairs':[pair] if touching else []}
            if index<substeps-1:sample['poses']=f.poses
            samples.append(sample)
        contact.update(events=events,pairs=samples[-1]['pairs'],substeps=samples)
        update_contact_record(state,f,contact,True,substeps)
        if tick==30:assert not state.egg_broken
    report=timed_report(state,substeps)
    assert report['egg_broken'] and report['contact_pair_ticks']['eggs|robot:/robot0/link7']==30*substeps
    assert report['physics_samples']==31*substeps+1 and report['frames']==32
    assert report['elapsed_physics_s']==pytest.approx(31*.004)
    assert contact['events'][0]['points'][0]['separation_m']==-.0013 and not contact['pairs']
    malformed={**contact,'substeps':contact['substeps'][:1]}
    with pytest.raises(ValueError,match='Missing physics substeps'):
        update_contact_record(state,f,malformed,True,substeps)
    duplicate={**contact,'substeps':[contact['substeps'][1],*contact['substeps'][1:]]}
    with pytest.raises(ValueError,match='clock or event offsets'):
        update_contact_record(state,f,duplicate,True,substeps)


@pytest.mark.parametrize('side,occupied,should_count', [
    ('same', False, True), ('other', False, False), ('same', True, False),
    ('base', False, False), ('palm', False, False)])
def test_only_rim_gripping_fingers_can_touch_empty_paper_below_the_rim(side, occupied, should_count):
    scene = build('grocery')
    state = HouseholdState(scene, .004)
    f = folded_frame(scene, OPEN_DEG)
    for name in ('bag', *scene.parameters['paper_facets']):
        f.poses[name][2] += .081
    pairs, events = rim_grip(scene, f)
    actor = events[0]['actors'][0]
    point = np.array(events[0]['points'][0]['position_world'])
    direction = f.poses[actor][:3] + np.array([0., 0., .765]) - point
    point += .025 * direction / np.linalg.norm(direction)
    if occupied:
        f.poses['milk'][:3] = f.poses['bag'][:3] + np.array([0., 0., .047])
    if side == 'same':
        events[1]['points'].append(dict(position_world=point.tolist()))
    else:
        finger = {'other': 'robot:/robot1/link8', 'palm': 'robot:/robot0/link6'}.get(side, 'robot:/robot0/link8')
        if side == 'base':
            actor = 'bag'
            point = f.poses['bag'][:3] + np.array([0., 0., .765])
        pairs.append((actor, finger))
        events.append(dict(event='persists', actors=[actor, finger],
                           colliders=[f'/World/SteadyPlay/{actor}/shape_0', finger+'/pad'],
                           actual_contact=True, points=[dict(position_world=point.tolist())]))
    state.update(f, row(0, pairs, events))
    assert (state.lift_run > 0) == should_count


@pytest.mark.parametrize('x,strict,total', [(.048, True, 22.), (.051, False, 22.), (.054, False, 10.)])
def test_rim_graze_and_deep_penetration_on_otherwise_identical_descents(x, strict, total):
    scene = build('grocery', 1001)
    state, frames = lower_into_bag(scene, 'can', xy=(x, 0.), dt=.02)
    sack = state.sack_interior
    assert any(sack.intersects(sack.paper(f), f, 'can', tolerance=0.) for f in frames)
    assert sack.contains(sack.surface(frames[-1]), frames[-1], 'can')
    assert ('can' in state.ever_entered) is strict
    result = finish_at_rest(state, frames, [('can', 'bag')])
    assert result['grocery_score']['total'] == total


@pytest.mark.parametrize('x,clear', [(.088, False), (.113, False), (.115, True)])
def test_previous_entry_expires_only_once_the_item_clears_the_shell(x, clear):
    scene = build('grocery', 1001)
    state, frames = lower_into_bag(scene, 'can', dt=.02)
    assert state.entered == {'can'}
    move_item(state, frames, 'can', [x, .006, .031])
    f = frames[-1]
    sack = state.sack_interior
    surface = sack.surface(f)
    assert not sack.contains(surface, f, 'can')
    assert sack.fully_outside(surface, sack.paper(f), f, 'can') is clear
    assert ('can' in state.entered) is not clear
    assert state.ever_entered == {'can'}


@pytest.mark.parametrize('over_rim', [False, True])
def test_escaped_can_needs_another_legal_top_entry(over_rim):
    scene = build('grocery', 1001)
    state, frames = lower_into_bag(scene, 'can', dt=.02)
    move_item(state, frames, 'can', [.15, .006, .031])
    assert state.ever_entered == {'can'} and not state.entered
    if over_rim:
        move_item(state, frames, 'can', [.15, .006, .18])
        move_item(state, frames, 'can', [.012, .006, .18])
    move_item(state, frames, 'can', [.012, .006, .031])
    result = finish_at_rest(state, frames, [('can', 'bag')])
    assert result['intact_retained'] == (['can'] if over_rim else [])
    assert result['grocery_score']['total'] == (22. if over_rim else 16.)
