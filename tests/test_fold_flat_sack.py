"""Geometry and replay controls for task 07. Synthetic poses do not certify a robot run."""
from copy import deepcopy
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agentbenchmark.folding_sack import FOLDED_DEG, PANELS, PLINTH, VERSION, fold_vertices
from agentbenchmark.geometry import corners, quat, rotation
from agentbenchmark.evaluation import Trace
from agentbenchmark.household_evaluation import HouseholdState, evaluate
from agentbenchmark.household_scenes import grocery
from agentbenchmark.initialization import setup_failures
from agentbenchmark.kraft_bag import SackInterior, mouth, opening_depth
from scripts.check_seeded_layouts import authored_layout_digest
from test_household import frame, grip, loaded_rim_grip, row, rim_grip


OPEN_DEG = 76.  # Stable unloaded opening. The paper can flex farther under load.
# Millimetres from the centre of the inside floor in insertion order.
# The apple is lower than the can so its curved top bears no load.
PACKING_MM = {'can': (-18, -25.5, 29), 'apple': (39, -25.5, 25),
              'milk': (-38, 41, 45), 'pasta': (26, 41, 45), 'eggs': (-6, -25.5, 76.5)}


def folded_frame(scene, angle, t=0.):
    # A rigid transform per facet, with no change in the lengths of any edges.
    f = frame(scene, t)
    src, dst = fold_vertices(FOLDED_DEG), fold_vertices(angle)
    for name, indices in PANELS.items():
        a, b = src[list(indices)], dst[list(indices)]
        r, _ = Rotation.align_vectors(b-b.mean(0), a-a.mean(0))
        np.testing.assert_allclose(r.apply(a-a.mean(0)), b-b.mean(0), atol=1e-9, rtol=0.)
        f.poses[name] = [*(b.mean(0) + f.poses['bag'][:3]), *np.roll(r.as_quat(), 1)]
    return f


def test_grocery_scene_and_score_protocol_match_the_published_task():
    from agentbenchmark.grocery_rules import VERSION as rubric
    root = Path(__file__).resolve().parents[1] / 'configs/p1'
    task, = (t for t in json.loads((root/'manifest.json').read_text()) if t['task'] == 'grocery')
    published = json.loads((root/'grocery.json').read_text())
    assert task['seed'] == published['parameters']['seed'] == 1001
    scene = grocery(task['seed'])
    p = scene.parameters
    assert p['layout_version'] == VERSION
    assert p['score_protocol'] == rubric
    assert p['items'] == ['milk', 'can', 'pasta', 'apple', 'eggs']
    assert p['physics_substeps_per_control_tick'] == 4
    assert p['paper_solver_iterations'] == [255, 64]
    assert (p['lift_height_m'], p['lift_hold_s'], p['maximum_tilt_degrees']) == (.070, 1., 20.)
    assert (p['egg_impact_Ns'], p['egg_crush_force_N'], p['egg_crush_duration_s']) == (.12, 1.2, .12)
    assert authored_layout_digest(published).hex() == task['layout_sha256']
    assert authored_layout_digest(scene.to_dict()).hex() == task['layout_sha256']


def test_finger_slot_is_real_and_unfolded_or_crushed_starts_are_rejected():
    s = grocery(1001)
    f = frame(s)
    rim = mouth(s, f)
    assert not setup_failures(s, f)
    assert FOLDED_DEG == 24. and PLINTH == .038
    assert .088 < rim[:, 2].max() < .090
    assert .068 < rim[:, 2].min() < .069
    assert .048 < rim[2, 0] - rim[5, 0] < .049
    assert .039 < np.ptp(rim[:, 1]) < .040
    assert opening_depth(rim, s.parameters['bag_inner_xy_m'][0]) < s.parameters['minimum_open_gap_m']
    # A central vertical approach clears all moving panels, even conservatively
    # projecting their actual prism vertices into the table plane.
    for name in PANELS:
        xy = corners(s.mapping()[name])[:, :2] - s.mapping()['bag'].position[:2]
        assert np.any((xy.min(0) >= [.023, .019]) | (xy.max(0) <= [-.023, -.019]))
    opened = folded_frame(s, OPEN_DEG)
    assert setup_failures(s, opened)
    open_rim = mouth(s, opened)
    assert open_rim[2, 0] - open_rim[5, 0] > .140
    assert np.ptp(open_rim[:, 1]) > .135
    assert opening_depth(open_rim, s.parameters['bag_inner_xy_m'][0]) > .120
    f.poses['paper_front'][2] -= .014
    assert setup_failures(s, f)


@pytest.mark.parametrize('degrees', [FOLDED_DEG, 26., 27., 40., 65., 72., OPEN_DEG, 90.])
def test_fold_keeps_all_hinges_sealed_and_in_range(degrees):
    s = grocery(1001)
    f = folded_frame(s, degrees)
    assert len(s.joints) == 12
    for j in s.joints:
        a, b = f.poses[j['parent']], f.poses[j['body']]
        ra, rb = rotation(a[3:]), rotation(b[3:])
        axis = rotation(j['frame_q'])[:, 0]
        np.testing.assert_allclose(ra @ axis, rb @ axis, atol=1e-9, rtol=0.)
        np.testing.assert_allclose(a[:3]+ra@j['parent_anchor'], b[:3]+rb@j['local_anchor'],
                                   atol=1e-9, rtol=0.)
        angle = np.rad2deg(Rotation.from_matrix(ra.T@rb).as_rotvec() @ axis)
        assert j['limits_deg'][0] - 1e-5 <= angle <= j['limits_deg'][1] + 1e-5
    # Verify the actual seam endpoints before the surface reducer averages
    # coincident vertices. Include all four walls bonded to the floor.
    expected = fold_vertices(degrees)
    origin = np.asarray(f.poses['bag'][:3])
    for name, indices in PANELS.items():
        pose = f.poses[name]
        actual = np.asarray(s.parameters['paper_facets'][name]) @ rotation(pose[3:]).T
        np.testing.assert_allclose(actual + (pose[:3] - origin), expected[list(indices)],
                                   atol=1e-9, rtol=0.)
    base, *walls = s.mapping()['bag'].parts
    assert base.size == (.176, .140, .002) and len(walls) == 4
    for i, (part, wall) in enumerate(zip(walls, s.parameters['glued_base_walls'], strict=True)):
        lower, upper = np.asarray(wall[:2]), np.asarray(wall[2:][::-1])
        np.testing.assert_allclose(upper, expected[[i, (i+1) % 4]], atol=1e-9, rtol=0.)
        np.testing.assert_allclose(lower[:, 2], s.parameters['bag_floor_m'], atol=1e-9, rtol=0.)
        np.testing.assert_allclose(part.center, np.mean(wall, axis=0), atol=1e-9, rtol=0.)
        assert part.size[2] == PLINTH and part.size[i % 2] == base.size[i % 2]
    interior = SackInterior(s)
    triangles = interior.surface(f)
    # Every directed edge in the closed surface has exactly one opposite.
    edges = [(tuple(a),tuple(b)) for face in triangles for a,b in zip(face,np.roll(face,-1,axis=0))]
    assert len(set(edges)) == len(edges)
    assert set(edges) == {(b,a) for a,b in edges}
    assert np.linalg.det(triangles).sum() > 0.


def test_unfolding_energy_has_a_barrier_and_an_open_rest():
    s = grocery(1001)
    energy = []
    angles = np.arange(FOLDED_DEG, 90.1, .5)
    for angle in angles:
        points = fold_vertices(angle)
        gravity = sum(9.81*s.mapping()[n].mass_properties()[0]*points[list(ids),2].mean()
                      for n,ids in PANELS.items())
        elastic = sum(.5*j['spring_Nm_per_rad']*np.deg2rad(j['rest_deg']-angle+FOLDED_DEG)**2
                      for j in s.joints)
        energy.append(gravity+elastic)
    peak = int(np.argmax(energy))
    rest = int(np.argmin(energy))
    assert 26. <= angles[peak] <= 28.
    assert 1e-6 < energy[peak] - energy[0] < 2e-5
    assert abs(angles[rest] - OPEN_DEG) <= 1.
    assert energy[rest] < energy[0] - 1e-4
    assert (np.diff(energy[:peak+1])>0).all() and (np.diff(energy[peak:rest+1])<0).all()
    assert (np.diff(energy[rest:])>0).all()


def assert_clear_descent(shell, f, name, destination):
    """Sweep a vertical entry with 1 mm clearance from the paper midsurface."""
    paper = shell.paper(f)
    start = destination.copy()
    start[2] = f.poses['bag'][2] + .20
    for point in np.linspace(start, destination, 48):
        # The usual replay tolerance permits small contact penetrations.
        # Check an enlarged solid here to guarantee actual route clearance.
        f.poses[name][:3] = point
        assert not shell.intersects(paper, f, name, tolerance=-.001)
    surface = shell.surface(f)
    assert shell.contains(surface, f, name)
    assert shell.volume_fraction(surface, f, name) == 1.


@pytest.mark.parametrize('name', ['milk', 'can', 'apple', 'pasta', 'eggs'])
def test_every_item_fits_with_lateral_error_but_only_after_hand_opening(name):
    s = grocery(1001)
    shell = SackInterior(s)
    folded, opened = frame(s), folded_frame(s, OPEN_DEG)
    origin = np.array(folded.poses['bag'][:3])
    bottom = corners(s.mapping()[name], [0, 0, 0, 1, 0, 0, 0])[:, 2].min()
    for x, y in itertools.product((-.012, 0., .012), repeat=2):
        destination = origin + [x, y, s.parameters['bag_floor_m'] - bottom]
        # At the same lateral offsets the original crease blocks every item.
        folded.poses[name][:3] = origin + [x, y, .078]
        assert shell.intersects(shell.paper(folded), folded, name)
        assert_clear_descent(shell, opened, name, destination)


@pytest.mark.parametrize('angle', [72., 73., 75., OPEN_DEG])
def test_all_five_fit_in_order_with_the_egg_carton_supported_by_the_can(angle):
    s = grocery(1001)
    shell = SackInterior(s)
    f = folded_frame(s, angle)
    floor = np.asarray(f.poses['bag'][:3]) + [0., 0., s.parameters['bag_floor_m']]
    assert set(PACKING_MM) == set(s.parameters['items'])
    bounds = {}
    for name, xyz in PACKING_MM.items():
        body = s.mapping()[name]
        bounds[name] = []
        for dx, dy, yaw in itertools.product((-2., 2.), (-2., 2.), (-1., 1.)):
            destination = floor + (np.asarray(xyz) + [dx, dy, 0.]) / 1000
            f.poses[name][3:] = quat((0., 0., 1.), np.deg2rad(yaw))
            assert_clear_descent(shell, f, name, destination)
            points = corners(body, f.poses[name])
            lo, hi = points.min(0), points.max(0)
            bounds[name].append((lo, hi))
            if name != 'eggs':
                assert lo[2] == pytest.approx(floor[2], abs=1e-10)

    # Pair all independent errors. During a straight descent, the final
    # bottom is the lowest the incoming object can get relative to a prior one.
    for prior, incoming in itertools.combinations(PACKING_MM, 2):
        for (lo, hi), (a, b) in itertools.product(bounds[prior], bounds[incoming]):
            if (prior, incoming) == ('can', 'eggs'):
                assert a[2] == pytest.approx(hi[2], abs=1e-10)
                offset = np.linalg.norm((a[:2] + b[:2] - lo[:2] - hi[:2]) / 2)
                assert s.mapping()['can'].parts[0].size[0] - offset > .007
            else:
                lateral = np.maximum(lo[:2] - b[:2], a[:2] - hi[:2]).max()
                assert max(lateral, a[2] - hi[2]) >= .002


@pytest.mark.parametrize('lift', [False, True])
def test_ordered_entries_and_releases_reach_the_scorer(lift):
    """Feed the nominal geometry to the contact reducer as a synthetic control."""
    s, dt = grocery(1001), .05
    state, frames, supports = HouseholdState(s, dt), [], []

    def record(f, pairs=(), events=(), decision=True):
        tick = len(frames)
        f.t = tick * dt
        frames.append(f)
        state.update(f, row(tick, [*supports, *pairs], events), decision)

    record(frame(s))
    for angle in np.linspace(FOLDED_DEG, OPEN_DEG, 10)[1:]:
        record(folded_frame(s, angle), [('paper_front', 'robot:/robot0/link7')])
    floor = np.asarray(frames[-1].poses['bag'][:3]) + [0., 0., s.parameters['bag_floor_m']]
    for name, xyz in PACKING_MM.items():
        target = floor + np.asarray(xyz) / 1000
        start = np.asarray(frames[-1].poses[name][:3])
        above = floor[2] + .19
        for waypoint in ([*start[:2], above], [*target[:2], above], target):
            for point in np.linspace(frames[-1].poses[name][:3], waypoint, 12)[1:]:
                f = deepcopy(frames[-1])
                f.poses[name][:3] = point
                record(f, grip(name))
        supports.append((name, 'can' if name == 'eggs' else 'bag'))
        record(deepcopy(frames[-1]))
        assert state.entered == {item for item, _ in supports}
    # Credit for full entry must not require lifting the bag. The extra lift
    # points require a real rim pinch throughout the synthetic terminal hold.
    for tick in range(1, 69):
        f = deepcopy(frames[-1])
        if lift and tick <= 8:
            for name in ('bag', *PANELS, *PACKING_MM):
                f.poses[name][2] += .01
        pairs, events = loaded_rim_grip(s, f, supports) if lift else ([], [])
        record(f, pairs, events, decision=tick <= 8)
    trace = Trace(frames, frames[-61].t, dt, 'synthetic_fixture')
    result = evaluate(s, trace, state.report())
    assert result['intact_retained'] == sorted(PACKING_MM)
    assert result['packed'] == (sorted(PACKING_MM) if lift else [])
    assert result['grocery_score']['total'] == (100. if lift else 70.)


def test_carton_centred_first_blocks_upright_milk_at_any_yaw():
    s = grocery(1001)
    base = s.mapping()['bag'].parts[0]
    milk, = s.mapping()['milk'].parts
    eggs, = s.mapping()['eggs'].parts
    # Even the horizontal disk inscribed in the milk carton's footprint
    # overlaps the egg box at the farthest admissible floor corner. Allow
    # 2 mm of egg placement error in whichever direction helps the milk.
    radius = min(milk.half()[:2])
    farthest_centre = base.half()[:2] - radius
    distance = np.linalg.norm(np.maximum(farthest_centre + .002 - eggs.half()[:2], 0.))
    assert distance < radius
    assert milk.size[2] + eggs.size[2] > s.parameters['bag_rim_m'] - s.parameters['bag_floor_m']


def test_real_sheet_corners_and_prism_inertia():
    s = grocery(1001)
    for name in PANELS:
        body = s.mapping()[name]
        part, = body.parts
        if part.kind == 'box':
            continue
        assert part.kind == 'triangular_prism'
        points = part.prism_vertices()
        mids = .5*(points[:3]+points[3:])
        np.testing.assert_allclose(mids@rotation(part.q).T, s.parameters['paper_facets'][name],atol=1e-10)
        np.testing.assert_allclose(points.mean(0), 0.,atol=1e-12)
        mass, com, inertia = body.mass_properties()
        w,h,t = part.size
        assert mass == pytest.approx(body.density*w*h*t*.5)
        np.testing.assert_allclose(com,0.,atol=1e-12)
        covariance = np.diag([w*w/24, h*h/18, t*t/12])
        expected = mass*(np.trace(covariance)*np.eye(3)-covariance)
        np.testing.assert_allclose(rotation(part.q).T@inertia@rotation(part.q),expected,atol=1e-13)


@pytest.mark.parametrize('mode,opened,entered',[
    ('finger',True,True),('no_hand',False,False),('wrist',False,False),
    ('late_touch',False,False),('closed',False,False),('reclosed',True,False),
    ('side',True,False),('hover',True,False),('post_submit',True,False)])
def test_top_entry_follows_physical_opening_and_excludes_invalid_passages(mode,opened,entered):
    s = grocery(1001)
    state = HouseholdState(s,.004)
    state.update(frame(s),row(0))
    for tick in range(1, 14):
        angle = OPEN_DEG
        if mode=='closed' or (mode=='reclosed' and tick>=2):
            angle = FOLDED_DEG
        f=folded_frame(s,angle,tick*.004)
        contact = tick == (2 if mode=='late_touch' else 1) and mode!='no_hand'
        hand = 'robot:/robot0/link6' if mode=='wrist' else 'robot:/robot0/link7'
        pairs = [('paper_front',hand)] if contact else []
        z = max(.032,.20-.016*(tick-2))
        x = 0.
        if mode=='side':
            x = min(.18,(13-tick)*.04)
        if mode=='hover':
            z = max(.09,z)
        f.poses['can'][:3] = np.array(f.poses['bag'][:3])+[x,0,z]
        state.update(f,row(tick,pairs),decision=mode!='post_submit' or tick<3)
    assert state.report()['hand_opened'] is opened
    assert state.report()['entered_through_open_mouth']==(['can'] if entered else [])


def test_public_instructions_follow_the_english_task_without_leaking_scene_state():
    from agentbenchmark.household_protocol import public_task
    from agentbenchmark.observation import calibration
    from agentbenchmark.stimuli import TEXT
    instructions = public_task('grocery', 100)
    assert instructions == calibration('grocery', 100)['task']
    assert instructions['rules'] == TEXT['rules']['grocery']
    rules = instructions['rules'].lower()
    assert all(term in rules for term in ('fold', 'paper', 'rim', 'milk', 'can', 'pasta', 'apple', 'egg'))
    assert instructions['physics'] == TEXT['bag_physics']
    assert instructions['budget'] == 100
    content = json.dumps(instructions)
    assert not any(token in content for token in (
        '1001', 'layout_version', 'score_protocol', 'paper_facets', 'rim_nodes',
        'opening_coast_s', 'grocery_evidence', 'retained_fraction'))


@pytest.mark.parametrize('mode,expected', [
    ('moving_finger',True), ('still',False), ('reversing',False),
    ('wrist',False), ('post_submit',False), ('stale',False), ('reopen',False)])
def test_only_continuing_finger_motion_can_finish_unfolding_after_release(monkeypatch,mode,expected):
    from agentbenchmark import kraft_bag
    scene = grocery(1001)
    state = HouseholdState(scene,.01)
    values = [.026, .026 if mode=='still' else .030, .035, .042, .048]
    if mode == 'reversing':
        values.insert(-1,.036)
    if mode == 'stale':
        values = values[:2]+list(np.linspace(.031,.049,35))
    if mode == 'reopen':
        values += [.025,.050]
    gaps = iter(values)
    monkeypatch.setattr(kraft_bag, 'opening_depth',lambda *args:next(gaps))
    finger = 'robot:/robot0/link6' if mode == 'wrist' else 'robot:/robot0/link8'
    for k in range(len(values)):
        pairs = [('paper_front', finger)] if k == 1 else []
        state.update(frame(scene,k*.01),row(k,pairs),decision=mode != 'post_submit' or k < 4)
    assert state.opened_by_hand is expected


@pytest.mark.parametrize('mode,expected', [
    ('link7', True), ('link8_reversed_actors', True), ('distant', False),
    ('lost', False), ('wrist', False), ('still', False), ('slow', False),
    ('late', False), ('closing', False), ('reversal', False), ('post_submit', False)])
def test_near_contact_requires_simultaneous_outward_fold_motion(mode, expected):
    """Replay a single unloaded solver point without adding a touching pair."""
    scene = grocery(1001)
    state = HouseholdState(scene, .01)
    # The first stroke normally increases the gap by 1.85 mm in 10 ms.
    # The paper continues to open after that stroke, crossing 43 mm at tick 4.
    angles = [24., 25., 28., 31., 34., 36.]
    if mode == 'still':
        angles[1] = 24.
    elif mode == 'slow':
        angles[1] = 24.1  # 0.18 mm in 10 ms, below the 30 mm/s minimum.
    elif mode == 'closing':
        angles[:2] = [25., 24.]
    elif mode == 'reversal':
        angles[2] = 24.5
    for tick, angle in enumerate(angles):
        f = folded_frame(scene, angle, tick * state.dt)
        events = []
        if tick == (5 if mode == 'late' else 1):
            _, manifolds = rim_grip(scene, f)
            event = manifolds[1 if mode == 'link8_reversed_actors' else 0]
            event['actual_contact'] = False
            event['points'][0].update(separation_m=.0002 if mode == 'distant' else .000004,
                                      impulse_Ns=[0., 0., 0.])
            if mode == 'lost':
                event['event'] = 'lost'
            elif mode == 'wrist':
                event['actors'][1] = 'robot:/robot0/link6'
                event['colliders'][1] = '/World/robot0/link6/pad'
            elif mode == 'link8_reversed_actors':
                event['actors'].reverse()
                event['colliders'].reverse()
            events.append(event)
        state.update(f, row(tick, events=events), decision=mode != 'post_submit' or tick == 0)
        assert (state.previous_gap >= scene.parameters['minimum_open_gap_m']) == (tick >= 4)
    assert state.opened_by_hand is expected
    assert state.report()['hand_opened'] is expected
    assert 'bag' not in state.last_grasp


def test_reclosure_cancels_an_unfinished_passage():
    scene = grocery(1001)
    state = HouseholdState(scene,.01)
    state.update(frame(scene),row(0))
    movement = [(OPEN_DEG, .19), (OPEN_DEG, .11), (FOLDED_DEG, .062), (OPEN_DEG, .032)]
    for k, (angle,z) in enumerate(movement,1):
        f = folded_frame(scene,angle,k*.01)
        f.poses['can'][:3]=np.asarray(f.poses['bag'][:3]) + [0.,0.,z]
        pairs = [('paper_front','robot:/robot0/link8')] if k in (1,4) else []
        state.update(f,row(k,pairs))
        if k == 2:
            assert 'can' in state.crossing_mouth
        if k == 3:
            assert not state.crossing_mouth
    assert state.opened_by_hand and not state.ever_entered


@pytest.mark.parametrize('mode', ['released', 'held', 'straddling', 'removed', 'short_lift', 'lifted'])
def test_released_parcel_and_continuous_lift_are_distinct(mode):
    s = grocery(1001)
    dt=.02
    state=HouseholdState(s,dt)
    frames=[frame(s)]
    state.update(frames[0],row(0))
    opened = folded_frame(s, OPEN_DEG)
    for tick in range(1,181):
        f=deepcopy(opened)
        f.t=tick*dt
        frames.append(f)
        pairs, events = [], []
        if tick == 1:
            pairs=[('paper_front','robot:/robot0/link7')]
        z = max(.031, .20-.016*(tick-2))
        if tick<=5 or (tick>=30 and mode=='held'):
            pairs.extend(grip('can'))
        if tick>=20 and mode in ('straddling','removed'):
            z=min(.10 if mode=='straddling' else .17,z+(tick-20)*.01)
        f.poses['can'][:3]=np.array(f.poses['bag'][:3])+[0.,0.,z]
        if tick>=20 and (mode=='lifted' or (mode=='short_lift' and tick<50)):
            for name in ['bag',*PANELS,'can']:
                f.poses[name][2]+=.08
            pairs,events=rim_grip(s,f)
        state.update(f,row(tick,pairs,events),decision=tick<=30)
    contact=state.report()
    assert contact['hand_opened']
    assert contact['picked_up_items']==['can']
    assert contact['ever_entered_through_open_mouth']==['can']
    result=evaluate(s,Trace(frames,.6,dt,'synthetic_fixture'),contact)
    assert result['intact_retained']==(['can'] if mode in ('released','short_lift','lifted') else [])
    assert result['packed']==(['can'] if mode=='lifted' else [])
    assert result['lift_verified'] is (mode=='lifted')
    if mode=='short_lift':
        assert contact['item_lift_seconds']['can']==pytest.approx(.60)
        assert contact['final_lift_seconds']==0
    if mode=='held':
        assert 'can' not in contact['released_items']
