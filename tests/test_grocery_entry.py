"""Recorded 4 ms PhysX trajectory of a carton rolling through the spread paper rim."""
from pathlib import Path
import numpy as np
import pytest

from agentbenchmark.geometry import corners
from agentbenchmark.household_evaluation import HouseholdState,local
from agentbenchmark.household_scenes import build
from agentbenchmark.kraft_bag import mouth,within_mouth
from test_household import frame


@pytest.mark.parametrize('path,expected',[('native',True),('side',False),('touch_only',False),('closed',False)])
def test_oblique_entry_requires_complete_passage_through_the_open_rim(path,expected):
    scene=build('grocery');state=HouseholdState(scene,.004)
    # The complete carton projection was outside the mouth at first contact.
    # Positions and xyzw quaternions are native CPU solver outputs with a 25° X5 spreader.
    with np.load(Path(__file__).parent/'data'/'grocery_oblique_entry.npz') as record:
        ticks,poses,names=record['ticks'],record['poses'],record['labels']
    previous_bottom=np.inf;previous_level=0.;failed_old_gate=False
    for tick,transforms in zip(ticks,poses):
        f=frame(scene,tick*.004)
        for name,pose in zip(names,transforms):
            f.poses[name]=[*pose[:3],pose[6],*pose[3:6]]
        if path=='side' and tick<1465:f.poses['milk'][0]+=.19
        if path=='touch_only' and tick>1420:break
        rim=mouth(scene,f);state.opened_by_hand=path!='closed'
        pts=local(f,'bag',corners(scene.mapping()['milk'],f.poses['milk']))
        bottom=pts[:,2].min();level=np.median(rim[:,2])
        if previous_bottom>previous_level and bottom<=level:
            failed_old_gate |= not within_mouth(pts[:,:2],rim[:,:2])
        state._track_sack_entry(f,rim,True)
        previous_bottom,previous_level=bottom,level
    assert ('milk' in state.entered) is expected
    assert ('milk' in state.ever_entered) is expected
    if path=='native':
        assert failed_old_gate
        assert state.sack_interior.contains(state.sack_interior.surface(f),f,'milk')
        f.poses['milk'][2]+=.32
        state._track_sack_entry(f,rim,True)
        assert state.report()['entered_through_open_mouth']==[]
        assert state.report()['ever_entered_through_open_mouth']==['milk']


def test_finger_on_facet_meeting_top_corner_can_pinch_the_edge():
    scene=build('grocery');state=HouseholdState(scene,.004);f=frame(scene,0)
    name,edge=next((n,v) for n,v in state.sack_interior.grip_edges.items() if len(v)==1)
    pos=np.array(f.poses[name][:3])+edge[0]+[0,0,.765]
    pairs=[(name,'robot:/robot0/link'+str(i)) for i in (7,8)]
    events=[dict(event='found',actors=p,colliders=[name+'/shape_5',p[1]+'/pad'],actual_contact=True,
                 points=[{'position_world':pos.tolist()}]) for p in pairs]
    from test_household import row
    state.update(f,row(0,pairs,events))
    assert state.last_grasp['bag']==0 and not state.wall_contacts


def test_hand_opened_audit_latches_after_release_without_awarding_entry():
    import json
    from test_household import row
    scene=build('grocery');state=HouseholdState(scene,.004)
    spread=json.loads((Path(__file__).parent/'data'/'grocery_spread_pose.json').read_text())
    state.update(frame(scene,0),row(0))
    opened=frame(scene,.004);opened.poses.update(spread)
    name=next(iter(scene.parameters['rim_edges']))
    state.update(opened,row(1,[('robot:/robot1/link7',name)]))
    state.update(frame(scene,.008),row(2))
    report=state.report()
    assert not state.opened_by_hand and report['hand_opened']
    assert not report['entered_through_open_mouth'] and report['final_lift_seconds']==0


def test_touching_an_already_open_rim_cannot_earn_opening_credit(monkeypatch):
    from agentbenchmark import kraft_bag
    from test_household import row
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
    from test_household import row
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


def test_lift_allows_finger_side_on_empty_upper_paper_but_not_second_hand_or_load_support():
    from test_household import frame, rim_grip, row
    scene=build('grocery')
    for side, occupied, should_count in [('same',False,True),('other',False,False),
                                         ('same',True,False),('base',False,False),('palm',False,False)]:
        state=HouseholdState(scene,.004)
        f=frame(scene)
        for body in scene.bodies:
            if body.name=='bag' or body.role=='paper':f.poses[body.name][2]+=.081
        pairs,events=rim_grip(scene,f)
        rim_actor=events[0]['actors'][0]
        rim_point=np.array(events[0]['points'][0]['position_world'])
        point=rim_point-[0,0,.025]
        finger={'other':'robot:/robot1/link8','palm':'robot:/robot0/link6'}.get(side,'robot:/robot0/link8')
        actor='bag' if side=='base' else rim_actor
        if occupied:
            f.poses['milk'][:3]=[f.poses['bag'][0],f.poses['bag'][1],point[2]-.765]
        pairs.append((actor,finger))
        events.append(dict(event='persists',actors=[actor,finger],colliders=[f'/World/{actor}/shape_1',finger+'/pad'],
                           actual_contact=True,points=[dict(position_world=point.tolist())]))
        state.update(f,row(0,pairs,events))
        assert (state.lift_run>0)==should_count


@pytest.mark.parametrize(('native_panels','expected'), [(True,True),(False,False)])
def test_native_can_rubs_inside_face_after_entering_the_opening(native_panels,expected):
    scene=build('grocery')
    if not native_panels:scene.parameters.pop('entry_protocol')
    state=HouseholdState(scene,.004)
    data=np.load(Path(__file__).parent/'data'/'grocery_can_grazing.npz')
    names=list(data['names'])
    for tick,poses in zip(data['ticks'],data['poses']):
        f=frame(scene,tick*.004)
        f.poses.update(dict(zip(names,poses)))
        state.opened_by_hand=True
        state._track_sack_entry(f,mouth(scene,f),True)
        if tick==7663:
            shell=state.sack_interior
            paper=shell.paper(f);welded=shell.surface(f,paper)
            assert shell.intersects(welded[:len(paper)],f,'can')
            assert not shell.intersects(paper,f,'can')
    assert ('can' in state.ever_entered) is expected


def test_can_touching_open_top_then_pushed_through_gusset_is_rejected():
    import json
    scene=build('grocery');state=HouseholdState(scene,.004)
    spread=json.loads((Path(__file__).parent/'data'/'grocery_spread_pose.json').read_text())
    start=np.array(scene.mapping()['bag'].position);pierced=False;cap_touched=False
    points=np.array([[.054,0,.26],[.054,0,.18],[.081,0,.17],[.081,0,.11],[0,0,.11]])
    for tick,u in enumerate(np.linspace(0,4,401)):
        f=frame(scene,tick*.004);f.poses.update(spread)
        segment=min(3,int(u));a=points[segment];pos=start+a+(points[segment+1]-a)*(u-segment)
        f.poses['can']=[*pos,1,0,0,0]
        paper=state.sack_interior.paper(f);surface=state.sack_interior.surface(f,paper)
        cap_touched|=state.sack_interior.intersects(surface[32:40],f,'can')
        pierced|=state.sack_interior.intersects(paper,f,'can')
        state.opened_by_hand=True;state._track_sack_entry(f,mouth(scene,f),True)
    assert cap_touched and pierced and state.sack_interior.contains(surface,f,'can')
    assert 'can' not in state.ever_entered


@pytest.mark.parametrize(('excursion_x','return_through_mouth','retained'), [
    (.070,False,True),   # The can still straddles the physical side panel.
    (.090,False,True),   # The geometries still meet within the contact tolerance.
    (.092,False,False),  # Completely outside, then pushed back through the side.
    (.092,True,True),    # A new top entry restores eligibility.
])
def test_last_legal_entry_survives_only_until_the_item_clears_the_sack(
        excursion_x,return_through_mouth,retained):
    import json
    from agentbenchmark.evaluation import Trace,evaluate
    from test_household import rim_grip,row
    scene=build('grocery')
    state=HouseholdState(scene,.05)
    spread=json.loads((Path(__file__).parent/'data'/'grocery_spread_pose.json').read_text())
    base=np.array(spread['bag'][:3])
    frames=[]
    def advance(x,z,lift=False):
        f=frame(scene,len(frames)*state.dt)
        pairs=[];events=[]
        if frames:
            f.poses.update({n:q.copy() for n,q in spread.items()})
            f.poses['can']=[*(base+[x,.006,z]),1,0,0,0]
            pairs=[(scene.parameters['rim_nodes'][0][0],'robot:/robot1/link7')]
        if lift:
            for n in ['bag','can',*scene.parameters['paper_facets']]:
                f.poses[n][2]+=.081
            pairs,events=rim_grip(scene,f)
        state.update(f,row(len(frames),pairs,events))
        frames.append(f)

    advance(0,.27)
    for z in np.linspace(.27,.10,18):advance(0,z)
    assert state.entered=={'can'} and state.ever_opened_by_hand
    for x in np.linspace(0,excursion_x,16):advance(x,.10)
    shell=state.sack_interior
    paper=shell.paper(frames[-1]);closed=shell.surface(frames[-1],paper)
    assert not shell.contains(closed,frames[-1],'can')
    assert shell.fully_outside(closed,paper,frames[-1],'can') == (excursion_x==.092)
    assert ('can' in state.entered)==(excursion_x!=.092)
    for x in np.linspace(excursion_x,0,16):advance(x,.10)
    if return_through_mouth:
        for z in np.linspace(.10,.27,18):advance(0,z)
        for z in np.linspace(.27,.10,18):advance(0,z)
    decision_end=frames[-1].t+state.dt
    for _ in range(61):advance(0,.10,lift=True)
    report=state.report()
    result=evaluate(scene,Trace(frames,decision_end,state.dt,'synthetic_fixture'),report)
    assert report['ever_entered_through_open_mouth']==['can']
    assert report['entered_through_open_mouth']==(['can'] if retained else [])
    assert result['lift_verified'] and result['packed']==(['can'] if retained else [])
