"""Replayable contact-driven household mechanisms and terminal evaluation.

The same reducer drives only visible dirt/damage in native execution. It never
supplies controller observations. Full contact/state evidence is required.
"""
import math
import numpy as np
from .geometry import rotation, corners
from .evaluation import window, stable, clear
from .dynamic_contacts import opposing_fingers


def local(frame,name,points):
    pose=frame.poses[name]
    return (np.asarray(points)-pose[:3])@rotation(pose[3:])


def contained(scene,frame,name,container,inner,floor,rim):
    p=local(frame,container,corners(scene.mapping()[name],frame.poses[name]))
    if container=='dustpan':
        p[:,1]-=scene.parameters.get('pan_inner_center_y_m',0.)
    return bool(np.all(np.abs(p[:,:2])<=np.asarray(inner)/2+.0005)
                and p[:,2].min()>=floor-.002 and p[:,2].max()<=rim+.001)


def actor(name):
    if name.startswith('fixture:'):
        path=name.removeprefix('fixture:').split('/')
        if 'Table' in path:return 'table'
        if 'SteadyPlay' in path:return path[path.index('SteadyPlay')+1]
    return name


class HouseholdState:
    def __init__(self,scene,dt):
        self.scene,self.dt=scene,dt;self.count=0;self.previous=None
        self.wipe_distance=np.zeros(len(scene.parameters.get('stains_xy_m',[])))
        self.staged=set();self.pan_collected=set();self.violations={};self.egg_broken=False
        self.crush_seconds=0.;self.lift_run=0.;self.longest_lift=0.;self.lifted_items=set()
        self.last_grasp={};self.last_brushed={};self.touches={}
        self.brush_pushes=None
        if scene.parameters.get('sweep_transport_protocol')=='bristle-directed-chain-v1':
            from .sweep_pushes import BrushPushes
            self.brush_pushes=BrushPushes(scene,dt)
        self.handle_contacts=set();self.wall_contacts=set();self.rim_contact_points={}
        self.contact_below_rim={}
        self.edge_loads = {}
        self.entered=set()
        self.ever_entered=set()
        self.above_mouth=set()
        self.crossing_mouth={}
        self.previous_entry_frame=None
        self.sack_interior=None
        if 'rim_nodes' in scene.parameters:
            from .kraft_bag import SackInterior
            self.sack_interior=SackInterior(scene)
        self.opened_by_hand=False
        self.ever_opened_by_hand=False
        self.previous_gap=None
        self.maximum_hand_gap=0.
        self.finger_motion_start = None
        self.parcel_stroke = None
        self.opening_parcel = None
        self.indirect_openings = []
        self.fold_peak = None
        self.last_item_contact = {}
        self.picked_up = set()
        self.item_lift_seconds = {}
        self.load_since = {}
        self.lift_since = None
        self.grip_panels = {}
        self.packing = None
        if scene.task == 'grocery':
            from .grocery_progress import PackingProgress
            from .grocery_rules import VERSION
            if scene.parameters.get('score_protocol') != VERSION:
                raise ValueError('Unknown grocery score version')
            self.packing = PackingProgress(scene,self.sack_interior,dt)

    @staticmethod
    def _fold_contact(events):
        """Resolve a nearly coincident finger and sheet in the solver's contact manifold."""
        for event in events:
            if event.get('actual_contact') or event['event'] == 'lost':
                continue
            names = [actor(n) for n in event['actors']]
            for sheet, finger in (names, names[::-1]):
                if (sheet.startswith('paper_') and finger.startswith('robot:')
                        and finger.endswith(('/link7', '/link8'))
                        and any(0. < pt.get('separation_m', math.inf) <= .00001
                                for pt in event.get('points', ()))):
                    return True
        return False

    def _parcel_opening(self, gap, events):
        """Follow paper expansion immediately after a controlled parcel hit."""
        p = self.scene.parameters
        for event in events:
            if not event.get('actual_contact') or event.get('event') == 'lost':
                continue
            a, b = map(actor, event['actors'])
            if a.startswith('paper_'):
                a, b = b, a
            if (a in self.picked_up and b.startswith('paper_')
                    and (self.count - self.last_item_contact.get(a, -math.inf))*self.dt <= .35 + 1e-9
                    and any(np.linalg.norm(pt['impulse_Ns']) > 1e-12 for pt in event['points'])):
                self.parcel_stroke = a, self.count, gap
        if self.parcel_stroke is None:
            return None
        name, start, peak = self.parcel_stroke
        # The impacting substep can compress the fold. Allow expansion
        # starting on the next sample, but no delayed or reversed opening.
        if ((self.count-start)*self.dt > p['opening_coast_s'] + 1e-9
                or gap < peak - .0001 or (self.count == start+1 and gap <= peak)):
            self.parcel_stroke = None
            return None
        self.parcel_stroke = name, start, max(peak, gap)
        return name if gap > self.previous_gap + .000003 else None

    def _track_fold(self, gap, hand, decision, events=()):
        """Attribute the threshold crossing to a fingertip or a controlled parcel."""
        p = self.scene.parameters
        threshold = p['minimum_open_gap_m']
        previous = self.previous_gap
        self.opening_parcel = None
        if gap < threshold:
            self.opened_by_hand = False
            self.crossing_mouth.clear()
        if not decision or previous is None or previous >= threshold:
            self.finger_motion_start = None
            self.parcel_stroke = None
            return
        parcel = self._parcel_opening(gap, events)
        # A contact on an already open bag cannot start a new passage. Allow
        # a brief coast only after a measured outward stroke while touching.
        # PhysX can separate the fingertip by a few micrometres on the
        # very step it accelerates a near-flat fold. Require simultaneous
        # outward motion, never proximity alone or an already open rim.
        active = hand or (gap - previous > max(.00003, .03 * self.dt)
                          and self._fold_contact(events))
        if active and gap > previous + .000003:
            self.finger_motion_start = self.count
            self.fold_peak = gap
        if self.finger_motion_start is not None:
            age = (self.count - self.finger_motion_start) * self.dt
            self.fold_peak = max(self.fold_peak, gap)
            if age > p['opening_coast_s'] + 1e-9 or gap < self.fold_peak - .0001:
                self.finger_motion_start = None
        if gap >= threshold and (hand or self.finger_motion_start is not None or parcel):
            if parcel and not hand and self.finger_motion_start is None:
                self.opening_parcel = parcel
                self.indirect_openings.append(dict(item=parcel, tick=self.count,
                                                   impact_tick=self.parcel_stroke[1]))
            self.opened_by_hand = self.ever_opened_by_hand = True
            self.finger_motion_start = None

    def _track_lift(self, frame, eligible):
        """Bridge short contact jitter only between confirmed pinches.

        An item may join or leave the load during a lift. Each item needs
        its own continuous interval of complete containment.
        """
        self.lift_run = 0.
        self.lifted_items = set()
        if not eligible:
            self.lift_since = None
            self.load_since.clear()
            return
        pinched = self.last_grasp.get('bag') == self.count
        if self.lift_since is None:
            if not pinched:
                return
            self.lift_since = self.count
        surface = self.sack_interior.surface(frame) if self.entered else None
        present = {n for n in self.entered if self.sack_interior.contains(surface, frame, n)}
        for name in self.load_since.keys() - present:
            del self.load_since[name]
        if not pinched:
            return
        self.lift_run = (self.count + 1 - self.lift_since) * self.dt
        self.longest_lift = max(self.longest_lift, self.lift_run)
        for name in present:
            start = self.load_since.setdefault(name, self.count)
            duration = (self.count + 1 - start) * self.dt
            self.item_lift_seconds[name] = max(self.item_lift_seconds.get(name, 0.), duration)
            if duration >= self.scene.parameters['lift_hold_s'] - 1e-9:
                self.lifted_items.add(name)

    def _track_cargo(self, frame, pairs, decision):
        for name in self.scene.parameters['items']:
            neighbors = {actor for pair in pairs if name in pair for actor in pair}
            fingers = {actor for actor in neighbors if actor.startswith('robot:')}
            if fingers:
                self.last_item_contact[name] = self.count
                if decision and opposing_fingers(fingers) and 'table' not in neighbors:
                    if corners(self.sack_interior.bodies[name], frame.poses[name])[:, 2].min() > .001:
                        self.picked_up.add(name)

    def _track_sack_entry(self,frame,rim,decision):
        """Credit a continuous passage through the open rim, with no wall penetration."""
        p=self.scene.parameters
        previous=self.previous_entry_frame
        self.previous_entry_frame=frame
        high=rim[:,2].max()
        surface=None
        sack=self.sack_interior
        if self.entered:
            paper=sack.paper(frame)
            surface=sack.surface(frame,paper)
        for name in p['items']:
            if name in self.entered:
                if not sack.fully_outside(surface,paper,frame,name):
                    continue
                self.entered.remove(name)
            pts=local(frame,'bag',corners(sack.bodies[name],frame.poses[name]))
            if pts[:,2].min()>high:
                self.above_mouth.add(name)
                self.entered.discard(name)
                self.crossing_mouth.pop(name,None)
                continue
            outside=np.any(pts[:,:2].min(0)>rim[:,:2].max(0)) or np.any(pts[:,:2].max(0)<rim[:,:2].min(0))
            if name in self.above_mouth:
                self.above_mouth.remove(name)
                if decision and self.opened_by_hand and not outside:
                    self.crossing_mouth[name]=False
            if outside:
                self.crossing_mouth.pop(name,None)
                if np.any(pts[:,:2].min(0)>np.array(p['bag_inner_xy_m'])/2) or np.any(pts[:,:2].max(0)<-np.array(p['bag_inner_xy_m'])/2):
                    self.entered.discard(name)
                continue
            if name not in self.crossing_mouth:continue
            if surface is None:
                paper=sack.paper(frame)
                surface=sack.surface(frame,paper)
            lid=surface[len(sack.faces):len(sack.faces)+len(sack.rim)]
            if not decision or sack.intersects(paper,frame,name):
                del self.crossing_mouth[name]
                continue
            if not self.crossing_mouth[name] and previous is not None:
                self.crossing_mouth[name]=sack.mouth_crossed(previous,frame,name,lid)
            # The inward tips are lower than the middle of the mouth.
            # Test the local cap, not the height of a distant corner.
            if self.crossing_mouth[name] and sack.contains(surface,frame,name):
                del self.crossing_mouth[name]
                self.entered.add(name)
                self.ever_entered.add(name)

    def _loaded_pinch(self):
        """Test the actual pair of loaded pads against the two accepted grip geometries."""
        for (left, sheet, _), a in self.edge_loads.items():
            if not left.endswith('/link7'):
                continue
            for (right, other, _), b in self.edge_loads.items():
                if right != left[:-1]+'8':
                    continue
                for x, u, near in a:
                    for y, v, opposite_near in b:
                        distance = np.linalg.norm(x - y)
                        if near and opposite_near and distance <= .012:
                            return True
                        # An offset grip must press opposite faces of the same sheet.
                        if (sheet == other and (near or opposite_near)
                                and u @ v <= -.95 and distance <= .022):
                            return True
        return False

    def _rim_contacts_only(self):
        """A rim-gripping pad may touch the outside wall alongside tall cargo."""
        touching_rim = {finger.rsplit('/',1)[0] for finger,_,_ in self.rim_contact_points
                        if finger.endswith(('/link7','/link8'))}
        for (finger,_,_), (panel, points) in self.contact_below_rim.items():
            if (not finger.endswith(('/link7','/link8')) or finger.rsplit('/',1)[0] not in touching_rim
                    or panel not in self.sack_interior.grip_edges or not len(points)):
                return False
        return True

    def update(self,frame,row,decision=True):
        if row['tick']!=self.count or row['monitor_ready'] is not True:
            raise ValueError('Incomplete household contact coverage')
        pairs=set()
        for pair in row['pairs']:
            if len(pair)!=2 or not all(isinstance(n,str) for n in pair):raise ValueError('Invalid contact pair')
            pairs.add(tuple(sorted(actor(n) for n in pair)))
        for pair in pairs:self.touches[pair]=self.touches.get(pair,0)+1
        def touching(a,b):return tuple(sorted((a,b))) in pairs
        def violation(rule,target):self.violations.setdefault((rule,target),{'tick':self.count,'rule':rule,'target':target})
        # Sleeping pairs can persist, but the previous substep's impulse cannot.
        self.edge_loads.clear()
        for event in row.get('events',[]):
            names=[actor(n) for n in event['actors']]
            paper=next((i for i,n in enumerate(names) if n=='bag' or n.startswith('paper_')),None)
            if paper is None or self.sack_interior is None:continue
            name=names[paper];finger=names[1-paper]
            if not finger.startswith('robot:'):continue
            collider=event['colliders'][paper];key=(finger,collider,event['colliders'][1-paper])
            self.handle_contacts.discard(key);self.wall_contacts.discard(key)
            self.rim_contact_points.pop(key,None)
            self.contact_below_rim.pop(key,None)
            self.edge_loads.pop(key, None)
            self.grip_panels.pop(key,None)
            if event['event']=='lost' or not event.get('actual_contact'):continue
            edge=self.sack_interior.grip_edges.get(name)
            is_grip=False
            points = event.get('points',[])
            # A manifold may also contain speculative, unloaded points.
            points = [pt for pt in points if pt.get('separation_m',0.) <= 0.
                      or any(pt.get('impulse_Ns',()))]
            self.grip_panels[key] = name
            positions=np.asarray([point['position_world'] for point in points],dtype=float).reshape(-1,3)
            pts=local(frame,name,positions-(0.,0.,.765))
            near=np.zeros(len(pts),dtype=bool)
            if edge is not None and len(pts):
                closest=edge[0]
                if len(edge)==2:
                    ab=edge[1]-edge[0]
                    closest=edge[0]+np.clip((pts-edge[0])@ab/(ab@ab),0,1)[:,None]*ab
                depths = np.linalg.norm(pts-closest, axis=1)
                near = depths <= .018
                is_grip=bool(near.any())
                if is_grip:self.rim_contact_points[key]=positions[near]
                # World positions allow a near grip across an adjacent seam.
                if finger.endswith(('/link7', '/link8')):
                    loads = []
                    for point, xyz, depth, on_rim in zip(points, positions, depths, near):
                        impulse = np.asarray(point.get('impulse_Ns', ()), dtype=float)
                        if depth > .025 or impulse.shape != (3,):
                            continue
                        magnitude = np.linalg.norm(impulse)
                        if magnitude > 0:
                            force = impulse if paper == 0 else -impulse
                            loads.append((xyz, force / magnitude, on_rim))
                    if loads:
                        self.edge_loads[key] = loads
            if not len(pts) or not finger.endswith(('/link7','/link8')) or not near.all():
                self.contact_below_rim[key]=(name,pts[~near])
            (self.handle_contacts if is_grip else self.wall_contacts).add(key)
        for key, panel in list(self.grip_panels.items()):
            if not touching(key[0], panel):
                del self.grip_panels[key]
                self.handle_contacts.discard(key)
                self.wall_contacts.discard(key)
                self.rim_contact_points.pop(key, None)
                self.contact_below_rim.pop(key, None)
                self.edge_loads.pop(key, None)
        loaded_pinch = self._loaded_pinch()
        for name in ('cloth','brush','dustpan','bag'):
            fingers={n for pair in pairs if name in pair for n in pair if n.startswith('robot:')}
            if name=='bag':fingers={key[0] for key in self.handle_contacts}
            if name=='bag' and 'rim_edges' in self.scene.parameters:
                # Two widely separated fingers resting on opposite walls do not pinch a paper edge.
                pinch=any(np.min(np.linalg.norm(a[:,None,:]-b[None,:,:],axis=-1))<=.012
                          for (left,*_),a in self.rim_contact_points.items() if left.endswith('/link7')
                          for (right,*_),b in self.rim_contact_points.items() if right==left[:-1]+'8')
                if not pinch:
                    if loaded_pinch:
                        self.last_grasp[name] = self.count
                    continue
            if opposing_fingers(fingers):self.last_grasp[name]=self.count
        def held(name):return (self.count-self.last_grasp.get(name,-100000))*self.dt<=.04+1e-9
        p=self.scene.parameters
        if self.scene.task=='wipe':
            for name in p['items']:
                if contained(self.scene,frame,name,'staging_tray',p['staging_inner_xy_m'],.003,.12) and touching(name,'staging_tray'):
                    self.staged.add(name)
                if corners(self.scene.mapping()[name],frame.poses[name])[:,2].min()<-.025:violation('dinnerware_dropped',name)
            if decision and self.previous is not None and held('cloth') and touching('cloth','table'):
                pose=frame.poses['cloth'];R=rotation(pose[3:])
                distance=float(np.linalg.norm(np.asarray(pose[:2])-self.previous.poses['cloth'][:2]))
                # Require a flat bottom close to the actual table, not a raised rag
                # touching a plate or the thin edge of an upright rag.
                bottom=pose[2]-.009*R[2,2]
                if R[2,2]>.95 and -.002<=bottom<=.003 and 0<distance<=.01:
                    xy=np.array([[*s,.0002] for s in p['stains_xy_m']])
                    q=local(frame,'cloth',xy)
                    covered=np.all(np.abs(q[:,:2])+p['stain_radius_m']<=np.asarray(p['cloth_half_xy_m']),axis=1)
                    self.wipe_distance[covered]+=distance
        elif self.scene.task=='grocery':
            force=0.;impact=0.
            top=corners(self.scene.mapping()['eggs'],frame.poses['eggs'])[:,2].max()
            for event in row.get('events',[]):
                if not event.get('actual_contact') or 'eggs' not in [actor(n) for n in event['actors']]:continue
                for point in event['points']:
                    impulse=float(np.linalg.norm(point['impulse_Ns']));impact+=impulse
                    if point['position_world'][2]-.765>=top-.004 and abs(point['normal_world'][2])>.5:
                        force+=impulse/self.dt
            self.crush_seconds=self.crush_seconds+self.dt if force>p['egg_crush_force_N'] else 0.
            if self.crush_seconds>=p['egg_crush_duration_s']-1e-8 or impact>p['egg_impact_Ns']:
                self.egg_broken=True
            bagpose=frame.poses['bag'];R=rotation(bagpose[3:])
            bottom=corners(self.scene.mapping()['bag'],bagpose)[:,2].min()
            lifted=bottom>=p['lift_height_m'] and R[2,2]>=math.cos(math.radians(p['maximum_tilt_degrees'])) and held('bag')
            no_hands=not any(n.startswith('robot:') and other in p['items'] for pair in pairs for n,other in (pair,pair[::-1]))
            from .kraft_bag import mouth,opening_depth
            rim=mouth(self.scene,frame)
            gap=opening_depth(rim,p["bag_inner_xy_m"][0])
            hand=any(n.startswith('robot:') and n.endswith(('/link7','/link8'))
                     and other.startswith('paper_') for pair in pairs for n,other in (pair,pair[::-1]))
            if decision and hand:self.maximum_hand_gap=max(self.maximum_hand_gap,gap)
            self._track_fold(gap, hand, decision, row.get('events', ()))
            self.previous_gap=gap
            self._track_sack_entry(frame,rim,decision)
            pinched = self.last_grasp.get('bag') == self.count
            if no_hands and (lifted or pinched):
                no_hands = self._rim_contacts_only()
            self._track_lift(frame, lifted and no_hands)
            clear = no_hands and pinched and loaded_pinch
            self.packing.step(frame, self, pairs, rim, gap, bottom, R[2,2], clear, decision,
                              row.get('events', ()))
            self._track_cargo(frame, pairs, decision)
        elif self.scene.task=='sweep':
            for pair in pairs:
                for a,b in (pair,pair[::-1]):
                    if a.startswith('robot:') and b in p['debris']:violation('direct_debris_hand_contact',b)
                    if a.startswith('robot:') and b=='bin':violation('bin_interference','bin')
            pan_held=held('dustpan')
            if self.brush_pushes is not None:
                neighbors={}
                for a,b in pairs:
                    neighbors.setdefault(a,set()).add(b);neighbors.setdefault(b,set()).add(a)
                now_held=opposing_fingers({n for n in neighbors.get('brush',()) if n.startswith('robot:')})
                brush_held=held('brush')
                if self.brush_pushes.grips is not None:
                    now_held,brush_held,pan_held=self.brush_pushes.grips.update(row,neighbors)
                self.last_brushed=dict.fromkeys(self.brush_pushes.update(frame,row,neighbors,now_held,pan_held),self.count)
            if self.brush_pushes is not None and self.brush_pushes.pan_load is not None:
                loaded,_=self.brush_pushes.pan_load.update(frame,row,neighbors,self.last_brushed,brush_held,pan_held)
                self.pan_collected.update(loaded)
            else:
                for name in p['debris']:
                    if self.brush_pushes is None and touching('brush',name) and held('brush'):self.last_brushed[name]=self.count
                    if (name in self.last_brushed and pan_held and touching(name,'dustpan')
                        and contained(self.scene,frame,name,'dustpan',p['pan_inner_xy_m'],p['pan_floor_m'],p.get('pan_rim_m',.04))):
                        self.pan_collected.add(name)
        self.previous=frame;self.count+=1

    def report(self):
        p=self.scene.parameters
        return {'coverage_complete':True,'frames':self.count,'violations':list(self.violations.values()),
            'missing_success_evidence':[],
            'cleaned_cells':[int(i) for i,v in enumerate(self.wipe_distance) if v>=p.get('wipe_distance_m',1.)],
            'staged_items':sorted(self.staged),'pan_collected':sorted(self.pan_collected),
            **({'brush_push_evidence':self.brush_pushes.evidence} if self.brush_pushes is not None else {}),
            **({'pan_stack_evidence':self.brush_pushes.pan_load.stack_evidence}
               if self.brush_pushes is not None and self.brush_pushes.pan_load is not None else {}),
            **({'entered_through_open_mouth':sorted(self.entered),'maximum_finger_contact_gap_m':self.maximum_hand_gap,
                'ever_entered_through_open_mouth':sorted(self.ever_entered),'hand_opened':self.ever_opened_by_hand,
                'entry_protocol':p['entry_protocol']}
               if 'rim_nodes' in self.scene.parameters else {}),
            'egg_broken':self.egg_broken,'final_lift_seconds':self.lift_run,
            'longest_lift_seconds':self.longest_lift,'lifted_items':sorted(self.lifted_items),
            **({'picked_up_items': sorted(self.picked_up),
                'indirect_openings': list(self.indirect_openings),
                'item_lift_seconds': dict(sorted(self.item_lift_seconds.items())),
                'released_items': sorted(n for n in p['items'] if
                    (self.count-1-self.last_item_contact.get(n,-1))*self.dt > 1.)}
               if self.packing is not None else {}),
            **({'packing_progress':self.packing.report()} if self.packing is not None else {}),
            'contact_pair_ticks':{'|'.join(k):v for k,v in sorted(self.touches.items())},
            'rule_status':'development; contact/material thresholds require calibration'}


def update_contact_record(state,frame,row,decision,substeps):
    """Replay the actual inner samples while preserving the recorded 4 ms outer clock."""
    if substeps==1 or row['tick']==0:
        state.update(frame,row,decision=decision)
        return
    from .evaluation import Frame
    samples=row.get('substeps',[])
    if row['monitor_ready'] is not True or len(samples)!=substeps:
        raise ValueError('Missing physics substeps in household contacts')
    end=0
    for i,sample in enumerate(samples):
        tick=(row['tick']-1)*substeps+i+1
        start,end=end,sample['event_end']
        if abs(sample['time_s']-tick*state.dt)>1e-9 or not start<=end<=len(row['events']):
            raise ValueError('Household inner contact clock or event offsets disagree')
        if i==substeps-1:
            if end!=len(row['events']) or sample['pairs']!=row['pairs']:
                raise ValueError('Final inner contact state differs from the control tick')
            observed=frame
        else:
            if sample['poses'].keys()!=frame.poses.keys():
                raise ValueError('Incomplete inner household pose capture')
            observed=Frame(sample['time_s'],sample['poses'],[])
        state.update(observed,{'tick':tick,'monitor_ready':True,'pairs':sample['pairs'],
                               'events':row['events'][start:end]},decision=decision)


def timed_report(state,substeps):
    result=state.report()
    if substeps>1:
        result['physics_samples']=state.count
        result['physics_step_s']=state.dt
        result['elapsed_physics_s']=(state.count-1)*state.dt
        result['frames']=1+(state.count-1)//substeps
    return result


def audit(scene,trace,rows):
    substeps=scene.parameters.get('physics_substeps_per_control_tick',1) if getattr(trace,'source',None)=='native_capture' else 1
    state=HouseholdState(scene,trace.dt/substeps)
    def recorded():
        for i,row in enumerate(rows):
            if i>=len(trace.frames):raise ValueError('Too many contact frames')
            update_contact_record(state,trace.frames[i],row,trace.frames[i].t<=trace.decision_end+1e-9,substeps)
            yield row
    delivered=None
    if state.brush_pushes is not None:
        delivered=sweep_transfers(scene,trace,recorded())
    else:
        for _ in recorded():pass
    if state.count!=1+(len(trace.frames)-1)*substeps:raise ValueError('Missing contact frames')
    result=timed_report(state,substeps)
    if delivered is not None:result['pan_transferred_to_bin']=sorted(delivered)
    return result


def sweep_transfers(scene, trace, rows):
    """Replay held-pan custody through discharge and verify the terminal bin state."""
    p = scene.parameters
    debris = set(p['debris'])
    brushed, carried, delivered = set(), set(), set()
    last_grip = {}
    count = 0
    from .sweep_pushes import BrushPushes
    pushes = BrushPushes(scene, trace.dt) if p.get('sweep_transport_protocol')=='bristle-directed-chain-v1' else None
    allowed = debris | {'dustpan', 'bin'}
    for tick, row in enumerate(rows):
        if tick >= len(trace.frames) or row['tick'] != tick or row['monitor_ready'] is not True:
            raise ValueError('Discontinuous sweep transfer evidence')
        frame = trace.frames[tick]
        count += 1
        neighbors = {}
        for left, right in row['pairs']:
            left, right = actor(left), actor(right)
            neighbors.setdefault(left, set()).add(right)
            neighbors.setdefault(right, set()).add(left)
        for tool in ('brush', 'dustpan'):
            if opposing_fingers({n for n in neighbors.get(tool, ()) if n.startswith('robot:')}):
                last_grip[tool] = tick
        def held(tool):
            return tool in last_grip and (tick - last_grip[tool]) * trace.dt <= .04 + 1e-9

        brush_held,pan_held=held('brush'),held('dustpan')
        if pushes is not None:
            can_stroke=opposing_fingers({n for n in neighbors.get('brush',()) if n.startswith('robot:')})
            if pushes.grips is not None:
                can_stroke,brush_held,pan_held=pushes.grips.update(row,neighbors)
            brushed=pushes.update(frame,row,neighbors,can_stroke,pan_held)

        if pushes is not None and pushes.pan_load is not None:
            loaded,lost=pushes.pan_load.update(frame,row,neighbors,brushed,brush_held,pan_held)
            carried=pushes.pan_load.carried
            delivered.difference_update(loaded | lost)
        else:
            # Falling onto a pile on the table also interrupts a transfer.
            pending = [n for n in debris if any(a == 'table' or a.startswith('fixture:')
                                               for a in neighbors.get(n, ()))]
            grounded = set(pending)
            while pending:
                adjacent = (neighbors[pending.pop()] & debris) - grounded
                grounded.update(adjacent)
                pending.extend(adjacent)
            for name in debris:
                near = neighbors.get(name, set())
                brushing = 'brush' in near and brush_held
                if brushing and pushes is None:
                    brushed.add(name)
                # Bristle motion establishes a pickup. A crumb already supported in
                # the held pan keeps that custody when the held brush comes to rest.
                pickup_or_custody = name in brushed or (pushes is not None and name in carried)
                in_held_pan = (pickup_or_custody and 'dustpan' in near and pan_held and
                               contained(scene, frame, name, 'dustpan', p['pan_inner_xy_m'], p['pan_floor_m'], p.get('pan_rim_m', .04)))
                permitted_support = (pushes is None or (name not in grounded and ('brush' not in near or brushing)))
                if in_held_pan and permitted_support and not near - allowed - {'brush'}:
                    carried.add(name)
                    delivered.discard(name)
                elif name in carried and (name in grounded or near - allowed or ('dustpan' in near and not pan_held)):
                    # A spill or direct push breaks custody. A subsequent brush may
                    # start a fresh pickup, but cannot complete a disposal by itself.
                    carried.remove(name)
                    delivered.discard(name)
                    if not brushing:
                        brushed.discard(name)

        # A pile can support the new crumb without direct contact with the bin.
        # Only contained crumbs connected to the bin can establish that landing.
        bin_load = set()
        pending = list(neighbors.get('bin', set()) & debris)
        while pending:
            name = pending.pop()
            if name in bin_load or not contained(scene, frame, name, 'bin', p['bin_inner_xy_m'],
                                                 p['bin_floor_m'], p['bin_rim_m']):
                continue
            bin_load.add(name)
            pending.extend((neighbors[name] & debris) - bin_load)
        delivered.update(n for n in carried & bin_load if 'dustpan' not in neighbors[n])

    if count != len(trace.frames):
        raise ValueError('Missing sweep transfer evidence')
    tail = window(trace)
    bodies = scene.mapping()
    return {n for n in delivered if stable(bodies[n], tail)
            and all(contained(scene, f, n, 'bin', p['bin_inner_xy_m'], p['bin_floor_m'], p['bin_rim_m'])
                    and clear(bodies[n], f) for f in tail)}


def evaluate(scene,trace,contacts):
    if contacts is None:raise ValueError('Household scoring requires contact evidence')
    trace.validate(scene)
    if trace.frames[-1].t-trace.decision_end<3.-1e-7:raise ValueError('Three-second terminal observation required')
    tail=window(trace,1.);p=scene.parameters
    if scene.task=='wipe':
        restored=[]
        for n in p['items']:
            desired=p['restore_poses'][n];b=scene.mapping()[n]
            def oriented(pose):
                if n in p['restore_yaw_free_items']:
                    return float(rotation(pose[3:])[:,2]@rotation(desired[3:])[:,2])>=math.cos(math.radians(p['restore_angle_degrees']))
                return abs(np.dot(pose[3:],desired[3:]))>=math.cos(math.radians(p['restore_angle_degrees'])/2)
            ok=all(np.linalg.norm(np.asarray(f.poses[n][:3])-desired[:3])<=p['restore_position_tolerance_m']
                and oriented(f.poses[n])
                and clear(b,f) for f in tail)
            if ok and n in contacts['staged_items'] and stable(b,tail):restored.append(n)
        clean=len(contacts['cleaned_cells'])/len(p['stains_xy_m']);fraction=len(restored)/len(p['items'])
        cloth_released=all(clear(scene.mapping()['cloth'],f) for f in tail)
        result={'score':clean*fraction if cloth_released else 0.,
                'unit':'clean_and_restored_fraction','clean_fraction':clean,
                'restored':restored,'cloth_released':cloth_released,
                'success':cloth_released and clean>=.97 and len(restored)==len(p['items'])}
    elif scene.task=='grocery':
        lift=contacts['final_lift_seconds']>=p['lift_hold_s']
        items=[n for n in contacts['lifted_items'] if (n!='eggs' or not contacts['egg_broken'])
               and stable_relative(trace,n,'bag')]
        result={'score':len(items) if lift else 0,'unit':'intact_lifted_items','packed':items if lift else [],
                'egg_broken':contacts['egg_broken'],'lift_verified':lift,'success':lift and len(items)==len(p['items'])}
        # A previous crossing may survive while the parcel straddles the
        # mouth. Confirm the whole object is still inside, with hands off.
        from .kraft_bag import SackInterior
        sack = SackInterior(scene)
        retained = set(contacts['entered_through_open_mouth']) & set(contacts['released_items'])
        if contacts['egg_broken']:
            retained.discard('eggs')
        retained = {n for n in retained if stable_relative(trace, n, 'bag')}
        for f in tail:
            if not retained:
                break
            surface = sack.surface(f)
            retained = {n for n in retained if sack.contains(surface, f, n)}
        result['intact_retained'] = sorted(retained)
        from .grocery_progress import evidence
        from .grocery_rules import score
        measurements = evidence(scene,trace,contacts)
        result.update(grocery_evidence=measurements, grocery_score=score(measurements))
    else:
        eligible=contacts['pan_collected']
        if p.get('sweep_transport_protocol')=='bristle-directed-chain-v1':
            if 'pan_transferred_to_bin' not in contacts:raise ValueError('Missing held-pan discharge evidence')
            eligible=contacts['pan_transferred_to_bin']
        collected=[n for n in p['debris'] if n in eligible and
            all(contained(scene,f,n,'bin',p['bin_inner_xy_m'],p['bin_floor_m'],p['bin_rim_m']) and clear(scene.mapping()[n],f) for f in tail)
            and stable(scene.mapping()[n],tail)]
        result={'score':len(collected),'unit':'disposed_crumbs','disposed':collected,
                'total':len(p['debris']),'success':len(collected)==len(p['debris'])}
    if contacts['violations']:result.update(score=0,success=False)
    return {'task':scene.task,'trace_source':trace.source,'validation_level':'offline_contact_and_state_evaluation',
            'native_task_accepted':False,**result}


def stable_relative(trace,name,reference):
    positions=np.array([local(f,reference,f.poses[name][:3]) for f in window(trace,1.)])
    return bool(np.linalg.norm(np.ptp(positions,axis=0))<=.006)
