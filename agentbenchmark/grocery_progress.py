"""Observable packing milestones for the folded grocery sack.

The strict whole-object and final-lift checks remain separate diagnostics.
These measurements never enter a policy observation.
"""
from collections import Counter, deque
import math

import numpy as np

from .evaluation import window
from .geometry import corners, rotation
from .grocery_rules import MIN_SUPPORTED_FRACTION
from .kraft_bag import SackInterior


def vertical_impulses(events, items):
    """Signed vertical impulse on each parcel by source, in N s."""
    from .household_evaluation import actor
    loads = {name: Counter() for name in items}
    for event in events:
        if not event.get('actual_contact') or event.get('event') == 'lost':
            continue
        a, b = map(actor, event['actors'])
        if a not in loads and b not in loads:
            continue
        # The recorded impulse acts on actor zero. Actor one gets its opposite.
        impulse = sum(p['impulse_Ns'][2] for p in event['points'])
        if not math.isfinite(impulse):
            raise ValueError('Non-finite grocery contact impulse')
        if a in loads:
            loads[a][b] += impulse
        if b in loads:
            loads[b][a] -= impulse
    return loads


def supported_items(loads):
    """Follow positive net support from the bag through any stacked parcels."""
    def bag_part(name):
        return name == 'bag' or name.startswith('paper_')

    parents = {name: {k for k, impulse in forces.items() if impulse > 1e-12}
               for name, forces in loads.items()}
    # External support travels through a stack, including where a second
    # path leads to the bag. Do not disqualify unrelated parcels.
    external = {k for sources in parents.values() for k in sources
                if not bag_part(k) and k not in loads}
    while added := {k for k, sources in parents.items() if k not in external and sources & external}:
        external.update(added)
    supported = set()
    pending = {}
    for name, forces in loads.items():
        # Ignore roundoff left after removal of old samples from the window.
        if name in external or sum(forces.values()) <= 1e-12:
            continue
        if any(bag_part(k) for k in parents[name]):
            supported.add(name)
        else:
            pending[name] = parents[name]
    while added := {k for k, parents in pending.items() if parents & supported}:
        supported.update(added)
        for name in added:
            del pending[name]
    return supported


class PackingProgress:
    """Follow individual parcels from above the rim through release and lift."""

    def __init__(self, scene, sack, dt):
        self.p = scene.parameters
        self.sack = sack
        self.bag_parts = {'bag', *self.p['paper_facets']}
        self.dt = dt
        self.open_ticks = self.peak_open = 0
        self.last_command = -math.inf
        self.overhead = set()
        self.above_closed = {}
        self.partial = set()
        self.support_window = deque(maxlen=max(1, round(.5 / dt)))
        self.approaching = set()
        self.inside = set()
        self.entered = set()
        self.released_ticks = {}
        self.lifts = {}
        self.best = {}
        self.stack_lifts = {}
        self.stack_best = {}
        self.hold_ticks = max(1, round(.5 / dt))

    def _leave(self, name):
        self.approaching.discard(name)
        self.partial.discard(name)
        self.inside.discard(name)
        self.released_ticks.pop(name, None)
        self.lifts.pop(name, None)
        self.stack_lifts.pop(name, None)
        self.stack_best.pop(name, None)

    def step(self, frame, state, pairs, rim, gap, bottom, tilt_cos, pinch_clear, decision, events):
        if decision:
            self.last_command = state.count
        if state.opened_by_hand and gap >= .10:
            self.open_ticks += 1
            self.peak_open = max(self.peak_open, self.open_ticks)
        else:
            self.open_ticks = 0
        # A small placement error changes only this parcel's credit. Permit
        # the last released item to finish falling during terminal observation.
        may_enter = (state.count - self.last_command) * self.dt <= .35 + 1e-9
        # Tipping interrupts entry, release and lift windows. It is not
        # evidence that a parcel already through the mouth has fallen out.
        upright = tilt_cos >= math.cos(math.radians(45))
        # The opening parcel can already straddle the rim when the folds
        # spring apart. Preserve its approach only from above the closed bag.
        bodies = self.sack.bodies
        origin = np.asarray(frame.poses['bag'][:3])
        axes = rotation(frame.poses['bag'][3:])
        high = rim[:,2].max()
        if not upright:
            self.above_closed.clear()
        elif not state.opened_by_hand and decision:
            for name in state.picked_up:
                if ((corners(bodies[name], frame.poses[name])-origin) @ axes[:,2]).min() > high:
                    self.above_closed[name] = state.count
        elif state.opened_by_hand:
            name = state.opening_parcel
            if name and (state.count-self.above_closed.get(name, -math.inf))*self.dt <= .35 + 1e-9:
                self.overhead.add(name)
            self.above_closed.clear()
        if not state.opened_by_hand or not upright:
            self.support_window.clear()
            self.overhead.clear()
            self.approaching.clear()
            self.released_ticks.clear()
            if not state.opened_by_hand:
                self.inside.clear()
                self.partial.clear()
                self.lifts.clear()
                self.stack_lifts.clear()
                self.stack_best.clear()
            if not self.inside and not self.partial:
                return
        paper = surface = None
        eligible = set()
        released = set()
        for name in self.p['items']:
            pos = np.asarray(frame.poses[name][:3])
            if name not in self.inside and name not in self.partial:
                if not upright:
                    continue
                lowest = ((corners(bodies[name],frame.poses[name])-origin) @ axes[:,2]).min()
                if lowest > high:
                    self.overhead.add(name)
                    self.approaching.discard(name)
                    continue
                if name in self.overhead:
                    self.overhead.remove(name)
                    self.approaching.add(name)
                if not may_enter or name not in self.approaching:
                    self._leave(name)
                    continue
            if surface is None:
                paper = self.sack.paper(frame)
                surface = self.sack.surface(frame, paper)
                n = len(self.sack.faces)
                lid = surface[n:n+len(self.sack.rim)]
            # Small numerical and edge-contact errors must not erase progress.
            # A path through a wall or the floor is never an alternative entrance.
            if (self.sack.intersects(paper, frame, name, tolerance=.004)
                    or self.sack.intersects(surface[n+len(lid):], frame, name)):
                self._leave(name)
                continue
            centered = self.sack.encloses_center(surface, pos)
            if name not in self.inside and centered:
                if not upright or not may_enter or not self.sack.mouth_crossed(state.previous, frame, name, lid):
                    self._leave(name)
                    continue
                self.partial.discard(name)
                self.stack_best.pop(name, None)
                self.stack_lifts.pop(name, None)
                self.released_ticks.pop(name, None)
                self.inside.add(name)
                self.approaching.discard(name)
            if not centered:
                # A top layer can rest across the moving cap. This only
                # nominates a candidate, never awards entry on contact.
                if not self.sack.intersects(lid, frame, name, tolerance=0.):
                    if name in self.inside or name in self.partial:
                        self._leave(name)
                    continue
                if name in self.inside:
                    self.lifts.pop(name, None)
                self.inside.discard(name)
                self.approaching.discard(name)
                self.partial.add(name)
            # Even while tipped, enforce the wall, floor and containment tests
            # above. A lost parcel must make a fresh valid top entry.
            if not upright:
                continue
            unsupported = any(name in pair and any(k == 'table' or k.startswith('robot:') for k in pair)
                              for pair in pairs)
            if unsupported:
                self.released_ticks[name] = 0
            else:
                self.released_ticks[name] = self.released_ticks.get(name,0) + 1
                released.add(name)
            if centered and self.released_ticks[name]*self.dt >= .2-1e-9:
                self.entered.add(name)
            # Best half-second of real rim support. A 5 cm lift is worth 5/7
            # of a 7 cm lift. Brief contact jitter costs only the missing samples.
            if unsupported or bottom <= .001 or tilt_cos < math.cos(
                    math.radians(self.p['maximum_tilt_degrees'])):
                continue
            eligible.add(name)
        if upright:
            self.support_window.append(vertical_impulses(events, released))
        if eligible or self.lifts or self.stack_lifts:
            height = min(1., float(bottom / self.p['lift_height_m'])) if pinch_clear else 0.
            # Provisional loads must never make a different item eligible
            # for support or backdate lift credit before actual entry.
            self._weigh(eligible - self.partial, height, events)
            if self.partial:
                self._weigh(eligible, height, events, stacked=True)
            else:
                self.stack_lifts.clear()

    def _weigh(self, eligible, height, events, *, stacked=False):
        windows = self.stack_lifts if stacked else self.lifts
        best = self.stack_best if stacked else self.best
        # Integrate contact impulses over the same window as height. Individual
        # solver substeps can have zero load even while the bag is suspended.
        impulses = vertical_impulses(events, eligible | self.bag_parts) if eligible and height else {}
        # A parcel outside the bag can prop up the floor or the paper even
        # when the pads touch the rim. Only upward support invalidates a sample.
        if impulses and any(value > 1e-12 and source not in eligible and source not in self.bag_parts
                            and not source.startswith('robot:')
                            for part in self.bag_parts for source, value in impulses[part].items()):
            height = 0.
        loads = {}
        # Keep the half-second clock running through invalid samples, using
        # zero for their contribution. Leaving the bag still ends the window.
        for name in eligible | windows.keys():
            history, total, forces = windows.get(name, (deque(), 0., Counter()))
            sample = height if name in eligible else 0.
            row = impulses[name] if sample else {}
            # Record eligibility when the impulse happened. A parcel that
            # enters later cannot retroactively support an earlier lift.
            for source in (row.keys() & self.p['items']) - eligible:
                row['outside:' + source] = row.pop(source)
            history.append((sample, row))
            total += sample
            forces.update(row)
            if len(history) > self.hold_ticks:
                old_height, old_impulses = history.popleft()
                total -= old_height
                forces.subtract(old_impulses)
            windows[name] = history, total, forces
            if name in eligible:
                loads[name] = forces
            best.setdefault(name, 0.)
        for name in supported_items(loads):
            if not stacked or name in self.partial:
                fraction = windows[name][1] / self.hold_ticks
                best[name] = max(best[name], min(1., fraction))

    def _terminal_support(self):
        if len(self.support_window) < self.hold_ticks:
            return []
        # A supporting parcel must itself have been released throughout.
        names = set.intersection(*(set(row) for row in self.support_window))
        loads = {name: Counter() for name in names}
        for row in self.support_window:
            for name in names:
                loads[name].update(row[name])
        return sorted(supported_items(loads))

    def report(self):
        return dict(usable_open_s=self.peak_open*self.dt, seated_through_mouth=sorted(self.entered),
                    terminal_support=self._terminal_support(),
                    partial_lift_fraction={n:round(self.stack_best[n],8)
                                           for n in sorted(self.partial & self.stack_best.keys())},
                    released_in_bag=sorted(n for n in self.inside | self.partial if
                                           self.released_ticks.get(n,0)*self.dt >= .5-1e-9),
                    supported_lift_fraction={n:round(self.best[n],8) for n in sorted(self.best)})


def evidence(scene, trace, contacts):
    """Check release, physical support and how much of each item remains inside."""
    progress = contacts['packing_progress']
    entered = set(contacts['ever_entered_through_open_mouth']) | set(progress['seated_through_mouth'])
    supported = set(progress.get('terminal_support', ()))
    candidates = set(progress['released_in_bag']) & (entered | supported)
    fractions = {}
    if candidates:
        sack = SackInterior(scene)
        tail = window(trace, .5)
        for name in candidates:
            local = [(np.asarray(f.poses[name][:3])-f.poses['bag'][:3]) @ rotation(f.poses['bag'][3:])
                     for f in tail]
            if np.linalg.norm(np.ptp(local,axis=0)) <= .010:
                fractions[name] = 1.
        for f in tail:
            if not fractions:
                break
            shell = sack.surface(f)
            for name in fractions:
                if not sack.contains(shell,f,name):
                    fractions[name] = min(fractions[name], sack.volume_fraction(shell,f,name))
    partial = {n for n, f in fractions.items()
               if n in supported and f >= MIN_SUPPORTED_FRACTION and (n not in entered or f < .75)}
    entered.update(partial)
    lifts = dict(progress['supported_lift_fraction'])
    for name in partial:
        if name in progress.get('partial_lift_fraction', {}):
            lifts[name] = max(lifts.get(name, 0.), progress['partial_lift_fraction'][name])
    return dict(hand_opened=contacts['hand_opened'], usable_open_s=progress['usable_open_s'],
                supported_partial=sorted(partial),
                picked_up=contacts['picked_up_items'], entered=sorted(entered),
                retained_fraction={k:round(v,6) for k,v in sorted(fractions.items()) if k in entered},
                lift_fraction={k:v for k,v in lifts.items() if k in entered},
                egg_broken=contacts['egg_broken'])
