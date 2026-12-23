"""Observable packing milestones for the folded grocery sack.

The strict whole-object and final-lift checks remain separate diagnostics.
These measurements never enter a policy observation.
"""
from collections import deque
import math

import numpy as np

from .evaluation import window
from .geometry import corners, rotation
from .kraft_bag import SackInterior


class PackingProgress:
    """Follow individual parcels from above the rim through release and lift."""

    def __init__(self, scene, sack, dt):
        self.p = scene.parameters
        self.sack = sack
        self.dt = dt
        self.open_ticks = self.peak_open = 0
        self.last_command = -math.inf
        self.overhead = set()
        self.approaching = set()
        self.inside = set()
        self.entered = set()
        self.released_ticks = {}
        self.lifts = {}
        self.best = {}
        self.hold_ticks = max(1, round(.5 / dt))

    def _leave(self, name):
        self.approaching.discard(name)
        self.inside.discard(name)
        self.released_ticks.pop(name, None)
        self.lifts.pop(name, None)

    def step(self, frame, state, pairs, rim, gap, bottom, tilt_cos, pinch_clear, decision):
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
        if not state.opened_by_hand or tilt_cos < math.cos(math.radians(45)):
            self.overhead.clear()
            for name in self.inside | self.approaching:
                self._leave(name)
            return
        bodies = self.sack.bodies
        origin = np.asarray(frame.poses['bag'][:3])
        axes = rotation(frame.poses['bag'][3:])
        high = rim[:,2].max()
        paper = surface = None
        for name in self.p['items']:
            pos = np.asarray(frame.poses[name][:3])
            if name not in self.inside:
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
            if name not in self.inside:
                if not self.sack.mouth_crossed(state.previous, frame, name, lid):
                    continue
                self.inside.add(name)
                self.approaching.discard(name)
            if not self.sack.encloses_center(surface, pos):
                self._leave(name)
                continue
            unsupported = any(name in pair and any(k == 'table' or k.startswith('robot:') for k in pair)
                              for pair in pairs)
            if unsupported:
                self.released_ticks[name] = 0
            else:
                self.released_ticks[name] = self.released_ticks.get(name,0) + 1
            if self.released_ticks[name]*self.dt >= .2-1e-9:
                self.entered.add(name)
            # Best half-second of real rim support. A 5 cm lift is worth 5/7
            # of a 7 cm lift. Brief contact jitter costs only the missing samples.
            if unsupported or bottom <= .001 or tilt_cos < math.cos(
                    math.radians(self.p['maximum_tilt_degrees'])):
                self.lifts.pop(name, None)
                continue
            height = min(1., float(bottom / self.p['lift_height_m'])) if pinch_clear else 0.
            history, total = self.lifts.get(name, (deque(), 0.))
            history.append(height)
            total += height
            if len(history) > self.hold_ticks:
                total -= history.popleft()
            self.lifts[name] = history, total
            self.best[name] = max(self.best.get(name,0.), min(1., total/self.hold_ticks))

    def report(self):
        return dict(usable_open_s=self.peak_open*self.dt, seated_through_mouth=sorted(self.entered),
                    released_in_bag=sorted(n for n in self.inside if
                                           self.released_ticks.get(n,0)*self.dt >= .5-1e-9),
                    supported_lift_fraction={n:round(self.best[n],8) for n in sorted(self.best)})


def evidence(scene, trace, contacts):
    """Check release, physical support and how much of each item remains inside."""
    progress = contacts['packing_progress']
    entered = set(contacts['ever_entered_through_open_mouth']) | set(progress['seated_through_mouth'])
    candidates = set(progress['released_in_bag']) & entered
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
    return dict(hand_opened=contacts['hand_opened'], usable_open_s=progress['usable_open_s'],
                picked_up=contacts['picked_up_items'], entered=sorted(entered),
                retained_fraction={k:round(v,6) for k,v in sorted(fractions.items())},
                lift_fraction={k:v for k,v in progress['supported_lift_fraction'].items() if k in entered},
                egg_broken=contacts['egg_broken'])
