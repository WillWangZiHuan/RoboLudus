"""Finite optical rays shared by the mirror camera overlay and the scorer."""
from functools import lru_cache
import math

import numpy as np

from .challenge_scenes import build, mirror
from .scenes import table
import random
from .geometry import rotation


def box_entry(origin, direction, lower, upper):
    near, far = -math.inf, math.inf
    for x, d, lo, hi in zip(origin, direction, lower, upper):
        if abs(d) < 1e-10:
            if x < lo or x > hi:
                return math.inf
            continue
        a, b = (lo-x)/d, (hi-x)/d
        near = max(near, min(a, b))
        far = min(far, max(a, b))
        if near > far:
            return math.inf
    return max(0., near) if far > 1e-6 else math.inf


def cylinder_entry(o, d, radius, height):
    half = height / 2
    hits = []
    a = d[0]**2 + d[1]**2
    b = o[0]*d[0] + o[1]*d[1]
    disc = b*b - a*(o[0]**2 + o[1]**2 - radius**2)
    if a > 1e-12 and disc >= 0:
        for t in ((-b-math.sqrt(disc))/a, (-b+math.sqrt(disc))/a):
            if t > 1e-6 and abs(o[2]+t*d[2]) <= half:
                hits.append(t)
    if abs(d[2]) > 1e-10:
        for z in (-half, half):
            t = (z-o[2])/d[2]
            if t > 1e-6 and (o[0]+t*d[0])**2 + (o[1]+t*d[1])**2 <= radius**2:
                hits.append(t)
    return min(hits, default=math.inf)


@lru_cache(maxsize=2)
def fixture_shapes():
    # Static optical fixtures have the same geometry for all target phases.
    parts = []
    bodies = [table()]
    mirror(bodies, {}, [], random.Random(0))
    for body in bodies:
        if not body.static:
            continue
        basis = rotation(body.q)
        for part in body.parts:
            parts.append((body.name, part.kind, body.position + basis @ part.center,
                          basis @ rotation(part.q), np.asarray(part.size)))
    return parts


@lru_cache(maxsize=1)
def yoke_parts():
    return [(np.asarray(part.center), np.asarray(part.size)) for part
            in build('mirror').mapping()['mirror_yoke'].parts]


def optical_path(p, frame, *, report=False):
    """Return the last point of each visible leg and any illuminated screen point."""
    origin = np.asarray(p['source'])
    direction = np.asarray(p['direction'])
    pose = frame.poses['mirror']
    basis = rotation(pose[3:])
    center = np.asarray(pose[:3])
    local_source = (origin-center) @ basis
    local_ray = direction @ basis
    mirror_box = np.array([.0515,.0405,.004])
    handles = p['mirror_handle_boxes']
    yp = frame.poses['mirror_yoke']
    basis_yoke = rotation(yp[3:])
    shapes = fixture_shapes() + [('mirror_yoke', 'box', np.asarray(yp[:3])+basis_yoke@offset,
                                  basis_yoke, size) for offset,size in yoke_parts()]

    def cast(start, ray, incident):
        # A ray leaving the apparatus is drawn to the edge of the work volume.
        limits = [(.70,.60,.75),(-.70,-.60,-.05)]
        distances = [(bound-pos)/v for plane in limits for bound,pos,v in zip(plane,start,ray)
                     if abs(v)>1e-10 and (bound-pos)/v>1e-6]
        length = min(distances)
        name = 'boundary'
        for lo, hi in frame.robot_boxes:
            entry = box_entry(start, ray, lo, hi)
            if entry < length:
                length, name = entry, 'robot'
        for obj, kind, pos, rot, size in shapes:
            if incident and obj == 'lamp':
                continue
            o, d = (start-pos) @ rot, ray @ rot
            entry = (box_entry(o,d,-size/2,size/2) if kind=='box'
                     else cylinder_entry(o,d,*size))
            if entry < length:
                length, name = entry, obj
        local_o, local_d = (start-center) @ basis, ray @ basis
        for handle_center, size in handles:
            half = np.asarray(size)/2
            entry = box_entry(local_o-handle_center,local_d,-half,half)
            if entry < length:
                length, name = entry, 'handle'
        if incident:
            entry = box_entry(local_source,local_ray,-mirror_box,mirror_box)
            if entry < length:
                length, name = entry, 'mirror'
        return start+length*ray, name

    hit, obj = cast(origin,direction,True)
    local = (hit-center) @ basis
    if (obj!='mirror' or local_ray[2]>=-1e-8 or abs(local[2]-.004)>1e-6
            or abs(local[0])>.04975 or abs(local[1])>.03875):
        result = (hit, None, None)
        return (result, obj, None) if report else result
    normal = basis[:,2]
    outgoing = direction-2*local_ray[2]*normal
    end, obj = cast(hit,outgoing,False)
    on_screen = (obj=='screen' and abs(end[1]-p['screen_y'])<1e-6
                 and abs(end[0])<=p['screen_half_size'][0]
                 and abs(end[2]-p['screen_center_z'])<=p['screen_half_size'][1])
    result = (hit, end, end if on_screen else None)
    return (result, 'mirror', obj) if report else result
