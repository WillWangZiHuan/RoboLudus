"""Replay the long-handle mirror and the released right pendulum under the published 18 s rule."""
import math
import numpy as np
from agentbenchmark.challenge_evaluation import angle, target
from agentbenchmark.challenge_optics import optical_path


def closeness(error, full, zero):
    return min(1., max(0., (zero-error)/(zero-full)))


def weighted_seconds(task, parameters, dt, end, rows):
    active = False
    first = None
    history = []
    weights = []
    strict = 0
    moving_frames = 0
    last_tick = min(end, round(18/dt))
    body = 'mirror' if task == 'mirror' else 'pendulum_1'
    for tick, frame, contact in rows:
        if tick > last_tick:
            break
        assert abs(frame.t - tick*dt) < 1e-6
        touch = any(body in pair and any(x.startswith('robot:') for x in pair) for pair in contact['pairs'])
        if task == 'mirror':
            if not tick:
                continue
            if touch and not active:
                pose = frame.poses[body]
                if first is None:
                    first = pose
                active = math.dist(pose[:3], first[:3]) > .001 or abs(np.dot(pose[3:], first[3:])) < .99999
            if not active:
                continue
            (_, _, hit), _, _ = optical_path(parameters, frame, report=True)
            if hit is None:
                continue
            ratio = float(np.linalg.norm(hit-target(parameters, frame.t))/parameters['target_radius'])
            if ratio <= 1:
                strict += 1
            else:
                weights.append(.60*closeness(ratio, 1, 8))
        else:
            angles = np.array([angle(frame.poses[name]) for name in ('pendulum_0','pendulum_1')])
            history.append(angles)
            if not tick:
                continue
            active |= touch
            if not active or touch:
                continue
            speed = (angles-history[-2])/dt
            earlier = history[max(0, tick-round(.12/dt))]
            if not np.all((abs(speed)>.15) | (abs(angles-earlier)>.025)):
                continue
            moving_frames += 1
            scaled = speed/parameters['natural_angular_frequencies'][1]
            amp = np.degrees(np.hypot(angles, scaled))
            phase = np.arctan2(-scaled, angles)
            gap = math.degrees(math.acos(np.clip(math.cos(phase[0]-phase[1]),-1,1)))
            diff = abs(amp[0]-amp[1])
            if gap<=22 and diff<=5 and speed[0]*speed[1]>=0 and np.all((amp>=12)&(amp<=34)):
                strict += 1
            else:
                weights.append(.30*closeness(gap,22,180)+.30*closeness(diff,5,45))
    assert tick >= last_tick
    near = math.fsum(weights)*dt
    return strict*dt+near, dict(strict_s=strict*dt, near_equivalent_s=near, positive_motion_frames=moving_frames)
