"""Rounded, rate-independent elastic–plastic angular hinges for folded paper."""
import numpy as np

from .geometry import rotation


class PaperCreases:
    """The natural angle follows a physical fold only after its elastic range is exceeded."""

    def __init__(self, scene):
        joints = scene.joints
        self.names = sorted({n for j in joints for n in (j['body'], j['parent'])})
        self.parents = np.array([self.names.index(j['parent']) for j in joints])
        self.children = np.array([self.names.index(j['body']) for j in joints])
        self.axes = np.array([rotation(j['frame_q'])[:, 0] for j in joints])
        self.stiffness = np.array([j['spring_Nm_per_rad'] for j in joints])
        self.rest = np.array([j['rest_deg'] for j in joints], dtype=float)
        self.yield_angle = scene.parameters['crease_yield_angle_deg']
        self.resolution = scene.parameters['crease_target_resolution_deg']
        self.plastic_work_j = 0.

    def advance(self, orientations):
        q = np.asarray(orientations)
        parent, child = q[self.parents], q[self.children]
        # The hinge axis is authored in each body's local frame. Project the
        # vector part of the relative quaternion on it to obtain the axial twist.
        vector = (parent[:, :1] * child[:, 1:] - child[:, :1] * parent[:, 1:]
                  - np.cross(parent[:, 1:], child[:, 1:]))
        scalar = (parent * child).sum(axis=1)
        angle = np.degrees(2 * np.arctan2((vector * self.axes).sum(axis=1), scalar))
        angle = (angle + 180.) % 360. - 180.
        target = angle - np.clip(angle - self.rest, -self.yield_angle, self.yield_angle)
        delta = target - self.rest
        changed = np.flatnonzero(abs(delta) > self.resolution)
        self.plastic_work_j += float(np.sum(self.stiffness[changed] * np.deg2rad(self.yield_angle)
                                             * np.abs(np.deg2rad(delta[changed]))))
        self.rest[changed] = target[changed]
        return changed


class MountedPaperCreases:
    def __init__(self, scene, stage, root):
        from pxr import UsdPhysics
        self.material = PaperCreases(scene)
        self.targets = []
        for joint in scene.joints:
            prim = stage.GetPrimAtPath(root + '/' + joint['name'])
            drive = UsdPhysics.DriveAPI.Get(prim, 'angular')
            if not np.isclose(drive.GetStiffnessAttr().Get(), joint['spring_Nm_per_rad'] * np.pi / 180.,
                              rtol=1e-6, atol=1e-10):
                raise ValueError('Mounted paper crease stiffness disagrees with its task')
            self.targets.append(drive.GetTargetPositionAttr())

    def advance(self, orientations):
        changed = self.material.advance(orientations)
        for i in changed:
            self.targets[i].Set(float(self.material.rest[i]))
        return changed
