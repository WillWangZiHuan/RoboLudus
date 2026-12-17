from types import SimpleNamespace

import numpy as np
import pytest

from agentbenchmark.geometry import quat
from agentbenchmark.paper_creases import PaperCreases


def material():
    hinge = dict(parent='a', body='b', frame_q=quat([0, 0, 1], np.pi / 2),
                 spring_Nm_per_rad=.0264, rest_deg=0.)
    return PaperCreases(SimpleNamespace(joints=[hinge], parameters={
        'crease_yield_angle_deg': 15., 'crease_target_resolution_deg': .015}))


def orientations(degrees):
    # The bodies share a world rotation about z. The hinge itself bends about local y.
    q = np.asarray(quat([0, 0, 1], 1.21))
    r = np.asarray(quat([0, 1, 0], np.deg2rad(degrees)))
    product = [q[0]*r[0]-q[1:]@r[1:], *(q[0]*r[1:]+r[0]*q[1:]+np.cross(q[1:], r[1:]))]
    return [q, product]


def test_crease_load_unload_and_reverse_with_positive_work():
    model = material()
    for angle, rest in [(0, 0), (10, 0), (40, 25), (55, 40), (50, 40), (25, 40), (-5, 10)]:
        model.advance(orientations(angle))
        assert model.rest[0] == pytest.approx(rest)
    assert model.plastic_work_j == pytest.approx(.0264*np.deg2rad(15)*np.deg2rad(70))


def test_quaternion_sign_and_small_solver_jitter_do_not_change_fold():
    model = material()
    pose = np.array(orientations(35))
    model.advance(pose)
    work = model.plastic_work_j
    for p in [pose*[-1., -1., -1., -1.], [-pose[0], pose[1]], orientations(35.01)]:
        assert not model.advance(p).size
    assert model.plastic_work_j == work


def test_rigid_body_rotation_at_rest_never_opens_the_fold():
    model = material()
    for angle in np.linspace(-np.pi, np.pi, 32):
        q = quat([1, 2, -1], angle)
        assert not model.advance([q, q]).size
    assert model.rest.tolist() == [0.]
    assert model.plastic_work_j == 0.


def test_mounted_fold_updates_angular_targets_once(tmp_path):
    from pxr import Usd, UsdPhysics
    from agentbenchmark.household_assets import write_household_scene
    from agentbenchmark.household_scenes import build
    from agentbenchmark.paper_creases import MountedPaperCreases

    scene = build('grocery', 1001)
    path = tmp_path / 'grocery.usda'
    write_household_scene(scene, path)
    stage = Usd.Stage.Open(str(path))
    folds = MountedPaperCreases(scene, stage, '/World')
    hinges = scene.joints
    facets = set(scene.parameters['paper_facets'])

    assert len(hinges) == 48 and len(facets) == 32
    orientations = np.tile([1., 0., 0., 0.], (len(folds.material.names), 1))
    target = next(i for i,h in enumerate(hinges) if h['parent'] != 'bag')
    orientations[folds.material.children[target]] = quat(folds.material.axes[target], np.deg2rad(110))
    changed = folds.advance(orientations)
    assert target in changed and len(changed) < len(hinges)
    for i, attr in enumerate(folds.targets):
        if i in changed:
            assert attr.Get() == pytest.approx(folds.material.rest[i])
    assert not folds.advance(orientations).size
