"""The exported sack has a free floor, articulated panels and two passive springs."""
from itertools import combinations

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from agentbenchmark.folding_sack import FOLDED_DEG, PANELS
from agentbenchmark.household_assets import write_household_scene
from agentbenchmark.household_scenes import grocery


@pytest.fixture(scope='module')
def mounted(tmp_path_factory):
    scene = grocery(1001)
    path = tmp_path_factory.mktemp('grocery') / 'folds.usda'
    write_household_scene(scene, path)
    return scene, Usd.Stage.Open(str(path))


def test_only_the_end_gussets_supply_restoring_torque(mounted):
    scene, stage = mounted
    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
    assert len(joints) == len(scene.joints) == 12
    assert stage.GetPrimAtPath('/World/bag').HasAPI(UsdPhysics.RigidBodyAPI)
    sprung = set()
    for entry in scene.joints:
        prim = joints[entry['name']]
        joint = UsdPhysics.RevoluteJoint(prim)
        assert joint and joint.GetJointEnabledAttr().Get()
        assert joint.GetAxisAttr().Get() == entry['axis']
        assert list(map(str, joint.GetBody0Rel().GetTargets())) == ['/World/'+entry['parent']]
        assert list(map(str, joint.GetBody1Rel().GetTargets())) == ['/World/'+entry['body']]
        np.testing.assert_allclose(joint.GetLocalPos0Attr().Get(), entry['parent_anchor'], atol=1e-8)
        np.testing.assert_allclose(joint.GetLocalPos1Attr().Get(), entry['local_anchor'], atol=1e-8)
        for q in (joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()):
            np.testing.assert_allclose([q.GetReal(), *q.GetImaginary()], entry['frame_q'], atol=1e-7)
        limits = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
        assert limits == pytest.approx(entry['limits_deg'])
        drive = UsdPhysics.DriveAPI(prim, 'angular')
        assert drive.GetTypeAttr().Get() == 'force'
        assert drive.GetTargetVelocityAttr().Get() == 0.
        assert drive.GetTargetPositionAttr().Get() == pytest.approx(entry['rest_deg'])
        damping = scene.parameters['passive_damping_Nms_per_rad']
        assert drive.GetDampingAttr().Get() == pytest.approx(damping*np.pi/180)
        stiffness = drive.GetStiffnessAttr().Get()
        assert stiffness == pytest.approx(entry['spring_Nm_per_rad']*np.pi/180)
        if stiffness:
            assert entry['parent'] == 'bag'
            assert limits == [0., 90.-FOLDED_DEG]
            assert 0. < entry['rest_deg'] < limits[1]
            sprung.add(entry['body'])
        else:
            assert entry['rest_deg'] == 0.
    assert sprung == {'paper_left', 'paper_right'}


def test_only_panels_sharing_a_seam_or_corner_have_collision_filters(mounted):
    _, stage = mounted
    vertices = {'bag': (0, 1, 2, 3), **PANELS}
    expected = {frozenset((a, b)) for a, b in combinations(vertices, 2)
                if set(vertices[a]).intersection(vertices[b])}
    actual = set()
    for name in vertices:
        prim = stage.GetPrimAtPath('/World/'+name)
        relation = prim.GetRelationship('physics:filteredPairs')
        if relation:
            for target in relation.GetTargets():
                assert target.GetParentPath() == '/World'
                actual.add(frozenset((name, target.name)))
    assert actual == expected


def test_rendered_sheets_and_glued_walls_meet_the_collision_seams(mounted):
    scene, stage = mounted
    for name, corners in scene.parameters['paper_facets'].items():
        root = f'/World/{name}'
        part, = scene.mapping()[name].parts
        collider = stage.GetPrimAtPath(root+'/shape_0')
        assert collider.HasAPI(UsdPhysics.CollisionAPI)
        if len(corners) == 3:
            hull = UsdGeom.Mesh(collider)
            np.testing.assert_allclose(hull.GetPointsAttr().Get(), part.prism_vertices(), atol=1e-8)
            assert UsdPhysics.MeshCollisionAPI(collider).GetApproximationAttr().Get() == 'convexHull'
        else:
            assert collider.IsA(UsdGeom.Cube)
        sheet = UsdGeom.Mesh.Get(stage, root+'/rebuilt/sheet')
        points = np.asarray(sheet.GetPointsAttr().Get())
        for corner in corners:
            assert np.linalg.norm(points-corner, axis=1).min() < 1e-7
        hem = UsdGeom.Mesh.Get(stage, root+'/rebuilt/hem')
        assert bool(hem) == (name in scene.parameters['rim_edges'])
        for mesh in (sheet, hem) if hem else (sheet,):
            assert mesh.GetDoubleSidedAttr().Get()
            uv = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Get())
            assert np.linalg.matrix_rank(uv-uv.mean(axis=0)) == 2
    for i, wall in enumerate(scene.parameters['glued_base_walls']):
        mesh = UsdGeom.Mesh.Get(stage, f'/World/bag/rebuilt/wall_{i}')
        np.testing.assert_allclose(mesh.GetPointsAttr().Get(), wall, atol=1e-8)
        assert stage.GetPrimAtPath(f'/World/bag/shape_{i+1}').HasAPI(UsdPhysics.CollisionAPI)
