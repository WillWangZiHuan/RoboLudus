"""A rectangular bounding box alone cannot establish a legal lift."""
import numpy as np
import pytest

from agentbenchmark.evaluation import Trace
from agentbenchmark.household_evaluation import contained, evaluate
from agentbenchmark.household_scenes import grocery
from test_folded_grocery_contacts import hold_aloft, lower_into_bag, move_item


@pytest.mark.parametrize('x,strict,total', [
    (.050, True, 28.),    # Fully inside.
    (.057, False, 28.),   # Only a shallow crease contact.
    (.061, False, 16.),   # Piercing the gusset loses retention and lift.
])
def test_lift_checks_the_real_gusset_inside_the_rectangular_bounds(x, strict, total):
    scene = grocery(1001)
    p = scene.parameters
    state, frames = lower_into_bag(scene, 'can', dt=.02)
    assert state.entered == {'can'}
    move_item(state, frames, 'can', [x, 0., .055])
    hold_aloft(state, frames, 1)
    f = frames[-1]
    assert contained(scene, f, 'can', 'bag', p['bag_inner_xy_m'], p['bag_floor_m'], p['bag_rim_m'])
    sack = state.sack_interior
    shell = sack.surface(f)
    assert sack.contains(shell, f, 'can') is strict
    assert sack.volume_fraction(shell, f, 'can') > .95
    decision_end = f.t
    hold_aloft(state, frames, 150, decision=False)
    trace = Trace(frames, decision_end, state.dt, 'synthetic_fixture')
    result = evaluate(scene, trace, state.report())
    assert result['lift_verified']
    assert result['packed'] == (['can'] if strict else [])
    assert result['grocery_score']['total'] == total


@pytest.mark.parametrize('yaw', [0., 90., 180., 270.])
def test_walls_and_floor_block_entry_in_any_bag_orientation(yaw):
    from scipy.spatial.transform import Rotation
    from agentbenchmark.kraft_bag import SackInterior
    from test_fold_flat_sack import OPEN_DEG, PANELS, folded_frame
    scene = grocery(1001)
    sack = SackInterior(scene)
    f = folded_frame(scene, OPEN_DEG)
    origin = np.asarray(f.poses['bag'][:3])
    turn = Rotation.from_euler('z', yaw, degrees=True)
    for name in ('bag', *PANELS):
        pose = f.poses[name]
        pose[:3] = origin + turn.apply(pose[:3]-origin)
        pose[3:] = np.roll((turn * Rotation.from_quat(np.roll(pose[3:], -1))).as_quat(), 1)
    paper = sack.paper(f)
    shell = sack.surface(f, paper)
    floor = shell[len(sack.faces)+len(sack.rim):]
    for dx, dy in [(-.088, 0.), (.088, 0.), (0., -.070), (0., .070)]:
        # The egg carton lies entirely below the first hinge.
        f.poses['eggs'][:3] = origin + turn.apply([dx, dy, .021])
        assert sack.intersects(paper, f, 'eggs')
        assert not sack.contains(shell, f, 'eggs')
    f.poses['eggs'][:3] = origin + [0., 0., .002]
    assert sack.intersects(floor, f, 'eggs')
    assert not sack.contains(shell, f, 'eggs')
