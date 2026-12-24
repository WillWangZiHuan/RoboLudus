"""A kraft grocery sack with a reinforced base and inward-folding end gussets.

The long sides and the four corner triangles rotate together. Only the
two end folds are sprung. The bag, including its bottom, is always free.
"""
import math

import numpy as np

from .geometry import Body, Part
from .kraft_bag import PAPER, THICKNESS, basis

VERSION = 'folded-kraft-sack-v8'
WIDTH = .176
DEPTH = .140
FLOOR = .002
PLINTH = .038
FOLDED_DEG = 24.
MATERIAL = 'precreased-gusset-v2'
REST_DEG = 80.31
STIFFNESS = .0011612

# Viewed from above, the bottom is 0..3 counter-clockwise. Its raised
# corners are 4..7. The two inward tips in the top edge are 8 and 9.
PANELS = {
    'paper_front': (0, 1, 5, 4),
    'paper_back': (2, 3, 7, 6),
    'paper_right': (1, 2, 8),
    'paper_right_front': (1, 8, 5),
    'paper_right_back': (8, 2, 6),
    'paper_left': (3, 0, 9),
    'paper_left_back': (3, 9, 7),
    'paper_left_front': (9, 0, 4),
}
RIM = (4, 5, 8, 6, 7, 9)


def fold_vertices(angle_deg):
    """Stress-free assembly geometry for a given end fold, in bag coordinates."""
    w, d = WIDTH / 2, DEPTH / 2
    phi = math.radians(angle_deg)
    # The diagonal from each floor corner to its end tip has length sqrt(2)*d.
    # The remaining triangle has two equal legs of length d. This imposes
    # tan(theta/2) = sin(phi) without stretching either sheet of paper.
    theta = 2 * math.atan(math.sin(phi))
    y, z = d * (1 - math.cos(theta)), d * math.sin(theta)
    x, h = w - d * math.cos(phi), d * math.sin(phi)
    return np.array([(-w, -d, 0), (w, -d, 0), (w, d, 0), (-w, d, 0),
                     (-w, -y, z), (w, -y, z), (w, y, z), (-w, y, z),
                     (x, 0, h), (-x, 0, h)]) + (0., 0., FLOOR+PLINTH)


def _panel(vertices):
    # All triangles are isosceles, with the longest edge listed first.
    a, b = vertices[:2]
    x, y = b - a, vertices[-1] - (a + b) / 2 if len(vertices) == 3 else vertices[-1] - a
    span, rise = np.linalg.norm(x), np.linalg.norm(y)
    x, y = x / span, y / rise
    shape = 'triangular_prism' if len(vertices) == 3 else 'box'
    # NumPy's vector norm can differ by one ulp across CPU architectures.
    # Canonicalize only the authored collider, never the live measurements.
    q = tuple(round(float(c), 14) for c in basis(x, y, np.cross(x, y)))
    return Part(shape, (round(float(span), 12), round(float(rise), 12), THICKNESS), q=q)


def build_sack():
    origin = np.array([0., -.265, .001])
    vertices = fold_vertices(FOLDED_DEG)
    # The glued bottom folds form a shallow tray. Its four walls belong to
    # the free floor body and meet the first moving paper creases exactly.
    parts = [Part('box', (WIDTH, DEPTH, FLOOR), (0., 0., FLOOR/2))]
    walls = []
    for i in range(4):
        a,b = vertices[[i,(i+1)%4]]
        low = np.array((0.,0.,PLINTH))
        walls.append(np.array([a-low,b-low,b,a]).tolist())
        size = (WIDTH,THICKNESS,PLINTH) if i%2==0 else (THICKNESS,DEPTH,PLINTH)
        parts.append(Part('box',size,tuple((a+b-low)/2)))
    bottom = Body('bag', parts, tuple(origin), density=480., friction=.76,
                  color=PAPER, role='container')
    bodies = [bottom]
    offsets = {'bag': np.zeros(3)}
    facets, edges, rim_edges = {}, {}, {}
    rim_nodes, base_nodes = {}, {}
    for name, ids in PANELS.items():
        polygon = vertices[list(ids)]
        center = polygon.mean(axis=0)
        offsets[name] = center
        facets[name] = (polygon-center).tolist()
        bodies.append(Body(name, [_panel(polygon)], tuple(origin+center),
                           density=125., friction=.75, color=PAPER, role='paper'))
        for i, j in zip(ids, ids[1:]+ids[:1]):
            key = tuple(sorted((i, j)))
            if min(key) >= 4:
                # Boundary winding of the open shell is opposite its closing cap.
                rim_edges[name] = (vertices[[j, i]] - center).tolist()
                rim_nodes[j] = (name, rim_edges[name][0])
            else:
                edges.setdefault(key, []).append((name, i, j))
                if max(key) < 4:
                    base_nodes[i] = (name, (vertices[i]-center).tolist())

    joints = []
    for key, owners in edges.items():
        child, i, j = owners[0]
        at_base = max(key) < 4
        if len(owners) != (1 if at_base else 2):
            raise ValueError('Unpaired paper crease')
        parent = 'bag' if at_base else owners[1][0]
        axis = vertices[j] - vertices[i]
        axis /= np.linalg.norm(axis)
        z = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        z /= np.linalg.norm(z)
        mid = (vertices[i]+vertices[j])/2
        # Folding stops keep a finger slot and prevent the gussets inverting.
        # At the stop gravity holds the broad faces down. Once the end folds
        # rotate far enough their passive restoring moment overcomes gravity.
        # Under load the side folds keep a small V at the rim. They can still
        # flex all the way to vertical as goods go through the opening.
        sprung = at_base and child in ('paper_left', 'paper_right')
        travel = 90. - FOLDED_DEG
        joints.append(dict(
            name=f'crease_{key[0]}_{key[1]}', parent=parent, body=child, axis='X',
            parent_anchor=(mid-offsets[parent]).tolist(), local_anchor=(mid-offsets[child]).tolist(),
            frame_q=basis(axis, np.cross(z, axis), z),
            limits_deg=[0., travel] if sprung else [-155., 155.],
            rest_deg=REST_DEG-FOLDED_DEG if sprung else 0.,
            spring_Nm_per_rad=STIFFNESS if sprung else 0.))

    return bodies, joints, dict(
        bag_inner_xy_m=[WIDTH-.002, DEPTH-.002], bag_floor_m=FLOOR, bag_rim_m=DEPTH/2+FLOOR+PLINTH,
        glued_base_walls=walls,
        folded_rim_m=vertices[list(RIM)].tolist(), minimum_open_gap_m=.043,
        passive_damping_Nms_per_rad=.000015, crease_material=MATERIAL,
        paper_contact_stiffness_N_per_m=0., paper_contact_damping_Ns_per_m=0.,
        paper_max_impulse_Ns=.08,
        paper_facets=facets, rim_edges=rim_edges, rim_nodes=[rim_nodes[i] for i in RIM],
        base_nodes=[base_nodes[i] for i in range(4)],
        opening_protocol='finger-started-fold-motion-v2', opening_coast_s=.15,
        entry_protocol='native-paper-center-through-mouth-v3',
        lift_contact_protocol='pinched-rim-continuous-load-v3',
        score_protocol='folded-grocery-contact-load-v2')


def filter_seams(stage, scene):
    """Joined corners have finite thickness. Do not repel the same material twice."""
    from pxr import UsdPhysics

    vertices = {}
    bodies = scene.mapping()
    for name, polygon in scene.parameters['paper_facets'].items():
        for point in np.array(polygon) + bodies[name].position:
            vertices.setdefault(tuple(point.round(7)), set()).add(name)
    for owner, local in scene.parameters['base_nodes']:
        point = np.array(local) + bodies[owner].position
        vertices[tuple(point.round(7))].add('bag')
    pairs = {(a, b) for seam in vertices.values() for a in seam for b in seam if a < b}
    for a, b in sorted(pairs):
        prim = stage.GetPrimAtPath('/World/' + a)
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().AddTarget('/World/' + b)


def dress_panels(stage, scene, surfaces, paper):
    """Use the same local vertices as the colliders, with texture in sheet coordinates."""
    from .model_assets import remove_display_geometry

    for i, polygon in enumerate(scene.parameters.get('glued_base_walls',())):
        verts = np.asarray(polygon)
        w = np.linalg.norm(verts[0]-verts[1])/.12
        h = np.linalg.norm(verts[0]-verts[3])/.12
        surfaces.mesh(f'/World/bag/rebuilt/wall_{i}',verts.tolist(),[[0,1,2,3]],
                      paper,[(0.,0.),(w,0.),(w,h),(0.,h)])

    for name, polygon in scene.parameters['paper_facets'].items():
        remove_display_geometry(stage, name)
        verts = np.array(polygon)
        a, b, c = verts[:3]
        x = (b - a) / np.linalg.norm(b - a)
        normal = np.cross(x, c - a)
        normal /= np.linalg.norm(normal)
        y = np.cross(normal, x)
        points, faces, uv = [], [], []
        for corner in range(1, len(verts)-1):
            b, c = verts[corner:corner+2]
            rows = []
            steps = 28
            for j in range(steps+1):
                row = []
                for k in range(steps+1-j):
                    v, u = j/steps, k/steps
                    w = 1-u-v
                    p = w*a + u*b + v*c
                    s, t = (p-a) @ x, (p-a) @ y
                    # Fine ripples die away at every seam, including the
                    # triangulation diagonal across each unbroken broad face.
                    ripple = .0012 * (27*u*v*w) * math.sin(148*s+31*t) * math.sin(69*t-22*s)
                    row.append(len(points))
                    points.append(p + normal*ripple)
                    uv.append((s/.12, t/.12))
                rows.append(row)
            for j, row in enumerate(rows[:-1]):
                for k in range(len(row)-1):
                    faces.append([row[k], row[k+1], rows[j+1][k]])
                    if k+1 < len(rows[j+1]):
                        faces.append([row[k+1], rows[j+1][k+1], rows[j+1][k]])
        path = '/World/' + name + '/rebuilt/'
        surfaces.mesh(path + 'sheet', points, faces, paper, uv)
        if name in scene.parameters['rim_edges']:
            # A paper-thickness edge makes the folded lip visible edge-on.
            start, end = np.array(scene.parameters['rim_edges'][name])
            edge = end-start
            edge /= np.linalg.norm(edge)
            down = np.cross(edge, normal)
            if down @ (verts.mean(axis=0)-(start+end)/2) < 0:
                down *= -1
            cap = [p + d*down + z*normal for p in (start, end)
                   for d, z in ((.006,.00055),(0.,.00055),(0.,-.00055),(.006,-.00055))]
            length = np.linalg.norm(end - start)
            surfaces.mesh(path+'hem', cap, [[i, i+4, i+5, i+1] for i in range(3)], paper,
                          [(s/.12, t/.12) for s in (0., length) for t in (0., .006, .0071, .0131)])
