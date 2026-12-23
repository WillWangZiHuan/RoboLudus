"""Live paper geometry, containment and rendering for the grocery sack."""
import math

import numpy as np

from .geometry import rotation

PAPER = (.56,.33,.15)
THICKNESS = .0012


def basis(x,y,z):
    """Quaternion for a local frame whose columns are x, y and z."""
    m=np.column_stack((x,y,z))
    # Select the largest quaternion component for a well-conditioned conversion.
    diag=m.diagonal()
    values=np.r_[1+diag.sum(),1+2*diag-diag.sum()]
    i=int(values.argmax());q=np.empty(4);q[i]=.5*math.sqrt(values[i])
    if i==0:
        q[1:]=np.array([m[2,1]-m[1,2],m[0,2]-m[2,0],m[1,0]-m[0,1]])/(4*q[0])
    else:
        a=i-1;b=(a+1)%3;c=(a+2)%3
        q[0]=(m[c,b]-m[b,c])/(4*q[i])
        q[b+1]=(m[b,a]+m[a,b])/(4*q[i])
        q[c+1]=(m[c,a]+m[a,c])/(4*q[i])
    return tuple(float(v) for v in q)


def mouth(scene,frame):
    """Boundary of the moving rim in the bag bottom's frame."""
    bag=frame.poses['bag'];to_bag=rotation(bag[3:])
    nodes=[]
    for name,point in scene.parameters['rim_nodes']:
        pose=frame.poses[name]
        nodes.append((np.asarray(pose[:3])+rotation(pose[3:])@point-bag[:3])@to_bag)
    return np.array(nodes)


def opening_depth(rim,width):
    x,y=rim[:,:2].T
    return abs(float(x@np.roll(y,-1)-y@np.roll(x,-1)))/(2*width)


def within_mouth(xy,polygon):
    """Even-odd containment, including the concave side gussets."""
    inside=np.zeros(len(xy),dtype=bool)
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        if abs(b[1]-a[1])<1e-12:continue
        inside ^= ((a[1]>xy[:,1])!=(b[1]>xy[:,1])) & (
            xy[:,0]<(b[0]-a[0])*(xy[:,1]-a[1])/(b[1]-a[1])+a[0])
    return bool(inside.all())


# Collision strips and the ideal paper midsurface can differ near a crease.
# Permit surface contact, but never accept a centre outside the closed shell.
CONTACT_SLOP = .002


def _clips_solid(triangles, planes, limits):
    """Clip only candidate triangles to the interior of the convex primitive."""
    distances = triangles @ planes.T - limits
    candidates = np.flatnonzero(~np.any(distances.min(axis=1) >= 0., axis=1))
    for index in candidates:
        polygon = triangles[index]
        for plane_index in np.flatnonzero(distances[index].max(axis=0) >= 0.):
            signed = polygon @ planes[plane_index] - limits[plane_index]
            previous = np.roll(polygon, 1, axis=0)
            before = np.roll(signed, 1)
            updated = []
            for a, b, da, db in zip(previous, polygon, before, signed):
                if (da < 0) != (db < 0):
                    updated.append(a + da / (da - db) * (b - a))
                if db < 0:
                    updated.append(b)
            if not updated:
                break
            polygon = np.asarray(updated)
        else:
            return True
    return False


def _touches_sphere(triangles, radius):
    """Closest point to the origin lies on a triangle edge or its face."""
    edges = np.roll(triangles, -1, axis=1) - triangles
    projection = np.einsum('tvi,tvi->tv', -triangles, edges)
    length_sq = np.einsum('tvi,tvi->tv', edges, edges)
    edge_points = triangles + np.clip(projection / np.maximum(length_sq, 1e-20), 0, 1)[:,:,None] * edges
    if np.any(np.einsum('tvi,tvi->tv', edge_points, edge_points) < radius**2):
        return True
    normal = np.cross(edges[:,0], edges[:,1])
    normal_sq = np.einsum('ti,ti->t', normal, normal)
    plane_dist = np.einsum('ti,ti->t', triangles[:,0], normal)
    close = (normal_sq > 1e-20) & (plane_dist**2 < radius**2 * normal_sq)
    oriented = np.cross(edges[close], -triangles[close])
    return bool(np.any(np.all(np.einsum('tvi,ti->tv', oriented, normal[close]) >= -1e-13, axis=1)))


class SackInterior:
    """A closed triangle mesh reconstructed from the live linked paper panels."""
    def __init__(self, scene):
        self.bodies = scene.mapping()
        facets = scene.parameters['paper_facets']
        self.names = tuple(facets)
        # Triangulate the two broad rectangular faces without introducing
        # extra physical seams.
        triangles, owners = [], []
        for i, name in enumerate(self.names):
            points = facets[name]
            for j in range(1, len(points)-1):
                triangles.append((points[0], points[j], points[j+1]))
                owners.append(i)
        base_walls = scene.parameters['glued_base_walls']
        if base_walls:
            for a,b,c,d in base_walls:
                triangles.extend(((a,b,c),(a,c,d)))
                owners.extend((len(self.names),)*2)
            self.names += ('bag',)
        self.owners = np.array(owners)
        self.local = np.array(triangles)
        rest = self.local + np.array([self.bodies[n].position for n in self.names])[self.owners,None,:]
        # Paired panels share a crease. Average their two estimates of each vertex
        # so small PhysX joint errors cannot introduce holes in the containment test.
        _, ids = np.unique(rest.reshape(-1,3).round(7), axis=0, return_inverse=True)
        self.ids = ids.reshape(-1)
        self.faces = self.ids.reshape(-1,3)
        self.counts = np.bincount(self.ids)
        def vertex(owner, point):
            owned = self.owners == self.names.index(owner)
            matches = self.faces[owned][np.linalg.norm(self.local[owned]-point,axis=2) < 1e-7]
            if not len(matches) or not np.all(matches == matches[0]):
                raise ValueError('Invalid paper boundary vertex')
            return matches[0]
        self.rim = [vertex(*v) for v in scene.parameters['rim_nodes']]
        # On a nonplanar cap a crossing at the shared fan centre must still
        # land on a triangle. Resolve its time to well within the edge test.
        self.crossing_iterations = 40
        self.base = [vertex('bag', wall[0]) for wall in base_walls]
        self.grip_edges = {}
        for name, points in facets.items():
            top = [point for point in points if vertex(name, point) in self.rim]
            if top:
                self.grip_edges[name] = np.array(top)
        self.planes={}
        self._volume_samples = {}
        box_planes=np.vstack((np.eye(3),-np.eye(3)))
        angles=np.arange(32)*2*np.pi/32
        cylinder_planes=np.vstack((np.column_stack((np.cos(angles),np.sin(angles),np.zeros(32))),box_planes[[2,5]]))
        for name in scene.parameters['items']:
            for i, part in enumerate(self.bodies[name].parts):
                if part.kind=='box':
                    self.planes[name,i]=(box_planes,np.tile(part.half(),2))
                elif part.kind=='cylinder':
                    # Circumscribed 32-gon: <0.12 mm radial excess on the 24 mm can.
                    r,h=part.size
                    self.planes[name,i]=(cylinder_planes,np.r_[np.full(32,r),h/2,h/2])

    def paper(self, frame):
        """Actual panel midplanes before crease vertices are welded for containment."""
        poses=np.array([frame.poses[n] for n in self.names])[self.owners]
        q=poses[:,None,4:]
        cross=2*np.cross(q,self.local)
        return self.local+poses[:,None,:3]+poses[:,None,3:4]*cross+np.cross(q,cross)

    def surface(self, frame, paper=None):
        vertices=(self.paper(frame) if paper is None else paper).reshape(-1,3)
        points=np.column_stack([np.bincount(self.ids,weights=c)/self.counts for c in vertices.T])
        triangles=[points[self.faces]]
        for indices in (self.rim,self.base[::-1]):
            loop=points[indices]
            triangles.append(np.stack((np.broadcast_to(loop.mean(axis=0),loop.shape),loop,np.roll(loop,-1,axis=0)),axis=1))
        return np.concatenate(triangles)

    def mouth_crossed(self, previous, frame, name, lid):
        """The body centre travels from above to below a finite moving cap triangle."""
        cap=self.surface(previous)[len(self.faces):len(self.faces)+len(self.rim)]
        before=cap-np.asarray(previous.poses[name][:3])
        after=lid-np.asarray(frame.poses[name][:3])
        def side(tri):
            return np.sum(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*(-tri[:,0]),axis=1)
        mask=(side(before)>0)&(side(after)<=0)
        for start,end in zip(before[mask],after[mask]):
            low,high=0.,1.
            for _ in range(self.crossing_iterations):
                mid=(low+high)/2
                a,b,c=start+(end-start)*mid
                if np.dot(np.cross(b-a,c-a),-a)>0:low=mid
                else:high=mid
            normal=np.cross(b-a,c-a)
            if all(np.dot(np.cross(q-p,-p),normal)>=-1e-16 for p,q in ((a,b),(b,c),(c,a))):
                return True
        return False

    @staticmethod
    def _encloses_origin(triangles):
        u,v,w=triangles.transpose(1,0,2)
        lengths=np.linalg.norm(triangles,axis=2)
        a,b,c=lengths.T
        numer=np.einsum('ti,ti->t',u,np.cross(v,w))
        denom=a*b*c+np.einsum('ti,ti->t',u,v)*c+np.einsum('ti,ti->t',v,w)*a+np.einsum('ti,ti->t',w,u)*b
        # An oriented closed surface subtends 4π steradians inside and zero outside.
        return bool(abs(np.arctan2(numer,denom).sum())>=np.pi)

    def contains(self, triangles, frame, name):
        pose=frame.poses[name]
        body_local=(triangles-pose[:3])@rotation(pose[3:])
        return self._encloses_origin(body_local) and not self._intersects_body(body_local,name)

    def volume_fraction(self, shell, frame, name):
        """Estimate the fraction of the actual grocery solid inside a closed shell."""
        if name not in self._volume_samples:
            from .geometry import corners
            body = self.bodies[name]
            bounds = corners(body, [0., 0., 0., 1., 0., 0., 0.])
            # Fixed rank-one lattice. Cycle axes and stagger the three copies
            # to reduce alignment with oblique cuts. Each axis visits every
            # stratum once, independent of the frame and of the scene seed.
            k = np.arange(509)[:, None]
            phase = math.sqrt(2.) - 1.  # Avoid sampling exactly on a half-depth cut.
            unit = np.vstack([((k * np.roll([1, 67, 157], i)) % 509 + (i+phase)/3) / 509
                              for i in range(3)])
            points = bounds.min(axis=0) + unit * np.ptp(bounds, axis=0)
            # Keep the union, counting overlap between the apple and its
            # small resting base only once.
            keep = np.zeros(len(points), dtype=bool)
            for part in body.parts:
                p = (points - part.center) @ rotation(part.q)
                if part.kind == 'box':
                    keep |= np.all(np.abs(p) <= part.half(), axis=1)
                elif part.kind == 'sphere':
                    keep |= np.sum(p*p, axis=1) <= part.size[0]**2
                elif part.kind == 'cylinder':
                    radius, height = part.size
                    keep |= (np.sum(p[:, :2]**2, axis=1) <= radius**2) & (np.abs(p[:, 2]) <= height/2)
                else:
                    raise ValueError(f'Unsupported grocery primitive: {part.kind}')
            if not keep.any():
                raise ValueError(f'No volume samples inside {name}')
            self._volume_samples[name] = points[keep]

        # Evaluate the same solid-angle inclusion test as _encloses_origin
        # for every sample. The cap follows the live, nonplanar paper rim.
        pose = frame.poses[name]
        local = (shell - pose[:3]) @ rotation(pose[3:])
        points = self._volume_samples[name]
        u, v, w = (local[None] - points[:, None, None, :]).transpose(2, 0, 1, 3)

        def dot(x, y):
            return np.einsum('...i,...i->...', x, y)

        a, b, c = (np.sqrt(dot(p, p)) for p in (u, v, w))
        numer = dot(u, np.cross(v, w))
        denom = a*b*c + dot(u, v)*c + dot(v, w)*a + dot(w, u)*b
        inside = np.abs(np.arctan2(numer, denom).sum(axis=1)) >= np.pi
        return float(inside.mean())

    def fully_outside(self, shell, paper, frame, name):
        """Prove every primitive is exterior and clear of the moving paper and caps."""
        pose=frame.poses[name]
        basis=rotation(pose[3:])
        local_shell=(shell-pose[:3])@basis
        if any(self._encloses_origin(local_shell-part.center) for part in self.bodies[name].parts):
            return False
        local_paper=(paper-pose[:3])@basis
        # At a crease the real facets and their welded closure can disagree.
        # Both must clear the expanded item before revoking its last legal entry.
        return not self._intersects_body(np.concatenate((local_shell,local_paper)),name,padding=CONTACT_SLOP)

    def encloses_center(self, shell, position):
        return self._encloses_origin(shell-position)

    def intersects(self, triangles, frame, name, *, tolerance=CONTACT_SLOP):
        """Test the live paper or the virtual opening against the item's actual primitives."""
        pose=frame.poses[name]
        return self._intersects_body((triangles-pose[:3])@rotation(pose[3:]),name,padding=-tolerance)

    def _intersects_body(self, body_local, name, padding=-CONTACT_SLOP):
        for i,part in enumerate(self.bodies[name].parts):
            local=(body_local-part.center)@rotation(part.q)
            if part.kind=='sphere':
                if _touches_sphere(local,part.size[0]+padding):
                    return True
            else:
                planes,limits=self.planes[name,i]
                if _clips_solid(local,planes,limits+padding):
                    return True
        return False


def dress(stage,scene,surfaces):
    from pathlib import Path
    import os
    from pxr import Sdf,UsdShade
    from .appearance import pbr,ASSETS
    from .model_assets import remove_display_geometry
    paper=pbr(stage,'/World/KraftPaper',PAPER,roughness=.88)
    shader=UsdShade.Shader.Get(stage,'/World/KraftPaper/Surface')
    surfaces.texture(paper,'pbr/kraft_diff.jpg')
    shader.GetInput('diffuse_texture').GetAttr().SetMetadata('colorSpace','sRGB')
    normal_input=shader.CreateInput('normalmap_texture',Sdf.ValueTypeNames.Asset)
    normal_input.Set(Sdf.AssetPath(os.path.relpath(ASSETS/'pbr/pressed_pulp_nor_gl.png',Path(stage.GetRootLayer().realPath).parent)))
    normal_input.GetAttr().SetMetadata('colorSpace','raw')
    shader.CreateInput('bump_factor',Sdf.ValueTypeNames.Float).Set(.85)
    shader.CreateInput('round_edges_radius',Sdf.ValueTypeNames.Float).Set(0.)
    remove_display_geometry(stage,'bag')
    bottom = scene.mapping()['bag'].parts[0]
    surfaces.rounded_box('/World/bag/rebuilt/bottom',bottom.center,bottom.size,.0007,paper)
    from .folding_sack import dress_panels
    dress_panels(stage, scene, surfaces, paper)
