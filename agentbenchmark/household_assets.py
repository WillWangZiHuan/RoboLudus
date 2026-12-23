"""Authored household products and the task's visible stain/damage state."""
import numpy as np
from .export import write_scene
from .appearance import pbr
from .household_meshes import Surfaces


def write_household_scene(scene,target):
    from pxr import Gf,Sdf,Usd,UsdShade
    write_scene(scene,target)
    stage=Usd.Stage.Open(str(target));surfaces=Surfaces(stage)
    def material(name,color,roughness=.6):
        return pbr(stage,'/World/HouseholdLooks/'+name,color,roughness=roughness)
    if scene.task=='wipe':
        stain=material('coffee_residue',(.30,.16,.06),.91)
        surfaces.texture(stain,'household_coffee.png',opacity=True)
        stain_shader=UsdShade.Shader(stage.GetPrimAtPath(str(stain.GetPath())+'/Surface'))
        stain_shader.CreateInput('round_edges_radius',Sdf.ValueTypeNames.Float).Set(0.)
        stain_shader.CreateInput('opacity_constant',Sdf.ValueTypeNames.Float).Set(.45)
        stain_shader.CreateInput('albedo_brightness',Sdf.ValueTypeNames.Float).Set(.4)
        stain_shader.CreateInput('diffuse_tint',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.70,.36,.12))
        h=scene.parameters['stain_cell_spacing_m']/2
        centers=np.asarray(scene.parameters['stain_centers_xy_m'])
        for i,(x,y) in enumerate(scene.parameters['stains_xy_m']):
            center=centers[np.argmin(np.linalg.norm(centers-[x,y],axis=1))]
            points=[(x+dx*h,y+dy*h,.0008) for dx,dy in [(-1,-1),(1,-1),(1,1),(-1,1)]]
            uv=[((u-center[0])/.052+.5,(v-center[1])/.052+.5) for u,v,z in points]
            surfaces.mesh(f'/World/stains/cell_{i}',points,[[0,1,2,3]],stain,uv)
    elif scene.task=='grocery':
        from .kraft_bag import dress
        dress(stage,scene,surfaces)
        # Let paper bend at its creases and keep each thin face load-bearing.
        for name in scene.parameters['paper_facets']:
            mat = stage.GetPrimAtPath('/World/' + name + '/Material')
            mat.AddAppliedSchema('PhysxMaterialAPI')
            mat.CreateAttribute('physxMaterial:compliantContactStiffness',
                                Sdf.ValueTypeNames.Float).Set(scene.parameters['paper_contact_stiffness_N_per_m'])
            mat.CreateAttribute('physxMaterial:compliantContactDamping',
                                Sdf.ValueTypeNames.Float).Set(scene.parameters['paper_contact_damping_Ns_per_m'])
        # A crease trapped between the wrist and other facets can produce
        # a single solver impulse hundreds of times larger than normal.
        # The glued floor carries several times the full load on one point.
        for name in ('bag', *scene.parameters['paper_facets']):
            body = stage.GetPrimAtPath('/World/' + name)
            impulse = .025 if name == 'bag' else scene.parameters['paper_max_impulse_Ns']
            body.CreateAttribute('physxRigidBody:maxContactImpulse',
                                 Sdf.ValueTypeNames.Float).Set(impulse)
            body.CreateAttribute('physxRigidBody:maxDepenetrationVelocity',
                                 Sdf.ValueTypeNames.Float).Set(.5)
            # A light, broad panel loses energy to the air as it rotates.
            # Use native rigid-body bounds beyond the table-work envelope
            # to prevent a contact singularity from integrating a huge step.
            body.CreateAttribute('physxRigidBody:maxLinearVelocity',
                                 Sdf.ValueTypeNames.Float).Set(4.)
            body.CreateAttribute('physxRigidBody:maxAngularVelocity',
                                 Sdf.ValueTypeNames.Float).Set(1440.)
            if name != 'bag':
                body.CreateAttribute('physxRigidBody:linearDamping',
                                     Sdf.ValueTypeNames.Float).Set(1.)
                body.CreateAttribute('physxRigidBody:angularDamping',
                                     Sdf.ValueTypeNames.Float).Set(1.5)
                paper_material = stage.GetPrimAtPath('/World/' + name + '/Material')
                paper_material.GetAttribute('physics:staticFriction').Set(.45)
                paper_material.GetAttribute('physics:dynamicFriction').Set(.35)
        if 'paper_solver_iterations' in scene.parameters:
            # The crease network and the opposing fingertips load the same
            # thin panel. Resolve the competing constraints on the paper.
            position,velocity=scene.parameters['paper_solver_iterations']
            for name in scene.parameters['paper_facets']:
                prim=stage.GetPrimAtPath('/World/'+name)
                prim.GetAttribute('physxRigidBody:solverPositionIterationCount').Set(position)
                prim.GetAttribute('physxRigidBody:solverVelocityIterationCount').Set(velocity)
        from .folding_sack import filter_seams
        filter_seams(stage, scene)
        broken = material('cracked_carton',(.23,.055,.025),.96)
        from .household_geometry import eggs_lid_height
        path=np.array([[-.048,-.021],[-.025,-.009],[-.014,-.016],[.009,.007],[.029,.001],[.047,.020]])
        points=[];faces=[]
        for start,end in zip(path,path[1:]):
            tangent=end-start;normal=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
            offset=len(points)
            for fraction in np.linspace(0,1,17):
                center=start*(1-fraction)+end*fraction
                for side in [-1,1]:
                    x,y=center+side*.0012*normal
                    points.append((float(x),float(y),float(eggs_lid_height(x,y)+.00025)))
            faces.extend((offset+2*i,offset+2*i+1,offset+2*i+3,offset+2*i+2) for i in range(16))
        damage=surfaces.mesh('/World/eggs/damage',points,faces,broken)
        damage.CreateVisibilityAttr('invisible')
    elif scene.task=='sweep' and 'brush_rest' in scene.mapping():
        from .model_assets import remove_display_geometry
        rest=scene.mapping()['brush_rest']
        block=rest.parts[0]
        remove_display_geometry(stage,rest.name)
        surfaces.rounded_box('/World/brush_rest/rebuilt/block',block.center,block.size,.00035,
                             material('brush_rest',rest.color))
    from .asset_detail import refine
    refine(stage,scene)
    stage.GetRootLayer().customLayerData={**stage.GetRootLayer().customLayerData,
        'household_appearance':'authored-product-meshes-v3'}
    stage.GetRootLayer().Save()
