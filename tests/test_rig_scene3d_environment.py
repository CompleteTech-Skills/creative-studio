"""Real generated geometry, spatial limits and immutable save/reopen regressions."""
from collections import Counter, deque
from copy import deepcopy
import json
import hashlib
import math
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from model3d_topology import orient_mesh, topology_report
from rig_errors import RigError
from rig_models import Mesh as TopologyMesh
from scene3d_geometry import Mesh, primitive, revolve, wall, extrude, curve, polygon
from scene3d_terrain import Heightfield, scatter
from scene3d_environment import plan, create_environment, create_environments, apply_recipe, apply_recipes, load_meshes, fingerprint
from scene3d_contracts import load_project, canonical_bytes
from scene3d_graph import SceneGraph
from scene3d_snapshot import snapshot_project


def recipe(generator='rooms',**parameters):
    return dict(id='test',version=1,seed=7,generator=generator,parameters=parameters,budget=100)


class GeometryTests(unittest.TestCase):
    def test_supported_primitives_have_real_nondegenerate_meshes(self):
        for kind in ('box','plane','cylinder','cone','sphere','capsule','torus','ramp','stairs','pipe','beam','platform','door','window'):
            with self.subTest(kind=kind):
                mesh=primitive(kind);mesh.validate()
                self.assertGreater(len(mesh.obj()),100)
                self.assertIn(b'\nf ',mesh.obj())
                self.assertIn(b'\nvn ',mesh.obj())
        extrude([[0,0],[1,0],[1,1],[0,1]]).validate()
        curve([[0,0,0],[1,1,0],[2,1,1]]).validate()

    def test_concave_custom_polygon_and_closed_extrusion(self):
        points=[[0,0],[3,0],[3,1],[1,1],[1,3],[0,3]]
        mesh=polygon(points);v=np.array(mesh.vertices);f=np.array(mesh.triangles)
        self.assertAlmostEqual(sum(np.linalg.norm(np.cross(v[b]-v[a],v[c]-v[a]))/2 for a,b,c in f),5)
        for profile in (points,list(reversed(points))):
            solid=extrude(profile,height=2);v=np.array(solid.vertices);f=np.array(solid.triangles)
            volume=np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()/6
            self.assertAlmostEqual(volume,10)
        with self.assertRaises(RigError):polygon([[0,0],[2,2],[0,2],[2,0]])

    def test_integer_json_vertices_emit_finite_unit_normals(self):
        mesh=Mesh([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]])
        mesh.validate();payload=mesh.obj()
        self.assertIn(b'f 1//1 2//1 3//1',payload)
        normals=[line for line in payload.decode().splitlines() if line.startswith('vn ')]
        self.assertEqual(len(normals),1)
        self.assertAlmostEqual(np.linalg.norm([float(v) for v in normals[0].split()[1:]]),1)
        self.assertEqual(mesh.vertices,[[0,0,0],[1,0,0],[0,1,0]])
        numeric_strings=Mesh([['0','0','0'],['1','0','0'],['0','1','0']],[[0,1,2]])
        self.assertEqual(numeric_strings.bounds,dict(minimum=[0.,0.,0.],maximum=[1.,1.,0.]))
        self.assertEqual(numeric_strings.obj(),payload)

    def test_default_obj_import_shares_box_corners_by_normal(self):
        from rig_import import load_character_model

        def imported(mesh):
            with tempfile.TemporaryDirectory() as temporary:
                path=Path(temporary)/'mesh.obj';path.write_bytes(mesh.obj())
                return load_character_model(path).geometry.meshes[0]

        def edge_uses(triangles):
            return Counter(tuple(sorted(edge)) for a,b,c in np.asarray(triangles).tolist()
                           for edge in ((a,b),(b,c),(c,a)))

        source=primitive('box');mesh=imported(source)
        # Three creased sides meet at each of the eight corners; each quad keeps its diagonal.
        self.assertEqual(len(mesh.positions),24)
        self.assertEqual(Counter(edge_uses(mesh.triangles).values()),{1:24,2:6})
        self.assertNotIn('TEXCOORD_0',mesh.attributes)
        corners=np.asarray(source.vertices)
        np.testing.assert_array_equal(mesh.positions[mesh.triangles],corners[source.triangles])
        welded={tuple(p):i for i,p in enumerate(corners.tolist())}
        shared=[[welded[tuple(mesh.positions[i].tolist())] for i in face] for face in mesh.triangles]
        self.assertEqual(set(edge_uses(shared).values()),{2})

        # A flat surface stays one connected piece.
        flat=imported(Heightfield(width=2,depth=2,resolution=5,elevation=1,heights=np.zeros((5,5))).mesh())
        self.assertEqual(len(flat.positions),25)
        # Rotated coplanar quads share normals despite cross-product rounding.
        for kind in ('sphere','torus'):
            with self.subTest(kind=kind):
                source=primitive(kind);mesh=imported(source)
                face_normals=np.asarray(mesh.attributes['NORMAL'])[mesh.triangles]
                np.testing.assert_array_equal(face_normals,face_normals[:,:1].repeat(3,axis=1))
                v=np.asarray(source.vertices);f=np.asarray(source.triangles)
                expected=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
                expected/=np.linalg.norm(expected,axis=1)[:,None]
                np.testing.assert_allclose(face_normals[:,0],expected,rtol=0,atol=2e-9)
                quads=sum(1 for uses in edge_uses(mesh.triangles).values() if uses==2)
                caps=48 if kind=='sphere' else 0
                self.assertEqual(quads,(len(source.triangles)-caps)//2)

    def test_coplanar_faces_can_split_after_normal_rounding(self):
        from rig_import import load_character_model

        source=Mesh([[0,0,0],[1,0.3,1],[2,0.6,2.00000001],[0,0,-3]],
                    [[0,2,1],[0,1,3]])
        payload=source.obj()
        self.assertEqual(sum(line.startswith('vn ') for line in payload.decode().splitlines()),2)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'mesh.obj';path.write_bytes(payload)
            mesh=load_character_model(path).geometry.meshes[0]
        self.assertEqual(len(mesh.positions),6)
        reference=(Path(__file__).resolve().parents[1]/'references'/'scene3d-environment.md').read_text()
        for description in (Mesh.obj.__doc__,reference):
            self.assertIn('Coplanar faces can still split through rounding',description)
            self.assertIn('24 vertices',description)

    def test_authored_texture_coordinates_keep_exact_obj_records(self):
        mesh=Mesh([[0,0,0],[0,0,1],[1,0,1],[1,0,0]],[[0,1,2],[0,2,3]],[[0,0],[0,1],[1,1],[1,0]])
        self.assertEqual(mesh.obj().decode().splitlines()[1:],[
            'v 0 0 0','v 0 0 1','v 1 0 1','v 1 0 0','vn 0 1 0','vn 0 1 0',
            'vt 0 0','vt 0 1','vt 1 1','vt 1 0','f 1/1/1 2/2/1 3/3/1','f 1/1/2 3/3/2 4/4/2'])

    def test_custom_coordinate_overflow_is_rejected_before_normals(self):
        for coordinate in (1e100,1e155):
            with self.assertRaises(RigError):polygon([[0,0],[coordinate,0],[coordinate,coordinate],[0,coordinate]]).obj()
        mesh=polygon([[0,0],[10000,0],[10000,10000],[0,10000]])
        normals=[line for line in mesh.obj().decode().splitlines() if line.startswith('vn ')]
        self.assertTrue(normals)
        for line in normals:
            self.assertAlmostEqual(np.linalg.norm([float(v) for v in line.split()[1:]]),1)

    def test_large_json_integer_parameters_fail_typed_before_geometry_or_publication(self):
        huge=10**400
        terrain=Heightfield(width=2,depth=2,resolution=2,elevation=1,heights=[[0,0],[0,0]])
        before=terrain.mesh().obj()
        for value in (huge,-huge):
            cases=[lambda:primitive('box',width=value),
                   lambda:wall(2,2,.2,[dict(x=value,y=0,width=1,height=1)]),
                   lambda:Heightfield(elevation=value),
                   lambda:terrain.sample(value,0),
                   lambda:terrain.edit([dict(x=0,z=0,height=value)]),
                   lambda:terrain.mask([[0,0],[0,1]],target=value),
                   lambda:terrain.path([[-1,0],[1,0]],1,elevation=value),
                   lambda:scatter(terrain,1,exclusions=[[-abs(value),-abs(value),abs(value),abs(value)]]),
                   lambda:scatter(terrain,1,clearance=value)]
            for operation in cases:
                with self.subTest(value_sign=value>0,operation=cases.index(operation)):
                    with self.assertRaises(RigError):operation()
                    self.assertEqual(terrain.mesh().obj(),before)
            with tempfile.TemporaryDirectory() as temporary:
                destination=Path(temporary)/'invalid'
                with self.assertRaises(RigError):
                    create_environment(destination,recipe('primitive',kind='box',dimensions=dict(width=value)))
                self.assertFalse(destination.exists())

    def test_closed_shapes_outward_winding(self):
        for kind in ('box','sphere','cylinder','cone','torus','pipe','capsule'):
            mesh=primitive(kind);v=np.array(mesh.vertices);f=np.array(mesh.triangles)
            volume=np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()/6
            self.assertGreater(volume,0,kind)

    def test_ramp_faces_point_outward_with_exact_volume(self):
        for dimensions,signed_volume6 in ((dict(),3.),(dict(width=6.5,height=1.6,depth=6.5),3*6.5*1.6*6.5)):
            mesh=primitive('ramp',**dimensions);v=np.array(mesh.vertices);f=np.array(mesh.triangles)
            corners=v[f];normals=np.cross(corners[:,1]-corners[:,0],corners[:,2]-corners[:,0])
            self.assertAlmostEqual(np.einsum('ij,ij->',corners[:,0],np.cross(corners[:,1],corners[:,2])),signed_volume6)
            self.assertTrue((np.einsum('ij,ij->i',normals,corners.mean(axis=1)-v.mean(axis=0))>0).all())

    def test_closed_shapes_need_no_outward_reorientation(self):
        # The plane and polygon are open surfaces.
        square=[[0,0],[1,0],[1,1],[0,1]]
        shapes={kind:primitive(kind) for kind in ('box','cylinder','cone','sphere','capsule','torus','ramp','stairs','pipe','beam','platform','door','window')}
        shapes.update(extrude=extrude(square),reversed_extrude=extrude(square[::-1]),curve=curve([[0,0,0],[1,1,0],[2,1,1]]),
                      wall=wall(2,2,.2,[dict(x=.5,y=.5,width=.5,height=.5)]))
        for kind,shape in shapes.items():
            with self.subTest(kind=kind):
                mesh=TopologyMesh(kind,np.array(shape.vertices,float),np.array(shape.triangles,np.int64))
                np.testing.assert_array_equal(orient_mesh(mesh,outward=True).triangles,mesh.triangles)

    def test_opening_has_no_crossing_triangles(self):
        mesh=wall(5,3,.2,[dict(x=2,y=0,width=1,height=2)])
        for tri in np.array(mesh.vertices)[mesh.triangles]:
            center=tri.mean(axis=0)
            self.assertFalse(-.5<center[0]<.5 and 0<center[1]<2)

    def test_capsule_hemispheres_are_symmetric_for_odd_and_even_rings(self):
        segments=16
        for radius,height in ((1,4),(1,2),(.3,1.7)):
            for rings in (4,5,7,12):
                with self.subTest(radius=radius,height=height,rings=rings):
                    mesh=primitive('capsule',radius=radius,height=height,segments=segments,rings=rings)
                    v=np.array(mesh.vertices);f=np.array(mesh.triangles);half=height/2-radius
                    # Each pole is one vertex; every latitude between them is one run of segments.
                    levels=v[1:-1].reshape(-1,segments,3)
                    radii=np.hypot(levels[:,:,0],levels[:,:,2]);y=levels[:,0,1]
                    np.testing.assert_allclose(levels[:,:,1],np.repeat(y[:,None],segments,axis=1),atol=0)
                    np.testing.assert_allclose(radii,np.repeat(radii[:,:1],segments,axis=1),atol=1e-12)
                    self.assertTrue((np.diff(y)>0).all())
                    np.testing.assert_allclose(y,-y[::-1],atol=1e-12)
                    np.testing.assert_allclose(radii[:,0],radii[::-1,0],atol=1e-12)
                    np.testing.assert_allclose(v[[0,-1]],[[0,-height/2,0],[0,height/2,0]],atol=1e-12)
                    for equator in (-half,half):
                        found=radii[np.isclose(y,equator,rtol=0,atol=1e-12)]
                        self.assertEqual(len(found),1)
                        np.testing.assert_allclose(found,radius,atol=1e-12)
                    # Every latitude lies on its own hemisphere, never on a taper between them.
                    np.testing.assert_allclose(np.hypot(radii[:,0],np.abs(y)-half),radius,atol=1e-12)
                    edges=[(int(a),int(b)) for face in f for a,b in zip(face,np.roll(face,-1))]
                    self.assertEqual(len(set(edges)),len(edges))
                    self.assertEqual({(b,a) for a,b in edges},set(edges))
                    volume=np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()/6
                    self.assertGreater(volume,0)

    def test_odd_capsule_uses_center_equator_for_too_thin_band(self):
        for radius,segments,rings in ((1,16,5),(.15,24,7),(10,128,9)):
            for gap in (1e-14,1e-12):
                height=2*radius+gap
                with self.subTest(radius=radius,segments=segments,rings=rings,gap=gap):
                    mesh=primitive('capsule',radius=radius,height=height,segments=segments,rings=rings)
                    v=np.array(mesh.vertices);f=np.array(mesh.triangles)
                    levels=v[1:-1].reshape(-1,segments,3)
                    self.assertEqual(np.count_nonzero(levels[:,0,1]==0),1)
                    np.testing.assert_array_equal(v[[0,-1],1],[-height/2,height/2])
                    self.assertEqual(len(levels),rings)
                    edges=[(int(a),int(b)) for face in f for a,b in zip(face,np.roll(face,-1))]
                    self.assertEqual(len(set(edges)),len(edges))
                    self.assertEqual({(b,a) for a,b in edges},set(edges))
                    self.assertGreater(np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum(),0)
                    mesh.obj()

        # Once the band clears the area cutoff both equators must be retained.
        mesh=primitive('capsule',radius=1,height=2+1e-10,segments=16,rings=5)
        y=np.array(mesh.vertices)[1:-1].reshape(-1,16,3)[:,0,1]
        self.assertEqual(len(y),6)
        self.assertEqual(sum(abs(y)<1e-9),2)

    def assert_watertight(self,mesh,volume):
        native=TopologyMesh('mesh',np.array(mesh.vertices,float),np.array(mesh.triangles))
        report=topology_report(native)
        self.assertEqual(report['duplicate_positions'],0)
        for defect in ('boundary_edges','nonmanifold_edges','inconsistent_edges','degenerate_faces','isolated_vertices'):
            self.assertEqual(report[defect],[],defect)
        self.assertEqual(len(report['face_components']),1)
        oriented=orient_mesh(native,outward=True)
        a,b,c=(oriented.positions[oriented.triangles[:,i]] for i in range(3))
        self.assertAlmostEqual(np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6,volume)
        return native,oriented

    def test_pipe_is_watertight_and_already_outward(self):
        for options in ({},dict(segments=3),dict(radius=.15,inner_radius=.1,height=4.5,segments=17)):
            with self.subTest(options=options):
                segments=options.get('segments',24);outer=options.get('radius',1)
                inner=options.get('inner_radius',outer*.75);height=options.get('height',2)
                area=segments/2*math.sin(2*math.pi/segments)*(outer**2-inner**2)
                mesh=primitive('pipe',**options)
                self.assertEqual((len(mesh.vertices),len(mesh.triangles)),(4*segments,8*segments))
                native,oriented=self.assert_watertight(mesh,area*height)
                np.testing.assert_array_equal(oriented.triangles,native.triangles)

    def test_closed_custom_profiles_weld_the_seam(self):
        # Pappus: a regular n-gon sweep has area*centroid_radius*n*sin(2*pi/n) volume.
        sweep=24*math.sin(2*math.pi/24)
        triangle=[(1,0),(2,0),(1,1),(1,0)]
        circle=[(2+.5*math.cos(2*math.pi*i/8),.5*math.sin(2*math.pi*i/8)) for i in range(9)]
        straight_join=[(2,0),(3,0),(3,1),(1,1),(1,0),(2,1e-12)]
        self.assertNotEqual(circle[0],circle[-1])  # Only rounding separates the seam.
        cases=dict(triangle=(triangle,.5*4/3*sweep),reversed=(triangle[::-1],.5*4/3*sweep),
                   rounded=(circle,.5*8*.25*math.sin(math.pi/4)*2*sweep),
                   straight_join=(straight_join,4*sweep),
                   axis=([(0,0),(1,-1),(1,1),(0,0)],2/3*sweep))
        for name,(profile,volume) in cases.items():
            with self.subTest(name=name):
                self.assert_watertight(revolve(profile),volume)

    def test_open_profiles_keep_every_ring(self):
        for profile in ([(1,0),(1,1)],[(1,0),(2,1),(1,2)],[(1,0),(2,0),(2,1),(1,1e-6)],[(1,0),(1,1),(1,0)],[(1,0),(1,1),(1,0),(1,1),(1,0)]):
            with self.subTest(profile=profile):
                mesh=revolve(profile,8)
                self.assertEqual((len(mesh.vertices),len(mesh.triangles)),(8*len(profile),16*(len(profile)-1)))

    def test_thin_cylinder_keeps_both_cap_centers_and_volume(self):
        radius=1000; height=1e-9; segments=24
        profile=[(0,-height/2),(radius,-height/2),(radius,height/2),(0,height/2)]
        expected=segments/2*math.sin(2*math.pi/segments)*radius**2*height
        for source, mesh in (('primitive',primitive('cylinder',radius=radius,height=height,segments=segments)),
                             ('profile',revolve(profile,segments))):
            with self.subTest(source=source):
                centers=[v for v in mesh.vertices if v[0]==0 and v[2]==0]
                self.assertEqual(centers,[[0,-height/2,0],[0,height/2,0]])
                v=np.array(mesh.vertices); f=np.array(mesh.triangles)
                volume=np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()/6
                self.assertTrue(math.isclose(volume,expected,rel_tol=1e-12))

    def test_numpy_integer_profile_gap_keeps_every_ring(self):
        profile=[[1,-64],[2,-64],[2,64],[1,64]]
        mesh=revolve(np.array(profile,dtype=np.int8),8)
        self.assertEqual((len(mesh.vertices),len(mesh.triangles)),(32,48))
        self.assertEqual(mesh,revolve(profile,8))

    def test_mixed_precision_axis_heights_keep_distinct_centers(self):
        # NumPy compares these heights at float32 precision, but the mesh stores both.
        profile = [(0,np.float32(1)),(2,1),(2,1+1e-8),(0,1+1e-8)]
        for points in (profile, profile[::-1]):
            with self.subTest(points=points):
                self.assertEqual(revolve(points, 8), revolve(points, 8, closed=False))

    def test_thin_open_profiles_keep_the_gap_in_the_short_dimension(self):
        profiles = [
            [(1,0),(1000,0),(1000,1e-10),(1,1e-10)],
            [(1,0),(1,1000),(1+1e-10,1000),(1+1e-10,0)],
        ]
        for profile in profiles:
            with self.subTest(profile=profile):
                self.assertEqual(revolve(profile, 8), revolve(profile, 8, closed=False))

    def test_profile_gap_is_translation_invariant_and_can_be_forced_open(self):
        elevated=[(1,500000),(2,500000),(2,500000.000001),(1,500000.00000025)]
        for profile in (elevated,[(r,y-500000) for r,y in elevated]):
            with self.subTest(profile=profile):
                self.assertEqual(len(revolve(profile,8).vertices),32)
        nearly_closed=[(10000,0),(20000,0),(20000,10000),(10000,1e-9)]
        self.assertEqual(len(revolve(nearly_closed,8).vertices),24)
        self.assertEqual(len(revolve(nearly_closed,8,closed=False).vertices),32)

    def test_near_axis_gap_stays_open_in_both_directions(self):
        profile=[(0,0),(10000,1),(0,2),(1e-9,0)]
        for points in (profile,profile[::-1]):
            with self.subTest(points=points):
                mesh=revolve(points,24)
                self.assertEqual(mesh,revolve(points,24,closed=False))
                self.assertEqual((len(mesh.vertices),len(mesh.triangles)),(50,72))

    def test_approximate_seam_keeps_open_band_when_welding_would_degenerate(self):
        cases = {
            'height gap': ([(1,0),(2,0),(2,100),(1,5e-13),(1,5e-11)], (40,64)),
            # The closing edge keeps its direction but becomes too short.
            'shortened band': ([(1,0),(2,0),(2,100),(1,5e-13),(1,-5e-11)], (40,64)),
            'radius gap': ([(1,0),(2,0),(2,100),(1+5e-13,0),(1+5e-11,0)], (40,64)),
            'axis fan': ([(5e-7,-900000),(2,-900000),(2,900000),(0,-900000),(2e-6,-900000)], (33,48)),
        }
        for name, (profile, counts) in cases.items():
            with self.subTest(name=name):
                open_mesh = revolve(profile, 8, closed=False)
                mesh = revolve(profile, 8)
                self.assertEqual((len(mesh.vertices), len(mesh.triangles)), counts)
                self.assertEqual(mesh, open_mesh)

    def test_approximate_seam_stays_open_when_closing_band_intersects_profile(self):
        profiles = {
            'first band overlap': [(1,0),(2,0),(3,0),(1,1e-12)],
            'first band overlap within tolerance': [(1,0),(2,0),(2,2),(3,2),(3,0),(1,-1e-12)],
            'last band overlap': [(1,0),(1,2),(.5,0),(2,0),(1,-1e-12)],
            'crossing': [(1,0),(1,-1),(1+4e-13,1),(3,1),(3,0),(1+1e-12,0)],
            'nonadjacent touch': [(1,0),(1,2),(2,1),(2,0),(3,1),(3,0),(1,-1e-12)],
        }
        for contact, profile in profiles.items():
            with self.subTest(contact=contact):
                open_mesh = revolve(profile, 8, closed=False)
                self.assertEqual(revolve(profile, 8), open_mesh)

    def test_approximate_seam_cannot_reverse_the_last_band(self):
        profile = [(1,0),(101,0),(101,100),(1,2e-11),(1,5e-11)]
        self.assertEqual(revolve(profile, 8), revolve(profile, 8, closed=False))

    def test_approximate_seam_cannot_hide_out_of_bounds_coordinates(self):
        limit = 1_000_000
        outside = math.nextafter(limit, math.inf)
        profiles = [
            [(limit,0),(1,0),(1,1),(outside,0)],
            [(1,limit),(1,0),(2,0),(1,outside)],
            [(1,-limit),(1,0),(2,0),(1,-outside)],
        ]
        for profile in profiles:
            for closed in (None, False):
                with self.subTest(profile=profile, closed=closed), self.assertRaises(RigError):
                    revolve(profile, 8, closed=closed)

    def test_closed_deque_profile(self):
        profile=[(1,0),(2,0),(1,1),(1,0)]
        self.assertEqual(revolve(deque(profile),8),revolve(profile,8))

    def test_profile_coordinates_need_not_be_hashable(self):
        for height in (0, 1):
            with self.subTest(height=height):
                points = [(1,0),(2,0),(2,1),(1,height)]
                arrays = [(np.array(r), np.array(y)) for r,y in points]
                self.assertEqual(revolve(arrays, 8), revolve(points, 8))

    def test_profile_iterator_can_reuse_a_point_buffer(self):
        profile = [(1,0),(2,0),(1,1),(1,0)]

        def points():
            point = []
            for pair in profile:
                point[:] = pair
                yield point

        self.assertEqual(revolve(points(), 8), revolve(profile, 8))

    def test_invalid_dimensions_and_profiles_rejected(self):
        for kwargs in (dict(width=0),dict(width=float('nan')),dict(no_such_parameter=1)):
            with self.assertRaises(RigError):primitive('box',**kwargs)
        with self.assertRaises(RigError):primitive('pipe',radius=1,inner_radius=2)
        with self.assertRaises(RigError):wall(2,2,.1,[dict(x=1,y=0,width=2,height=1)])
        with self.assertRaises(RigError):extrude([[0,0],[1,1],[0,1],[1,0]])


class TerrainTests(unittest.TestCase):
    def test_seed_slope_and_triangle_sampling(self):
        a=Heightfield(seed=8,max_slope=10);b=Heightfield(seed=8,max_slope=10)
        self.assertEqual(a.mesh().obj(),b.mesh().obj())
        self.assertNotEqual(a.mesh().obj(),Heightfield(seed=9).mesh().obj())
        t=Heightfield(width=2,depth=2,resolution=2,elevation=4,heights=[[0,1],[2,4]])
        self.assertAlmostEqual(t.sample(-.5,-.5)['height'],.75)
        self.assertAlmostEqual(t.sample(.5,.5)['height'],2.75)
        with self.assertRaises(RigError):t.sample(2,0)

    def test_triangle_slope_bound_and_edited_slope_failure(self):
        heights=np.zeros((5,5));heights[2,2]=1
        terrain=Heightfield(width=4,depth=4,resolution=5,elevation=1,heights=heights,max_slope=10)
        self.assertLessEqual(terrain.sample(.25,.25)['slope'],10+1e-9)
        terrain.heights[2,2]=4
        with self.assertRaises(RigError):terrain.mesh()

    def test_elevation_edits_masks_and_lod_preserve_limits(self):
        terrain=Heightfield(width=4,depth=4,resolution=5,elevation=2,heights=np.zeros((5,5)))
        terrain.edit([dict(x=2,z=2,height=2)])
        self.assertEqual(terrain.sample(0,0)['height'],2)
        coarse=terrain.lod_mesh(2)
        self.assertEqual(len(coarse.triangles),8)
        self.assertEqual(coarse.vertices[4],[0,2,0])
        mask=np.zeros((5,5));mask[2,2]=.5
        terrain.mask(mask,target=0)
        self.assertEqual(terrain.sample(0,0)['height'],1)
        previous=terrain.heights.copy()
        for updates in ([dict(x=2,z=2,height=3)], [dict(x=2,z=2,height=1)]*2):
            with self.assertRaises(RigError):terrain.edit(updates)
            np.testing.assert_array_equal(terrain.heights,previous)
        with self.assertRaises(RigError):terrain.mask(np.ones((5,5))*2)
        np.testing.assert_array_equal(terrain.heights,previous)
        with self.assertRaises(RigError):terrain.lod_mesh(3)

    def test_slope_violating_mask_and_edit_are_atomic(self):
        terrain=Heightfield(width=4,depth=4,resolution=5,elevation=2,heights=np.zeros((5,5)),max_slope=5)
        previous=terrain.heights.copy()
        with self.assertRaises(RigError):terrain.edit([dict(x=2,z=2,height=1)])
        np.testing.assert_array_equal(terrain.heights,previous)
        mask=np.zeros((5,5));mask[2,2]=1
        with self.assertRaises(RigError):terrain.mask(mask,target=1)
        np.testing.assert_array_equal(terrain.heights,previous)
        with self.assertRaises(RigError):terrain.path([[-2,0],[2,0]],width=1,elevation=1)
        np.testing.assert_array_equal(terrain.heights,previous)
        with self.assertRaises(RigError):terrain.path([[-2,0],[2,0]],width=1,elevation=3)
        np.testing.assert_array_equal(terrain.heights,previous)

    def test_flatten_path_and_spatial_scatter(self):
        a=Heightfield(seed=8).path([[-10,0],[10,0]],width=2,elevation=0)
        self.assertEqual(a.sample(0,0)['height'],0)
        points=scatter(a,20,spacing=2,seed=8,max_slope=90,exclusions=[[-2,-2,2,2]])
        self.assertEqual(points,scatter(a,20,spacing=2,seed=8,max_slope=90,exclusions=[[-2,-2,2,2]]))
        for i,p in enumerate(points):
            self.assertFalse(-2<=p[0]<=2 and -2<=p[2]<=2)
            for q in points[i+1:]:self.assertGreaterEqual(math.hypot(p[0]-q[0],p[2]-q[2]),2)
        with self.assertRaises(RigError):scatter(a,10,spacing=100,retries=1)


class EnvironmentTests(unittest.TestCase):
    def test_small_terrain_without_trees_has_no_prop_clearance_requirement(self):
        self.assertEqual(len(plan(dict(recipe('terrain',width=1,depth=1,scatter_count=0),budget=1))),1)

    def test_tree_geometry_fits_bounds_and_does_not_overlap(self):
        objects=plan(dict(recipe('terrain',elevation=0,scatter_count=100),budget=300))
        crowns=[o for o in objects if 'crown' in o['id']]
        for i,a in enumerate(crowns):
            self.assertLessEqual(abs(a['position'][0])+.65,10)
            self.assertLessEqual(abs(a['position'][2])+.65,10)
            for b in crowns[i+1:]:
                self.assertGreaterEqual(math.hypot(a['position'][0]-b['position'][0],a['position'][2]-b['position'][2]),1.3)

    def test_malformed_parameters_are_structured_errors(self):
        for p in ({'kind':[],'dimensions':{}},{'kind':'box','dimensions':[]}):
            with self.assertRaises(RigError):plan(recipe('primitive',**p))
        for data in ('not a heightmap',[[object()]]):
            with self.assertRaises(RigError):Heightfield(heights=data)
        with self.assertRaises(RigError):extrude([['a','b']])

    def test_external_house_door_and_internal_partition_have_real_ray_clearance(self):
        from rig_math import qmatrix
        def hits(item,origin):
            vertices=np.array(item['mesh'].vertices)@qmatrix(item['rotation']).T+item['position']
            direction=np.array([1.,0.,0.]);origin=np.array(origin);found=0
            for a,b,c in vertices[item['mesh'].triangles]:
                edge1=b-a;edge2=c-a;cross=np.cross(direction,edge2);det=float(np.dot(edge1,cross))
                if abs(det)<1e-10:continue
                offset=origin-a;u=float(np.dot(offset,cross)/det)
                if not 0<=u<=1:continue
                q=np.cross(offset,edge1);v=float(np.dot(direction,q)/det)
                if v<0 or u+v>1:continue
                distance=float(np.dot(edge2,q)/det)
                if 1e-8<distance<2:found+=1
            return found
        closed=next(o for o in plan(recipe(rooms=1)) if o['id']=='test-partition-0')
        opened=next(o for o in plan(recipe(rooms=1,external_door=True)) if o['id']=='test-partition-0')
        self.assertGreater(hits(closed,[-3.5,1.1,.1]),0)
        self.assertEqual(hits(opened,[-3.5,1.1,.1]),0)
        self.assertGreater(hits(opened,[-3.5,2.8,.1]),0)
        internal=next(o for o in plan(recipe(rooms=2,external_door=True)) if o['id']=='test-partition-1')
        self.assertEqual(hits(internal,[1.5,1.1,.1]),0)
        with self.assertRaises(RigError):plan(recipe(rooms=1,external_door='yes'))
        with self.assertRaises(RigError):plan(recipe(rooms=1,external_door=True,depth=1))

    def test_rooms_are_connected_and_bounded(self):
        items=plan(recipe(rooms=3))
        self.assertEqual(len([x for x in items if 'partition' in x['id']]),4)
        with self.assertRaises(RigError):plan(recipe(width=1,door_width=2))
        with self.assertRaises(RigError):plan(dict(recipe(),budget=2))
        with self.assertRaises(RigError):plan(recipe('caves'))

    def test_publication_requires_recipe_ids_that_fit_scene_metadata_and_nodes(self):
        r=recipe('primitive',kind='box',dimensions={})
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source'
            create_environment(source,dict(r,id='a'*46))
            bundle=load_project(source);path=bundle['project']['scenes'][-1]['path']
            for identifier in ('Upper','1test','-test','a'*47):
                with self.subTest(identifier=identifier):
                    output=root/'output'
                    with self.assertRaises(RigError) as failure:
                        apply_recipe(source,output,path,dict(r,id=identifier))
                    self.assertEqual(failure.exception.report['code'],'SCENE3D_GENERATOR_ID')
                    self.assertFalse(output.exists())

    def test_schema_valid_malformed_history_is_a_typed_atomic_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source'
            r=recipe('primitive',kind='box',dimensions={});create_environment(source,r)
            b=load_project(source);path=b['project']['scenes'][-1]['path']
            for i,(key,value) in enumerate((('generator_nodes_test','{'),('generator_deleted_test','{'),('generator_nodes_test',2))):
                scene=deepcopy(b['documents'][path]);scene['metadata'][key]=value
                staged=root/f'staged-{i}';snapshot_project(source,staged,SceneGraph(scene),scene_path=path,
                    expected_project_sha256=b['inventory']['project.json']['sha256'])
                staged_bundle=load_project(staged);selected=staged_bundle['project']['scenes'][-1]['path']
                with self.assertRaises(RigError):apply_recipe(staged,root/f'output-{i}',selected,r)
                self.assertFalse((root/f'output-{i}').exists())

    def test_hash_verified_malformed_obj_numbers_are_typed_failures(self):
        from scene3d_materials import obj_material_bindings
        payloads=[b'\xff',b'v bogus 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n',b'v 0 0 0\nv 1 0 0\nv 0 1 0\nf bogus 2 3\n']
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';create_environment(source,recipe('primitive',kind='box',dimensions={}))
            b=load_project(source);path=b['project']['scenes'][-1]['path']
            original_node=next(n for n in b['documents'][path]['nodes'] if n['id']=='test-mesh')
            for i,raw in enumerate(payloads):
                asset=deepcopy(b['documents'][original_node['asset']['path']]);asset['id']=f'malformed-{i}'
                file=dict(path=f'generated/malformed-{i}.obj',sha256=hashlib.sha256(raw).hexdigest())
                asset.update(content=file,source=file,meshes=[file],material_bindings=obj_material_bindings(asset['id']))
                asset['resources']['bytes']=len(raw);asset_path=f'generated/malformed-{i}.json'
                ref=dict(id=asset['id'],kind='scene3d-asset',version=asset['version'],path=asset_path,sha256=hashlib.sha256(canonical_bytes(asset)).hexdigest())
                scene=deepcopy(b['documents'][path]);n=deepcopy(original_node);n.update(id=f'malformed-node-{i}',asset=ref)
                scene['nodes'].append(n);scene['roots'].append(n['id']);scene['dependencies'].append(ref)
                staged=root/f'malformed-{i}'
                snapshot_project(source,staged,SceneGraph(scene),scene_path=path,derived_documents={asset_path:asset},
                    extra_payloads={file['path']:raw},expected_project_sha256=b['inventory']['project.json']['sha256'])
                verified=load_project(staged);selected=verified['project']['scenes'][-1]['path']
                with self.assertRaises(RigError) as failure:load_meshes(staged,selected)
                self.assertIsNotNone(failure.exception.__cause__)

    def test_saved_planar_terrain_uvs_match_lods_and_native_obj_import(self):
        from rig_obj import import_obj
        from rig_gltf import export_geometry
        from rig_import import load_character_model

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arguments = dict(width=12, depth=6, resolution=13, elevation=2, lod_strides=[2, 3])
            original = root / 'original'
            create_environment(original, recipe('terrain', **arguments))
            planar = root / 'planar'
            create_environment(planar, recipe('terrain', planar_uv=True, **arguments))

            def assets(project):
                bundle = load_project(project)
                path = bundle['project']['scenes'][-1]['path']
                scene = bundle['documents'][path]
                stored = json.loads((project / scene['metadata']['generator_recipe_test']).read_text())
                self.assertEqual(stored['parameters'].get('planar_uv', False), project == planar)
                ground = next(node for node in scene['nodes'] if node['id'] == 'test-ground')
                asset = bundle['documents'][ground['asset']['path']]
                return path, [asset, *(bundle['documents'][r['path']] for r in asset['lods'])]

            legacy_path, legacy_assets = assets(original)
            planar_path, planar_assets = assets(planar)
            explicit_false = root / 'explicit-false'
            create_environment(explicit_false, recipe('terrain', planar_uv=False, **arguments))
            self.assertEqual(assets(explicit_false)[1], legacy_assets)
            self.assertEqual(load_meshes(original, legacy_path), load_meshes(planar, planar_path))
            for stride, legacy_asset, asset in zip((1, 2, 3), legacy_assets, planar_assets, strict=True):
                with self.subTest(stride=stride):
                    path = planar / asset['content']['path']
                    lines = path.read_text().splitlines()
                    old = (original / legacy_asset['content']['path']).read_text().splitlines()
                    self.assertEqual([line for line in lines if line.startswith(('v ', 'vn '))],
                                     [line for line in old if line.startswith(('v ', 'vn '))])
                    uv = np.array([list(map(float, line.split()[1:])) for line in lines if line.startswith('vt ')])
                    n = 12 // stride + 1
                    self.assertEqual(uv.shape, (n*n, 2))
                    np.testing.assert_array_equal(uv[[0, n-1, -n, -1]], [[0, 1], [1, 1], [0, 0], [1, 0]])
                    if stride == 1:
                        full_uv = uv.reshape(n, n, 2)
                    else:
                        np.testing.assert_array_equal(uv, full_uv[::stride, ::stride].reshape(-1, 2))
                    imported = import_obj(path)
                    mesh = imported.geometry.meshes[0]
                    native_uv = np.column_stack((mesh.positions[:, 0] / 12 + .5, mesh.positions[:, 2] / 6 + .5))
                    np.testing.assert_allclose(mesh.attributes['TEXCOORD_0'], native_uv, rtol=0, atol=1e-15)
                    for extension in ('glb', 'gltf'):
                        output = root / f'lod-{stride}.{extension}'
                        export_geometry(imported.geometry, output, provenance={'fixture': True})
                        reopened = load_character_model(output).geometry.meshes[0]
                        np.testing.assert_array_equal(reopened.triangles, mesh.triangles)
                        np.testing.assert_allclose(reopened.positions, mesh.positions, rtol=0, atol=1e-6)
                        np.testing.assert_allclose(reopened.attributes['TEXCOORD_0'], native_uv, rtol=0, atol=1e-7)
            for index, value in enumerate((0, 1, None, 'true', [], {})):
                with self.subTest(planar_uv=value):
                    invalid = root / f'invalid-{index}'
                    with self.assertRaises(RigError):
                        create_environment(invalid, recipe('terrain', planar_uv=value))
                    self.assertFalse(invalid.exists())

    @unittest.skipUnless(os.environ.get('HATCH_RIG_INTEROP_TEST') == '1',
                         'Enable HATCH_RIG_INTEROP_TEST=1 for independent optional validators.')
    def test_khronos_accepts_saved_planar_ground_and_lod_transports(self):
        from rig_obj import import_obj
        from rig_gltf import export_geometry
        from rig_interop import validate_gltf

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / 'project'
            create_environment(project, recipe('terrain', width=12, depth=6, resolution=13,
                                              elevation=2, lod_strides=[2, 3], planar_uv=True))
            bundle = load_project(project)
            scene = bundle['documents'][bundle['project']['scenes'][-1]['path']]
            ground = next(node for node in scene['nodes'] if node['id'] == 'test-ground')
            asset = bundle['documents'][ground['asset']['path']]
            assets = [asset, *(bundle['documents'][ref['path']] for ref in asset['lods'])]
            for stride, asset in zip((1, 2, 3), assets, strict=True):
                geometry = import_obj(project / asset['content']['path']).geometry
                for extension in ('glb', 'gltf'):
                    with self.subTest(stride=stride, extension=extension):
                        output = root / f'lod-{stride}.{extension}'
                        exported = export_geometry(geometry, output, provenance={'fixture': True})
                        report = validate_gltf(output)
                        self.assertTrue(report['ok'], report)
                        self.assertEqual(report['issues']['numErrors'], 0)
                        self.assertIs(report['issues']['truncated'], False)
                        self.assertEqual(report['asset_sha256'], exported['sha256'])

    def test_actual_terrain_lod_dependency_closure_survives_reopen(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'terrain'
            create_environment(root,recipe('terrain',resolution=9,elevation=2,lod_strides=[2,4]))
            b=load_project(root);scene=b['documents'][b['project']['scenes'][-1]['path']]
            ground=next(n for n in scene['nodes'] if n['id']=='test-ground')
            asset=b['documents'][ground['asset']['path']]
            self.assertEqual(len(asset['lods']),2)
            self.assertEqual(asset['resources']['triangles'],128)
            from scene3d_materials import project_material_slots
            projection=project_material_slots(asset)
            self.assertEqual(projection[0]['slot'],'surface')
            self.assertIsNone(projection[0]['material_index'])
            self.assertEqual(projection[0]['mesh'],asset['id'])
            lods=[b['documents'][r['path']] for r in asset['lods']]
            self.assertEqual([a['resources']['triangles'] for a in lods],[32,8])
            for lod in lods:
                self.assertTrue((root/lod['content']['path']).is_file())
                self.assertEqual(project_material_slots(lod)[0]['mesh'],lod['id'])

    def test_multi_recipe_snapshot_is_atomic_and_records_local_placement(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);first=root/'first';create_environment(first,recipe(rooms=1))
            b=load_project(first);path=b['project']['scenes'][-1]['path'];original=b['documents'][path]
            left=dict(recipe('primitive',kind='box',dimensions={}),id='left')
            right=dict(recipe('primitive',kind='sphere',dimensions={}),id='right')
            result=apply_recipes(first,root/'batch',path,[left,right],offsets={'left':[3,0,0],'right':[0,2,0]},parents={'right':'left-mesh'})
            final=load_project(root/'batch');scene=final['documents'][final['project']['scenes'][-1]['path']]
            self.assertEqual(scene['revision'],original['revision']+1)
            self.assertEqual(len(final['project']['scenes']),len(b['project']['scenes'])+1)
            graph=SceneGraph(scene)
            np.testing.assert_allclose(np.asarray(graph.evaluate_base('right-mesh')['world_matrix'])[:3,3],[3,2,0])
            stored=[json.loads((root/'batch'/r['path']).read_text()) for r in scene['recipes']]
            self.assertTrue(any(r.get('placement',{}).get('parent')=='left-mesh' for r in stored))
            invalid=dict(right,parameters={'kind':'box','dimensions':{'width':0}})
            with self.assertRaises(RigError):apply_recipes(first,root/'failed',path,[left,invalid])
            self.assertFalse((root/'failed').exists())
            self.assertEqual(load_project(first)['documents'][path],original)
            with self.assertRaises(RigError):apply_recipes(first,root/'duplicate',path,[left,left])

    def test_regeneration_preserves_each_omitted_placement_and_accepts_explicit_reset(self):
        left=dict(recipe('primitive',kind='box',dimensions={}),id='left')
        right=dict(recipe('primitive',kind='sphere',dimensions={}),id='right')
        changed=dict(right,parameters={'kind':'sphere','dimensions':{'radius':2}})
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            source=root/'initial'
            create_environments(source,[left,right],offsets={'left':(3,0,0),'right':(0,2,0)},
                                parents={'right':'left-mesh'})
            path=load_project(source)['project']['scenes'][-1]['path']
            steps=[
                ('omitted',{},'left-mesh',[0,2,0],[3,2,0]),
                ('new-offset',{'offsets':{'right':[0,4,0]}},'left-mesh',[0,4,0],[3,4,0]),
                ('new-parent',{'parents':{'right':'root'}},'root',[0,4,0],[0,4,0]),
                ('reset-parent',{'parents':{'right':None}},None,[0,4,0],[0,4,0]),
                ('reset-offset',{'offsets':{'right':None}},None,[0,0,0],[0,0,0]),
                ('reopen-defaults',{},None,[0,0,0],[0,0,0]),
            ]
            for name,kwargs,parent,local,world in steps:
                with self.subTest(name=name):
                    target=root/name
                    result=apply_recipes(source,target,path,[left,changed],**kwargs)
                    self.assertEqual(result['conflicts'],[])
                    self.assertEqual(result['generated'],2)
                    bundle=load_project(target)
                    path=bundle['project']['scenes'][-1]['path']
                    scene=bundle['documents'][path]
                    child=next(n for n in scene['nodes'] if n['id']=='right-mesh')
                    self.assertEqual(child['parent'],parent)
                    self.assertEqual(child['transform']['translation'],local)
                    matrix=SceneGraph(scene).evaluate_base('right-mesh')['world_matrix']
                    np.testing.assert_allclose(np.asarray(matrix)[:3,3],world)
                    stored=json.loads((target/scene['metadata']['generator_recipe_right']).read_text())
                    expected=changed if parent is None and local==[0,0,0] else {
                        'recipe':changed,'placement':{'offset':local,'parent':parent}
                    }
                    self.assertEqual(stored,expected)
                    source=target
            placed=root/'placed'
            apply_recipe(source,placed,path,changed,offset=(1,2,3),parent='left-mesh')
            path=load_project(placed)['project']['scenes'][-1]['path']
            reopened=root/'singular-reopen'
            apply_recipe(placed,reopened,path,changed)
            bundle=load_project(reopened);path=bundle['project']['scenes'][-1]['path']
            scene=bundle['documents'][path]
            child=next(n for n in scene['nodes'] if n['id']=='right-mesh')
            self.assertEqual(child['parent'],'left-mesh')
            self.assertEqual(child['transform']['translation'],[1,2,3])
            reset=root/'singular-reset'
            apply_recipe(reopened,reset,path,changed,offset=None,parent=None)
            bundle=load_project(reset)
            scene=bundle['documents'][bundle['project']['scenes'][-1]['path']]
            child=next(n for n in scene['nodes'] if n['id']=='right-mesh')
            self.assertIsNone(child['parent'])
            self.assertEqual(child['transform']['translation'],[0,0,0])

    def test_hash_verified_invalid_stored_placement_fails_atomically(self):
        r=recipe('primitive',kind='box',dimensions={})
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'initial'
            create_environment(source,r)
            bundle=load_project(source);path=bundle['project']['scenes'][-1]['path']
            scene=deepcopy(bundle['documents'][path])
            raw=json.dumps({'recipe':r,'placement':{'offset':[0,False,0],'parent':None}}).encode()
            sha=hashlib.sha256(raw).hexdigest()
            stored=f'generated/recipe-{sha}.json'
            scene['metadata']['generator_recipe_test']=stored
            scene['recipes']=[dict(path=stored,sha256=sha)]
            staged=root/'staged'
            snapshot_project(source,staged,SceneGraph(scene),scene_path=path,extra_payloads={stored:raw},
                             expected_project_sha256=bundle['inventory']['project.json']['sha256'])
            reopened=load_project(staged);path=reopened['project']['scenes'][-1]['path']
            output=root/'output'
            with self.assertRaises(RigError) as failure:
                apply_recipe(staged,output,path,r)
            self.assertEqual(failure.exception.report['code'],'SCENE3D_GENERATOR_HISTORY')
            self.assertFalse(output.exists())
            self.assertEqual(load_project(staged)['inventory'],reopened['inventory'])

    def test_deleted_nodes_stay_deleted_across_generator_switch(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);first=root/'first'
            original=recipe('primitive',kind='box',dimensions={})
            create_environment(first,original)
            b=load_project(first);path=b['project']['scenes'][-1]['path']
            graph=SceneGraph.from_bundle(b,path,source_root=first);graph.delete('test-mesh')
            snapshot_project(first,root/'deleted',graph,scene_path=path,
                             expected_project_sha256=b['inventory']['project.json']['sha256'])
            b=load_project(root/'deleted');path=b['project']['scenes'][-1]['path']
            apply_recipe(root/'deleted',root/'rooms',path,recipe(rooms=1))
            b=load_project(root/'rooms');path=b['project']['scenes'][-1]['path']
            result=apply_recipe(root/'rooms',root/'back',path,original)
            b=load_project(root/'back');scene=b['documents'][b['project']['scenes'][-1]['path']]
            self.assertIn('test-mesh',result['conflicts'])
            self.assertNotIn('test-mesh',[n['id'] for n in scene['nodes']])

    def test_deleting_a_preserved_obsolete_edit_leaves_a_tombstone(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);first=root/'first'
            original=recipe('primitive',kind='box',dimensions={})
            create_environment(first,original)
            bundle=load_project(first);path=bundle['project']['scenes'][-1]['path']
            graph=SceneGraph.from_bundle(bundle,path,source_root=first)
            generated=next(n for n in graph.document()['nodes'] if n['id']=='test-mesh')
            transform=deepcopy(generated['transform']);transform['translation']=[1,2,3]
            graph.set_transform('test-mesh',transform)
            edited=root/'edited'
            snapshot_project(first,edited,graph,scene_path=path,
                             expected_project_sha256=bundle['inventory']['project.json']['sha256'])
            path=load_project(edited)['project']['scenes'][-1]['path']

            switched=root/'switched'
            result=apply_recipe(edited,switched,path,recipe(rooms=1))
            self.assertEqual(result['conflicts'],['test-mesh'])
            bundle=load_project(switched);path=bundle['project']['scenes'][-1]['path']
            graph=SceneGraph.from_bundle(bundle,path,source_root=switched)
            obsolete=next(n for n in graph.document()['nodes'] if n['id']=='test-mesh')
            self.assertEqual(obsolete['transform'],transform)
            self.assertEqual(obsolete['metadata']['generated_fingerprint'],
                             generated['metadata']['generated_fingerprint'])
            graph.delete('test-mesh')
            deleted=root/'deleted'
            snapshot_project(switched,deleted,graph,scene_path=path,
                             expected_project_sha256=bundle['inventory']['project.json']['sha256'])
            path=load_project(deleted)['project']['scenes'][-1]['path']

            restored=root/'restored'
            result=apply_recipe(deleted,restored,path,original)
            self.assertEqual(result['conflicts'],['test-mesh'])
            bundle=load_project(restored)
            scene=bundle['documents'][bundle['project']['scenes'][-1]['path']]
            self.assertNotIn('test-mesh',[n['id'] for n in scene['nodes']])
            self.assertEqual(json.loads(scene['metadata']['generator_deleted_test']),['test-mesh'])

    def test_preprocessing_collections_are_bounded(self):
        with self.assertRaises(RigError):plan(recipe('terrain',paths=[{}]*9))
        with self.assertRaises(RigError):scatter(Heightfield(),1,exclusions=[[0,0,1,1]]*129)

    def test_real_save_reopen_and_manual_edit_survive_regeneration(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);first=root/'first'
            result=create_environment(first,recipe(rooms=2))
            bundle=load_project(first)
            scene_ref=bundle['project']['scenes'][-1]
            scene=bundle['documents'][scene_ref['path']]
            generated=[n for n in scene['nodes'] if n['metadata'].get('generator_id')=='test']
            self.assertEqual(len(generated),11)
            for node in generated:
                asset=bundle['documents'][node['asset']['path']]
                self.assertIn(b'\nf ',(first/asset['content']['path']).read_bytes())
            graph=SceneGraph(scene)
            selected=generated[0]['id']
            transform=deepcopy(generated[0]['transform']);transform['translation'][1]=12
            graph.set_transform(selected,transform)
            edited=root/'edited';saved=snapshot_project(first,edited,graph,scene_path=scene_ref['path'],
                expected_project_sha256=bundle['inventory']['project.json']['sha256'])
            b=load_project(edited);active=b['project']['scenes'][-1]['path']
            regenerated=root/'regenerated'
            result=apply_recipe(edited,regenerated,active,recipe(rooms=3))
            self.assertEqual(result['conflicts'],[selected])
            final=load_project(regenerated);nodes=final['documents'][final['project']['scenes'][-1]['path']]['nodes']
            self.assertEqual(next(n for n in nodes if n['id']==selected)['transform']['translation'][1],12)
            with self.assertRaises(RigError):apply_recipe(edited,root/'rejected',active,recipe(),policy='reject')
            self.assertFalse((root/'rejected').exists())

if __name__=='__main__':unittest.main()
