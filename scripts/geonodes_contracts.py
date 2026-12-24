"""Strict data-only contracts for Blender Geometry Nodes graphs, presets and builds.

Pure JSON validation: no bpy import, no process launch and no code evaluation.
NODES is the complete allowlist. A node type that is not listed is rejected, so
script, group, image, file-import, scene-reference and simulation nodes cannot be
expressed. Socket lists keep Blender 4.5 order, including the sockets that the
current property values hide, so a socket index means the same thing here and in
``node.inputs`` / ``node.outputs``.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from typing import NamedTuple

from model3d_mesh_contracts import MAX_FILE_BYTES, MAX_TRIANGLES, MAX_VERTICES
from rig_errors import RigError, finite_json, object_hash, portable_name, require

CATALOG = 'blender-4.5'
KINDS = ('geonodes-graph', 'geonodes-preset', 'geonodes-build')
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024
MAX_NODES = 256
MAX_LINKS = 1024
MAX_GROUP_SOCKETS = 64
MAX_PARAMETERS = 32
MAX_OPTIONS = 32
MAX_INSTANCES = 1_000_000
MAX_NUMBER = 1_000_000_000
INT_RANGE = (-2**31, 2**31 - 1)
GROUP_INPUT, GROUP_OUTPUT, GRAPH_SEED = 'group_input', 'group_output', 'graph_seed'
RESERVED_IDS = (GROUP_INPUT, GROUP_OUTPUT, GRAPH_SEED)

# ---------------------------------------------------------------------------
# Node catalog
# ---------------------------------------------------------------------------


class Socket(NamedTuple):
    identifier: str
    type: str               # Socket type, or '@property' when a property selects it.
    when: tuple             # Alternatives of {property: allowed values}; () is always.
    multi: bool             # Accepts more than one link.


class Node(NamedTuple):
    inputs: tuple
    outputs: tuple
    properties: dict        # name -> (allowed values, Blender's initial value)


# Property values that choose a socket type, mapped to that type.
SOCKET_TYPES = {
    'FLOAT': 'float', 'INT': 'int', 'BOOLEAN': 'boolean', 'VECTOR': 'vector',
    'FLOAT_VECTOR': 'vector', 'FLOAT2': 'vector', 'RGBA': 'color', 'FLOAT_COLOR': 'color',
    'ROTATION': 'rotation', 'QUATERNION': 'rotation', 'GEOMETRY': 'geometry'}
NEVER = ({None: ()},)       # Present in Blender's list but unreachable from this contract.


def _sockets(text):
    """Parse ``Identifier:type[*][?condition]; ...``; * marks a multi-input socket.

    A condition is ``a=X|Y&b=Z/c=W``: '/' separates alternatives, '&' joins
    requirements and '|' lists accepted values. ``?never`` keeps the index only.
    """
    result = []
    for item in filter(None, (part.strip() for part in text.split(';'))):
        head, _, condition = item.partition('?')
        identifier, _, kind = head.rpartition(':')
        if condition == 'never':
            when = NEVER
        else:
            when = tuple({name: tuple(values.split('|')) for name, values in
                          (clause.split('=') for clause in option.split('&'))}
                         for option in condition.split('/')) if condition else ()
        result.append(Socket(identifier, kind.rstrip('*'), when, kind.endswith('*')))
    return tuple(result)


def _node(inputs, outputs, **properties):
    return Node(_sockets(inputs), _sockets(outputs),
                {name: ((False, True), values) if isinstance(values, bool)
                 else (tuple(values[0].split()), values[1]) for name, values in properties.items()})


_FILL = 'NONE NGON TRIANGLE_FAN'
_DOMAIN = 'POINT EDGE FACE CORNER CURVE INSTANCE'
_SEPARABLE = 'POINT EDGE FACE CURVE INSTANCE'
_DIMENSIONS = ('1D 2D 3D 4D', '3D')
_MATH_ONE = ('SQRT INVERSE_SQRT ABSOLUTE EXPONENT SIGN ROUND FLOOR CEIL TRUNC FRACT SINE COSINE '
             'TANGENT ARCSINE ARCCOSINE ARCTANGENT SINH COSH TANH RADIANS DEGREES')
_MATH_TWO = ('ADD SUBTRACT MULTIPLY DIVIDE POWER LOGARITHM MINIMUM MAXIMUM LESS_THAN GREATER_THAN '
             'MODULO FLOORED_MODULO SNAP PINGPONG ARCTAN2')
_MATH_THREE = 'MULTIPLY_ADD COMPARE SMOOTH_MIN SMOOTH_MAX WRAP'
_VECTOR_ONE = 'LENGTH SCALE NORMALIZE ABSOLUTE SIGN FLOOR CEIL FRACTION SINE COSINE TANGENT'
_VECTOR_TWO = ('ADD SUBTRACT MULTIPLY DIVIDE CROSS_PRODUCT PROJECT REFLECT REFRACT DOT_PRODUCT '
               'DISTANCE POWER MINIMUM MAXIMUM MODULO SNAP')
_VECTOR_THREE = 'MULTIPLY_ADD FACEFORWARD WRAP'
_VECTOR_SCALAR = 'LENGTH DISTANCE DOT_PRODUCT'
_INTEGER_ONE = 'ABSOLUTE NEGATE SIGN'
_INTEGER_TWO = ('ADD SUBTRACT MULTIPLY DIVIDE POWER MINIMUM MAXIMUM DIVIDE_ROUND DIVIDE_FLOOR '
                'DIVIDE_CEIL FLOORED_MODULO MODULO GCD LCM')


def _any(*groups, exclude=''):
    dropped = exclude.split()
    return '|'.join(value for group in groups for value in group.split() if value not in dropped)


_VORONOI_CELL = 'feature=F1|F2|SMOOTH_F1'
_VORONOI_LAYER = 'feature=F1|F2|SMOOTH_F1|DISTANCE_TO_EDGE'
_CURVE_IN = 'Curve:geometry'
_SELECT = 'Selection:boolean'
_CIRCLE_POINTS = '?mode=POINTS'

NODES = {
    # Mesh primitives
    'GeometryNodeMeshGrid': _node('Size X:float; Size Y:float; Vertices X:int; Vertices Y:int',
                                  'Mesh:geometry; UV Map:vector'),
    'GeometryNodeMeshCube': _node('Size:vector; Vertices X:int; Vertices Y:int; Vertices Z:int',
                                  'Mesh:geometry; UV Map:vector'),
    'GeometryNodeMeshUVSphere': _node('Segments:int; Rings:int; Radius:float',
                                      'Mesh:geometry; UV Map:vector'),
    'GeometryNodeMeshIcoSphere': _node('Radius:float; Subdivisions:int', 'Mesh:geometry; UV Map:vector'),
    'GeometryNodeMeshCylinder': _node(
        'Vertices:int; Side Segments:int; Fill Segments:int?fill_type=NGON|TRIANGLE_FAN; Radius:float; Depth:float',
        'Mesh:geometry; Top:boolean; Side:boolean; Bottom:boolean; UV Map:vector', fill_type=(_FILL, 'NGON')),
    'GeometryNodeMeshCone': _node(
        'Vertices:int; Side Segments:int; Fill Segments:int?fill_type=NGON|TRIANGLE_FAN; '
        'Radius Top:float; Radius Bottom:float; Depth:float',
        'Mesh:geometry; Top:boolean; Bottom:boolean; Side:boolean; UV Map:vector', fill_type=(_FILL, 'NGON')),
    'GeometryNodeMeshCircle': _node('Vertices:int; Radius:float', 'Mesh:geometry', fill_type=(_FILL, 'NONE')),
    'GeometryNodeMeshLine': _node(
        'Count:int?mode=OFFSET/count_mode=TOTAL; Resolution:float?mode=END_POINTS&count_mode=RESOLUTION; '
        'Start Location:vector; Offset:vector', 'Mesh:geometry',
        mode=('OFFSET END_POINTS', 'OFFSET'), count_mode=('TOTAL RESOLUTION', 'TOTAL')),
    # Curve primitives
    'GeometryNodeCurvePrimitiveLine': _node(
        'Start:vector; End:vector?mode=POINTS; Direction:vector?mode=DIRECTION; Length:float?mode=DIRECTION',
        _CURVE_IN, mode=('POINTS DIRECTION', 'POINTS')),
    'GeometryNodeCurvePrimitiveCircle': _node(
        f'Resolution:int; Point 1:vector{_CIRCLE_POINTS}; Point 2:vector{_CIRCLE_POINTS}; '
        f'Point 3:vector{_CIRCLE_POINTS}; Radius:float?mode=RADIUS',
        f'Curve:geometry; Center:vector{_CIRCLE_POINTS}', mode=('POINTS RADIUS', 'RADIUS')),
    'GeometryNodeCurvePrimitiveQuadrilateral': _node(
        'Width:float?mode=RECTANGLE|PARALLELOGRAM|KITE; Height:float?mode=RECTANGLE|PARALLELOGRAM|TRAPEZOID; '
        'Bottom Width:float?mode=TRAPEZOID; Top Width:float?mode=TRAPEZOID; '
        'Offset:float?mode=PARALLELOGRAM|TRAPEZOID; Bottom Height:float?mode=KITE; Top Height:float?mode=KITE; '
        'Point 1:vector?mode=POINTS; Point 2:vector?mode=POINTS; Point 3:vector?mode=POINTS; '
        'Point 4:vector?mode=POINTS', _CURVE_IN,
        mode=('RECTANGLE PARALLELOGRAM TRAPEZOID KITE POINTS', 'RECTANGLE')),
    'GeometryNodeCurvePrimitiveBezierSegment': _node(
        'Resolution:int; Start:vector; Start Handle:vector; End Handle:vector; End:vector', _CURVE_IN,
        mode=('POSITION OFFSET', 'POSITION')),
    'GeometryNodeCurveQuadraticBezier': _node(
        'Resolution:int; Start:vector; Middle:vector; End:vector', _CURVE_IN),
    'GeometryNodeCurveSpiral': _node(
        'Resolution:int; Rotations:float; Start Radius:float; End Radius:float; Height:float; Reverse:boolean',
        _CURVE_IN),
    'GeometryNodeCurveStar': _node('Points:int; Inner Radius:float; Outer Radius:float; Twist:float',
                                   'Curve:geometry; Outer Points:boolean'),
    # Curve operations
    'GeometryNodeCurveToMesh': _node(
        'Curve:geometry; Profile Curve:geometry; Scale:float; Fill Caps:boolean', 'Mesh:geometry'),
    'GeometryNodeCurveToPoints': _node(
        'Curve:geometry; Count:int?mode=COUNT; Length:float?mode=LENGTH',
        'Points:geometry; Tangent:vector; Normal:vector; Rotation:rotation',
        mode=('EVALUATED COUNT LENGTH', 'COUNT')),
    'GeometryNodeCurveLength': _node(_CURVE_IN, 'Length:float'),
    'GeometryNodeResampleCurve': _node(
        f'{_CURVE_IN}; {_SELECT}; Count:int?mode=COUNT; Length:float?mode=LENGTH', _CURVE_IN,
        mode=('EVALUATED COUNT LENGTH', 'COUNT'), keep_last_segment=True),
    'GeometryNodeSubdivideCurve': _node(f'{_CURVE_IN}; Cuts:int', _CURVE_IN),
    'GeometryNodeFilletCurve': _node(
        f'{_CURVE_IN}; Count:int?mode=POLY; Radius:float; Limit Radius:boolean', _CURVE_IN,
        mode=('BEZIER POLY', 'BEZIER')),
    'GeometryNodeTrimCurve': _node(
        f'{_CURVE_IN}; {_SELECT}; Start:float?mode=FACTOR; End:float?mode=FACTOR; '
        'Start_001:float?mode=LENGTH; End_001:float?mode=LENGTH', _CURVE_IN, mode=('FACTOR LENGTH', 'FACTOR')),
    'GeometryNodeReverseCurve': _node(f'{_CURVE_IN}; {_SELECT}', _CURVE_IN),
    'GeometryNodeFillCurve': _node(f'{_CURVE_IN}; Group ID:int', 'Mesh:geometry',
                                   mode=('TRIANGLES NGONS', 'TRIANGLES')),
    'GeometryNodeSetCurveRadius': _node(f'{_CURVE_IN}; {_SELECT}; Radius:float', _CURVE_IN),
    'GeometryNodeSetCurveTilt': _node(f'{_CURVE_IN}; {_SELECT}; Tilt:float', _CURVE_IN),
    'GeometryNodeSetSplineCyclic': _node(f'Geometry:geometry; {_SELECT}; Cyclic:boolean', 'Geometry:geometry'),
    'GeometryNodeSplineParameter': _node('', 'Factor:float; Length:float; Index:int'),
    'GeometryNodeMeshToCurve': _node(f'Mesh:geometry; {_SELECT}', _CURVE_IN, mode=('EDGES FACES', 'EDGES')),
    # Mesh operations
    'GeometryNodeSubdivideMesh': _node('Mesh:geometry; Level:int', 'Mesh:geometry'),
    'GeometryNodeSubdivisionSurface': _node(
        'Mesh:geometry; Level:int; Edge Crease:float; Vertex Crease:float; Limit Surface:boolean', 'Mesh:geometry',
        uv_smooth=('NONE PRESERVE_CORNERS PRESERVE_CORNERS_AND_JUNCTIONS PRESERVE_CORNERS_JUNCTIONS_AND_CONCAVE '
                   'PRESERVE_BOUNDARIES SMOOTH_ALL', 'PRESERVE_BOUNDARIES'),
        boundary_smooth=('PRESERVE_CORNERS ALL', 'ALL')),
    'GeometryNodeExtrudeMesh': _node(
        f'Mesh:geometry; {_SELECT}; Offset:vector; Offset Scale:float; Individual:boolean?mode=FACES',
        'Mesh:geometry; Top:boolean; Side:boolean', mode=('VERTICES EDGES FACES', 'FACES')),
    'GeometryNodeMeshBoolean': _node(
        'Mesh 1:geometry?operation=DIFFERENCE; Mesh 2:geometry*; Self Intersection:boolean?solver=EXACT; '
        'Hole Tolerant:boolean?solver=EXACT',
        'Mesh:geometry; Intersecting Edges:boolean?solver=EXACT|MANIFOLD',
        operation=('INTERSECT UNION DIFFERENCE', 'DIFFERENCE'), solver=('EXACT FLOAT MANIFOLD', 'FLOAT')),
    'GeometryNodeTriangulate': _node(
        f'Mesh:geometry; {_SELECT}', 'Mesh:geometry',
        quad_method=('BEAUTY FIXED FIXED_ALTERNATE SHORTEST_DIAGONAL LONGEST_DIAGONAL', 'SHORTEST_DIAGONAL'),
        ngon_method=('BEAUTY CLIP', 'BEAUTY')),
    'GeometryNodeDualMesh': _node('Mesh:geometry; Keep Boundaries:boolean', 'Dual Mesh:geometry'),
    'GeometryNodeFlipFaces': _node(f'Mesh:geometry; {_SELECT}', 'Mesh:geometry'),
    'GeometryNodeSetShadeSmooth': _node(f'Geometry:geometry; {_SELECT}; Shade Smooth:boolean', 'Geometry:geometry',
                                        domain=('EDGE FACE', 'FACE')),
    # Geometry operations
    'GeometryNodeSetPosition': _node(f'Geometry:geometry; {_SELECT}; Position:vector; Offset:vector',
                                     'Geometry:geometry'),
    'GeometryNodeTransform': _node(
        'Geometry:geometry; Translation:vector; Rotation:rotation; Scale:vector; Transform:matrix?never',
        'Geometry:geometry'),
    'GeometryNodeJoinGeometry': _node('Geometry:geometry*', 'Geometry:geometry'),
    'GeometryNodeMergeByDistance': _node(f'Geometry:geometry; {_SELECT}; Distance:float', 'Geometry:geometry',
                                         mode=('ALL CONNECTED', 'ALL')),
    'GeometryNodeBoundBox': _node('Geometry:geometry; Use Radius:boolean',
                                  'Bounding Box:geometry; Min:vector; Max:vector'),
    'GeometryNodeConvexHull': _node('Geometry:geometry', 'Convex Hull:geometry'),
    'GeometryNodeDeleteGeometry': _node(f'Geometry:geometry; {_SELECT}', 'Geometry:geometry',
                                        mode=('ALL EDGE_FACE ONLY_FACE', 'ALL'), domain=(_SEPARABLE, 'POINT')),
    'GeometryNodeSeparateGeometry': _node(f'Geometry:geometry; {_SELECT}', 'Selection:geometry; Inverted:geometry',
                                          domain=(_SEPARABLE, 'POINT')),
    # Points and instances
    'GeometryNodeDistributePointsOnFaces': _node(
        f'Mesh:geometry; {_SELECT}; Distance Min:float?distribute_method=POISSON; '
        'Density Max:float?distribute_method=POISSON; Density:float?distribute_method=RANDOM; '
        'Density Factor:float?distribute_method=POISSON; Seed:int',
        'Points:geometry; Normal:vector; Rotation:rotation', distribute_method=('RANDOM POISSON', 'RANDOM')),
    'GeometryNodeInstanceOnPoints': _node(
        f'Points:geometry; {_SELECT}; Instance:geometry; Pick Instance:boolean; Instance Index:int; '
        'Rotation:rotation; Scale:vector', 'Instances:geometry'),
    'GeometryNodeRealizeInstances': _node(f'Geometry:geometry; {_SELECT}; Realize All:boolean; Depth:int',
                                          'Geometry:geometry'),
    'GeometryNodeTranslateInstances': _node(
        f'Instances:geometry; {_SELECT}; Translation:vector; Local Space:boolean', 'Instances:geometry'),
    'GeometryNodeRotateInstances': _node(
        f'Instances:geometry; {_SELECT}; Rotation:rotation; Pivot Point:vector; Local Space:boolean',
        'Instances:geometry'),
    'GeometryNodeScaleInstances': _node(
        f'Instances:geometry; {_SELECT}; Scale:vector; Center:vector; Local Space:boolean', 'Instances:geometry'),
    # Fields and attributes
    'GeometryNodeInputPosition': _node('', 'Position:vector'),
    'GeometryNodeInputNormal': _node('', 'Normal:vector; True Normal:vector'),
    'GeometryNodeInputTangent': _node('', 'Tangent:vector'),
    'GeometryNodeInputIndex': _node('', 'Index:int'),
    'GeometryNodeInputID': _node('', 'ID:int'),
    'GeometryNodeInputMeshFaceArea': _node('', 'Area:float'),
    'GeometryNodeInputNamedAttribute': _node(
        'Name:string', 'Attribute:@data_type; Exists:boolean',
        data_type=('FLOAT INT FLOAT_VECTOR FLOAT_COLOR BOOLEAN QUATERNION', 'FLOAT')),
    'GeometryNodeStoreNamedAttribute': _node(
        f'Geometry:geometry; {_SELECT}; Name:string; Value:@data_type', 'Geometry:geometry',
        data_type=('FLOAT INT FLOAT_VECTOR FLOAT_COLOR BOOLEAN FLOAT2 QUATERNION', 'FLOAT'),
        domain=(_DOMAIN, 'POINT')),
    'GeometryNodeBlurAttribute': _node('Value:@data_type; Iterations:int; Weight:float', 'Value:@data_type',
                                       data_type=('FLOAT INT FLOAT_VECTOR FLOAT_COLOR', 'FLOAT')),
    'GeometryNodeAttributeStatistic': _node(
        f'Geometry:geometry; {_SELECT}; Attribute:@data_type',
        '; '.join(f'{name}:@data_type' for name in ('Mean', 'Median', 'Sum', 'Min', 'Max', 'Range',
                                                    'Standard Deviation', 'Variance')),
        data_type=('FLOAT FLOAT_VECTOR', 'FLOAT'), domain=(_DOMAIN, 'POINT')),
    'GeometryNodeSwitch': _node('Switch:boolean; False:@input_type; True:@input_type', 'Output:@input_type',
                                input_type=('FLOAT INT BOOLEAN VECTOR ROTATION RGBA GEOMETRY', 'GEOMETRY')),
    # Function nodes
    'FunctionNodeRandomValue': _node(
        'Min:vector?data_type=FLOAT_VECTOR; Max:vector?data_type=FLOAT_VECTOR; Min_001:float?data_type=FLOAT; '
        'Max_001:float?data_type=FLOAT; Min_002:int?data_type=INT; Max_002:int?data_type=INT; '
        'Probability:float?data_type=BOOLEAN; ID:int; Seed:int',
        'Value:vector?data_type=FLOAT_VECTOR; Value_001:float?data_type=FLOAT; Value_002:int?data_type=INT; '
        'Value_003:boolean?data_type=BOOLEAN', data_type=('FLOAT INT FLOAT_VECTOR BOOLEAN', 'FLOAT')),
    'FunctionNodeCompare': _node(
        'A:float?data_type=FLOAT; B:float?data_type=FLOAT; A_INT:int?data_type=INT; B_INT:int?data_type=INT; '
        'A_VEC3:vector?data_type=VECTOR; B_VEC3:vector?data_type=VECTOR; A_COL:color?never; B_COL:color?never; '
        'A_STR:string?never; B_STR:string?never; C:float?data_type=VECTOR&mode=DOT_PRODUCT; '
        'Angle:float?data_type=VECTOR&mode=DIRECTION; '
        'Epsilon:float?data_type=FLOAT|VECTOR&operation=EQUAL|NOT_EQUAL', 'Result:boolean',
        operation=('LESS_THAN LESS_EQUAL GREATER_THAN GREATER_EQUAL EQUAL NOT_EQUAL', 'GREATER_THAN'),
        data_type=('FLOAT INT VECTOR', 'FLOAT'),
        mode=('ELEMENT LENGTH AVERAGE DOT_PRODUCT DIRECTION', 'ELEMENT')),
    'FunctionNodeBooleanMath': _node(
        'Boolean:boolean; Boolean_001:boolean?operation=AND|OR|NAND|NOR|XNOR|XOR|IMPLY|NIMPLY', 'Boolean:boolean',
        operation=('AND OR NOT NAND NOR XNOR XOR IMPLY NIMPLY', 'AND')),
    'FunctionNodeIntegerMath': _node(
        f'Value:int; Value_001:int?operation={_any(_INTEGER_TWO, "MULTIPLY_ADD")}; '
        'Value_002:int?operation=MULTIPLY_ADD', 'Value:int',
        operation=(f'{_INTEGER_ONE} {_INTEGER_TWO} MULTIPLY_ADD', 'ADD')),
    'FunctionNodeFloatToInt': _node('Float:float', 'Integer:int',
                                    rounding_mode=('ROUND FLOOR CEILING TRUNCATE', 'ROUND')),
    'FunctionNodeEulerToRotation': _node('Euler:vector', 'Rotation:rotation'),
    'FunctionNodeRotateVector': _node('Vector:vector; Rotation:rotation', 'Vector:vector'),
    'FunctionNodeAlignRotationToVector': _node(
        'Rotation:rotation; Factor:float; Vector:vector', 'Rotation:rotation',
        axis=('X Y Z', 'Z'), pivot_axis=('AUTO X Y Z', 'AUTO')),
    # Shared math nodes: Blender registers these under ShaderNode*, and Geometry
    # Nodes has no other scalar or vector arithmetic.
    'ShaderNodeMath': _node(
        f'Value:float; Value_001:float?operation={_any(_MATH_TWO, _MATH_THREE)}; '
        f'Value_002:float?operation={_any(_MATH_THREE)}', 'Value:float',
        operation=(f'{_MATH_ONE} {_MATH_TWO} {_MATH_THREE}', 'ADD'), use_clamp=False),
    'ShaderNodeVectorMath': _node(
        f'Vector:vector; Vector_001:vector?operation={_any(_VECTOR_TWO, _VECTOR_THREE)}; '
        f'Vector_002:vector?operation={_any(_VECTOR_THREE)}; Scale:float?operation=SCALE|REFRACT',
        f'Vector:vector?operation={_any(_VECTOR_ONE, _VECTOR_TWO, _VECTOR_THREE, exclude=_VECTOR_SCALAR)}; '
        f'Value:float?operation={_any(_VECTOR_SCALAR)}',
        operation=(f'{_VECTOR_ONE} {_VECTOR_TWO} {_VECTOR_THREE}', 'ADD')),
    'ShaderNodeCombineXYZ': _node('X:float; Y:float; Z:float', 'Vector:vector'),
    'ShaderNodeSeparateXYZ': _node('Vector:vector', 'X:float; Y:float; Z:float'),
    'ShaderNodeClamp': _node('Value:float; Min:float; Max:float', 'Result:float',
                             clamp_type=('MINMAX RANGE', 'MINMAX')),
    'ShaderNodeMapRange': _node(
        '; '.join([f'{name}:float?data_type=FLOAT' for name in ('Value', 'From Min', 'From Max', 'To Min', 'To Max')]
                  + ['Steps:float?data_type=FLOAT&interpolation_type=STEPPED']
                  + [f'{name}:vector?data_type=FLOAT_VECTOR' for name in (
                      'Vector', 'From_Min_FLOAT3', 'From_Max_FLOAT3', 'To_Min_FLOAT3', 'To_Max_FLOAT3')]
                  + ['Steps_FLOAT3:vector?data_type=FLOAT_VECTOR&interpolation_type=STEPPED']),
        'Result:float?data_type=FLOAT; Vector:vector?data_type=FLOAT_VECTOR',
        data_type=('FLOAT FLOAT_VECTOR', 'FLOAT'),
        interpolation_type=('LINEAR STEPPED SMOOTHSTEP SMOOTHERSTEP', 'LINEAR'), clamp=True),
    'ShaderNodeMix': _node(
        'Factor_Float:float?data_type=FLOAT|RGBA|ROTATION/factor_mode=UNIFORM; '
        'Factor_Vector:vector?data_type=VECTOR&factor_mode=NON_UNIFORM; '
        'A_Float:float?data_type=FLOAT; B_Float:float?data_type=FLOAT; '
        'A_Vector:vector?data_type=VECTOR; B_Vector:vector?data_type=VECTOR; '
        'A_Color:color?data_type=RGBA; B_Color:color?data_type=RGBA; '
        'A_Rotation:rotation?data_type=ROTATION; B_Rotation:rotation?data_type=ROTATION',
        'Result_Float:float?data_type=FLOAT; Result_Vector:vector?data_type=VECTOR; '
        'Result_Color:color?data_type=RGBA; Result_Rotation:rotation?data_type=ROTATION',
        data_type=('FLOAT VECTOR RGBA ROTATION', 'FLOAT'), factor_mode=('UNIFORM NON_UNIFORM', 'UNIFORM'),
        clamp_factor=True),
    # Procedural textures (image and environment textures read files and stay out)
    'ShaderNodeTexNoise': _node(
        'Vector:vector?noise_dimensions=2D|3D|4D; W:float?noise_dimensions=1D|4D; Scale:float; Detail:float; '
        'Roughness:float; Lacunarity:float; '
        'Offset:float?noise_type=RIDGED_MULTIFRACTAL|HYBRID_MULTIFRACTAL|HETERO_TERRAIN; '
        'Gain:float?noise_type=RIDGED_MULTIFRACTAL|HYBRID_MULTIFRACTAL; Distortion:float',
        'Fac:float; Color:color', noise_dimensions=_DIMENSIONS,
        noise_type=('MULTIFRACTAL RIDGED_MULTIFRACTAL HYBRID_MULTIFRACTAL FBM HETERO_TERRAIN', 'FBM'),
        normalize=True),
    'ShaderNodeTexVoronoi': _node(
        'Vector:vector?voronoi_dimensions=2D|3D|4D; W:float?voronoi_dimensions=1D|4D; Scale:float; '
        f'Detail:float?{_VORONOI_LAYER}; Roughness:float?{_VORONOI_LAYER}; Lacunarity:float?{_VORONOI_LAYER}; '
        'Smoothness:float?feature=SMOOTH_F1; '
        f'Exponent:float?distance=MINKOWSKI&voronoi_dimensions=2D|3D|4D&{_VORONOI_CELL}; Randomness:float',
        f'Distance:float?{_VORONOI_LAYER}; Color:color?{_VORONOI_CELL}; '
        f'Position:vector?{_VORONOI_CELL}&voronoi_dimensions=2D|3D|4D; '
        f'W:float?{_VORONOI_CELL}&voronoi_dimensions=1D|4D; Radius:float?feature=N_SPHERE_RADIUS',
        voronoi_dimensions=_DIMENSIONS, distance=('EUCLIDEAN MANHATTAN CHEBYCHEV MINKOWSKI', 'EUCLIDEAN'),
        feature=('F1 F2 SMOOTH_F1 DISTANCE_TO_EDGE N_SPHERE_RADIUS', 'F1'), normalize=False),
    'ShaderNodeTexWhiteNoise': _node(
        'Vector:vector?noise_dimensions=2D|3D|4D; W:float?noise_dimensions=1D|4D', 'Value:float; Color:color',
        noise_dimensions=_DIMENSIONS),
    'ShaderNodeTexGradient': _node('Vector:vector', 'Color:color; Fac:float', gradient_type=(
        'LINEAR QUADRATIC EASING DIAGONAL SPHERICAL QUADRATIC_SPHERE RADIAL', 'LINEAR')),
    'ShaderNodeTexWave': _node(
        'Vector:vector; Scale:float; Distortion:float; Detail:float; Detail Scale:float; Detail Roughness:float; '
        'Phase Offset:float', 'Color:color; Fac:float', wave_type=('BANDS RINGS', 'BANDS'),
        bands_direction=('X Y Z DIAGONAL', 'X'), rings_direction=('X Y Z SPHERICAL', 'X'),
        wave_profile=('SIN SAW TRI', 'SIN')),
    'ShaderNodeTexChecker': _node('Vector:vector; Color1:color; Color2:color; Scale:float', 'Color:color; Fac:float'),
    'ShaderNodeTexBrick': _node(
        'Vector:vector; Color1:color; Color2:color; Mortar:color; Scale:float; Mortar Size:float; '
        'Mortar Smooth:float; Bias:float; Brick Width:float; Row Height:float', 'Color:color; Fac:float'),
    'ShaderNodeTexMagic': _node('Vector:vector; Scale:float; Distortion:float', 'Color:color; Fac:float'),
}


def socket_state(bl_idname, properties=None):
    """Resolve ``(inputs, outputs)`` as ``(identifier, type or None, multi)`` rows.

    The type is None for a socket that Blender lists but hides for these property
    values. Omitted properties take the catalog's explicit initial value.
    """
    node = NODES[bl_idname]
    current = {name: default for name, (_, default) in node.properties.items()}
    current.update(properties or {})

    def resolve(socket):
        available = not socket.when or any(
            all(current.get(name) in values for name, values in option.items()) for option in socket.when)
        kind = SOCKET_TYPES[current[socket.type[1:]]] if socket.type.startswith('@') else socket.type
        return socket.identifier, kind if available else None, socket.multi

    return tuple(map(resolve, node.inputs)), tuple(map(resolve, node.outputs))


def convertible(source, target):
    """Mirror Blender 4.5's implicit Geometry Nodes link conversions."""
    values = ('float', 'int', 'boolean', 'vector', 'color')
    return (source == target or (source in values and target in values)
            or (source in ('float', 'vector') and target == 'rotation')
            or (source == 'rotation' and target == 'vector'))


# ---------------------------------------------------------------------------
# Structural schemas
# ---------------------------------------------------------------------------


def _object(properties, optional=()):
    return dict(type='object', additionalProperties=False, properties=properties,
                required=[name for name in properties if name not in optional])


def _array(items, minimum, maximum):
    return dict(type='array', items=items, minItems=minimum, maxItems=maximum)


def _integer(minimum, maximum):
    return dict(type='integer', minimum=minimum, maximum=maximum)


def schemas():
    """Return fresh Draft 2020-12 structural schemas for the three documents."""
    # (?![\s\S]) instead of $, which would also accept a trailing newline.
    identifier = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}(?![\s\S])')
    label = dict(type='string', pattern=r'^[^\x00-\x1f\x7f\ud800-\udfff]{1,63}(?![\s\S])')
    digest = dict(type='string', pattern=r'^[0-9a-f]{64}(?![\s\S])')
    number = dict(type='number', minimum=-MAX_NUMBER, maximum=MAX_NUMBER)
    vector = _array(number, 3, 3)
    whole = _integer(*INT_RANGE)

    def header(kind):
        return dict(schema_version=dict(type='integer', const=1), kind=dict(const=kind), id=identifier,
                    catalog=dict(const=CATALOG))

    def group_input(kind, value=None, bounded=False):
        fields = dict(name=label, type=dict(const=kind))
        if value is not None:
            fields['default'] = value
        if bounded:
            fields.update(minimum=value, maximum=value)
        return _object(fields)

    budgets = _object(dict(max_vertices=_integer(3, MAX_VERTICES), max_triangles=_integer(1, MAX_TRIANGLES),
                           max_instances=_integer(0, MAX_INSTANCES)))
    endpoint = _object(dict(node=identifier, socket=_integer(0, MAX_GROUP_SOCKETS - 1)))
    # Wide enough for every int; _literal applies the bound of the socket's own type.
    scalar = dict(type='number', minimum=INT_RANGE[0], maximum=INT_RANGE[1])
    value = dict(anyOf=[scalar, dict(type='boolean'), dict(type='string', maxLength=63), _array(number, 3, 4)])
    node = _object(dict(
        id=identifier, bl_idname=dict(enum=sorted(NODES)),
        properties=dict(type='object', maxProperties=8, propertyNames=identifier,
                        additionalProperties=dict(type=['string', 'boolean'], maxLength=64)),
        inputs=_array(_object(dict(socket=_integer(0, MAX_GROUP_SOCKETS - 1), value=value)), 0, 16)),
        optional=('properties', 'inputs'))
    graph = _object(dict(
        **header('geonodes-graph'), seed=_integer(0, INT_RANGE[1]), budgets=budgets,
        group_inputs=_array(dict(oneOf=[
            group_input('geometry'), group_input('float', number, True), group_input('int', whole, True),
            group_input('boolean', dict(type='boolean')), group_input('vector', vector, True)]), 0, MAX_GROUP_SOCKETS),
        group_outputs=_array(_object(dict(name=label, type=dict(
            enum=['geometry', 'float', 'int', 'boolean', 'vector']))), 1, MAX_GROUP_SOCKETS),
        nodes=_array(node, 1, MAX_NODES),
        links=_array(_object({'from': endpoint, 'to': endpoint}), 1, MAX_LINKS)))

    def slider(kind, value):
        return _object(dict(id=identifier, label=label, type=dict(const=kind), default=value, minimum=value,
                            maximum=value, bind=_object(dict(group_input=label))))

    option = dict(type='string', pattern=r'^[A-Z0-9_]{1,64}(?![\s\S])')
    preset = _object(dict(
        **header('geonodes-preset'), description=dict(type='string', minLength=1, maxLength=4096), graph=graph,
        parameters=_array(dict(oneOf=[
            slider('float', number), slider('int', whole), slider('vec3', vector),
            _object(dict(id=identifier, label=label, type=dict(const='enum'), default=option,
                         options=dict(_array(option, 1, MAX_OPTIONS), uniqueItems=True),
                         bind=_object(dict(node=identifier, property=identifier))))]), 0, MAX_PARAMETERS)))

    def artifact(suffix):
        return _object(dict(path=dict(type='string', minLength=1, maxLength=1024,
                                      pattern=r'\.' + suffix + r'(?![\s\S])'),
                            bytes=_integer(1, MAX_FILE_BYTES), sha256=digest))

    build = _object(dict(
        **header('geonodes-build'), graph_sha256=digest, budgets=budgets,
        blender_version=dict(type='string', pattern=r'^4\.5\.(0|[1-9][0-9]{0,3})(?![\s\S])'),
        counts=_object(dict(vertices=_integer(3, MAX_VERTICES), triangles=_integer(1, MAX_TRIANGLES),
                            instances=_integer(0, MAX_INSTANCES))),
        artifacts=_object(dict(blend=artifact('blend'), glb=artifact('glb')))))
    result = {}
    for kind, schema in zip(KINDS, (graph, preset, build)):
        result[kind + '.schema.json'] = {
            '$schema': 'https://json-schema.org/draft/2020-12/schema',
            'title': 'Hatch ' + kind + ' v1',
            'description': 'Structural contract only. Runtime also checks node properties, socket indices and types, '
                           'links, cycles, bindings and budgets. Nothing is compiled or executed.', **schema}
    return result


@lru_cache(maxsize=None)
def _validator(kind):
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('GEONODES_DEPENDENCY', 'Install requirements-rig.txt to validate Geometry Nodes documents.',
                       stage='geonodes') from exc
    return Draft202012Validator(schemas()[kind + '.schema.json'])


def _check(condition, code, message, asset=None, **details):
    require(condition, 'GEONODES_' + code, message, stage='geonodes', asset=asset, **details)


def _limits(graph, where=''):
    """Name an excess count or a disallowed node before the generic schema message."""
    if not isinstance(graph, dict):
        return
    for name, limit in (('nodes', MAX_NODES), ('links', MAX_LINKS)):
        items = graph.get(name)
        count = len(items) if isinstance(items, list) else 0
        _check(count <= limit, 'LIMIT', f'Graph exceeds {limit} {name}.', f'{where}/{name}',
               expected=limit, observed=count)
    nodes = graph.get('nodes')
    for index, node in enumerate(nodes if isinstance(nodes, list) else ()):
        kind = node.get('bl_idname') if isinstance(node, dict) else None
        _check(not isinstance(kind, str) or kind in NODES, 'NODE_TYPE', 'Node type is not in the allowlist.',
               f'{where}/nodes/{index}/bl_idname', observed=str(kind)[:128])


def _document(value, kind):
    finite_json(value)
    _check(isinstance(value, dict) and value.get('kind') == kind, 'KIND', f'Expected a {kind} document.')
    if kind == 'geonodes-graph':
        _limits(value)
    elif kind == 'geonodes-preset':
        _limits(value.get('graph'), '/graph')
    error = next(_validator(kind).iter_errors(value), None)
    if error is not None:
        raise RigError('GEONODES_SCHEMA', error.message[:2048], stage='geonodes',
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    return _whole(deepcopy(value), schemas()[kind + '.schema.json'])


def _whole(value, schema):
    """Store schema integers as int: JSON Schema also admits 3.0 as an integer."""
    if schema.get('type') == 'integer':
        return int(value)
    if isinstance(value, dict) and 'properties' in schema:
        return {key: _whole(child, schema['properties'].get(key, {})) for key, child in value.items()}
    if isinstance(value, list) and 'items' in schema:
        items = schema['items']
        if 'oneOf' in items:            # Variants are told apart by their constant type.
            variants = {option['properties']['type']['const']: option for option in items['oneOf']}
            return [_whole(child, variants[child['type']]) for child in value]
        return [_whole(child, items) for child in value]
    return value


# ---------------------------------------------------------------------------
# Relational validation
# ---------------------------------------------------------------------------


def _unique(values, label, where):
    _check(len(values) == len(set(values)), 'DUPLICATE', f'Duplicate {label}.', where)


def _literal(value, kind, where):
    """Return the literal in the one form that its socket type stores."""
    bound = -INT_RANGE[0] if kind == 'int' else MAX_NUMBER

    def number(item):
        return not isinstance(item, bool) and isinstance(item, (int, float)) and abs(item) <= bound

    size = {'vector': 3, 'rotation': 3, 'color': 4}.get(kind)
    if kind == 'boolean':
        valid = isinstance(value, bool)
    elif kind == 'int':
        valid = number(value) and value == int(value) and INT_RANGE[0] <= value <= INT_RANGE[1]
        value = int(value) if valid else value
    elif kind == 'float':
        valid = number(value)
        value = float(value) if valid else value
    elif kind == 'string':
        # Attribute names only; a leading dot is reserved for Blender's internal data.
        valid = isinstance(value, str) and value.isprintable() and value == value.strip() \
            and value[:1] not in ('', '.')
    else:
        valid = size is not None and isinstance(value, list) and len(value) == size and all(map(number, value))
        value = [float(item) for item in value] if valid else value
    _check(valid, 'VALUE', f'Literal does not fit a {kind} socket.', where, expected=kind)
    return value


def _range(item, where):
    """Check minimum <= default <= maximum, per component for vectors."""
    rows = [item[name] if isinstance(item[name], list) else [item[name]] for name in ('minimum', 'default', 'maximum')]
    _check(all(low <= value <= high for low, value, high in zip(*rows)), 'RANGE',
           'Expected minimum <= default <= maximum.', where)


def _acyclic(edges):
    # Iterative Kahn traversal: work and stack stay bounded by the admitted graph.
    incoming = {key: 0 for key in edges}
    for targets in edges.values():
        for target in targets:
            incoming[target] += 1
    ready = [key for key, count in incoming.items() if not count]
    visited = 0
    while ready:
        visited += 1
        for target in edges[ready.pop()]:
            incoming[target] -= 1
            if not incoming[target]:
                ready.append(target)
    _check(visited == len(edges), 'CYCLE', 'Node links form a cycle.', '/links',
           observed=sorted(key for key, count in incoming.items() if count)[:16])


def _graph(graph):
    """Check a structurally valid, already copied graph in place and return it."""
    inputs, outputs = graph['group_inputs'], graph['group_outputs']
    _unique([item['name'] for item in inputs], 'group input name', '/group_inputs')
    _unique([item['name'] for item in outputs], 'group output name', '/group_outputs')
    # Blender's modifier takes one geometry input, first, and needs geometry as first output.
    _check(all(item['type'] != 'geometry' for item in inputs[1:]), 'INTERFACE',
           'Only the first group input may be geometry.', '/group_inputs')
    _check(outputs[0]['type'] == 'geometry', 'INTERFACE', 'The first group output must be geometry.', '/group_outputs/0')
    for index, item in enumerate(inputs):
        for name in ('minimum', 'default', 'maximum'):
            if name in item:
                item[name] = _literal(item[name], item['type'], f'/group_inputs/{index}/{name}')
        if 'minimum' in item:
            _range(item, f'/group_inputs/{index}')

    _unique([node['id'] for node in graph['nodes']], 'node ID', '/nodes')
    interface = [(item['name'], item['type'], False) for item in inputs]
    sources = {GROUP_INPUT: interface, GRAPH_SEED: [('Seed', 'int', False)]}
    targets = {GROUP_OUTPUT: [(item['name'], item['type'], False) for item in outputs]}
    literals = set()
    for index, node in enumerate(graph['nodes']):
        where = f'/nodes/{index}'
        _check(node['id'] not in RESERVED_IDS, 'RESERVED', 'Node ID is reserved for the group interface.', where + '/id')
        allowed = NODES[node['bl_idname']].properties
        for name, value in node.setdefault('properties', {}).items():
            _check(name in allowed and any(value is item or (isinstance(value, str) and value == item)
                                           for item in allowed[name][0]),
                   'PROPERTY', 'Unknown node property or value.', f'{where}/properties/{name}',
                   expected=list(allowed[name][0]) if name in allowed else sorted(allowed), observed=value)
        targets[node['id']], sources[node['id']] = socket_state(node['bl_idname'], node['properties'])
        for position, item in enumerate(node.setdefault('inputs', [])):
            here = f'{where}/inputs/{position}'
            kind = _socket(targets, node['id'], item['socket'], here)[1]
            _check(kind != 'geometry', 'VALUE', 'A geometry socket takes a link, not a literal.', here)
            item['value'] = _literal(item['value'], kind, here + '/value')
            _check((node['id'], item['socket']) not in literals, 'DUPLICATE', 'Socket has two literals.', here)
            literals.add((node['id'], item['socket']))

    edges = {name: [] for name in {*sources, *targets}}
    linked, pairs = set(), set()
    for index, link in enumerate(graph['links']):
        where = f'/links/{index}'
        source, target = ((link[end]['node'], link[end]['socket']) for end in ('from', 'to'))
        source_type = _socket(sources, *source, where + '/from')[1]
        _, target_type, multi = _socket(targets, *target, where + '/to')
        _check(convertible(source_type, target_type), 'LINK_TYPE', 'Linked socket types are incompatible.', where,
               expected=target_type, observed=source_type)
        _check((source, target) not in pairs, 'DUPLICATE', 'Duplicate link.', where)
        _check(multi or target not in linked, 'DUPLICATE', 'A single input takes one link.', where)
        _check(target not in literals, 'DUPLICATE', 'A socket cannot have both a link and a literal.', where)
        pairs.add((source, target))
        linked.add(target)
        edges[source[0]].append(target[0])
    _check((GROUP_OUTPUT, 0) in linked, 'INTERFACE', 'The first group output needs a link.', '/links')
    _acyclic(edges)
    return graph


def _socket(table, node, index, where):
    _check(node in table, 'REFERENCE', 'Link references a node that is missing or has no socket on this side.', where,
           observed=node)
    rows = table[node]
    _check(index < len(rows), 'SOCKET', 'Socket index is out of range.', where, expected=len(rows), observed=index)
    _check(rows[index][1] is not None, 'SOCKET', 'Socket is not available with these node properties.', where,
           observed=rows[index][0])
    return rows[index]


def validate_graph(value):
    """Validate a geonodes-graph and return an independent normalized copy."""
    return _graph(_document(value, 'geonodes-graph'))


def graph_sha256(value):
    """Hash the normalized graph, so 1 and 1.0 in a float socket agree."""
    return object_hash(validate_graph(value))


SLIDER_TYPES = {'float': 'float', 'int': 'int', 'vec3': 'vector'}


def _apply(preset, values):
    """Return a normalized graph with already range-checked slider values bound."""
    graph = deepcopy(preset['graph'])
    inputs = {item['name']: item for item in graph['group_inputs']}
    nodes = {node['id']: node for node in graph['nodes']}
    for item in preset['parameters']:
        value = values[item['id']]
        if item['type'] == 'enum':
            nodes[item['bind']['node']]['properties'][item['bind']['property']] = value
        else:
            inputs[item['bind']['group_input']]['default'] = deepcopy(value)
    return _graph(graph)


def validate_preset(value):
    """Validate a geonodes-preset, including the graph that each enum option gives.

    Options are tried one at a time against the other defaults; resolve_preset
    checks the exact combination that a caller picks.
    """
    preset = _document(value, 'geonodes-preset')
    parameters = preset['parameters']
    _unique([item['id'] for item in parameters], 'parameter ID', '/parameters')
    _unique([tuple(sorted(item['bind'].items())) for item in parameters], 'parameter binding', '/parameters')
    preset['graph'] = _graph(preset['graph'])
    inputs = {item['name']: item for item in preset['graph']['group_inputs']}
    nodes = {node['id']: node for node in preset['graph']['nodes']}
    for index, item in enumerate(parameters):
        where, bind = f'/parameters/{index}', item['bind']
        if item['type'] == 'enum':
            _check(bind['node'] in nodes, 'REFERENCE', 'Parameter binds a missing node.', where, observed=bind['node'])
            allowed = NODES[nodes[bind['node']]['bl_idname']].properties.get(bind['property'], ((),))[0]
            _check(set(item['options']) <= set(allowed), 'PROPERTY', 'Options must be values of the bound property.',
                   where, expected=list(allowed), observed=item['options'])
            _check(item['default'] in item['options'], 'RANGE', 'The default must be one of the options.', where)
            continue
        kind, target = SLIDER_TYPES[item['type']], inputs.get(bind['group_input'])
        _check(target is not None and target['type'] == kind, 'REFERENCE',
               'Parameter needs a group input of the same type.', where, expected=kind, observed=bind['group_input'])
        for name in ('minimum', 'default', 'maximum'):
            item[name] = _literal(item[name], kind, f'{where}/{name}')
        _range(item, where)
        for name in ('minimum', 'maximum'):     # The slider may narrow the group input, never widen it.
            _range(dict(target, default=item[name]), where)
    defaults = {item['id']: item['default'] for item in parameters}
    _apply(preset, defaults)
    for item in parameters:
        for option in item.get('options', ()):
            _apply(preset, {**defaults, item['id']: option})
    return preset


def resolve_preset(value, values=None, *, seed=None):
    """Return the validated geonodes-graph for chosen slider values and seed."""
    preset = validate_preset(value)
    values = {} if values is None else values
    _check(isinstance(values, dict), 'VALUE', 'Expected an object of parameter values.')
    finite_json(values)
    parameters = {item['id']: item for item in preset['parameters']}
    _check(set(values) <= set(parameters), 'REFERENCE', 'Unknown preset parameter.',
           observed=sorted(set(values) - set(parameters))[:16])
    chosen = {}
    for name, item in parameters.items():
        chosen[name] = values.get(name, item['default'])
        if item['type'] == 'enum':
            _check(chosen[name] in item['options'], 'RANGE', 'Value is not one of the options.', name,
                   expected=item['options'], observed=str(chosen[name])[:128])
        else:
            chosen[name] = _literal(chosen[name], SLIDER_TYPES[item['type']], name)
            _range(dict(item, default=chosen[name]), name)
    if seed is not None:
        _check(type(seed) is int and 0 <= seed <= INT_RANGE[1], 'VALUE', 'Seed must be a non-negative 32-bit integer.')
        preset['graph']['seed'] = seed
    return _apply(preset, chosen)


def validate_build(value, graph=None):
    """Validate a geonodes-build receipt; with graph, also check that it binds it.

    The receipt's file hashes stay claims here: this function reads no artifact.
    """
    build = _document(value, 'geonodes-build')
    for name in ('vertices', 'triangles', 'instances'):
        _check(build['counts'][name] <= build['budgets']['max_' + name], 'BUDGET', f'Realized {name} exceed the budget.',
               '/counts/' + name, expected=build['budgets']['max_' + name], observed=build['counts'][name])
    for item in build['artifacts'].values():
        portable_name(item['path'])
    if graph is not None:
        graph = validate_graph(graph)
        _check(build['graph_sha256'] == object_hash(graph), 'BINDING', 'Receipt binds a different graph.',
               '/graph_sha256', expected=object_hash(graph), observed=build['graph_sha256'])
        _check(build['budgets'] == graph['budgets'], 'BINDING', 'Receipt budgets differ from the graph.', '/budgets')
    return build


def validate_document(value):
    """Dispatch on kind and return the normalized document."""
    kind = value.get('kind') if isinstance(value, dict) else None
    _check(isinstance(kind, str) and kind in KINDS, 'KIND', 'Unknown Geometry Nodes document kind.', expected=KINDS)
    return {'geonodes-graph': validate_graph, 'geonodes-preset': validate_preset,
            'geonodes-build': validate_build}[kind](value)
