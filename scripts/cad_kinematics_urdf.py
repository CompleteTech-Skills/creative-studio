"""Numeric URDF joint frame conversion, with column-vector transforms.

ROS X forward/Y left/Z up maps to canonical Z forward/-X left/Y up,
following the rig's side labels. This correspondence is a reflection, not a
proper rotation: the two published forward/up/right labels have opposite
handedness. Both parent and child bases change, so rotations are conjugated;
revolute axes are axial vectors and gain an additional minus sign. Prismatic
axes and translations are polar vectors. RPY is
fixed-axis XYZ (Rz @ Ry @ Rx), in radians. Axis magnitudes are preserved.
These helpers do not parse XML or define an assembly schema.
"""
import math

# ROS polar vector (x, y, z) becomes (-y, z, x); determinant is -1.
_C = ((0, -1, 0), (0, 0, 1), (1, 0, 0))
_CT = tuple(zip(*_C))


def _vector(value, n):
    try:
        v = tuple(float(x) for x in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('expected finite numeric vector') from exc
    if len(v) != n or not all(math.isfinite(x) for x in v):
        raise ValueError('expected finite numeric vector')
    return v


def _matmul(a, b):
    return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _map(c, v):
    return tuple(sum(c[i][j]*v[j] for j in range(3)) for i in range(3))


def _axis_map(c, axis, kind):
    mapped = _map(c, axis)
    return tuple(-v for v in mapped) if kind in ('revolute', 'continuous') else mapped


def _rpy_matrix(rpy):
    r, p, y = _vector(rpy, 3)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return ((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
            (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
            (-sp, cp*sr, cp*cr))


def _matrix_quaternion(m):
    trace = sum(m[i][i] for i in range(3))
    if trace > 0:
        s = 2 * math.sqrt(1 + trace)
        q = ((m[2][1]-m[1][2])/s, (m[0][2]-m[2][0])/s, (m[1][0]-m[0][1])/s, s/4)
    else:
        i = max(range(3), key=lambda k: m[k][k])
        j, k = (i+1)%3, (i+2)%3
        s = 2 * math.sqrt(max(0, 1 + m[i][i] - m[j][j] - m[k][k]))
        q = [0., 0., 0., (m[k][j]-m[j][k])/s]
        q[i], q[j], q[k] = s/4, (m[j][i]+m[i][j])/s, (m[k][i]+m[i][k])/s
    length = math.hypot(*q)
    return tuple(x/length for x in q)


def _quaternion_matrix(rotation):
    q = _vector(rotation, 4)
    length = math.hypot(*q)
    if length == 0 or not math.isfinite(length):
        raise ValueError('quaternion must have finite nonzero length')
    x, y, z, w = (v/length for v in q)
    return ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
            (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
            (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))


def _matrix_rpy(m):
    # Near gimbal lock, couple roll and yaw to avoid amplifying rounding error.
    cp = math.hypot(m[0][0], m[1][0])
    pitch = math.atan2(-m[2][0], cp)
    if cp < 1e-8:
        return (math.atan2(-m[1][2], m[1][1]), pitch, 0.0)
    return (math.atan2(m[2][1], m[2][2]), pitch, math.atan2(m[1][0], m[0][0]))


def _joint(kind, axis, limits):
    if kind not in ('fixed', 'revolute', 'continuous', 'prismatic'):
        raise ValueError('unsupported joint type')
    if kind == 'fixed':
        if axis is not None or limits is not None:
            raise ValueError('fixed joints have no axis or limits')
        return None, None
    axis = _vector(axis, 3)
    if not any(axis):
        raise ValueError('joint axis cannot be zero')
    if kind == 'continuous':
        if limits is not None:
            raise ValueError('continuous joints are unbounded')
        return axis, None
    bounds = _vector(limits, 2)
    if bounds[0] > bounds[1]:
        raise ValueError('joint limits are reversed')
    return axis, bounds


def to_canonical(kind, xyz, rpy, axis=None, limits=None):
    """Convert a parsed joint; bounded limits are radians or metres as authored."""
    axis, limits = _joint(kind, axis, limits)
    rotation = _matmul(_matmul(_C, _rpy_matrix(rpy)), _CT)
    return {'translation': _map(_C, _vector(xyz, 3)), 'rotation': _matrix_quaternion(rotation),
            'axis': _axis_map(_C, axis, kind) if axis is not None else None, 'limits': limits}


def to_urdf(kind, translation, rotation, axis=None, limits=None):
    """Convert canonical joint values to URDF numeric XYZ and fixed-axis RPY."""
    axis, limits = _joint(kind, axis, limits)
    matrix = _matmul(_matmul(_CT, _quaternion_matrix(rotation)), _C)
    return {'xyz': _map(_CT, _vector(translation, 3)), 'rpy': _matrix_rpy(matrix),
            'axis': _axis_map(_CT, axis, kind) if axis is not None else None, 'limits': limits}
