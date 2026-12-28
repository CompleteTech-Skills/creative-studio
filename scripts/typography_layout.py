"""Layout of validated built-in typography records in metres.

``layout`` returns glyph contours, CCW triangles, ink bounds and an SVG path.
It accepts records already checked by typography_contracts.validate_contract.
File fonts, bent glyphs and 3D extrusion are deliberately outside this API.
"""
from bisect import bisect_right
from decimal import Context, Decimal, localcontext
from functools import lru_cache
import math

from typography_builtin import glyph
from typography_caps import triangulate_rings

# Two round-trip float inputs can contribute 17 digits each to a product.
# Leave room to sum a full line before rounding back to metres.
_PRECISION = 40

# Original font-specific optical adjustments, in ems. All other pairs are zero.
KERNING = {('A', 'V'): -.08, ('A', 'W'): -.06, ('A', 'Y'): -.08,
           ('T', 'A'): -.06, ('T', 'o'): -.04, ('V', 'A'): -.08,
           ('W', 'A'): -.06, ('Y', 'A'): -.08, ('Y', 'o'): -.05}


@lru_cache(maxsize=95)
def _geometry(ch):
    advance, rings = glyph(ch)
    # The cell tracer retains straight intermediate vertices; the cap helper
    # requires strictly non-collinear corners.
    clean = []
    for ring in rings:
        ring = tuple((round(x*100), round(y*100)) for x,y in ring)
        clean.append(tuple(p for i, p in enumerate(ring)
                           if (p[0]-ring[i-1][0])*(ring[(i+1)%len(ring)][1]-p[1]) !=
                              (p[1]-ring[i-1][1])*(ring[(i+1)%len(ring)][0]-p[0])))
    if not clean:
        return advance, (), ()
    vertices, faces, boundaries = triangulate_rings(clean)
    vertices = [(x/100, y/100) for x,y in vertices]
    return advance, tuple(tuple(vertices[i] for i in b) for b in boundaries), tuple(
        tuple(vertices[i] for i in face) for face in faces)


def _metrics(text, size, tracking):
    size, tracking = Decimal(str(size)), Decimal(str(tracking))
    advances = [size*Decimal(str(glyph(ch)[0])) for ch in text]
    gaps = [size*(tracking + Decimal(str(KERNING.get(pair, 0)))) for pair in zip(text, text[1:])]
    return advances, gaps


def _width(text, size, tracking):
    with localcontext(Context(prec=_PRECISION)):
        advances, gaps = _metrics(text, size, tracking)
        return float(sum(advances) + sum(gaps))


def _lines(text, width, size, tracking):
    result = []
    for paragraph in text.split('\n'):
        # With negative tracking, adding a space can shorten the line.
        if width is not None:
            for word in paragraph.split(' '):
                if word and _width(word, size, tracking) > width + 1e-9:
                    raise ValueError('A word exceeds the line width.')
        remaining = paragraph
        while width is not None and _width(remaining, size, tracking) > width + 1e-9:
            candidates = [i for i, ch in enumerate(remaining) if ch == ' '
                          and _width(remaining[:i], size, tracking) <= width + 1e-9]
            if not candidates:
                raise ValueError('A word exceeds the line width.')
            cut = candidates[-1]
            result.append((remaining[:cut], True))
            remaining = remaining[cut+1:]
            if not remaining.strip(' '):
                remaining = ''
                break
        if remaining or not result or not paragraph:
            result.append((remaining, False))
        elif result:
            line, _ = result[-1]
            result[-1] = (line, False)
    return result


def _positions(text, size, tracking, alignment, width, wrapped, path):
    # Keep the midpoint in decimal until sampling. Negative tracking can
    # cancel the advance, and a long path can dwarf the final segment.
    with localcontext(Context(prec=_PRECISION)) as context:
        advances, gaps = _metrics(text, size, tracking)
        length = sum(advances) + sum(gaps)
        if path and float(length) > path.length + 1e-9:
            raise ValueError('Text exceeds the curve length.')
        adjustment = None
        if alignment == 'justify':
            if path and gaps:
                # Negative tracking can make the adjustment hundreds of
                # times the path length. Keep three guard digits for that
                # difference and three for multiplying by up to 255 gaps.
                context.prec += 6
                adjustment = path.decimal_length-length
            elif not path and wrapped and ' ' in text:
                extra = (Decimal(str(width))-length)/text.count(' ')
                advances = [a+extra if ch == ' ' else a for a, ch in zip(advances, text)]
        cursor = 0
        if alignment == 'right':
            cursor = -length
        elif alignment == 'center':
            cursor = -length/2
        positions = []
        for i, (advance, gap) in enumerate(zip(advances, gaps + [0])):
            position, share = cursor, 0
            if adjustment is not None:
                # Divide only after scaling. Multiplying a rounded gap
                # can put an exact midpoint just before a corner.
                position += adjustment*i/len(gaps)
                share = Decimal(i)/len(gaps)
            positions.append((float(advance), float(position), position+advance/2, share))
            cursor += advance + gap
        return positions


def _bezier(points, t):
    u = 1-t
    return tuple(u**3*points[0][i]+3*u*u*t*points[1][i]+3*u*t*t*points[2][i]+t**3*points[3][i] for i in (0,1))


def _derivative(points, t):
    u = 1-t
    return tuple(3*(u*u*(points[1][i]-points[0][i])+2*u*t*(points[2][i]-points[1][i])+t*t*(points[3][i]-points[2][i])) for i in (0,1))


def _integral(points, end, start=0.):
    """Return the measured length and its estimated absolute error."""
    # Adaptive Simpson integration handles nonuniform parameter speeds even on
    # a perfectly straight cubic, where flatness-based subdivision fails.
    def f(t):
        dx, dy = _derivative(points, t)
        return dx, dy, math.hypot(dx, dy)

    def bounds(a, b, fa, fm, fb):
        # The derivative is quadratic. Recover its middle Bezier control
        # vector from the midpoint. Scaled by (b-a)/3, the three vectors
        # are the subcurve's control edges, whose sum is its chord.
        middle = tuple(2*fm[i] - (fa[i]+fb[i])/2 for i in (0, 1))
        chord = math.hypot(*(fa[i]+middle[i]+fb[i] for i in (0, 1)))
        polygon = fa[2]+math.hypot(*middle)+fb[2]
        return chord*(b-a)/3, polygon*(b-a)/3

    error = 0.

    def recurse(a, b, fa, fm, fb, whole, tol, depth):
        nonlocal error
        m = (a+b)/2; l = (a+m)/2; r = (m+b)/2
        if m == a or m == b:
            error += math.ulp(whole)
            return whole
        fl, fr = f(l), f(r)
        left = (m-a)*(fa[2]+4*fl[2]+fm[2])/6
        right = (b-m)*(fm[2]+4*fr[2]+fb[2])/6
        delta = left+right-whole
        # Coarse Simpson estimates can coincide even on a curved segment.
        # Require two subdivisions before trusting the error estimate.
        if depth == 44 or (depth >= 2 and abs(delta) <= 15*tol):
            estimate = left+right+delta/15
            lower, upper = bounds(a, b, fa, fm, fb)
            if lower-tol <= estimate <= upper+tol or depth == 44:
                value = min(upper, max(lower, estimate))
                # Count the observed correction, not the entire budget.
                # Simpson can integrate a curved piece's speed exactly.
                error += abs(delta)/15 + abs(value-estimate)
                return value
        return recurse(a,m,fa,fl,fm,left,tol/2,depth+1)+recurse(m,b,fm,fr,fb,right,tol/2,depth+1)
    if end == start:
        return 0.0, 0.0
    a, b, c = f(start), f((start+end)/2), f(end)
    whole = (end-start)*(a[2]+4*b[2]+c[2])/6
    # Scale the error budget with the interval length so even small glyphs
    # can touch within the separating-axis tolerance.
    # Near a turn, derivative terms can nearly cancel. Avoid subdividing
    # below the rounding noise in those terms.
    step = max(math.dist(p, q) for p, q in zip(points, points[1:]))
    tol = max(2e-15*whole, (end-start)*math.ulp(step))
    length = recurse(start, end, a, b, c, whole, tol, 0)
    return length, error + math.ulp(length)


def _parameter(part, d):
    lo, hi = 0., 1.
    # Integrate only the new half interval. Keep the residual distance
    # relative to lo and stop when no float separates the bounds.
    while True:
        t = (lo+hi)/2
        if t == lo or t == hi:
            break
        length, _ = _integral(part, t, lo)
        if length == d:
            break
        if length < d:
            lo = t
            d -= length
        else:
            hi = t
    return t


def _split(part, t):
    """Split at the alignment anchor so both halves can be sampled from it."""
    def step(points):
        return [tuple((1-t)*a + t*b for a, b in zip(p, q))
                for p, q in zip(points, points[1:])]

    # Keep the split point and handles precise until the anchor is subtracted.
    with localcontext(Context(prec=_PRECISION)):
        t = Decimal.from_float(t)
        a, b, c = step(part)
        d, e = step([a, b, c])
        center, = step([d, e])
    return [part[0], a, d, center], [center, e, c, part[-1]]


def _relative(part, origin):
    # Subtract the round-trip decimal coordinates before converting offsets
    # to floats. Otherwise 10.3 - 10 can move a join many ulps past .3.
    with localcontext(Context(prec=_PRECISION)):
        return [tuple(float(x-a) for x, a in zip(point, origin)) for point in part]


def _straight_length(part):
    # A validated straight cubic follows its chord, even with uneven handles.
    x, y = part[0]
    dx, dy = part[-1][0]-x, part[-1][1]-y
    if all((u-x)*dy == (v-y)*dx for u, v in part[1:-1]):
        return (dx*dx + dy*dy).sqrt()
    return None


def _measure(parts, alignment):
    # Keep both sides of each join in decimal through subtraction. Rounding
    # the total first can lose the sign of a small offset from the midpoint.
    with localcontext(Context(prec=_PRECISION)):
        distances = [Decimal(0)]
        errors = [Decimal(0)]
        for part in parts:
            error = 0
            length = _straight_length(part)
            if length is None:
                measured, uncertainty = _integral(_relative(part, part[0]), 1)
                length = Decimal.from_float(measured)
                error = Decimal.from_float(uncertainty)
            distances.append(distances[-1]+length)
            errors.append(errors[-1]+error)
        total = distances[-1]
        anchor = {'center': total/2, 'right': total}.get(alignment, 0)
        ends = [d-anchor for d in distances]
        # Right alignment measures from the end. Centering weights both
        # sides of each join equally. Justification varies by glyph.
        rounding = len(parts)*(total.next_plus()-total)
        if alignment == 'right':
            errors = [errors[-1]-e for e in errors]
        elif alignment == 'center':
            half = errors[-1]/2
            errors = [half]*len(ends)
            ends = [Decimal(0) if abs(d) <= half+rounding else d for d in ends]
        return total, ends, errors, rounding


def _arc_rotation(curve, fraction):
    # Reduce to the nearest quarter turn before converting to radians.
    # Equivalent starts then share a rotation, including at +/-180 degrees.
    with localcontext(Context(prec=_PRECISION)):
        degrees = Decimal(str(curve['start_deg'])) + Decimal(fraction)*Decimal(str(curve['sweep_deg']))
        quarter = round(degrees/90)
        angle = math.radians(float(degrees-90*quarter))
    c, s = math.cos(angle), math.sin(angle)
    return ((c, s), (-s, c), (-c, -s), (s, -c))[quarter % 4]


class _Path:
    def __init__(self, curve, alignment='left'):
        self.curve = curve
        self.kind = curve['type']
        self.context = Context(prec=_PRECISION)
        if self.kind == 'arc':
            fraction = {'right': 1., 'center': .5}.get(alignment, 0.)
            self.length = curve['radius_m'] * abs(math.radians(curve['sweep_deg']))
            self.decimal_length = Decimal(str(self.length))
            self.start = self.context.multiply(Decimal(-fraction), self.decimal_length)
            self.end = self.context.add(self.start, self.decimal_length)
            # Anchor the local x axis on the radius at the alignment point.
            self.rotation = _arc_rotation(curve, fraction)
            self.origin = self._rotate((curve['radius_m'], 0.))
            return
        points = [tuple(Decimal(str(x)) for x in p) for p in curve['points_m']]
        cubic = self.kind == 'cubic_bezier'
        stride = 3 if cubic else 1
        self.parts = [points[i:i+stride+1] for i in range(0, len(points)-1, stride)]
        self.decimal_length, self.ends, self.errors, self.rounding = _measure(self.parts, alignment)
        self.length = float(self.decimal_length)
        self.start, self.end = self.ends[0], self.ends[-1]
        if cubic:
            self.split_intervals = {}
            index = bisect_right(self.ends, 0)-1
            if self.ends[index] != 0:
                # Split from the nearer endpoint. A short distance before a
                # corner can disappear when measured from the far endpoint.
                controls = self.parts[index]
                with localcontext(self.context):
                    if _straight_length(controls) is not None:
                        return
                part = _relative(controls, controls[0])
                before, after = -float(self.ends[index]), float(self.ends[index+1])
                if before <= after:
                    t = _parameter(part, before)
                    halves = _split(controls, t)
                else:
                    t = _parameter(_relative(controls[::-1], controls[-1]), after)
                    right, left = _split(controls[::-1], t)
                    halves = left[::-1], right[::-1]
                    t = 1-t
                # Keep the original parameter intervals in path order. Rounding
                # the split controls near a join can distort or erase the tangent.
                self.split_intervals[index] = (part, 0., t)
                self.split_intervals[index+1] = (part, t, 1.)
                self.parts[index:index+1] = halves
                index += 1
                self.ends.insert(index, Decimal(0))
                self.errors.insert(index, Decimal(0))

    def _rotate(self, point):
        x, y = point
        c, s = self.rotation
        return x*c-y*s, x*s+y*c

    def world(self, point):
        if self.kind == 'arc':
            x, y = self._rotate(point)
            return self.origin[0]+x, self.origin[1]+y
        return tuple(map(float, point))

    def _locate(self, distance, share):
        # A float sample can be one rounding step off a join. Applying that
        # allowance to decimal midpoints could erase a real offset on a long path.
        rounding = self.rounding
        if not isinstance(distance, Decimal):
            rounding = max(rounding, Decimal.from_float(math.ulp(distance)))
            distance = Decimal.from_float(distance)
        with localcontext(self.context):
            join = bisect_right(self.ends, distance)
            for j in (join-1, join):
                if not 0 <= j < len(self.ends):
                    continue
                error = self.errors[j]
                if share:
                    # The glyph includes this share of the total length.
                    # Errors before the join cancel in the same proportion.
                    error = (1-share)*error + share*(self.errors[-1]-error)
                if abs(distance-self.ends[j]) <= rounding+error:
                    distance = self.ends[j]
                    break
            index = min(bisect_right(self.ends, distance)-1, len(self.parts)-1)
            # Subtract before rounding. A short offset can disappear against
            # either the accumulated path length or a long segment's length.
            before = distance-self.ends[index]
            after = self.ends[index+1]-distance
            return index, after < before, min(before, after)

    def sample(self, distance, *, local_frame=False, share=0):
        """Return the center and tangent. For internal placement, keep
        arcs relative to their anchor and cubic centers in decimal.
        """
        if self.kind == 'arc':
            radius = self.curve['radius_m']
            sign = 1 if self.curve['sweep_deg'] > 0 else -1
            angle = sign*float(distance)/radius
            # Keep small angular separations independent of the start angle.
            # The half-angle identity avoids subtracting nearly equal radii.
            center = (-2*radius*math.sin(angle/2)**2, radius*math.sin(angle))
            tangent = (-sign*math.sin(angle), sign*math.cos(angle))
            if local_frame:
                return center, tangent
            return self.world(center), self._rotate(tangent)
        index, reverse, d = self._locate(distance, share)
        part = self.parts[index]
        with localcontext(self.context):
            length = _straight_length(part)
            if length is not None:
                # Direct interpolation avoids rounding a large distance to
                # a float parameter before two nearby centers are compared.
                direction = tuple((b-a)/length for a, b in zip(part[0], part[-1]))
                origin = part[-1] if reverse else part[0]
                offset = -d if reverse else d
                center = tuple(a+offset*u for a, u in zip(origin, direction))
                if not local_frame or self.kind == 'polyline':
                    center = self.world(center)
                return center, tuple(map(float, direction))

        # Invert from the nearer endpoint, keeping the forward tangent.
        if reverse:
            part = part[::-1]
        local = _relative(part, part[0])
        t = 0. if d == 0 else _parameter(local, float(d))
        if index in self.split_intervals:
            original, first, last = self.split_intervals[index]
            if reverse:
                first, last = last, first
            deriv = _derivative(original, (1-t)*first + t*last)
        else:
            deriv = _derivative(local, t)
            if reverse:
                deriv = (-deriv[0], -deriv[1])
        length = math.hypot(*deriv)
        with localcontext(self.context):
            center = _bezier(part, Decimal.from_float(t))
        return center if local_frame else self.world(center), (deriv[0]/length, deriv[1]/length)


def _translate(point, dx, dy):
    if isinstance(point[0], Decimal):
        with localcontext(Context(prec=_PRECISION)):
            return point[0]+Decimal(str(dx)), point[1]+Decimal(str(dy))
    return point[0]+dx, point[1]+dy


def layout(record):
    """Place a validated layout record; raise ValueError for unsupported or unfitting requests."""
    if record['font']['source'] != 'builtin:geometric-sans':
        raise ValueError('File fonts are not supported by this layout.')
    curve = record['curve']
    if curve['type'] != 'none' and curve['glyph_fit'] != 'rigid':
        raise ValueError('Bent glyph placement is not supported.')
    size, tracking, width = record['size_m'], record['tracking_em'], record['line_width_m']
    alignment = record['alignment']
    path = _Path(curve, alignment) if curve['type'] != 'none' else None
    lines = _lines(record['text'], width, size, tracking)
    output = []
    for line_no, (text, wrapped) in enumerate(lines):
        positions = _positions(text, size, tracking, alignment, width, wrapped, path)
        for ch, (advance, cursor, distance, share) in zip(text, positions):
            _, contours, triangles = _geometry(ch)
            if path:
                tolerance = Decimal.from_float(8*math.ulp(max(size, abs(float(distance)))))
                if (path.context.subtract(path.start, distance) > tolerance or
                        path.context.subtract(distance, path.end) > tolerance):
                    raise ValueError('Glyph midpoint is outside the curve.')
                distance = min(path.end, max(path.start, distance))
                center, tangent = path.sample(distance, local_frame=True, share=share)
                origin = _translate(center, -tangent[0]*advance/2, -tangent[1]*advance/2)
            else:
                tangent = (1., 0.); origin = (cursor, -line_no*record['leading_em']*size)
                center = (float(distance), origin[1])
            def transform(p):
                x, y = p[0]*size, p[1]*size
                return _translate(origin, x*tangent[0]-y*tangent[1], x*tangent[1]+y*tangent[0])
            rings = [[transform(p) for p in ring] for ring in contours]
            faces = [[transform(p) for p in face] for face in triangles]
            points = [p for ring in rings for p in ring]
            bounds = _bounds(points)
            if path and path.kind in ('arc', 'cubic_bezier') and bounds:
                for previous in output:
                    if previous['bounds'] and _boxes_overlap(bounds, previous['bounds']):
                        first, second = faces, previous['triangles']
                        if path.kind == 'cubic_bezier':
                            # Round only after both glyphs share a nearby origin.
                            first = [_relative(face, center) for face in first]
                            second = [_relative(face, center) for face in second]
                        if any(_triangles_overlap(a, b) for a in first for b in second):
                            raise ValueError('Glyph ink overlaps on the curve.')
            output.append(dict(character=ch, line=line_no, origin=origin, center=center,
                               advance=advance, contours=rings, triangles=faces, bounds=bounds))
    if path and path.kind in ('arc', 'cubic_bezier'):
        for item in output:
            for key in ('origin', 'center'):
                item[key] = path.world(item[key])
            for key in ('contours', 'triangles'):
                item[key] = [[path.world(p) for p in ring] for ring in item[key]]
            item['bounds'] = _bounds([p for ring in item['contours'] for p in ring])
    all_points = []
    commands = []
    for item in output:
        for ring in item['contours']:
            all_points.extend(ring)
            commands.append('M ' + ' L '.join(f'{x:.12g} {y:.12g}' for x,y in ring) + ' Z')
    return dict(glyphs=output, bounds=_bounds(all_points), svg_path=' '.join(commands))


def _bounds(points):
    return (min(x for x,y in points), min(y for x,y in points),
            max(x for x,y in points), max(y for x,y in points)) if points else None


def _boxes_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _triangles_overlap(a, b):
    """Separating-axis test for positive-area intersection; touching is allowed."""
    for triangle in (a, b):
        for i, p in enumerate(triangle):
            q = triangle[(i+1) % 3]
            axis = (p[1]-q[1], q[0]-p[0])
            # Translate first to avoid cancellation for curves far from the origin.
            pa = [(v[0]-p[0])*axis[0] + (v[1]-p[1])*axis[1] for v in a]
            pb = [(v[0]-p[0])*axis[0] + (v[1]-p[1])*axis[1] for v in b]
            tolerance = 1e-12 * max(max(pa)-min(pa), max(pb)-min(pb))
            if min(max(pa), max(pb)) - max(min(pa), min(pb)) <= tolerance:
                return False
    return True
