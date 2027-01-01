"""Trace bounded bundles through explicit coaxial spherical and planar surfaces.

Coordinates share arbitrary length units; light travels through surfaces in the
supplied order. Each surface has vertex ``z``, signed ``radius`` (None for a
plane), radial ``aperture``, and positive ``n_before`` and ``n_after``. The
sphere center is at z + radius and only the vertex-side hemisphere is used.
Indices can be scalars or one value per ray, allowing callers to supply their
own wavelength-dependent indices. This module does not decode prescriptions.

``trace`` returns origins, unit directions, transmission weight, and status
(``ok``, ``miss``, or ``tir``) per ray. A stopped ray retains its last position
and direction, and has zero transmitted weight. Fresnel weights represent the
unpolarized power transmission, excluding absorption and reflected paths.
"""


def trace(origins, directions, interfaces):
    """Trace an (N, 3) ray bundle, returning independent NumPy arrays."""
    import numpy as np  # Optional: importing this module needs no numerical package.

    p = np.array(origins, dtype=float, copy=True)
    d = np.array(directions, dtype=float, copy=True)
    if p.ndim != 2 or p.shape[1:] != (3,) or d.shape != p.shape:
        raise ValueError('origins and directions must have shape (N, 3)')
    if not np.isfinite(p).all() or not np.isfinite(d).all():
        raise ValueError('rays must be finite')
    norms = np.linalg.norm(d, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError('directions must have finite nonzero length')
    d /= norms[:, None]
    count = len(p)
    status = np.full(count, 'ok', dtype='<U4')
    weight = np.ones(count)

    for surface in interfaces:
        z = float(surface['z'])
        aperture = float(surface['aperture'])
        radius = surface['radius']
        if not np.isfinite(z) or not np.isfinite(aperture) or aperture <= 0:
            raise ValueError('surface vertex and positive aperture must be finite')
        if radius is not None:
            radius = float(radius)
            if not np.isfinite(radius) or radius == 0 or aperture > abs(radius):
                raise ValueError('sphere radius must be finite and at least the aperture')
        try:
            n1 = np.broadcast_to(np.asarray(surface['n_before'], dtype=float), (count,))
            n2 = np.broadcast_to(np.asarray(surface['n_after'], dtype=float), (count,))
        except ValueError as exc:
            raise ValueError('indices must be scalars or one per ray') from exc
        if (not np.isfinite(n1).all() or not np.isfinite(n2).all()
                or np.any(n1 <= 0) or np.any(n2 <= 0)):
            raise ValueError('indices must be finite and positive')

        active = status == 'ok'
        t = np.full(count, np.inf)
        if radius is None:
            nonparallel = active & (np.abs(d[:, 2]) > 1e-15)
            candidate = np.zeros(count)
            np.divide(z - p[:, 2], d[:, 2], out=candidate, where=nonparallel)
            valid = nonparallel & (candidate >= 0)
            t[valid] = candidate[valid]
        else:
            center = np.array([0., 0., z + radius])
            offset = p - center
            b = np.sum(offset * d, axis=1)
            discriminant = b*b - (np.sum(offset*offset, axis=1) - radius*radius)
            root = np.sqrt(np.maximum(discriminant, 0))
            for candidate in (-b - root, -b + root):
                cap_z = p[:, 2] + candidate*d[:, 2] - center[2]
                valid = (active & (discriminant >= 0) & (candidate >= 0)
                         & (cap_z * np.sign(radius) <= 0) & (candidate < t))
                t[valid] = candidate[valid]
        hit = active & np.isfinite(t)
        points = p.copy()
        points[hit] += t[hit, None] * d[hit]
        hit &= np.hypot(points[:, 0], points[:, 1]) <= aperture
        missed = active & ~hit
        status[missed] = 'miss'
        weight[missed] = 0
        if not np.any(hit):
            continue

        idx = np.flatnonzero(hit)
        if radius is None:
            normal = np.tile([0., 0., -1.], (len(idx), 1))
        else:
            normal = (points[idx] - center) / abs(radius)
        incoming = d[idx]
        dot = np.sum(incoming * normal, axis=1)
        normal[dot > 0] *= -1
        cos_i = np.clip(-np.sum(incoming * normal, axis=1), 0, 1)
        eta = n1[idx] / n2[idx]
        sin_t2 = eta*eta * np.maximum(0, 1 - cos_i*cos_i)
        tir = sin_t2 > 1
        p[idx] = points[idx]
        status[idx[tir]] = 'tir'
        weight[idx[tir]] = 0
        valid = ~tir
        if not np.any(valid):
            continue
        ii = idx[valid]
        ci = cos_i[valid]
        ct = np.sqrt(np.maximum(0, 1 - sin_t2[valid]))
        refracted = eta[valid, None] * incoming[valid] + (eta[valid]*ci - ct)[:, None] * normal[valid]
        d[ii] = refracted / np.linalg.norm(refracted, axis=1)[:, None]
        # At equal indices and grazing incidence the limiting reflectance is zero.
        a, b = n1[ii], n2[ii]
        rs_den = a*ci + b*ct
        rp_den = a*ct + b*ci
        rs = np.divide(a*ci - b*ct, rs_den, out=np.zeros_like(ci), where=rs_den != 0)
        rp = np.divide(a*ct - b*ci, rp_den, out=np.zeros_like(ci), where=rp_den != 0)
        weight[ii] *= 1 - (rs*rs + rp*rp)/2
    return dict(origins=p, directions=d, weight=weight, status=status)
