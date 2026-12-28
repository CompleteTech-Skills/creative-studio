"""Bounded geometric unfolding of a consistently wound indexed triangle mesh.

Each island has its own 2D coordinate frame. Faces retain input corner order;
creases describe only the selected tree hinges. Angles are radians in [-pi, pi]:
positive is a convex (mountain) fold for an outward-wound shell, negative is
concave (valley), and zero is flat. Reversing the shell winding reverses signs.
Boundary cuts and island coordinates are not packed or fabrication records.
"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

MAX_FACES = 512
MAX_CHECKS = 100000


@dataclass(frozen=True)
class Face:
    face_index: int
    vertex_indices: tuple
    points: tuple


@dataclass(frozen=True)
class Crease:
    parent_face: int
    child_face: int
    edge: tuple  # directed in the parent's winding
    angle: float


@dataclass(frozen=True)
class Island:
    faces: tuple
    creases: tuple


def _third(a, b, length_a, length_b):
    """Place the third corner to the left of directed edge a -> b."""
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = math.hypot(dx, dy)
    x = (length_a**2 - length_b**2 + length**2) / (2*length)
    height_sq = length_a**2 - x*x
    # Numerical cancellation may make an unrepresentable skinny triangle flat.
    if height_sq <= 0:
        raise ValueError('triangle cannot be represented in the unfolded plane')
    height = math.sqrt(height_sq)
    return (a[0] + (dx*x-dy*height)/length,
            a[1] + (dy*x+dx*height)/length)


def _overlap(a, b):
    # Separating-axis test for convex triangles. Contact along a boundary is OK.
    # Relative tolerance absorbs floating-point noise at shared boundaries.
    for tri in (a, b):
        for p, q in zip(tri, tri[1:]+tri[:1]):
            nx, ny = -(q[1]-p[1]), q[0]-p[0]
            # Translate before projecting, to avoid cancellation from offsets.
            ap = [(v[0]-p[0])*nx+(v[1]-p[1])*ny for v in a]
            bp = [(v[0]-p[0])*nx+(v[1]-p[1])*ny for v in b]
            scale = max(max(ap)-min(ap), max(bp)-min(bp))
            if min(max(ap), max(bp))-max(min(ap), min(bp)) <= 1e-12*scale:
                return False
    return True


def unfold(mesh, *, max_faces=MAX_FACES, max_checks=MAX_CHECKS):
    """Return deterministic islands, rejecting invalid topology or exhausted budgets.

    The check budget counts every proposed face/interior comparison. Input must
    satisfy scene3d_geometry.Mesh.validate and have at most two oppositely
    directed uses of each edge. This does not test for 3D self-intersections.
    """
    if type(max_faces) is not int or not 1 <= max_faces <= MAX_FACES:
        raise ValueError('invalid face budget')
    if type(max_checks) is not int or not 1 <= max_checks <= MAX_CHECKS:
        raise ValueError('invalid intersection-check budget')
    if len(mesh.triangles) > max_faces:
        raise ValueError('face budget exceeded')
    mesh.validate()
    vertices = np.asarray(mesh.vertices, dtype=float)
    triangles = [tuple(map(int, face)) for face in mesh.triangles]
    edges = {}
    normals = []
    for i, face in enumerate(triangles):
        a, b, c = vertices[list(face)]
        n = np.cross(b-a, c-a)
        normals.append(n / np.linalg.norm(n))
        for u, v in zip(face, face[1:]+face[:1]):
            edges.setdefault(tuple(sorted((u, v))), []).append((i, u, v))
    adjacency = [[] for _ in triangles]
    for uses in edges.values():
        if len(uses) > 2:
            raise ValueError('nonmanifold edge')
        if len(uses) == 2:
            (i, u, v), (j, x, y) = uses
            if (u, v) != (y, x):
                raise ValueError('inconsistent face winding')
            adjacency[i].append((j, u, v))
            adjacency[j].append((i, x, y))
    for neighbors in adjacency:
        neighbors.sort()

    remaining = set(range(len(triangles)))
    islands = []
    checks = 0
    while remaining:
        root = min(remaining)
        face = triangles[root]
        a, b, c = vertices[list(face)]
        distance = float(np.linalg.norm(b-a))
        points = ((0.0, 0.0), (distance, 0.0),
                  _third((0.0, 0.0), (distance, 0.0), float(np.linalg.norm(c-a)), float(np.linalg.norm(c-b))))
        placed = [Face(root, face, points)]
        creases = []
        remaining.remove(root)
        queue = deque(placed)
        while queue:
            parent = queue.popleft()
            mapping = dict(zip(parent.vertex_indices, parent.points))
            for child, u, v in adjacency[parent.face_index]:
                if child not in remaining:
                    continue
                child_face = triangles[child]
                w = next(k for k in child_face if k != u and k != v)
                # Child uses v -> u, so its third vertex belongs to that edge's left.
                coords = {u: mapping[u], v: mapping[v]}
                coords[w] = _third(coords[v], coords[u], float(np.linalg.norm(vertices[w]-vertices[v])),
                                   float(np.linalg.norm(vertices[w]-vertices[u])))
                proposed = tuple(coords[k] for k in child_face)
                collision = False
                for existing in placed:
                    checks += 1
                    if checks > max_checks:
                        raise ValueError('intersection-check budget exceeded')
                    if _overlap(proposed, existing.points):
                        collision = True
                        break
                if collision:
                    continue
                axis = vertices[v]-vertices[u]
                axis /= np.linalg.norm(axis)
                n1, n2 = normals[parent.face_index], normals[child]
                angle = math.atan2(float(np.dot(axis, np.cross(n1, n2))), float(np.dot(n1, n2)))
                placed_face = Face(child, child_face, proposed)
                creases.append(Crease(parent.face_index, child, (u, v), angle))
                placed.append(placed_face)
                queue.append(placed_face)
                remaining.remove(child)
        islands.append(Island(tuple(placed), tuple(creases)))
    return tuple(islands)
