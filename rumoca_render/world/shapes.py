"""Shapes that aircraft are built of: lofted skins, tubes, surfaces of revolution, an airfoil's
outline, and normals that crease where a surface does. Used by world/cub_mesh.py and
world/aircraft_mesh.py. Axes are forward, left, up."""
import numpy as np


def loft(rings, cap_start=True, cap_end=True):
    """Triangles over a stack of closed rings (S, N, 3)."""
    rings = np.asarray(rings, np.float64)
    S, N, _ = rings.shape
    positions = rings.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(S - 1), np.arange(N), indexing="ij")
    a, b = i * N + j, i * N + (j + 1) % N
    c, d = a + N, b + N
    triangles = [np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]
    extra = []
    for ring, wanted, flip in ((0, cap_start, True), (S - 1, cap_end, False)):
        if not wanted:
            continue
        center = len(positions) + len(extra)
        extra.append(rings[ring].mean(0))
        k = np.arange(N)
        fan = np.stack([np.full(N, center), ring * N + k, ring * N + (k + 1) % N], -1)
        triangles.append(fan[:, ::-1] if flip else fan)
    if extra:
        positions = np.concatenate([positions, np.array(extra)])
    return positions, np.concatenate(triangles)


def split(positions, triangles, chooser):
    """Triangles by a label chosen from each one's middle."""
    middles = positions[triangles].mean(1)
    labels = np.array([chooser(m) for m in middles])
    return {label: (positions, triangles[labels == label]) for label in set(labels)}


def tube(p0, p1, r0, r1, sides=10, flat=1.0):
    """A tapered tube between two points; `flat` below 1 makes its section an ellipse, thin across the airflow."""
    p0, p1 = np.asarray(p0, np.float64), np.asarray(p1, np.float64)
    axis = (p1 - p0) / np.linalg.norm(p1 - p0)
    side = np.cross(axis, [1.0, 0, 0])
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([0.0, 1, 0])
    fore = np.cross(side, axis)
    angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = lambda p, r: p + r * (np.cos(angle)[:, None] * fore + flat * np.sin(angle)[:, None] * side)
    return loft([ring(p0, r0), ring(p1, r1)])


def revolve(profile, origin, axis, sides=24):
    """A surface of revolution: profile rows are (distance along the axis, radius)."""
    axis = np.asarray(axis, np.float64)
    a = np.cross(axis, [0.0, 0, 1])
    a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([1.0, 0, 0])
    b = np.cross(axis, a)
    angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rings = [np.asarray(origin) + s * axis + max(r, 1e-5) * (np.cos(angle)[:, None] * a + np.sin(angle)[:, None] * b) for s, r in profile]
    return loft(rings)


def pchip(x, xs, ys):
    """Monotone cubic interpolation through (xs, ys), xs increasing."""
    xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    h, delta = np.diff(xs), np.diff(ys) / np.diff(xs)
    slope = np.zeros_like(ys)
    for k in range(1, len(xs) - 1):
        if delta[k - 1] * delta[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            slope[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
    slope[0], slope[-1] = delta[0], delta[-1]
    k = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    t = (x - xs[k]) / h[k]
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * ys[k] + (t ** 3 - 2 * t ** 2 + t) * h[k] * slope[k]
            + (-2 * t ** 3 + 3 * t ** 2) * ys[k + 1] + (t ** 3 - t ** 2) * h[k] * slope[k + 1])


CLARK_X = np.array([0, 0.0125, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])
CLARK_UP = np.array([0.035, 0.0545, 0.065, 0.079, 0.0885, 0.096, 0.1068, 0.1136, 0.117, 0.114, 0.1052, 0.0915, 0.0735, 0.0522, 0.028, 0.0149, 0.0012])
CLARK_LOW = np.array([0.035, 0.0193, 0.0147, 0.0093, 0.0063, 0.0042, 0.0015, 0.0003, 0, 0, 0, 0, 0, 0, 0, 0, 0])


def finish(positions, triangles, crease=40.0):
    """Unshared vertices with normals smoothed across edges gentler than the crease angle."""
    corners = positions[triangles]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(face, axis=1)
    keep = area > 1e-14
    triangles, corners, face, area = triangles[keep], corners[keep], face[keep], area[keep]
    unit = face / area[:, None]
    # Weld by position, so that seams between lofts and their caps can smooth or crease by angle alone.
    _, weld = np.unique(np.round(positions / 2e-6).astype(np.int64), axis=0, return_inverse=True)
    welded = weld.reshape(-1)[triangles]
    order = np.argsort(welded.reshape(-1), kind="stable")
    owners = welded.reshape(-1)[order]
    faces_of = order // 3
    starts = np.concatenate([[0], np.nonzero(np.diff(owners))[0] + 1, [len(owners)]])
    normals = np.zeros_like(corners)
    limit = np.cos(np.radians(crease))
    for a, b in zip(starts[:-1], starts[1:]):
        around = faces_of[a:b]
        agree = unit[around] @ unit[around].T > limit
        summed = agree @ face[around]
        for local, (f, corner) in enumerate(zip(around, order[a:b] % 3)):
            normals[f, corner] = summed[local]
    normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-20)
    count = len(triangles) * 3
    return corners.reshape(-1, 3), normals.reshape(-1, 3), np.arange(count).reshape(-1, 3)
