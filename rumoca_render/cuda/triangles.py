"""Triangle scenes as the tables the mesh ray kernels read.

This is data preparation: it reorders triangles, bounds them, and decodes textures.
It decides nothing about what a ray sees; `RumocaRender.meshRay` does.

Tables (all rows are one-based in the kernel):
  nodes[n,20]      bounds min, bounds max, the first triangle row of a leaf (0: an interior node), its
                   triangle count, then six pairs: the node to visit after a hit and after a miss (0: done)
                   for rays heading mostly +x, -x, +y, -y, +z, -z.
  triangles[t,9]   a corner and the two edges from it, ENU metres.
  attributes[t,19] three corner normals, three corner texture coordinates, the material row, a color.
  materials[m,8]   base color, first texel row minus one (negative: no texture), texture width and height,
                   metallic, roughness.
  texels[k,3]      linear color, row by row, one texture after another.
"""
import json, os, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEAF = 4      # must equal the kernel's leaf size

def area(low, high):
    d = np.maximum(high - low, 0.0)
    return d[..., 0] * d[..., 1] + d[..., 1] * d[..., 2] + d[..., 2] * d[..., 0]

def hierarchy(corners):
    """Bound the triangles top-down, splitting where the surface-area cost is least.

    Returns the triangle order and the node table: bounds, the first triangle row and count of a leaf,
    then for each of six ray headings (+x, -x, +y, -y, +z, -z) the node to visit after a hit and after a miss.
    A heading's links visit the child nearer along that axis first.
    """
    count = len(corners)
    low, high = corners.min(axis=1), corners.max(axis=1)
    centre = (low + high) / 2
    order = np.arange(count)
    bounds_low, bounds_high, first, size, left, right = [], [], [], [], [], []
    stack = [(0, count, -1, False)]            # range of `order`, parent row, is the right child
    while stack:
        start, end, parent, is_right = stack.pop()
        row = len(first)
        if parent >= 0:
            (right if is_right else left)[parent] = row
        members = order[start:end]
        node_low, node_high = low[members].min(axis=0), high[members].max(axis=0)
        bounds_low.append(node_low); bounds_high.append(node_high)
        left.append(-1); right.append(-1)
        n = end - start
        if n <= LEAF:
            first.append(start + 1); size.append(n)
            continue
        first.append(0); size.append(0)
        best = None
        if n > 12:
            # Sweep each axis: cost of every split of the triangles sorted by centre.
            for axis in range(3):
                by = members[np.argsort(centre[members, axis], kind="stable")]
                lo_l, hi_l = np.minimum.accumulate(low[by], axis=0), np.maximum.accumulate(high[by], axis=0)
                lo_r, hi_r = np.minimum.accumulate(low[by][::-1], axis=0)[::-1], np.maximum.accumulate(high[by][::-1], axis=0)[::-1]
                k = np.arange(1, n)
                cost = area(lo_l[:-1], hi_l[:-1]) * k + area(lo_r[1:], hi_r[1:]) * (n - k)
                at = int(np.argmin(cost))
                if best is None or cost[at] < best[0]:
                    best = (float(cost[at]), by, at + 1)
            _, by, cut = best
        else:
            axis = int(np.argmax(centre[members].max(axis=0) - centre[members].min(axis=0)))
            by, cut = members[np.argsort(centre[members, axis], kind="stable")], n // 2
        order[start:end] = by
        stack.append((start + cut, end, row, True))
        stack.append((start, start + cut, row, False))     # popped next: the left child is the next row
    total = len(first)
    nodes = np.zeros((total, 20))
    nodes[:, 0:3], nodes[:, 3:6], nodes[:, 6], nodes[:, 7] = np.array(bounds_low), np.array(bounds_high), first, size
    middle = (nodes[:, 0:3] + nodes[:, 3:6]) / 2
    for heading in range(6):
        axis, toward_plus = heading // 2, heading % 2 == 0
        hit, miss = np.zeros(total, dtype=np.int64), np.zeros(total, dtype=np.int64)
        walk = [(0, 0)]                          # node row, where to go when done with it (one-based, 0: finished)
        while walk:
            row, leave = walk.pop()
            miss[row] = leave
            if left[row] < 0:
                hit[row] = leave
                continue
            a, b = left[row], right[row]
            if (middle[a, axis] > middle[b, axis]) == toward_plus:
                a, b = b, a
            hit[row] = a + 1
            walk.append((a, b + 1))
            walk.append((b, leave))
        nodes[:, 8 + 2 * heading], nodes[:, 9 + 2 * heading] = hit, miss
    return order, nodes

def linear(encoded):
    c = encoded.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

class Scene:
    """Tables for one triangle soup. `corners[t,3,3]`, `normals[t,3,3]`, `coordinates[t,3,2]`,
    `material[t]` (zero-based), `color[t,3]`, `materials[m,8]` with texture slots filled here, `textures`
    a list of linear `[h,w,3]` arrays or None per material."""
    def __init__(self, corners, normals, coordinates, material, color, materials, textures):
        self.source = (corners, normals, coordinates, material, color, materials, textures)     # as given, for `World.flattened`
        order, self.nodes = hierarchy(corners)
        corners, normals, coordinates, material, color = corners[order], normals[order], coordinates[order], material[order], color[order]
        self.triangles = np.concatenate([corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], axis=1)
        self.attributes = np.concatenate([normals.reshape(-1, 9), coordinates.reshape(-1, 6), material[:, None] + 1.0, color], axis=1)
        self.materials = np.array(materials, dtype=np.float64).reshape(-1, 8)
        rows, offset, placed = [], 0, {}
        for index, texture in enumerate(textures):
            if texture is None:
                self.materials[index, 3:6] = (-1, 1, 1)
                continue
            if id(texture) not in placed:      # materials that share an image share its texels
                placed[id(texture)] = offset
                rows.append(texture.reshape(-1, 3))
                offset += texture.shape[0] * texture.shape[1]
            self.materials[index, 3:6] = (placed[id(texture)], texture.shape[1], texture.shape[0])
        self.texels = np.concatenate(rows) if rows else np.ones((1, 3))
        # The kernel reads LEAF rows of a leaf before it looks at the count: keep the last leaf's rows in range.
        pad = LEAF
        self.triangles = np.concatenate([self.triangles, np.zeros((pad, 9))])
        self.attributes = np.concatenate([self.attributes, np.zeros((pad, 19))])
        self.order = order

    def tables(self):
        return dict(nodes=self.nodes, triangles=self.triangles, attributes=self.attributes, materials=self.materials, texels=self.texels)

    def sizes(self):
        return dict(nNodes=len(self.nodes), nTriangles=len(self.triangles), nMaterials=len(self.materials), nTexels=len(self.texels))

def load(glb, name=None):
    """A glTF file through the host's own loader (`rumoca-render --triangles`), so both paths see the same triangles.
    The prepared tables are kept beside the exported arrays."""
    name = name or os.path.splitext(os.path.basename(glb))[0]
    folder = os.path.join(ROOT, "out/triangles", name)
    if not os.path.exists(os.path.join(folder, "mesh.json")):
        run = subprocess.run([os.path.join(ROOT, "target/release/rumoca-render"), "--triangles", glb, "--out", folder], capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(run.stderr[-2000:])
    kept = os.path.join(folder, "tables.npz")
    if os.path.exists(kept) and os.path.getmtime(kept) > max(os.path.getmtime(os.path.join(folder, "mesh.json")), os.path.getmtime(__file__)):
        scene = Scene.__new__(Scene)
        with np.load(kept) as data:
            for key in ("nodes", "triangles", "attributes", "materials", "texels", "order"):
                setattr(scene, key, data[key])
        return scene
    scene = Scene(*read(folder)[:7])
    np.savez(kept, order=scene.order, **scene.tables())
    return scene

def read(folder):
    """The arrays `rumoca-render --triangles` wrote: per triangle its corners, normals, texture coordinates, material
    row and color, then the materials, their textures, and per triangle the link it moves with (-1: none)."""
    summary = json.load(open(os.path.join(folder, "mesh.json")))
    vertices = np.fromfile(os.path.join(folder, "vertices.f32"), dtype=np.float32).reshape(-1, summary["vertex_scalars"]).astype(np.float64)
    indices = np.fromfile(os.path.join(folder, "indices.u32"), dtype=np.uint32).astype(np.int64)
    corner, material, link, materials, textures = [], [], [], [], []
    images = {}
    for row, primitive in enumerate(summary["primitives"]):
        local = indices[primitive["first_index"]:primitive["first_index"] + primitive["index_count"]] + primitive["base_vertex"]
        corner.append(local.reshape(-1, 3))
        material.append(np.full(len(local) // 3, row))
        link.append(np.full(len(local) // 3, -1 if primitive.get("link") is None else primitive["link"]))
        materials.append([*primitive["color"][:3], -1, 1, 1, primitive["metallic"], primitive["roughness"]])
        index = primitive["texture"]
        if index is None:
            textures.append(None)
        else:
            if index not in images:
                size = summary["images"][index]
                rgba = np.fromfile(os.path.join(folder, f"image_{index}.rgba8"), dtype=np.uint8).reshape(size["height"], size["width"], 4)
                images[index] = linear(rgba[..., :3])
            textures.append(images[index])
    corner, material, link = np.concatenate(corner), np.concatenate(material), np.concatenate(link)
    points = vertices[corner]                      # [t,3,11]
    return points[..., 0:3], points[..., 3:6], points[..., 6:8], material, points[..., 8:11].mean(axis=1), materials, textures, link

def load_links(glb, links, axes="z-up", name=None):
    """One Scene per named link node of a glTF file, each in that link's own frame (None for a link without triangles)."""
    name = name or os.path.splitext(os.path.basename(glb))[0] + "_links"
    folder = os.path.join(ROOT, "out/triangles", name)
    run = subprocess.run([os.path.join(ROOT, "target/release/rumoca-render"), "--triangles", glb, "--out", folder,
                          "--links", ",".join(links), "--axes", axes], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(run.stderr[-2000:])
    corners, normals, coordinates, material, color, materials, textures, link = read(folder)
    if (link < 0).any():
        raise RuntimeError(f"{glb}: {int((link < 0).sum())} triangles belong to no named link")
    parts = []
    for index in range(len(links)):
        own = link == index
        parts.append(Scene(corners[own], normals[own], coordinates[own], material[own], color[own], materials, textures) if own.any() else None)
    return parts

def rotation(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

class World:
    """A static scene and moving bodies in one set of tables: each has its own hierarchy, and a body's triangles
    stay in the body's frame. `bodies(poses)` gives the rows the kernel takes for one world's poses."""
    def __init__(self, static, parts):
        self.static, self.parts = static, parts
        tables = {key: [] for key in ("nodes", "triangles", "attributes", "materials", "texels")}
        counts = dict.fromkeys(tables, 0)
        self.roots, self.spheres = [], []
        for index, scene in enumerate([static, *parts]):
            if scene is None:
                self.roots.append(0); self.spheres.append(np.zeros(4))
                continue
            nodes, attributes, materials = scene.nodes.copy(), scene.attributes.copy(), scene.materials.copy()
            nodes[:, 6] += counts["triangles"] * (nodes[:, 6] > 0)                 # a leaf's first triangle row
            nodes[:, 8:20] += counts["nodes"] * (nodes[:, 8:20] > 0)               # links to other nodes; 0 ends the walk
            attributes[:, 15] += counts["materials"] * (attributes[:, 15] > 0)
            materials[:, 3] += counts["texels"] * (materials[:, 3] >= 0)
            self.roots.append(counts["nodes"] + 1)
            real = scene.triangles[:len(scene.triangles) - LEAF]
            points = np.concatenate([real[:, 0:3], real[:, 0:3] + real[:, 3:6], real[:, 0:3] + real[:, 6:9]])
            centre = (points.min(axis=0) + points.max(axis=0)) / 2
            self.spheres.append(np.array([*centre, np.linalg.norm(points - centre, axis=1).max()]))
            for key, rows in (("nodes", nodes), ("triangles", scene.triangles), ("attributes", attributes), ("materials", materials), ("texels", scene.texels)):
                tables[key].append(rows)
                counts[key] += len(rows)
        self.combined = {key: np.concatenate(rows) for key, rows in tables.items()}
        assert self.roots[0] == 1, "the static scene's hierarchy must come first"

    def tables(self):
        return self.combined

    def bodies(self, poses):
        """Rows for the kernel: pose, first node row, bounding sphere. `poses[len(parts),7]`: position and scalar-first quaternion."""
        rows = np.zeros((len(self.parts), 12))
        rows[:, 0:7], rows[:, 7], rows[:, 8:12] = poses, self.roots[1:], np.array(self.spheres[1:])
        rows[:, 3] = np.where(rows[:, 7] > 0, rows[:, 3], 1.0)        # an absent body still has a unit quaternion
        return rows

    def flattened(self, poses):
        """The same triangles as one static scene, every body moved to its pose on the host: the reference for the kernel's own placement."""
        corners, normals, coordinates, material, color, materials, textures = [], [], [], [], [], [], []
        for index, scene in enumerate([self.static, *self.parts]):
            if scene is None:
                continue
            c, n, uv, m, col, mats, tex = scene.source
            if index > 0:
                turn, shift = rotation(poses[index - 1][3:7]), np.asarray(poses[index - 1][:3])
                c, n = c @ turn.T + shift, n @ turn.T
            corners.append(c); normals.append(n); coordinates.append(uv); color.append(col)
            material.append(np.asarray(m) + len(materials))
            materials += [list(row) for row in mats]
            textures += list(tex)
        return Scene(np.concatenate(corners), np.concatenate(normals), np.concatenate(coordinates), np.concatenate(material),
                     np.concatenate(color), materials, textures)

def small():
    """A few hundred triangles with a texture, small enough for the CPU reference: a ball, a block, a tilted floor."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=np.float64)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    ball = v[f] / np.linalg.norm(v[0])
    # One subdivision: four triangles per face, pushed to the sphere.
    a, b, c = ball[:, 0], ball[:, 1], ball[:, 2]
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    ab, bc, ca = unit(a + b), unit(b + c), unit(c + a)
    ball = np.concatenate([np.stack(tri, axis=1) for tri in ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))])
    ball_normals = ball.copy()
    ball = ball * 0.45 + np.array([0.3, -0.2, 0.75])
    cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    quads = [(0, 1, 3, 2, [-1, 0, 0]), (4, 6, 7, 5, [1, 0, 0]), (0, 4, 5, 1, [0, -1, 0]), (2, 3, 7, 6, [0, 1, 0]), (0, 2, 6, 4, [0, 0, -1]), (1, 5, 7, 3, [0, 0, 1])]
    block, block_normals, block_uv = [], [], []
    for i, j, k, l, n in quads:
        for tri, uv in (((i, j, k), ((0, 0), (1, 0), (1, 1))), ((i, k, l), ((0, 0), (1, 1), (0, 1)))):
            block.append(cube[list(tri)] * np.array([0.35, 0.25, 0.3]) + np.array([-0.7, 0.6, 0.3]))
            block_normals.append([n, n, n])
            block_uv.append(uv)
    block, block_normals, block_uv = np.array(block), np.array(block_normals, dtype=np.float64), np.array(block_uv, dtype=np.float64)
    floor = np.array([[[-4, -4, 0.0], [4, -4, 0.1], [4, 4, 0.0]], [[-4, -4, 0.0], [4, 4, 0.0], [-4, 4, -0.1]]])
    floor_normals = np.tile(np.array([0, 0, 1.0]), (2, 3, 1))
    floor_uv = np.array([[[0, 0], [4, 0], [4, 4]], [[0, 0], [4, 4], [0, 4]]], dtype=np.float64)
    corners = np.concatenate([ball, block, floor])
    normals = np.concatenate([ball_normals, block_normals, floor_normals])
    coordinates = np.concatenate([np.zeros((len(ball), 3, 2)), block_uv, floor_uv])
    material = np.concatenate([np.zeros(len(ball)), np.ones(len(block)), np.full(len(floor), 2)]).astype(np.int64)
    color = np.ones((len(corners), 3))
    ys, xs = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    checker = np.where(((xs + ys) % 2)[..., None] == 0, np.array([0.9, 0.85, 0.7]), np.array([0.15, 0.25, 0.2]))
    stripes = np.where((xs % 4 < 2)[..., None], np.array([0.8, 0.3, 0.2]), np.array([0.95, 0.9, 0.5]))
    materials = [[0.7, 0.2, 0.2, -1, 1, 1, 0.0, 0.4], [1, 1, 1, -1, 1, 1, 0.0, 0.7], [1, 1, 1, -1, 1, 1, 0.0, 0.9]]
    return Scene(corners, normals, coordinates, material, color, materials, [None, stripes, checker])
