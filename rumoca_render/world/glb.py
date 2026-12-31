"""Read and write binary glTF with numpy: enough for meshes with one base color image per material.

A file is a list of nodes. A node has a name, an optional parent (by name) and parts; a part is
positions, normals, texture coordinates, optional vertex colors, triangles and a material. glTF axes
are x right, y up, z toward the viewer; `to_gltf` and `from_gltf` convert from and to the frame the
rest of this project uses (east, north, up; or for a body: forward, left, up)."""
import json
import struct

import numpy as np

COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def to_gltf(v):
    """(east, north, up) or (forward, left, up) to glTF's (x, y, z)."""
    v = np.asarray(v, np.float32)
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def from_gltf(v):
    v = np.asarray(v, np.float32)
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)


class Material:
    def __init__(self, name="", color=(1, 1, 1, 1), metallic=0.0, roughness=0.6, image=None, unlit=False):
        self.name, self.color, self.metallic, self.roughness = name, tuple(float(c) for c in color), float(metallic), float(roughness)
        self.image = image          # index into the file's images, or None
        self.unlit = unlit          # KHR_materials_unlit: the base color is what the surface shows


class Part:
    def __init__(self, positions, triangles, material, normals=None, uvs=None, colors=None):
        self.positions = np.ascontiguousarray(positions, np.float32)
        self.triangles = np.ascontiguousarray(triangles, np.uint32).reshape(-1, 3)
        self.normals = None if normals is None else np.ascontiguousarray(normals, np.float32)
        self.uvs = None if uvs is None else np.ascontiguousarray(uvs, np.float32)
        self.colors = None if colors is None else np.ascontiguousarray(colors, np.float32)
        self.material = material    # index into the file's materials


class Node:
    def __init__(self, name, parts=(), parent=None, translation=(0, 0, 0)):
        self.name, self.parts, self.parent, self.translation = name, list(parts), parent, tuple(float(t) for t in translation)


class File:
    def __init__(self):
        self.nodes, self.materials, self.images = [], [], []   # images: (mime type, bytes)
        self.repeat = False                                     # images tile rather than stop at their edges

    def triangles(self):
        return sum(len(part.triangles) for node in self.nodes for part in node.parts)


def read(path):
    """A file's nodes with their transforms baked in (translation, rotation, scale or a matrix)."""
    data = open(path, "rb").read()
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and version == 2, path
    size, _ = struct.unpack_from("<I4s", data, 12)
    doc = json.loads(data[20:20 + size])
    blob = memoryview(data)[20 + size + 8:]

    def accessor(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        kind, width = COMPONENT[a["componentType"]], WIDTH[a["type"]]
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride", 0)
        if stride and stride != np.dtype(kind).itemsize * width:
            rows = np.lib.stride_tricks.as_strided(np.frombuffer(blob, np.uint8, offset=offset, count=stride * (a["count"] - 1) + np.dtype(kind).itemsize * width),
                                                   (a["count"], np.dtype(kind).itemsize * width), (stride, 1))
            out = np.ascontiguousarray(rows).view(kind).reshape(a["count"], width)
        else:
            out = np.frombuffer(blob, kind, a["count"] * width, offset).reshape(a["count"], width)
        if a.get("normalized"):
            out = out.astype(np.float32) / np.iinfo(kind).max
        return out

    out = File()
    for image in doc.get("images", []):
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        out.images.append((image.get("mimeType", "image/jpeg"), bytes(blob[start:start + view["byteLength"]])))
    for m in doc.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        texture = pbr.get("baseColorTexture")
        image = None if texture is None else doc["textures"][texture["index"]].get("source")
        out.materials.append(Material(m.get("name", ""), pbr.get("baseColorFactor", (1, 1, 1, 1)), pbr.get("metallicFactor", 1.0),
                                      pbr.get("roughnessFactor", 1.0), image, "KHR_materials_unlit" in m.get("extensions", {})))

    def local(node):
        if "matrix" in node:
            return np.array(node["matrix"], np.float64).reshape(4, 4).T
        m = np.eye(4)
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        m[:3, :3] *= np.array(node.get("scale", (1, 1, 1)))
        m[:3, 3] = node.get("translation", (0, 0, 0))
        return m

    def visit(index, parent):
        node = doc["nodes"][index]
        world = parent @ local(node)
        parts = []
        if "mesh" in node:
            for primitive in doc["meshes"][node["mesh"]]["primitives"]:
                if primitive.get("mode", 4) != 4:
                    continue
                attributes = primitive["attributes"]
                positions = accessor(attributes["POSITION"]).astype(np.float64) @ world[:3, :3].T + world[:3, 3]
                normals = accessor(attributes["NORMAL"]).astype(np.float64) @ np.linalg.inv(world[:3, :3]) if "NORMAL" in attributes else None
                uvs = accessor(attributes["TEXCOORD_0"]) if "TEXCOORD_0" in attributes else None
                colors = accessor(attributes["COLOR_0"])[:, :3] if "COLOR_0" in attributes else None
                triangles = accessor(primitive["indices"]) if "indices" in primitive else np.arange(len(positions))
                parts.append(Part(positions, triangles.astype(np.uint32), primitive.get("material"), normals, uvs, colors))
        out.nodes.append(Node(node.get("name", f"node{index}"), parts))
        for child in node.get("children", []):
            visit(child, world)

    scene = doc["scenes"][doc.get("scene", 0)]
    for root in scene["nodes"]:
        visit(root, np.eye(4))
    return out


def write(path, file):
    blob = bytearray()
    views, accessors = [], []

    def view(data, target=None):
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), **({"target": target} if target else {})})
        blob.extend(data)
        return len(views) - 1

    def accessor(array, kind, target, bounds=False):
        array = np.ascontiguousarray(array)
        code = {np.dtype(np.float32): 5126, np.dtype(np.uint32): 5125}[array.dtype]
        entry = {"bufferView": view(array.tobytes(), target), "componentType": code, "count": len(array), "type": kind}
        if bounds:
            entry["min"], entry["max"] = array.min(0).tolist(), array.max(0).tolist()
        accessors.append(entry)
        return len(accessors) - 1

    meshes, nodes = [], []
    index_of = {node.name: i for i, node in enumerate(file.nodes)}
    for node in file.nodes:
        entry = {"name": node.name}
        if any(node.translation):
            entry["translation"] = list(node.translation)
        if node.parts:
            primitives = []
            for part in node.parts:
                attributes = {"POSITION": accessor(part.positions, "VEC3", 34962, True)}
                if part.normals is not None:
                    attributes["NORMAL"] = accessor(part.normals, "VEC3", 34962)
                if part.uvs is not None:
                    attributes["TEXCOORD_0"] = accessor(part.uvs, "VEC2", 34962)
                if part.colors is not None:
                    attributes["COLOR_0"] = accessor(part.colors, "VEC3", 34962)
                primitive = {"attributes": attributes, "indices": accessor(part.triangles.reshape(-1), "SCALAR", 34963)}
                if part.material is not None:
                    primitive["material"] = part.material
                primitives.append(primitive)
            entry["mesh"] = len(meshes)
            meshes.append({"primitives": primitives})
        nodes.append(entry)
    for i, node in enumerate(file.nodes):
        if node.parent is not None:
            nodes[index_of[node.parent]].setdefault("children", []).append(i)
    roots = [i for i, node in enumerate(file.nodes) if node.parent is None]

    images, textures, materials = [], [], []
    for mime, data in file.images:
        images.append({"bufferView": view(data), "mimeType": mime})
        textures.append({"source": len(images) - 1, "sampler": 0})
    unlit = False
    for m in file.materials:
        pbr = {"baseColorFactor": list(m.color), "metallicFactor": m.metallic, "roughnessFactor": m.roughness}
        if m.image is not None:
            pbr["baseColorTexture"] = {"index": m.image}
        entry = {"name": m.name, "pbrMetallicRoughness": pbr, "doubleSided": True}
        if m.unlit:
            entry["extensions"] = {"KHR_materials_unlit": {}}
            unlit = True
        materials.append(entry)
    doc = {"asset": {"version": "2.0", "generator": "rumoca_render world/glb.py"}, "scene": 0, "scenes": [{"nodes": roots}],
           "nodes": nodes, "meshes": meshes, "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    if materials:
        doc["materials"] = materials
    if images:
        doc["images"], doc["textures"] = images, textures
        wrap = 10497 if file.repeat else 33071
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": wrap, "wrapT": wrap}]
    if unlit:
        doc["extensionsUsed"] = ["KHR_materials_unlit"]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    while len(blob) % 4:
        blob.append(0)
    with open(path, "wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(blob)))
        out.write(struct.pack("<I4s", len(text), b"JSON"))
        out.write(text)
        out.write(struct.pack("<I4s", len(blob), b"BIN\0"))
        out.write(blob)
