"""The scenery a surveyed patch sits in: its photographs, which are of another season than the patch's."""
import cv2
import numpy as np

import glb

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def pushed(rgb):
    """The scenery's photographs are pale and their shade is blue. This is the color they are
    shown in: half as much color again, darker in the middle tones, so that their grass and
    concrete stand as far apart as grass and concrete do; and where they are dark, no bluer than
    they are green, since what is dark on open ground is growth or its shade (water is drawn as
    itself)."""
    grey = (rgb @ LUMA)[..., None]
    out = 255.0 * np.clip((0.92 * grey + 1.5 * (rgb - grey)) / 255.0, 0, 1) ** 1.25
    dark = np.clip((165.0 - grey[..., 0]) / 45.0, 0, 1)
    out[..., 2] -= dark * np.maximum(out[..., 2] - 0.80 * out[..., 1], 0)
    return out


def photographs(scenery, bounds, spacing):
    """The scenery's photographs over the patch on a grid of `spacing` metres (RGB, north row
    first), from the most detailed one that reaches each cell; and where any does."""
    x0, y0, x1, y1 = bounds
    photographed = {i for i, m in enumerate(scenery.materials) if m.image is not None}
    nx, ny = int((x1 - x0) / spacing), int((y1 - y0) / spacing)
    gx, gy = np.meshgrid(x0 + spacing * (np.arange(nx) + 0.5), y1 - spacing * (np.arange(ny) + 0.5))
    found = []
    for node in scenery.nodes:
        for part in node.parts:
            if part.material not in photographed or part.uvs is None:
                continue
            p = glb.from_gltf(part.positions)
            # The photograph is laid flat over its mesh: uv is a linear function of east and north.
            design = np.stack([p[:, 0], p[:, 1], np.ones(len(p))], -1).astype(np.float64)
            fit, *_ = np.linalg.lstsq(design, part.uvs.astype(np.float64), rcond=None)
            image = cv2.imdecode(np.frombuffer(scenery.images[scenery.materials[part.material].image][1], np.uint8), cv2.IMREAD_COLOR)
            found.append((image.shape[1] / np.ptp(p[:, 0]), fit, image, (p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max())))
    color = np.zeros((ny, nx, 3), np.float32)
    known = np.zeros((ny, nx), bool)
    for _, fit, image, (west, east, south, north) in sorted(found, key=lambda f: f[0]):
        uv = np.stack([gx, gy, np.ones_like(gx)], -1) @ fit
        inside = (gx >= west) & (gx <= east) & (gy >= south) & (gy <= north)
        sampled = cv2.remap(image, (uv[..., 0] * image.shape[1] - 0.5).astype(np.float32), (uv[..., 1] * image.shape[0] - 0.5).astype(np.float32), cv2.INTER_LINEAR)
        color[inside] = sampled[inside][:, ::-1]
        known |= inside
    return color, known
