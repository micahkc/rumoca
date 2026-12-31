"""A surveyed patch of ground as the tables `RumocaTerrain` reads.

This is data preparation: it lays the fetched rasters out so a kernel can index them with
integer arithmetic alone. What a ray sees is decided in `modelica/RumocaTerrain.mo`.

    ground = terrain.load("scenes/purdue_apron.world.toml")
    ground.tables()      heights, summits, photo (each [n, 1])
    ground.terrain       the 20 numbers that say where the ground lies and how the tables are laid out
"""
import os, sys, tomllib
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch

def atlas(level0, top, reduce, fill):
    """A pyramid in one table. Level 0 `[rows, cols, ...]`, padded to multiples of 2^top, fills the first rows of an
    atlas as wide as itself; level k lies in the rows below, from column width-2*width/2^k. Returns the flattened
    atlas, its width and the height of level 0."""
    step = 1 << top
    rows, cols = level0.shape[:2]
    tall, wide = -(-rows // step) * step, -(-cols // step) * step
    padded = fill(level0, tall - rows, wide - cols)
    sheet = np.zeros((tall + tall // 2, wide) + level0.shape[2:], dtype=level0.dtype)
    sheet[:tall] = padded
    level = padded
    for k in range(1, top + 1):
        level = reduce(level)
        left = wide - 2 * wide // (1 << k)
        sheet[tall:tall + level.shape[0], left:left + level.shape[1]] = level
    return sheet.reshape((-1,) + level0.shape[2:]), wide, tall

def blocks(level):
    rows, cols = level.shape[:2]
    return level.reshape((rows // 2, 2, cols // 2, 2) + level.shape[2:])

class Ground:
    def __init__(self, world, photo, surface, radiance=1.0, photo_top=8):
        """`photo[rows, cols, 3]` uint8 display-encoded, north row first; `surface[rows, cols]` metres up on cell corners,
        south row first. `radiance` is what a white texel stands for; the photograph is kept at `photo_top` halvings as well."""
        west, south, east, north = world["patch"]["bounds"]
        cell, texel = world["surface"]["spacing"], world["photo"]["texel"]
        self.bounds, self.cell, self.texel = (west, south, east, north), cell, texel
        self.surface = np.asarray(surface, dtype=np.float32)
        rows, cols = self.surface.shape
        nx, ny = cols - 1, rows - 1
        # The highest corner of each cell, then of each 2 x 2 block of the level below.
        h = self.surface
        highest = np.maximum(np.maximum(h[:-1, :-1], h[:-1, 1:]), np.maximum(h[1:, :-1], h[1:, 1:]))
        top = max(0, int(np.ceil(np.log2(max(nx, ny) / 8))))
        self.summits, wide, tall = atlas(highest, top, lambda level: blocks(level).max(axis=(1, 3)),
                                         lambda level, down, right: np.pad(level, ((0, down), (0, right)), constant_values=-1e6))
        # The photograph: levels are means in linear light, stored display-encoded like level 0.
        linear = lambda level: (level.astype(np.float32) / 255.0) ** 2.2
        encode = lambda level: np.clip(np.rint(255.0 * level ** (1 / 2.2)), 0, 255).astype(np.uint8)
        sheet, photo_wide, photo_tall = atlas(np.asarray(photo), photo_top, lambda level: encode(blocks(linear(level)).mean(axis=(1, 3))),
                                              lambda level, down, right: np.pad(level, ((0, down), (0, right), (0, 0)), mode="edge"))
        self.photo = (sheet[:, 0].astype(np.float32) + 256.0 * sheet[:, 1] + 65536.0 * sheet[:, 2])
        self.heights = self.surface.reshape(-1)
        self.terrain = np.array([west, south, cell, nx, ny, cols, wide, tall, top, float(h.min()), float(h.max()),
                                 west, north, texel, photo_wide, photo_tall, photo_top, radiance, 0, 0])
        assert max(wide * (tall + tall // 2), photo_wide, photo_tall) < 2 ** 31

    def tables(self):
        return dict(heights=self.heights[:, None], summits=self.summits[:, None], photo=self.photo[:, None])

    def sizes(self):
        return dict(nHeights=len(self.heights), nSummits=len(self.summits), nPhoto=len(self.photo))

    def elevation(self, east, north):
        """The ground's height at points, as the kernel's two triangles per cell give it."""
        west, south = self.bounds[:2]
        x, y = (np.asarray(east) - west) / self.cell, (np.asarray(north) - south) / self.cell
        rows, cols = self.surface.shape
        i, j = np.clip(np.floor(x).astype(int), 0, cols - 2), np.clip(np.floor(y).astype(int), 0, rows - 2)
        u, v = x - i, y - j
        a, b, c, d = self.surface[j, i], self.surface[j, i + 1], self.surface[j + 1, i], self.surface[j + 1, i + 1]
        return np.where(u + v <= 1, a + u * (b - a) + v * (c - a), d + (1 - u) * (c - d) + (1 - v) * (b - d))

def load(config, radiance=1.0):
    folder, world = fetch.fetch(config)
    return Ground(world, np.load(os.path.join(folder, "photo.npy"), mmap_mode="r"), np.load(os.path.join(folder, "surface.npy")), radiance), world
