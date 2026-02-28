# parser.py

import numpy as np
from collections import deque


class ARCObject:
    """
    Represents a single object in ARC grid.
    """

    def __init__(self, color, coords):
        self.color = int(color)
        self.coords = coords  # list of (r, c)
        self.size = len(coords)

        rows = [r for r, c in coords]
        cols = [c for r, c in coords]

        self.min_r = min(rows)
        self.max_r = max(rows)
        self.min_c = min(cols)
        self.max_c = max(cols)

        self.height = self.max_r - self.min_r + 1
        self.width = self.max_c - self.min_c + 1

        self.centroid = (
            sum(rows) / self.size,
            sum(cols) / self.size
        )

    def to_dict(self):
        return {
            "color": self.color,
            "coords": self.coords,
            "size": self.size,
            "bbox": (
                self.min_r,
                self.min_c,
                self.max_r,
                self.max_c
            ),
            "centroid": self.centroid,
            "height": self.height,
            "width": self.width
        }


# 4-connectivity directions
DIRS = [(1,0),(-1,0),(0,1),(0,-1)]


def extract_objects(grid):
    """
    Extract connected components (objects) from ARC grid.

    grid: np.ndarray (H, W)

    returns: list of ARCObject
    """

    H, W = grid.shape
    visited = np.zeros_like(grid, dtype=bool)

    objects = []

    for r in range(H):
        for c in range(W):

            color = grid[r, c]

            if color == 0:
                continue

            if visited[r, c]:
                continue

            coords = []

            queue = deque()
            queue.append((r, c))
            visited[r, c] = True

            while queue:

                cr, cc = queue.popleft()

                coords.append((cr, cc))

                for dr, dc in DIRS:

                    nr = cr + dr
                    nc = cc + dc

                    if (
                        0 <= nr < H
                        and 0 <= nc < W
                        and not visited[nr, nc]
                        and grid[nr, nc] == color
                    ):

                        visited[nr, nc] = True
                        queue.append((nr, nc))

            objects.append(ARCObject(color, coords))

    return objects


def get_objects(grid):
    """
    Main API used by training loop.

    Returns list of dict objects.
    """

    objs = extract_objects(grid)

    return [o.to_dict() for o in objs]


# ---------- GRAPH CONSTRUCTION ----------

def objects_adj_matrix(objects):
    """
    Build adjacency matrix based on spatial proximity.

    adjacency if bounding boxes touch or overlap
    """

    n = len(objects)

    if n == 0:
        return np.zeros((1,1), dtype=np.float32)

    adj = np.zeros((n, n), dtype=np.float32)

    for i in range(n):

        a = objects[i]

        for j in range(i+1, n):

            b = objects[j]

            touching = not (
                a["max_r"] < b["min_r"] - 1
                or b["max_r"] < a["min_r"] - 1
                or a["max_c"] < b["min_c"] - 1
                or b["max_c"] < a["min_c"] - 1
            )

            if touching:
                adj[i, j] = 1
                adj[j, i] = 1

    return adj


def grid_to_graph(grid):
    """
    Convert grid to graph representation.

    returns:
        node_features (N, F)
        adjacency (N, N)
    """

    objects = get_objects(grid)

    if len(objects) == 0:

        return (
            np.zeros((1, 8), dtype=np.float32),
            np.zeros((1,1), dtype=np.float32)
        )

    features = []

    for obj in objects:

        color = obj["color"]
        size = obj["size"]
        centroid_r, centroid_c = obj["centroid"]

        feature = [
            color,
            size,
            centroid_r,
            centroid_c,
            obj["height"],
            obj["width"],
            obj["bbox"][0],
            obj["bbox"][1]
        ]

        features.append(feature)

    features = np.array(features, dtype=np.float32)

    adj = objects_adj_matrix(objects)

    return features, adj