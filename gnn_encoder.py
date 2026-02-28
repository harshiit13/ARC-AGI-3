# gnn_encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def objects_to_features(obj_list, max_color_id=10):
    """
    Convert list of objects (parser.get_objects output) into node features.
    Each object dict expected to have 'coords' (list of (r,c)), 'color' (int), optionally 'bbox'.
    Returns:
      features: (n_nodes, feat_dim) numpy array
      adj: (n_nodes, n_nodes) adjacency matrix (0/1)
    """
    nodes = []
    bboxes = []
    for obj in obj_list:
        coords = obj.get("coords", [])
        color = int(obj.get("color", 0))
        coords_arr = np.array(coords) if len(coords) > 0 else np.zeros((1,2))
        size = coords_arr.shape[0]
        centroid = coords_arr.mean(axis=0) if size>0 else np.array([0.0,0.0])
        # bounding box
        minr = int(coords_arr[:,0].min()) if size>0 else 0
        minc = int(coords_arr[:,1].min()) if size>0 else 0
        maxr = int(coords_arr[:,0].max()) if size>0 else 0
        maxc = int(coords_arr[:,1].max()) if size>0 else 0
        bboxes.append((minr, minc, maxr, maxc))
        # color one-hot limited to max_color_id
        color_oh = np.zeros(max_color_id, dtype=np.float32)
        if 0 <= color < max_color_id:
            color_oh[color] = 1.0
        feat = np.concatenate([
            np.array([size, centroid[0], centroid[1]], dtype=np.float32),
            color_oh
        ])
        nodes.append(feat)
    if len(nodes) == 0:
        # empty graph → return a single zero node
        return np.zeros((1, 3 + max_color_id), dtype=np.float32), np.zeros((1,1), dtype=np.float32)

    features = np.stack(nodes, axis=0)  # (n, feat_dim)
    n = features.shape[0]
    adj = np.zeros((n, n), dtype=np.float32)
    # adjacency by bbox-touch or proximity
    for i in range(n):
        minri, minci, maxri, maxci = bboxes[i]
        for j in range(i+1, n):
            minrj, mincj, maxrj, maxcj = bboxes[j]
            touch = not (maxri < minrj-1 or maxrj < minri-1 or maxci < mincj-1 or maxcj < minci-1)
            if touch:
                adj[i, j] = 1.0
                adj[j, i] = 1.0
    return features, adj

class SimpleGNN(nn.Module):
    def __init__(self, in_feat, hidden=64, n_steps=2):
        super().__init__()
        self.node_mlp = nn.Sequential(nn.Linear(in_feat, hidden), nn.ReLU())
        self.msg_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU())
        self.update_mlp = nn.Sequential(nn.Linear(hidden*2, hidden), nn.ReLU())
        self.n_steps = n_steps

    def forward(self, node_feats, adj):
        """
        node_feats: tensor (n_nodes, in_feat)
        adj: tensor (n_nodes, n_nodes) (0/1)
        returns graph_embedding (hidden,)
        """
        h = self.node_mlp(node_feats)  # (n, hidden)
        for _ in range(self.n_steps):
            # message: sum of neighbors' embeddings
            m = torch.matmul(adj, h)  # (n, hidden)
            m = self.msg_mlp(m)
            h = self.update_mlp(torch.cat([h, m], dim=-1))
        # graph embedding: mean of node embeddings
        g = h.mean(dim=0)
        return g  # (hidden,)