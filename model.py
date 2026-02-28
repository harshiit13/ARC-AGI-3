# model.py
import torch
import torch.nn as nn
import os

class DQN(nn.Module):
    def __init__(self, input_dim=4096, n_actions=2, hidden_dims=(1024, 512, 256)):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            prev = h
        layers.append(nn.Linear(prev, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # expect x: (batch, 4096)
        return self.net(x)

def save_checkpoint(model, optimizer, path="arc_model.pth", meta=None):
    state = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "meta": meta
    }
    torch.save(state, path)

def load_checkpoint(model, optimizer=None, path="arc_model.pth", map_location=None):
    if not os.path.exists(path):
        return model, optimizer, None
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return model, optimizer, ckpt.get("meta")