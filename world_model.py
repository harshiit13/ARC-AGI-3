# world_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, input_dim=4096, hidden=512, latent=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, latent)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        z = self.fc2(h)
        return z  # latent vector (not probabilistic here for simplicity)

class TransitionModel(nn.Module):
    def __init__(self, latent_dim=128, n_actions=10, hidden=256):
        super().__init__()
        self.action_emb = nn.Embedding(n_actions, hidden)
        self.fc1 = nn.Linear(latent_dim + hidden, hidden)
        self.fc2 = nn.Linear(hidden, latent_dim)

    def forward(self, z, action):
        # z: (batch, latent_dim), action: (batch,) int
        a = self.action_emb(action)
        h = torch.cat([z, a], dim=-1)
        h = F.relu(self.fc1(h))
        z_next_pred = self.fc2(h)
        return z_next_pred

class Decoder(nn.Module):
    def __init__(self, latent_dim=128, hidden=512, output_dim=4096):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden)
        self.fc2 = nn.Linear(hidden, output_dim)

    def forward(self, z):
        h = F.relu(self.fc1(z))
        out = torch.sigmoid(self.fc2(h))  # predict pixel intensities in [0,1]
        return out

class WorldModel(nn.Module):
    def __init__(self, input_dim=4096, latent_dim=128, n_actions=10):
        super().__init__()
        self.encoder = Encoder(input_dim=input_dim, latent=latent_dim)
        self.trans = TransitionModel(latent_dim=latent_dim, n_actions=n_actions)
        self.decoder = Decoder(latent_dim=latent_dim, output_dim=input_dim)

    def forward(self, state, action):
        z = self.encoder(state)
        z_pred = self.trans(z, action)
        state_recon = self.decoder(z_pred)
        return z, z_pred, state_recon

    def intrinsic_reward(self, state, next_state, action, reduction='mean'):
        """
        Compute prediction error in latent space between predicted next latent and actual next latent.
        Return scalar intrinsic reward.
        """
        with torch.no_grad():
            z = self.encoder(state)
            z_next_pred = self.trans(z, action)
            z_next_true = self.encoder(next_state)
            # MSE error per sample
            mse = F.mse_loss(z_next_pred, z_next_true, reduction='none').mean(dim=1)  # (batch,)
        return mse  # (batch,) intrinsic reward

# helper save/load
def save_world(wnet, optim, path="world_model.pth"):
    torch.save({"model": wnet.state_dict(), "optim": optim.state_dict() if optim else None}, path)

def load_world(wnet, optim=None, path="world_model.pth", map_location=None):
    import os
    if not os.path.exists(path): return wnet, optim
    ckpt = torch.load(path, map_location=map_location)
    wnet.load_state_dict(ckpt["model"])
    if optim is not None and ckpt.get("optim") is not None:
        optim.load_state_dict(ckpt["optim"])
    return wnet, optim