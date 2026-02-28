# train_loop.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from replay import ReplayBuffer
from model import DQN, save_checkpoint, load_checkpoint
from world_model import WorldModel, save_world, load_world
from gnn_encoder import objects_to_features, SimpleGNN
from parser import get_objects  # your parser. :contentReference[oaicite:4]{index=4}
from dsl import ACTION_MAP  # your DSL/action map. :contentReference[oaicite:5]{index=5}

# hyperparams (tune)
INPUT_DIM = 4096
LATENT = 128
N_ACTIONS = len(ACTION_MAP)  # ensure ACTION_MAP maps 0..n-1
BATCH = 32
GAMMA = 0.99
LR = 1e-4
INTRINSIC_SCALE = 0.1  # scales intrinsic reward contribution
UPDATE_EVERY = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dqn = DQN(input_dim=INPUT_DIM, n_actions=N_ACTIONS).to(device)
dqn_target = DQN(input_dim=INPUT_DIM, n_actions=N_ACTIONS).to(device)
dqn_target.load_state_dict(dqn.state_dict())
opt = optim.Adam(dqn.parameters(), lr=LR)

world = WorldModel(input_dim=INPUT_DIM, latent_dim=LATENT, n_actions=N_ACTIONS).to(device)
wopt = optim.Adam(world.parameters(), lr=LR)

replay = ReplayBuffer(capacity=200000)

# Simple GNN for object encoding (optional)
gnn = SimpleGNN(in_feat=3 + 10, hidden=64).to(device)  # 10 color channels assumed

mse = nn.MSELoss()


def preprocess_grid(grid):

    grid = np.array(grid, dtype=np.float32)

    # Handle all ARC formats:
    # (64,64)
    # (1,64,64)
    # (2,64,64)
    # (64,64,1)
    # (64,64,2)

    if grid.ndim == 3:

        # channel-first: (C,H,W)
        if grid.shape[0] <= 10:
            grid = grid[0]

        # channel-last: (H,W,C)
        else:
            grid = grid[:, :, 0]

    # Now guaranteed 2D
    H, W = grid.shape

    out = np.zeros((64, 64), dtype=np.float32)

    out[:H, :W] = grid

    return out.flatten() / 10.0

def select_action(state_vec, epsilon=0.1):
    # state_vec: numpy or torch
    if np.random.rand() < epsilon:
        return np.random.randint(0, N_ACTIONS)
    with torch.no_grad():
        s = torch.tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
        q = dqn(s)
        return int(q.argmax(dim=-1).item())

# training step
def train_step():
    if len(replay) < BATCH:
        return
    states, actions, rewards, next_states, dones = replay.sample(BATCH)
    states = states.to(device)
    actions = actions.to(device)
    rewards = rewards.to(device)
    next_states = next_states.to(device)
    dones = dones.to(device)

    # DQN target
    with torch.no_grad():
        q_next = dqn_target(next_states)
        q_next_max = q_next.max(dim=1, keepdim=True)[0]
        target = rewards + (1 - dones) * GAMMA * q_next_max

    q_vals = dqn(states).gather(1, actions)
    loss_q = mse(q_vals, target)

    opt.zero_grad()
    loss_q.backward()
    opt.step()

    # soft-update target
    for p, pt in zip(dqn.parameters(), dqn_target.parameters()):
        pt.data.mul_(0.995)
        pt.data.add_(0.005 * p.data)

    # world model update (predict next latent and reconstruct next_state)
    z, z_pred, recon = world(states, actions.squeeze(1).to(torch.long).to(device))
    z_next_true = world.encoder(next_states)
    loss_trans = mse(z_pred, z_next_true.detach())
    loss_recon = mse(recon, next_states)
    w_loss = loss_trans + 0.5 * loss_recon
    wopt.zero_grad()
    w_loss.backward()
    wopt.step()

def main_training_loop(env, num_episodes=2000, max_steps=200, epsilon_start=1.0, epsilon_final=0.1, epsilon_decay=1e-5):
    epsilon = epsilon_start
    step = 0
    for ep in range(num_episodes):
        obs = env.reset()
        grid = obs.frame if hasattr(obs, "frame") else obs.image
        state_vec = preprocess_grid(grid)
        done = False
        total_reward = 0.0
        for t in range(max_steps):
            action_idx = select_action(state_vec, epsilon=epsilon)
            # map to environment-level actions using DSL
            actions_to_execute = ACTION_MAP[action_idx](steps=1)
            # execute first action and get obs_result
            obs = env.step(actions_to_execute[0])
            next_grid = obs.frame if hasattr(obs, "frame") else obs.image
            next_state_vec = preprocess_grid(next_grid)

            # compute intrinsic reward from world model
            with torch.no_grad():
                s = torch.tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
                ns = torch.tensor(next_state_vec, dtype=torch.float32, device=device).unsqueeze(0)
                a = torch.tensor([action_idx], dtype=torch.long, device=device)
                intrinsic = world.intrinsic_reward(s, ns, a).cpu().numpy()[0]
            reward = getattr(obs, "reward", 0.0)
            combined_reward = reward + INTRINSIC_SCALE * intrinsic

            done_flag = getattr(obs, "state", "NOT_FINISHED") != "NOT_FINISHED"
            replay.add(state_vec, action_idx, float(combined_reward), next_state_vec, float(done_flag))
            total_reward += combined_reward
            state_vec = next_state_vec

            # optional: parse objects and compute GNN embedding for logging or to augment state
            try:
                objs = get_objects(next_grid)  # from your parser. :contentReference[oaicite:6]{index=6}
                feats, adj = objects_to_features(objs)
                feats_t = torch.tensor(feats, dtype=torch.float32, device=device)
                adj_t = torch.tensor(adj, dtype=torch.float32, device=device)
                graph_emb = gnn(feats_t, adj_t)  # (hidden,)
                # you can concatenate graph_emb to DQN input (requires DQN architecture change)
            except Exception:
                pass

            step += 1
            # training
            if step % UPDATE_EVERY == 0:
                train_step()

            epsilon = max(epsilon_final, epsilon - epsilon_decay)

            if done_flag:
                break

        # episode end: save checkpoints periodically
        if ep % 10 == 0:
            save_checkpoint(dqn, opt, path=f"arc_model_ep{ep}.pth", meta={"episode": ep})
            save_world(world, wopt, path=f"world_model_ep{ep}.pth")
        print(f"Episode {ep} reward: {total_reward:.3f}, epsilon: {epsilon:.3f}")