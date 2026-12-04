# ppo_gaussian.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from dataclasses import dataclass
from typing import List, Tuple, Optional

class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden=(256, 256), act=nn.Tanh):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), act()]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden=(256, 256)):
        super().__init__()
        self.net = MLP(state_dim, action_dim, hidden, act=nn.Tanh)
    def forward(self, s: torch.Tensor) -> torch.Tensor:
        # Unbounded logits; env softmax is stable
        return self.net(s)


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden=(256, 256), device='cpu'):
        super().__init__()
        self.q = MLP(state_dim + action_dim, 1, hidden, act=nn.Tanh)
        self.device = device

    def forward(self, s, a) -> torch.Tensor:
        if isinstance(s, np.ndarray):
            s = torch.tensor(s, dtype=torch.float32, device=self.device)
            a = torch.tensor(a, dtype=torch.float32, device=self.device)
        x = torch.cat([s, a], dim=-1)
        return self.q(x).squeeze(-1)


class ReplayBuffer:
    def __init__(self, state_dim: int, action_dim: int, size: int, device: str):
        self.device = device
        self.size = int(size)
        self.ptr = 0
        self.full = False
        self.s = np.zeros((self.size, state_dim), dtype=np.float32)
        self.a = np.zeros((self.size, action_dim), dtype=np.float32)
        self.r = np.zeros((self.size,), dtype=np.float32)
        self.s2 = np.zeros((self.size, state_dim), dtype=np.float32)
        self.d = np.zeros((self.size,), dtype=np.float32)  # done as float in {0,1}
    def store(self, s, a, r, s2, d):
        idx = self.ptr
        self.s[idx] = s
        self.a[idx] = a
        self.r[idx] = r
        self.s2[idx] = s2
        self.d[idx] = d
        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or (self.ptr == 0)
    def __len__(self):
        return self.size if self.full else self.ptr
    def sample(self, batch_size: int):
        n = len(self)
        idx = np.random.randint(0, n, size=batch_size)
        s  = torch.as_tensor(self.s[idx],  dtype=torch.float32, device=self.device)
        a  = torch.as_tensor(self.a[idx],  dtype=torch.float32, device=self.device)
        r  = torch.as_tensor(self.r[idx],  dtype=torch.float32, device=self.device)
        s2 = torch.as_tensor(self.s2[idx], dtype=torch.float32, device=self.device)
        d  = torch.as_tensor(self.d[idx],  dtype=torch.float32, device=self.device)
        return s, a, r, s2, d


class OUNoise:
    def __init__(self, action_dim: int, mu=0.0, theta=0.15, sigma=0.2):
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(self.action_dim) * self.mu
    def reset(self):
        self.state = np.ones(self.action_dim) * self.mu
    def sample(self):
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.action_dim)
        self.state = self.state + dx
        return self.state


class DDPG:
    def __init__(self, state_dim: int, action_dim: int, cfg):
        self.device = cfg.device
        self.actor = Actor(state_dim, action_dim, cfg.hidden).to(self.device)
        self.actor_targ = Actor(state_dim, action_dim, cfg.hidden).to(self.device)
        self.critic = Critic(state_dim, action_dim, cfg.hidden, self.device).to(self.device)
        self.critic_targ = Critic(state_dim, action_dim, cfg.hidden, self.device).to(self.device)
        self.actor_targ.load_state_dict(self.actor.state_dict())
        self.critic_targ.load_state_dict(self.critic.state_dict())

        self.pi_opt = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.q_opt  = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.gamma = cfg.gamma
        self.tau = cfg.tau
        self.grad_clip = cfg.grad_clip
        self.actor_update_freq = cfg.actor_update_freq

    @torch.no_grad()
    def act(self, s: np.ndarray, noise: Optional[np.ndarray] = None) -> np.ndarray:
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        a = self.actor(s_t).cpu().numpy()
        if noise is not None:
            a = a + noise

        def softmax(x, axis=-1):
            x = np.asarray(x)
            e_x = np.exp(x)# - np.max(x, axis=axis, keepdims=True))  # for numerical stability
            return e_x / np.sum(e_x, axis=axis, keepdims=True)

        return softmax(a, -1)

    @torch.no_grad()
    def act_det(self, s: np.ndarray) -> np.ndarray:
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        return self.actor(s_t).softmax(-1).cpu().numpy()

    def update(self, buf: ReplayBuffer, cfg, updates: int = 1):
        for t in range(updates):
            s, a, r, s2, d = buf.sample(cfg.batch_size)
            with torch.no_grad():
                a2 = self.actor_targ(s2)
                q_target = self.critic_targ(s2, a2)
                y = r + (1.0 - d) * cfg.gamma * q_target
            q = self.critic(s, a)
            loss_q = ((q - y) ** 2).mean()
            self.q_opt.zero_grad()
            loss_q.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip)
            self.q_opt.step()

            # Delayed actor update not necessary for DDPG; kept configurable
            #@print(t, cfg.actor_update_freq)
            if (t % cfg.actor_update_freq) == 0:
                a_pi = self.actor(s)
                loss_pi = -self.critic(s, a_pi).mean()
                self.pi_opt.zero_grad()
                loss_pi.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_clip)
                self.pi_opt.step()

                # Polyak update targets
                with torch.no_grad():
                    for p_t, p in zip(self.actor_targ.parameters(), self.actor.parameters()):
                        p_t.mul_(1.0 - cfg.tau).add_(cfg.tau * p)
                    for p_t, p in zip(self.critic_targ.parameters(), self.critic.parameters()):
                        p_t.mul_(1.0 - cfg.tau).add_(cfg.tau * p)
        return float(loss_pi.item()), float(loss_q.item())
