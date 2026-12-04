from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .asg_hmarl_tools import BaseHighLevelPolicy
from .com_utils import (
    SectorMapping,
    _call_low_level_agent,
    _sanitize_prob_vector,
    _to_sector_env_state,
    softmax_np,
    softmax_torch,
)

class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_sizes: Sequence[int], act=nn.Tanh):
        super().__init__()
        layers: List[nn.Module] = []
        last = in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(last, int(h)), 
                       act()]
            last = int(h)
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MADDPGActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.net = MLP(obs_dim, act_dim, hidden_sizes)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # 输出 logits；外部用 softmax 映射到 sector 内部股票权重。
        return self.net(obs)

class MAACAttentionCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dims: Sequence[int],
        hidden_sizes: Sequence[int],
        embed_dim: int,
        attn_dim: int,
        num_heads: int = 1,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dims = [int(act_dim) for act_dim in act_dims]
        self.num_agents = len(self.act_dims)
        self.embed_dim = int(embed_dim)
        self.attn_dim = int(attn_dim)
        self.num_heads = max(int(num_heads), 1)

        if self.num_agents <= 0:
            raise ValueError("MAACAttentionCritic requires at least one agent")
        if self.attn_dim <= 0:
            raise ValueError(f"attn_dim must be positive, got {self.attn_dim}")
        if self.attn_dim % self.num_heads != 0:
            raise ValueError(
                f"critic_attn_dim ({self.attn_dim}) must be divisible by "
                f"critic_attn_heads ({self.num_heads})"
            )

        self.head_dim = self.attn_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.obs_encoder = MLP(self.obs_dim, self.embed_dim, hidden_sizes, act=nn.Tanh)
        self.sa_encoders = nn.ModuleList(
            [
                MLP(self.obs_dim + int(act_dim), self.embed_dim, hidden_sizes, act=nn.Tanh)
                for act_dim in self.act_dims
            ]
        )
        self.query_proj = nn.Linear(self.embed_dim, self.attn_dim)
        self.key_proj = nn.Linear(self.embed_dim, self.attn_dim)
        self.value_proj = nn.Linear(self.embed_dim, self.attn_dim)
        critic_input_dim = self.embed_dim * 2 + self.attn_dim
        self.q_heads = nn.ModuleList(
            [MLP(critic_input_dim, 1, hidden_sizes, act=nn.Tanh) for _ in range(self.num_agents)]
        )
        self.register_buffer("self_mask", torch.eye(self.num_agents, dtype=torch.bool))

    def _encode_inputs(
        self,
        obs_list: Sequence[torch.Tensor],
        act_list: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(obs_list) != self.num_agents or len(act_list) != self.num_agents:
            raise ValueError("MAACAttentionCritic.forward: obs_list/act_list length mismatch")

        obs_embed_list: List[torch.Tensor] = []
        sa_embed_list: List[torch.Tensor] = []
        query_list: List[torch.Tensor] = []
        key_list: List[torch.Tensor] = []
        value_list: List[torch.Tensor] = []

        for i in range(self.num_agents):
            obs_i = obs_list[i]
            act_i = act_list[i]
            obs_embed_i = self.obs_encoder(obs_i)
            sa_embed_i = self.sa_encoders[i](torch.cat([obs_i, act_i], dim=-1))
            obs_embed_list.append(obs_embed_i)
            sa_embed_list.append(sa_embed_i)
            query_list.append(
                self.query_proj(obs_embed_i).view(obs_i.shape[0], self.num_heads, self.head_dim)
            )
            key_list.append(
                self.key_proj(sa_embed_i).view(obs_i.shape[0], self.num_heads, self.head_dim)
            )
            value_list.append(
                self.value_proj(sa_embed_i).view(obs_i.shape[0], self.num_heads, self.head_dim)
            )

        obs_embed = torch.stack(obs_embed_list, dim=1)
        sa_embed = torch.stack(sa_embed_list, dim=1)
        queries = torch.stack(query_list, dim=1)
        keys = torch.stack(key_list, dim=1)
        values = torch.stack(value_list, dim=1)
        return obs_embed, sa_embed, queries, keys, values

    def _build_contexts(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        batch_size = queries.shape[0]
        if self.num_agents == 1:
            return values.new_zeros((batch_size, 1, self.attn_dim))

        contexts: List[torch.Tensor] = []
        for i in range(self.num_agents):
            q_i = queries[:, i].unsqueeze(1)  # (B, 1, H, D)
            scores = torch.sum(q_i * keys, dim=-1) * self.scale  # (B, M, H)
            scores = scores.permute(0, 2, 1)  # (B, H, M)
            scores = scores.masked_fill(
                self.self_mask[i].view(1, 1, self.num_agents),
                float("-inf"),
            )
            weights = softmax_torch(scores, axis=-1)  # (B, H, M)
            context_i = torch.einsum("bhm,bmhd->bhd", weights, values).reshape(batch_size, self.attn_dim)
            contexts.append(context_i)
        return torch.stack(contexts, dim=1)

    def forward(self, obs_list: Sequence[torch.Tensor], act_list: Sequence[torch.Tensor]) -> torch.Tensor:
        obs_embed, sa_embed, queries, keys, values = self._encode_inputs(obs_list, act_list)
        contexts = self._build_contexts(queries, keys, values)

        q_values: List[torch.Tensor] = []
        for i in range(self.num_agents):
            critic_input = torch.cat([obs_embed[:, i], sa_embed[:, i], contexts[:, i]], dim=-1)
            q_values.append(self.q_heads[i](critic_input).squeeze(-1))
        return torch.stack(q_values, dim=-1)



class FinAttentionCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dims: Sequence[int],
        hidden_sizes: Sequence[int],
        embed_dim: int,
        attn_dim: int,
        num_heads: int = 1,
        num_total_sectors: Optional[int] = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dims = [int(act_dim) for act_dim in act_dims]
        self.num_agents = len(self.act_dims)
        self.num_total_sectors = (
            int(num_total_sectors) if num_total_sectors is not None else self.num_agents
        )
        self.embed_dim = int(embed_dim)
        self.attn_dim = int(attn_dim)
        self.num_heads = max(int(num_heads), 1)

        if self.num_agents <= 0:
            raise ValueError("FInAttentionCritic requires at least one agent")
        if self.num_total_sectors < self.num_agents:
            raise ValueError(
                f"num_total_sectors ({self.num_total_sectors}) must be >= num_agents ({self.num_agents})"
            )
        if self.attn_dim <= 0:
            raise ValueError(f"attn_dim must be positive, got {self.attn_dim}")
        if self.attn_dim % self.num_heads != 0:
            raise ValueError(
                f"critic_attn_dim ({self.attn_dim}) must be divisible by "
                f"critic_attn_heads ({self.num_heads})"
            )

        self.max_sector_stocks = max(self.act_dims)
        if self.max_sector_stocks <= 0:
            raise ValueError("FinAttentionCritic requires positive action dimensions")
        self.context_dim = self.num_total_sectors * 2 + 1
        self.base_sector_obs_dim = self.obs_dim - self.context_dim
        if self.base_sector_obs_dim <= 2:
            raise ValueError(
                "obs_dim is too small to split into sector internal features and risk context"
            )
        per_stock_bundle, remainder = divmod(
            self.base_sector_obs_dim - 2,
            self.max_sector_stocks,
        )
        if remainder != 0 or per_stock_bundle < 2:
            raise ValueError(
                "obs_dim does not match expected sector-state layout "
                "[prices, tech, current_weights, sector_weight, cash_weight]"
            )
        self.tech_dim_per_stock = per_stock_bundle - 2
        self.sector_internal_dim = self.max_sector_stocks * (self.tech_dim_per_stock + 1)
        self.risk_dim = self.max_sector_stocks + 2 + self.context_dim

        self.head_dim = self.attn_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.sector_internal_encoder = MLP(
            self.sector_internal_dim, self.embed_dim, hidden_sizes
        )
        self.risk_encoder = MLP(self.risk_dim, self.embed_dim, hidden_sizes)
        self.sa_encoders = nn.ModuleList(
            [
                MLP(self.embed_dim * 2 + int(act_dim), self.embed_dim, hidden_sizes)
                for act_dim in self.act_dims
            ]
        )
        self.query_proj = nn.Linear(self.embed_dim, self.attn_dim)
        self.key_proj = nn.Linear(self.embed_dim, self.attn_dim)
        self.value_proj = nn.Linear(self.embed_dim, self.attn_dim)
        critic_input_dim = self.embed_dim + self.attn_dim
        self.q_heads = nn.ModuleList(
            [MLP(critic_input_dim, 1, hidden_sizes) for _ in range(self.num_agents)]
        )
        self.register_buffer("self_mask", torch.eye(self.num_agents, dtype=torch.bool))

    def _split_obs(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = obs.shape[0]
        base = obs[:, : self.base_sector_obs_dim]
        context = obs[:, self.base_sector_obs_dim :]

        offset = 0
        prices = base[:, offset : offset + self.max_sector_stocks]
        offset += self.max_sector_stocks

        tech_flat = base[:, offset : offset + self.max_sector_stocks * self.tech_dim_per_stock]
        offset += self.max_sector_stocks * self.tech_dim_per_stock

        current_weights = base[:, offset : offset + self.max_sector_stocks]
        offset += self.max_sector_stocks
        tail = base[:, offset : offset + 2]

        budgets = context[:, : self.num_total_sectors + 1]
        sector_id = context[:, self.num_total_sectors + 1 :]

        if self.tech_dim_per_stock > 0:
            tech = tech_flat.view(batch_size, self.max_sector_stocks, self.tech_dim_per_stock)
            tech_features = tech.reshape(batch_size, -1)
        else:
            tech_features = tech_flat.new_zeros((batch_size, 0))

        sector_internal = torch.cat([prices, tech_features], dim=-1)
        risk_info = torch.cat([current_weights, tail, budgets, sector_id], dim=-1)
        return sector_internal, risk_info

    def _encode_inputs(
        self,
        obs_list: Sequence[torch.Tensor],
        act_list: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(obs_list) != self.num_agents or len(act_list) != self.num_agents:
            raise ValueError("FInAttentionCritic.forward: obs_list/act_list length mismatch")

        sa_embed_list: List[torch.Tensor] = []
        query_list: List[torch.Tensor] = []
        key_list: List[torch.Tensor] = []
        value_list: List[torch.Tensor] = []

        for i in range(self.num_agents):
            obs_i = obs_list[i]
            act_i = act_list[i]
            sector_internal_i, risk_i = self._split_obs(obs_i)
            sector_embed_i = self.sector_internal_encoder(sector_internal_i)
            risk_embed_i = self.risk_encoder(risk_i)
            sa_embed_i = self.sa_encoders[i](torch.cat([sector_embed_i, risk_embed_i, act_i], dim=-1))
            sa_embed_list.append(sa_embed_i)
            query_list.append(
                self.query_proj(sa_embed_i).view(obs_i.shape[0], self.num_heads, self.head_dim)
            )
            key_list.append(
                self.key_proj(sa_embed_i).view(obs_i.shape[0], self.num_heads, self.head_dim)
            )
            value_list.append(
                self.value_proj(sa_embed_i).view(obs_i.shape[0], self.num_heads, self.head_dim)
            )

        sa_embed = torch.stack(sa_embed_list, dim=1)
        queries = torch.stack(query_list, dim=1)
        keys = torch.stack(key_list, dim=1)
        values = torch.stack(value_list, dim=1)
        return sa_embed, queries, keys, values

    def _build_contexts(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        batch_size = queries.shape[0]
        if self.num_agents == 1:
            return values.new_zeros((batch_size, 1, self.attn_dim))

        contexts: List[torch.Tensor] = []
        for i in range(self.num_agents):
            q_i = queries[:, i].unsqueeze(1)  # (B, 1, H, D)
            scores = torch.sum(q_i * keys, dim=-1) * self.scale  # (B, M, H)
            scores = scores.permute(0, 2, 1)  # (B, H, M)
            scores = scores.masked_fill(
                self.self_mask[i].view(1, 1, self.num_agents),
                float("-inf"),
            )
            weights = softmax_torch(scores, axis=-1)  # (B, H, M)
            context_i = torch.einsum("bhm,bmhd->bhd", weights, values).reshape(batch_size, self.attn_dim)
            contexts.append(context_i)
        return torch.stack(contexts, dim=1)

    def forward(self, obs_list: Sequence[torch.Tensor], act_list: Sequence[torch.Tensor]) -> torch.Tensor:
        sa_embed, queries, keys, values = self._encode_inputs(obs_list, act_list)
        contexts = self._build_contexts(queries, keys, values)

        q_values: List[torch.Tensor] = []
        for i in range(self.num_agents):
            critic_input = torch.cat([sa_embed[:, i], contexts[:, i]], dim=-1)
            q_values.append(self.q_heads[i](critic_input).squeeze(-1))
        return torch.stack(q_values, dim=-1)


class BasicMLPCritic(nn.Module):
    """不使用跨 agent 注意力的集中式 MLP critic。"""

    def __init__(
        self,
        obs_dim: int,
        act_dims: Sequence[int],
        hidden_sizes: Sequence[int],
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dims = [int(act_dim) for act_dim in act_dims]
        self.num_agents = len(self.act_dims)
        if self.num_agents <= 0:
            raise ValueError("BasicMLPCritic requires at least one agent")
        joint_input_dim = self.num_agents * self.obs_dim + int(sum(self.act_dims))
        self.q_net = MLP(joint_input_dim, self.num_agents, hidden_sizes)

    def forward(self, obs_list: Sequence[torch.Tensor], act_list: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(obs_list) != self.num_agents or len(act_list) != self.num_agents:
            raise ValueError("BasicMLPCritic.forward: obs_list/act_list length mismatch")
        joint_input = torch.cat([*obs_list, *act_list], dim=-1)
        return self.q_net(joint_input)


def _polyak_update(target: nn.Module, source: nn.Module, tau: float):
    with torch.no_grad():
        for p_t, p in zip(target.parameters(), source.parameters()):
            p_t.mul_(1.0 - tau).add_(tau * p)


@dataclass
class _ActorParamGroup:
    key: int
    name: str
    actor: MADDPGActor
    actor_targ: MADDPGActor
    actor_opt: optim.Optimizer
    agent_indices: List[int]


class SharedLowLevelPolicyBundle:
    """
    共享一套低层 actor/target/optimizer。

    actor 统一输出 `output_dim=max(act_dim_k)` 个 logits；
    每个 sector agent 只取自己需要的前 `act_dim` 个维度。
    """

    def __init__(
        self,
        obs_dim: int,
        output_dim: int,
        cfg,
    ):
        self.device = cfg.device
        self.output_dim = int(output_dim)
        if self.output_dim <= 0:
            raise ValueError(f"SharedLowLevelPolicyBundle.output_dim must be positive, got {self.output_dim}")

        self.actor = MADDPGActor(obs_dim, self.output_dim, cfg.hidden_sizes).to(self.device)
        self.actor_targ = MADDPGActor(obs_dim, self.output_dim, cfg.hidden_sizes).to(self.device)
        self.actor_targ.load_state_dict(self.actor.state_dict())
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)


class MADDPGSectorAgent:
    """
    单个 sector 的 MADDPG agent:
    - actor 输入本地 state（sector 级）；
    - 不持有 critic；共享集中式 Q 网络由 MADDPGSystem 统一维护。
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        cfg,
        shared_policy: Optional[SharedLowLevelPolicyBundle] = None,
    ):
        self.device = cfg.device
        self.act_dim = int(act_dim)
        self._policy_bundle = (
            shared_policy
            if shared_policy is not None
            else SharedLowLevelPolicyBundle(obs_dim=obs_dim, output_dim=self.act_dim, cfg=cfg)
        )
        if self._policy_bundle.output_dim < self.act_dim:
            raise ValueError(
                f"Shared policy output_dim={self._policy_bundle.output_dim} is smaller than act_dim={self.act_dim}"
            )

        self.actor = self._policy_bundle.actor
        self.actor_targ = self._policy_bundle.actor_targ
        self.actor_opt = self._policy_bundle.actor_opt
        self.expl_noise = float(cfg.expl_noise)

    @property
    def policy_group_key(self) -> int:
        return id(self._policy_bundle)

    @property
    def policy_output_dim(self) -> int:
        return int(self._policy_bundle.output_dim)

    def policy_logits(self, obs: torch.Tensor, target: bool = False) -> torch.Tensor:
        logits = (self.actor_targ if target else self.actor)(obs)
        return logits[..., : self.act_dim]

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, expl_noise: Optional[float] = None) -> np.ndarray:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        logits = self.policy_logits(obs, target=False).cpu().numpy().astype(np.float32)
        noise_scale = float(self.expl_noise if expl_noise is None else expl_noise)
        if noise_scale > 0:
            logits = logits + np.random.randn(*logits.shape).astype(np.float32) * noise_scale
        if expl_noise is None and self.expl_noise > 0:
            self.expl_noise *= 0.99
        return logits.astype(np.float32)

    @torch.no_grad()
    def act_det(self, obs_np: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        return self.policy_logits(obs, target=False).cpu().numpy().astype(np.float32)


class MultiAgentReplayBuffer:
    def __init__(self, obs_dim: int, act_dims: Sequence[int], size: int, device: str):
        self.device = device
        self.size = int(size)
        self.num_agents = len(act_dims)
        self.ptr = 0
        self.full = False

        self.obs = [np.zeros((self.size, obs_dim), dtype=np.float32) for _ in range(self.num_agents)]
        self.act = [np.zeros((self.size, int(act_dim)), dtype=np.float32) for act_dim in act_dims]
        self.rew = np.zeros((self.size, self.num_agents), dtype=np.float32)
        self.next_obs = [np.zeros((self.size, obs_dim), dtype=np.float32) for _ in range(self.num_agents)]
        self.done = np.zeros((self.size, 1), dtype=np.float32)

    def __len__(self) -> int:
        return self.size if self.full else self.ptr

    def store(
        self,
        obs_list: Sequence[np.ndarray],
        act_list: Sequence[np.ndarray],
        rew_list: Sequence[float],
        next_obs_list: Sequence[np.ndarray],
        done: float,
    ):
        if len(obs_list) != self.num_agents or len(act_list) != self.num_agents:
            raise ValueError("ReplayBuffer.store: obs_list/act_list length mismatch")
        if len(next_obs_list) != self.num_agents or len(rew_list) != self.num_agents:
            raise ValueError("ReplayBuffer.store: next_obs_list/rew_list length mismatch")

        idx = self.ptr
        for i in range(self.num_agents):
            self.obs[i][idx] = np.asarray(obs_list[i], dtype=np.float32)
            self.act[i][idx] = np.asarray(act_list[i], dtype=np.float32)
            self.next_obs[i][idx] = np.asarray(next_obs_list[i], dtype=np.float32)
            self.rew[idx, i] = float(rew_list[i])
        self.done[idx, 0] = float(done)

        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or (self.ptr == 0)

    def sample(self, batch_size: int) -> Dict[str, Any]:
        n = len(self)
        if n <= 0:
            raise ValueError("ReplayBuffer is empty")
        idx = np.random.randint(0, n, size=int(batch_size))
        return {
            "obs": [
                torch.as_tensor(self.obs[i][idx], dtype=torch.float32, device=self.device)
                for i in range(self.num_agents)
            ],
            "act": [
                torch.as_tensor(self.act[i][idx], dtype=torch.float32, device=self.device)
                for i in range(self.num_agents)
            ],
            "rew": torch.as_tensor(self.rew[idx], dtype=torch.float32, device=self.device),
            "next_obs": [
                torch.as_tensor(self.next_obs[i][idx], dtype=torch.float32, device=self.device)
                for i in range(self.num_agents)
            ],
            "done": torch.as_tensor(self.done[idx], dtype=torch.float32, device=self.device),
        }


class MADDPGSystem:
    def __init__(
        self,
        agents: Sequence[MADDPGSectorAgent],
        obs_dim: int,
        act_dims: Sequence[int],
        cfg,
    ):
        self.agents = list(agents)
        self.device = cfg.device
        self.num_agents = len(self.agents)
        self.obs_dim = int(obs_dim)
        self.act_dims = [int(act_dim) for act_dim in act_dims]
        critic_type = str(getattr(cfg, "low_level_critic_type", "attention")).strip().lower()
        if critic_type in {"attention", "attn", "maac", "fin_attention"}:
            self.critic_type = "attention"
            critic_cls = FinAttentionCritic
            critic_kwargs = {
                "obs_dim": self.obs_dim,
                "act_dims": self.act_dims,
                "hidden_sizes": cfg.hidden_sizes,
                "embed_dim": int(cfg.critic_embed_dim),
                "attn_dim": int(cfg.critic_attn_dim),
                "num_heads": int(cfg.critic_attn_heads),
                "num_total_sectors": int(getattr(cfg, "num_sectors", self.num_agents)),
            }
        elif critic_type in {"mlp", "basic_mlp"}:
            self.critic_type = "mlp"
            critic_cls = BasicMLPCritic
            critic_kwargs = {
                "obs_dim": self.obs_dim,
                "act_dims": self.act_dims,
                "hidden_sizes": cfg.hidden_sizes,
            }
        else:
            raise ValueError(f"Unsupported low_level_critic_type: {critic_type}")

        self.critic = critic_cls(**critic_kwargs).to(self.device)
        self.critic_targ = critic_cls(**critic_kwargs).to(self.device)
        self.critic_targ.load_state_dict(self.critic.state_dict())
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.update_step = 0
        self.actor_groups = self._build_actor_groups()

    def _build_actor_groups(self) -> List[_ActorParamGroup]:
        groups: Dict[int, _ActorParamGroup] = {}
        for idx, agent in enumerate(self.agents):
            key = int(agent.policy_group_key)
            group = groups.get(key)
            if group is None:
                group = _ActorParamGroup(
                    key=key,
                    name=f"policy_{len(groups)}",
                    actor=agent.actor,
                    actor_targ=agent.actor_targ,
                    actor_opt=agent.actor_opt,
                    agent_indices=[],
                )
                groups[key] = group
            group.agent_indices.append(idx)
        return list(groups.values())

    def update(self, replay: MultiAgentReplayBuffer, cfg, updates: int = 1) -> Dict[str, float]:
        if len(self.agents) == 0 or len(replay) < int(cfg.batch_size):
            return {"actor_loss": 0.0, "critic_loss": 0.0, "num_updates": 0}

        actor_losses: List[float] = []
        critic_losses: List[float] = []
        updates = max(int(updates), 1)
        actor_update_freq = max(int(cfg.actor_update_freq), 1)

        for _ in range(updates):
            batch = replay.sample(int(cfg.batch_size))
            obs_list = batch["obs"]
            act_list = batch["act"]
            rew = batch["rew"]  # (B, M)
            next_obs_list = batch["next_obs"]
            done = batch["done"]  # (B, 1)

            with torch.no_grad():
                next_actions = [
                    softmax_torch(agent.policy_logits(next_obs_list[i], target=True), axis=-1)
                    for i, agent in enumerate(self.agents)
                ]
                q_next = self.critic_targ(next_obs_list, next_actions)  # (B, M)
                y = rew + (1.0 - done) * float(cfg.gamma) * q_next  # (B, M)

            # 1) Shared critic update
            q = self.critic(obs_list, act_list)  # (B, M)
            loss_q = ((q - y) ** 2).mean()
            self.critic_opt.zero_grad()
            loss_q.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), float(cfg.max_grad_norm))
            self.critic_opt.step()
            critic_losses.append(float(loss_q.item()))

            # 2) Actor updates (delayed configurable)
            if (self.update_step % actor_update_freq) == 0:
                for p in self.critic.parameters():
                    p.requires_grad_(False)

                for group in self.actor_groups:
                    joint_pi_actions = []
                    group_agent_indices = set(group.agent_indices)
                    for j, agent_j in enumerate(self.agents):
                        a_j = softmax_torch(agent_j.policy_logits(obs_list[j], target=False), axis=-1)
                        if j not in group_agent_indices:
                            a_j = a_j.detach()
                        joint_pi_actions.append(a_j)
                    q_pi_all = self.critic(obs_list, joint_pi_actions)
                    loss_pi = -q_pi_all[:, group.agent_indices].mean()

                    group.actor_opt.zero_grad()
                    loss_pi.backward()
                    nn.utils.clip_grad_norm_(group.actor.parameters(), float(cfg.max_grad_norm))
                    group.actor_opt.step()
                    actor_losses.append(float(loss_pi.item()))

                for p in self.critic.parameters():
                    p.requires_grad_(True)

            # 3) Target networks
            for group in self.actor_groups:
                _polyak_update(group.actor_targ, group.actor, float(cfg.tau))
            _polyak_update(self.critic_targ, self.critic, float(cfg.tau))

            self.update_step += 1

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "num_updates": int(updates),
        }


def _snapshot_multi_agent_state_dicts(
    maddpg_list: List[Optional[MADDPGSectorAgent]],
    num_sectors: int,
    maddpg_system: Optional[MADDPGSystem] = None,
) -> dict:
    def _pack_policy(agent: MADDPGSectorAgent) -> dict:
        return {
            "output_dim": int(agent.policy_output_dim),
            "actor": copy.deepcopy(agent.actor.state_dict()),
            "actor_targ": copy.deepcopy(agent.actor_targ.state_dict()),
            "actor_opt": copy.deepcopy(agent.actor_opt.state_dict()),
        }

    policy_groups: Dict[int, str] = {}
    low_level_policies: Dict[str, dict] = {}
    sectors = {}
    for k in range(num_sectors):
        agent = maddpg_list[k]
        if agent is None:
            sectors[f"sector_{k}"] = None
            continue
        policy_key = int(agent.policy_group_key)
        policy_name = policy_groups.get(policy_key)
        if policy_name is None:
            policy_name = f"policy_{len(policy_groups)}"
            policy_groups[policy_key] = policy_name
            low_level_policies[policy_name] = _pack_policy(agent)
        sectors[f"sector_{k}"] = {
            "act_dim": int(agent.act_dim),
            "policy_group": policy_name,
        }

    out: dict = {
        "format": "lmarl_maddpg_fin_shared_q_v3",
        "sectors": sectors,
        "low_level_policies": low_level_policies,
    }
    if maddpg_system is not None:
        out["shared_q"] = {
            "critic_type": getattr(maddpg_system, "critic_type", "attention"),
            "critic": copy.deepcopy(maddpg_system.critic.state_dict()),
            "critic_targ": copy.deepcopy(maddpg_system.critic_targ.state_dict()),
            "critic_opt": copy.deepcopy(maddpg_system.critic_opt.state_dict()),
            "update_step": int(maddpg_system.update_step),
        }
    return out


def _load_multi_agent_state_dicts(
    maddpg_list: List[Optional[MADDPGSectorAgent]],
    state_dicts: dict,
    num_sectors: int,
    maddpg_system: Optional[MADDPGSystem] = None,
):
    def _load_policy(agent: MADDPGSectorAgent, packed: dict):
        if "actor" in packed:
            agent.actor.load_state_dict(packed["actor"])
        if "actor_targ" in packed:
            agent.actor_targ.load_state_dict(packed["actor_targ"])
        else:
            agent.actor_targ.load_state_dict(agent.actor.state_dict())
        if "actor_opt" in packed:
            agent.actor_opt.load_state_dict(packed["actor_opt"])

    sector_state_dicts = state_dicts.get("sectors", state_dicts) if isinstance(state_dicts, dict) else state_dicts
    low_level_policies = (
        state_dicts.get("low_level_policies")
        if isinstance(state_dicts, dict)
        else None
    )

    loaded_policy_groups: set[str] = set()
    if isinstance(sector_state_dicts, dict) and isinstance(low_level_policies, dict):
        for k in range(num_sectors):
            agent_k = maddpg_list[k]
            if agent_k is None:
                continue
            key = f"sector_{k}"
            packed = sector_state_dicts.get(key)
            if not isinstance(packed, dict):
                continue
            policy_name = packed.get("policy_group")
            if not isinstance(policy_name, str) or policy_name in loaded_policy_groups:
                continue
            policy_state = low_level_policies.get(policy_name)
            if not isinstance(policy_state, dict):
                continue
            _load_policy(agent_k, policy_state)
            loaded_policy_groups.add(policy_name)

    loaded_legacy_policy_keys: set[int] = set()
    active_policy_keys = {
        int(agent.policy_group_key)
        for agent in maddpg_list
        if agent is not None
    }
    shared_policy_enabled = len(active_policy_keys) < sum(agent is not None for agent in maddpg_list)
    legacy_shared_warning_emitted = False
    for k in range(num_sectors):
        agent_k = maddpg_list[k]
        if agent_k is None:
            continue
        if int(agent_k.policy_group_key) in loaded_legacy_policy_keys:
            continue
        key = f"sector_{k}"
        packed = sector_state_dicts.get(key)
        if packed is None:
            continue
        if not isinstance(packed, dict) or "actor" not in packed:
            continue
        if shared_policy_enabled and not legacy_shared_warning_emitted:
            print(
                "[_load_multi_agent_state_dicts] Loading legacy per-sector actors into shared low-level policy; "
                "only the first compatible sector policy of each shared group will be used."
            )
            legacy_shared_warning_emitted = True
        _load_policy(agent_k, packed)
        loaded_legacy_policy_keys.add(int(agent_k.policy_group_key))

    if maddpg_system is not None and isinstance(state_dicts, dict):
        shared_q = state_dicts.get("shared_q")
        if isinstance(shared_q, dict):
            saved_critic_type = str(
                shared_q.get("critic_type", getattr(maddpg_system, "critic_type", "attention"))
            ).strip().lower()
            current_critic_type = str(getattr(maddpg_system, "critic_type", saved_critic_type)).strip().lower()
            critic_type_matches = saved_critic_type == current_critic_type
            if not critic_type_matches:
                print(
                    "[_load_multi_agent_state_dicts] Skip incompatible critic state because "
                    f"saved critic_type={saved_critic_type} != current critic_type={current_critic_type}"
                )
            if critic_type_matches and "critic" in shared_q:
                try:
                    maddpg_system.critic.load_state_dict(shared_q["critic"])
                except RuntimeError as err:
                    print(f"[_load_multi_agent_state_dicts] Skip incompatible critic state: {err}")
            if critic_type_matches and "critic_targ" in shared_q:
                try:
                    maddpg_system.critic_targ.load_state_dict(shared_q["critic_targ"])
                except RuntimeError as err:
                    print(f"[_load_multi_agent_state_dicts] Skip incompatible critic_targ state: {err}")
                    maddpg_system.critic_targ.load_state_dict(maddpg_system.critic.state_dict())
            else:
                maddpg_system.critic_targ.load_state_dict(maddpg_system.critic.state_dict())
            if critic_type_matches and "critic_opt" in shared_q:
                try:
                    maddpg_system.critic_opt.load_state_dict(shared_q["critic_opt"])
                except ValueError as err:
                    print(f"[_load_multi_agent_state_dicts] Skip incompatible critic_opt state: {err}")
            if critic_type_matches:
                maddpg_system.update_step = int(shared_q.get("update_step", maddpg_system.update_step))
        else:
            # 兼容旧版无 shared_q checkpoint：用当前 critic 初始化 target。
            maddpg_system.critic_targ.load_state_dict(maddpg_system.critic.state_dict())


# ==================== LMARL Agent: 每个 sector 一个接口，可共享或独立底层 MADDPG ====================
class LMARLAgent:
    """
    多 agent 版 LMARL：
    - 高层输出 budgets: [cash, sector_0..sector_{K-1}]
    - 低层每个 sector 一个 MADDPG actor（或兼容接口的 agent），动作维度为该 sector 的股票数量。

    兼容性说明：
    - 历史代码将低层列表命名为 `ppo_list`；
    - 当前实现优先使用 `maddpg_list`，但仍接受 `ppo_list` 以兼容旧调用。
    """

    def __init__(
        self,
        maddpg_list: Optional[Sequence[Optional[Any]]] = None,
        high_level_policy: Optional[BaseHighLevelPolicy] = None,
        sector_mapping: Optional[SectorMapping] = None,
        device: str = "cpu",
        high_level_interval: int = 1,
        *,
        ppo_list: Optional[Sequence[Optional[Any]]] = None,
    ):
        if maddpg_list is None:
            maddpg_list = ppo_list
        elif ppo_list is not None and ppo_list is not maddpg_list:
            raise ValueError("Provide only one of maddpg_list or ppo_list")
        if maddpg_list is None:
            raise ValueError("maddpg_list is required (or pass legacy ppo_list)")
        if high_level_policy is None:
            raise ValueError("high_level_policy is required")
        if sector_mapping is None:
            raise ValueError("sector_mapping is required")

        self.high_level = high_level_policy
        self.mapping = sector_mapping
        self.device = device
        self.high_level_interval = max(int(high_level_interval), 1)

        self.num_stocks = int(self.mapping.stock_to_sector.shape[0])
        self.num_sectors = int(high_level_policy.num_sectors)
        if len(maddpg_list) != self.num_sectors:
            raise ValueError(
                f"maddpg_list length mismatch: expected {self.num_sectors}, got {len(maddpg_list)}"
            )
        if len(self.mapping.sector_to_indices) != self.num_sectors:
            raise ValueError(
                "sector_mapping.sector_to_indices length mismatch with num_sectors"
            )
        self.low_level_agents = list(maddpg_list)
        self.maddpg_list = self.low_level_agents
        # backward compatibility for old callers / training scripts
        self.ppo_list = self.low_level_agents

    def build_sector_state(
        self,
        env_state: Any,
        sector_budgets: np.ndarray,
        sector_id: int,
    ) -> np.ndarray:
        """
        s^L_{t,k} = [ s^{env}_{t,k}, b_t, one_hot(sector_id) ]。
        兼容旧版全局 env state，也兼容环境直接返回的 per-sector maddpg_state。
        """
        sector_env_state = _to_sector_env_state(env_state, sector_id, self.num_sectors)
        sector_one_hot = np.zeros(self.num_sectors, dtype=np.float32)
        sector_one_hot[sector_id] = 1.0
        return np.concatenate([sector_env_state, sector_budgets, sector_one_hot], axis=0).astype(np.float32)

    def get_sector_budgets(self, env, day: int, force_refresh: bool = False) -> np.ndarray:
        """
        读取高层 budgets。
        不再在 LMARLAgent 侧做缓存；当 `high_level_interval>1` 时，
        通过把 day 映射到 interval 的起始日来复用高层结果，
        具体的同 env / 同 day 缓存交给 high-level policy 自己处理。
        """
        day = int(day)
        query_day = day
        if force_refresh and hasattr(self.high_level, "clear_llm_budget_cache"):
            self.high_level.clear_llm_budget_cache(env)
        if not force_refresh and self.high_level_interval > 1:
            query_day = day - (day % self.high_level_interval)

        raw = self.high_level(env, query_day)
        budgets = _sanitize_prob_vector(raw, self.num_sectors + 1, cash_index=0)
        return np.asarray(budgets, dtype=np.float32).copy()

    def act(self, env, env_state: np.ndarray, deterministic: bool = False):
        """
        返回:
            weights_full: (N+1,)
            states_k: 长度 K，元素为 state 或 None
            actions_k: 长度 K，元素为动作向量或 None
            values_k: 长度 K，元素为 value 或 None
            logps_k: 长度 K，元素为 logp 或 None
            sector_budgets: (K+1,) 当前 high-level budgets
        """
        day = int(env.day)
        sector_budgets = self.get_sector_budgets(env, day)
        b_cash = float(sector_budgets[0])
        b_sectors = sector_budgets[1:]  # (K,)

        v_full = np.zeros(self.num_stocks, dtype=np.float32)
        states_k: List[Optional[np.ndarray]] = [None] * self.num_sectors
        actions_k: List[Optional[np.ndarray]] = [None] * self.num_sectors
        values_k: List[Optional[float]] = [None] * self.num_sectors
        logps_k: List[Optional[float]] = [None] * self.num_sectors

        for k in range(self.num_sectors):
            idx = self.mapping.sector_to_indices[k]
            agent_k = self.low_level_agents[k]
            if idx.size == 0 or agent_k is None:
                continue

            state_k = self.build_sector_state(env_state, sector_budgets, k)
            a_k, v_k, logp_k = _call_low_level_agent(agent_k, state_k, deterministic=deterministic)
            local_v = softmax_np(a_k).astype(np.float32)
            v_full[idx] = float(b_sectors[k]) * local_v

            states_k[k] = state_k
            actions_k[k] = a_k
            values_k[k] = float(v_k)
            logps_k[k] = float(logp_k)

        weights_full = np.zeros(self.num_stocks + 1, dtype=np.float32)
        weights_full[0] = b_cash
        weights_full[1:] = v_full
        weights_full = _sanitize_prob_vector(weights_full, self.num_stocks + 1, cash_index=0)

        return weights_full, states_k, actions_k, values_k, logps_k, sector_budgets

    def value_k(
        self,
        env_state: np.ndarray,
        sector_budgets: np.ndarray,
        sector_id: int,
    ) -> float:
        """
        计算 sector k 的状态价值（若低层 agent 支持）。
        - PPO 风格 agent：返回 state value；
        - MADDPG / DDPG 常见实现通常无 state-value 头，此时返回 0。
        """
        agent_k = self.low_level_agents[sector_id]
        idx = self.mapping.sector_to_indices[sector_id]
        if agent_k is None or idx.size == 0:
            return 0.0

        state_k = self.build_sector_state(env_state, sector_budgets, sector_id)
        if hasattr(agent_k, "value"):
            return float(agent_k.value(state_k))  # type: ignore[attr-defined]

        if hasattr(agent_k, "v"):
            v = agent_k.v(torch.as_tensor(state_k, dtype=torch.float32, device=self.device)).item()
            return float(v)

        return 0.0

__all__ = [
    "BasicMLPCritic",
    "LMARLAgent",
    "FinAttentionCritic",
    "MAACAttentionCritic",
    "MADDPGActor",
    "MADDPGSectorAgent",
    "MADDPGSystem",
    "MLP",
    "MultiAgentReplayBuffer",
    "SharedLowLevelPolicyBundle",
    "_load_multi_agent_state_dicts",
    "_snapshot_multi_agent_state_dicts",
]
