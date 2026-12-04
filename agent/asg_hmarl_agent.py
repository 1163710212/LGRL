from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .asg_hmarl_teacher import AllocationScoreTeacher
from .asg_hmarl_tools import (
    SectorIndicatorConfig,
    build_high_level_state,
    sanitize_prob_vector,
    trailing_sector_return_vector,
    trailing_stock_return_vector,
)
from .lmrl_agent_maddpg import (
    BasicMLPCritic,
    FinAttentionCritic,
    MAACAttentionCritic,
    MADDPGActor,
    MADDPGSectorAgent,
    MLP,
    SharedLowLevelPolicyBundle,
    _load_multi_agent_state_dicts,
    _snapshot_multi_agent_state_dicts,
)
from .com_utils import _to_sector_env_state, softmax_np, softmax_torch


def _cfg_get(cfg: Any, names: Sequence[str], default: Any) -> Any:
    if cfg is None:
        return default
    for name in names:
        if hasattr(cfg, name):
            value = getattr(cfg, name)
            if value is not None:
                return value
    return default


def _polyak_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for p_t, p in zip(target.parameters(), source.parameters()):
            p_t.mul_(1.0 - float(tau)).add_(float(tau) * p)


def _kl_teacher_to_policy(teacher: torch.Tensor, policy: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    teacher = torch.clamp(teacher, min=eps)
    teacher = teacher / (teacher.sum(dim=-1, keepdim=True) + eps)
    policy = torch.clamp(policy, min=eps)
    policy = policy / (policy.sum(dim=-1, keepdim=True) + eps)
    return torch.sum(teacher * (torch.log(teacher) - torch.log(policy)), dim=-1)


@dataclass(frozen=True)
class GuidanceScheduleConfig:
    warmup_epochs: int = 50
    guided_epochs: int = 50
    total_epochs: int = 200
    high_alpha_init: float = 1.0
    high_alpha_final: float = 0.05
    low_alpha_init: float = 1.0
    low_alpha_final: float = 0.05
    high_adv_epsilon: float = 0.0
    low_adv_epsilon: float = 0.0
    high_expl_warmup: float = 0.10
    low_expl_warmup: float = 0.20
    high_expl_guided_final: float = 0.01
    low_expl_guided_final: float = 0.02
    high_expl_finetune_final: float = 0.005
    low_expl_finetune_final: float = 0.01
    exploration_decay: str = "cosine"


class GuidanceScheduler:
    def __init__(self, cfg: GuidanceScheduleConfig):
        self.cfg = cfg

    def _anneal(self, start: float, end: float, progress: float) -> float:
        progress = float(np.clip(progress, 0.0, 1.0))
        if str(self.cfg.exploration_decay).strip().lower() == "linear":
            factor = progress
        else:
            factor = 0.5 - 0.5 * np.cos(np.pi * progress)
        return float(start + (end - start) * factor)

    def weights(self, epoch: int) -> Dict[str, Any]:
        epoch_index = max(int(epoch), 1) - 1
        warmup = max(int(self.cfg.warmup_epochs), 0)
        guided = max(int(self.cfg.guided_epochs), 0)
        total = max(int(self.cfg.total_epochs), warmup + guided + 1)
        if epoch_index < warmup:
            return {
                "stage": "warmup",
                "rl_coef": 0.0,
                "high_alpha": float(self.cfg.high_alpha_init),
                "low_alpha": float(self.cfg.low_alpha_init),
                "use_gate": False,
                "low_budget_source": "teacher",
                "high_expl_noise": float(self.cfg.high_expl_warmup),
                "low_expl_noise": float(self.cfg.low_expl_warmup),
            }
        if guided > 0 and epoch_index < warmup + guided:
            progress = float(epoch_index - warmup) / float(max(guided - 1, 1))
            high_alpha = self.cfg.high_alpha_final + (self.cfg.high_alpha_init - self.cfg.high_alpha_final) * (1.0 - progress)
            low_alpha = self.cfg.low_alpha_final + (self.cfg.low_alpha_init - self.cfg.low_alpha_final) * (1.0 - progress)
            return {
                "stage": "guided",
                "rl_coef": 1.0,
                "high_alpha": float(max(high_alpha, self.cfg.high_alpha_final)),
                "low_alpha": float(max(low_alpha, self.cfg.low_alpha_final)),
                "use_gate": True,
                "low_budget_source": "policy",
                "high_expl_noise": self._anneal(
                    self.cfg.high_expl_warmup,
                    self.cfg.high_expl_guided_final,
                    progress,
                ),
                "low_expl_noise": self._anneal(
                    self.cfg.low_expl_warmup,
                    self.cfg.low_expl_guided_final,
                    progress,
                ),
            }
        finetune_epochs = max(total - warmup - guided, 1)
        finetune_index = max(epoch_index - warmup - guided, 0)
        finetune_progress = float(finetune_index) / float(max(finetune_epochs - 1, 1))
        high_start = float(self.cfg.high_expl_guided_final if guided > 0 else self.cfg.high_expl_warmup)
        low_start = float(self.cfg.low_expl_guided_final if guided > 0 else self.cfg.low_expl_warmup)
        return {
            "stage": "finetune",
            "rl_coef": 1.0,
            "high_alpha": 0.0,
            "low_alpha": 0.0,
            "use_gate": False,
            "low_budget_source": "policy",
            "high_expl_noise": self._anneal(
                high_start,
                self.cfg.high_expl_finetune_final,
                finetune_progress,
            ),
            "low_expl_noise": self._anneal(
                low_start,
                self.cfg.low_expl_finetune_final,
                finetune_progress,
            ),
        }


@dataclass(frozen=True)
class BudgetDDPGConfig:
    device: str = "cpu"
    hidden_sizes: Tuple[int, ...] = (128, 64)
    actor_lr: float = 2e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    tau: float = 5e-3
    batch_size: int = 512
    update_after: int = 1_000
    actor_update_freq: int = 2
    max_grad_norm: float = 0.5
    expl_noise: float = 0.1

    @classmethod
    def from_namespace(cls, cfg: Any) -> "BudgetDDPGConfig":
        hidden = _cfg_get(cfg, ("high_level_hidden", "hidden_sizes"), (128, 64))
        return cls(
            device=str(_cfg_get(cfg, ("high_level_device", "device"), "cpu")),
            hidden_sizes=tuple(int(x) for x in hidden),
            actor_lr=float(_cfg_get(cfg, ("high_level_actor_lr", "actor_lr"), 2e-4)),
            critic_lr=float(_cfg_get(cfg, ("high_level_critic_lr", "critic_lr"), 1e-3)),
            gamma=float(_cfg_get(cfg, ("high_level_gamma", "gamma"), 0.99)),
            tau=float(_cfg_get(cfg, ("high_level_tau", "tau"), 5e-3)),
            batch_size=int(_cfg_get(cfg, ("high_level_batch_size", "batch_size"), 512)),
            update_after=int(_cfg_get(cfg, ("high_level_update_after", "update_after"), 1_000)),
            actor_update_freq=int(_cfg_get(cfg, ("high_level_actor_update_freq", "actor_update_freq"), 2)),
            max_grad_norm=float(_cfg_get(cfg, ("high_level_grad_clip", "max_grad_norm"), 0.5)),
            expl_noise=float(_cfg_get(cfg, ("high_level_expl_noise", "expl_noise"), 0.1)),
        )


class BudgetActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.net = MLP(state_dim, action_dim, hidden_sizes)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class BudgetCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.q = MLP(state_dim + action_dim, 1, hidden_sizes)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.q(torch.cat([state, action], dim=-1)).squeeze(-1)


class GuidedBudgetReplayBuffer:
    def __init__(self, state_dim: int, action_dim: int, size: int, device: str):
        self.device = str(device)
        self.size = int(size)
        self.ptr = 0
        self.full = False
        self.state = np.zeros((self.size, int(state_dim)), dtype=np.float32)
        self.action = np.zeros((self.size, int(action_dim)), dtype=np.float32)
        self.reward = np.zeros((self.size,), dtype=np.float32)
        self.next_state = np.zeros((self.size, int(state_dim)), dtype=np.float32)
        self.done = np.zeros((self.size,), dtype=np.float32)
        self.teacher = np.zeros((self.size, int(action_dim)), dtype=np.float32)
        self.sector_returns = np.zeros((self.size, int(action_dim)), dtype=np.float32)

    def __len__(self) -> int:
        return self.size if self.full else self.ptr

    def store(
        self,
        *,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        teacher: np.ndarray,
        sector_returns: np.ndarray,
    ) -> None:
        idx = self.ptr
        self.state[idx] = np.asarray(state, dtype=np.float32).reshape(-1)
        self.action[idx] = np.asarray(action, dtype=np.float32).reshape(-1)
        self.reward[idx] = float(reward)
        self.next_state[idx] = np.asarray(next_state, dtype=np.float32).reshape(-1)
        self.done[idx] = float(done)
        self.teacher[idx] = np.asarray(teacher, dtype=np.float32).reshape(-1)
        self.sector_returns[idx] = np.asarray(sector_returns, dtype=np.float32).reshape(-1)
        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or (self.ptr == 0)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        n = len(self)
        if n <= 0:
            raise ValueError("GuidedBudgetReplayBuffer is empty")
        idx = np.random.randint(0, n, size=int(batch_size))
        return {
            "state": torch.as_tensor(self.state[idx], dtype=torch.float32, device=self.device),
            "action": torch.as_tensor(self.action[idx], dtype=torch.float32, device=self.device),
            "reward": torch.as_tensor(self.reward[idx], dtype=torch.float32, device=self.device),
            "next_state": torch.as_tensor(self.next_state[idx], dtype=torch.float32, device=self.device),
            "done": torch.as_tensor(self.done[idx], dtype=torch.float32, device=self.device),
            "teacher": torch.as_tensor(self.teacher[idx], dtype=torch.float32, device=self.device),
            "sector_returns": torch.as_tensor(self.sector_returns[idx], dtype=torch.float32, device=self.device),
        }


class GuidedBudgetDDPG:
    def __init__(self, state_dim: int, action_dim: int, cfg: BudgetDDPGConfig):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.cfg = cfg
        self.device = str(cfg.device)
        self.actor = BudgetActor(self.state_dim, self.action_dim, cfg.hidden_sizes).to(self.device)
        self.actor_targ = BudgetActor(self.state_dim, self.action_dim, cfg.hidden_sizes).to(self.device)
        self.critic = BudgetCritic(self.state_dim, self.action_dim, cfg.hidden_sizes).to(self.device)
        self.critic_targ = BudgetCritic(self.state_dim, self.action_dim, cfg.hidden_sizes).to(self.device)
        self.actor_targ.load_state_dict(self.actor.state_dict())
        self.critic_targ.load_state_dict(self.critic.state_dict())
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=float(cfg.actor_lr))
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=float(cfg.critic_lr))
        self.update_step = 0
        self.num_actor_updates = 0

    @staticmethod
    def _budget_from_logits(logits: torch.Tensor) -> torch.Tensor:
        return softmax_torch(logits, axis=-1)

    @torch.no_grad()
    def act(
        self,
        state: np.ndarray,
        *,
        deterministic: bool = False,
        expl_noise: Optional[float] = None,
    ) -> np.ndarray:
        s = torch.as_tensor(np.asarray(state, dtype=np.float32), dtype=torch.float32, device=self.device)
        logits = self.actor(s)
        noise_scale = float(self.cfg.expl_noise if expl_noise is None else expl_noise)
        if not deterministic and noise_scale > 0.0:
            noise = torch.randn_like(logits) * noise_scale
            logits = logits + noise
        action = self._budget_from_logits(logits)
        return action.detach().cpu().numpy().astype(np.float32)

    def update(
        self,
        replay: GuidedBudgetReplayBuffer,
        scheduler: GuidanceScheduler,
        *,
        epoch: int,
        updates: int = 1,
    ) -> Dict[str, float]:
        schedule_epoch = max(int(epoch), 1)
        min_ready = max(int(self.cfg.batch_size), int(self.cfg.update_after))
        if len(replay) < min_ready:
            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "guide_loss": 0.0,
                "gate_rate": 0.0,
                "num_updates": 0.0,
                "num_actor_updates": 0.0,
                "stage": scheduler.weights(schedule_epoch)["stage"],
            }

        actor_losses: List[float] = []
        critic_losses: List[float] = []
        guide_losses: List[float] = []
        gate_rates: List[float] = []
        num_actor_updates = 0

        for _ in range(max(int(updates), 1)):
            batch = replay.sample(int(self.cfg.batch_size))
            s = batch["state"]
            a = batch["action"]
            r = batch["reward"]
            s2 = batch["next_state"]
            d = batch["done"]
            teacher = batch["teacher"]
            sector_returns = batch["sector_returns"]

            with torch.no_grad():
                a2 = self._budget_from_logits(self.actor_targ(s2))
                q2 = self.critic_targ(s2, a2)
                y = r + (1.0 - d) * float(self.cfg.gamma) * q2
            q = self.critic(s, a)
            loss_q = ((q - y) ** 2).mean()
            self.critic_opt.zero_grad()
            loss_q.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), float(self.cfg.max_grad_norm))
            self.critic_opt.step()
            critic_losses.append(float(loss_q.item()))

            weights = scheduler.weights(schedule_epoch)
            if (self.update_step % max(int(self.cfg.actor_update_freq), 1)) == 0:
                a_pi = self._budget_from_logits(self.actor(s))
                rl_loss = -self.critic(s, a_pi).mean()
                kl = _kl_teacher_to_policy(teacher, a_pi)
                if bool(weights["use_gate"]):
                    advantage = torch.sum((teacher - a_pi.detach()) * sector_returns, dim=-1)
                    gate = (advantage >= -float(scheduler.cfg.high_adv_epsilon)).float()
                else:
                    gate = torch.ones_like(kl)
                guide_loss = torch.mean(gate * kl)
                loss_pi = float(weights["rl_coef"]) * rl_loss + float(weights["high_alpha"]) * guide_loss

                self.actor_opt.zero_grad()
                loss_pi.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), float(self.cfg.max_grad_norm))
                self.actor_opt.step()
                actor_losses.append(float(loss_pi.item()))
                guide_losses.append(float(guide_loss.item()))
                gate_rates.append(float(gate.mean().item()))
                num_actor_updates += 1
                self.num_actor_updates += 1

            _polyak_update(self.actor_targ, self.actor, float(self.cfg.tau))
            _polyak_update(self.critic_targ, self.critic, float(self.cfg.tau))
            self.update_step += 1

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "guide_loss": float(np.mean(guide_losses)) if guide_losses else 0.0,
            "gate_rate": float(np.mean(gate_rates)) if gate_rates else 0.0,
            "num_updates": float(max(int(updates), 1)),
            "num_actor_updates": float(num_actor_updates),
            "stage": scheduler.weights(schedule_epoch)["stage"],
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "actor": self.actor.state_dict(),
            "actor_targ": self.actor_targ.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_targ": self.critic_targ.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "update_step": int(self.update_step),
            "num_actor_updates": int(self.num_actor_updates),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        self.actor.load_state_dict(state["actor"])
        self.actor_targ.load_state_dict(state.get("actor_targ", state["actor"]))
        self.critic.load_state_dict(state["critic"])
        self.critic_targ.load_state_dict(state.get("critic_targ", state["critic"]))
        if "actor_opt" in state:
            self.actor_opt.load_state_dict(state["actor_opt"])
        if "critic_opt" in state:
            self.critic_opt.load_state_dict(state["critic_opt"])
        self.update_step = int(state.get("update_step", 0))
        self.num_actor_updates = int(state.get("num_actor_updates", 0))


class GuidedMultiAgentReplayBuffer:
    def __init__(self, obs_dim: int, act_dims: Sequence[int], size: int, device: str):
        self.device = str(device)
        self.size = int(size)
        self.num_agents = len(act_dims)
        self.ptr = 0
        self.full = False
        self.obs = [np.zeros((self.size, int(obs_dim)), dtype=np.float32) for _ in range(self.num_agents)]
        self.act = [np.zeros((self.size, int(act_dim)), dtype=np.float32) for act_dim in act_dims]
        self.rew = np.zeros((self.size, self.num_agents), dtype=np.float32)
        self.next_obs = [np.zeros((self.size, int(obs_dim)), dtype=np.float32) for _ in range(self.num_agents)]
        self.done = np.zeros((self.size, 1), dtype=np.float32)
        self.teacher = [np.zeros((self.size, int(act_dim)), dtype=np.float32) for act_dim in act_dims]
        self.stock_returns = [np.zeros((self.size, int(act_dim)), dtype=np.float32) for act_dim in act_dims]
        self.sector_budget = np.zeros((self.size, self.num_agents), dtype=np.float32)
        self.teacher_sector_budget = np.zeros((self.size, self.num_agents), dtype=np.float32)

    def __len__(self) -> int:
        return self.size if self.full else self.ptr

    def store(
        self,
        *,
        obs_list: Sequence[np.ndarray],
        act_list: Sequence[np.ndarray],
        rew_list: Sequence[float],
        next_obs_list: Sequence[np.ndarray],
        done: float,
        teacher_list: Sequence[np.ndarray],
        stock_returns_list: Sequence[np.ndarray],
        sector_budget_list: Sequence[float],
        teacher_sector_budget_list: Sequence[float],
    ) -> None:
        expected = self.num_agents
        if not (
            len(obs_list)
            == len(act_list)
            == len(rew_list)
            == len(next_obs_list)
            == len(teacher_list)
            == len(stock_returns_list)
            == len(sector_budget_list)
            == len(teacher_sector_budget_list)
            == expected
        ):
            raise ValueError("GuidedMultiAgentReplayBuffer.store length mismatch")

        idx = self.ptr
        for i in range(self.num_agents):
            self.obs[i][idx] = np.asarray(obs_list[i], dtype=np.float32).reshape(-1)
            self.act[i][idx] = np.asarray(act_list[i], dtype=np.float32).reshape(-1)
            self.rew[idx, i] = float(rew_list[i])
            self.next_obs[i][idx] = np.asarray(next_obs_list[i], dtype=np.float32).reshape(-1)
            self.teacher[i][idx] = np.asarray(teacher_list[i], dtype=np.float32).reshape(-1)
            self.stock_returns[i][idx] = np.asarray(stock_returns_list[i], dtype=np.float32).reshape(-1)
            self.sector_budget[idx, i] = float(sector_budget_list[i])
            self.teacher_sector_budget[idx, i] = float(teacher_sector_budget_list[i])
        self.done[idx, 0] = float(done)
        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or (self.ptr == 0)

    def sample(self, batch_size: int) -> Dict[str, Any]:
        n = len(self)
        if n <= 0:
            raise ValueError("GuidedMultiAgentReplayBuffer is empty")
        idx = np.random.randint(0, n, size=int(batch_size))
        return {
            "obs": [torch.as_tensor(x[idx], dtype=torch.float32, device=self.device) for x in self.obs],
            "act": [torch.as_tensor(x[idx], dtype=torch.float32, device=self.device) for x in self.act],
            "rew": torch.as_tensor(self.rew[idx], dtype=torch.float32, device=self.device),
            "next_obs": [torch.as_tensor(x[idx], dtype=torch.float32, device=self.device) for x in self.next_obs],
            "done": torch.as_tensor(self.done[idx], dtype=torch.float32, device=self.device),
            "teacher": [torch.as_tensor(x[idx], dtype=torch.float32, device=self.device) for x in self.teacher],
            "stock_returns": [
                torch.as_tensor(x[idx], dtype=torch.float32, device=self.device) for x in self.stock_returns
            ],
            "sector_budget": torch.as_tensor(self.sector_budget[idx], dtype=torch.float32, device=self.device),
            "teacher_sector_budget": torch.as_tensor(
                self.teacher_sector_budget[idx], dtype=torch.float32, device=self.device
            ),
        }


@dataclass
class _ActorParamGroup:
    key: int
    actor: MADDPGActor
    actor_targ: MADDPGActor
    actor_opt: optim.Optimizer
    agent_indices: List[int]


class GuidedMADDPGSystem:
    def __init__(
        self,
        agents: Sequence[MADDPGSectorAgent],
        obs_dim: int,
        act_dims: Sequence[int],
        cfg: Any,
    ):
        self.agents = list(agents)
        self.device = str(cfg.device)
        self.num_agents = len(self.agents)
        self.obs_dim = int(obs_dim)
        self.act_dims = [int(x) for x in act_dims]
        critic_type = str(_cfg_get(cfg, ("low_level_critic_type",), "attention")).strip().lower()
        if critic_type in {"attention", "attn", "maac", "maac_attention"}:
            self.critic_type = "maac_attention"
            critic_kwargs = {
                "obs_dim": self.obs_dim,
                "act_dims": self.act_dims,
                "hidden_sizes": cfg.hidden_sizes,
                "embed_dim": int(cfg.critic_embed_dim),
                "attn_dim": int(cfg.critic_attn_dim),
                "num_heads": int(cfg.critic_attn_heads),
            }
            self.critic = MAACAttentionCritic(**critic_kwargs).to(self.device)
            self.critic_targ = MAACAttentionCritic(**critic_kwargs).to(self.device)
        elif critic_type in {"fin_attention", "fin_attn"}:
            self.critic_type = "fin_attention"
            critic_kwargs = {
                "obs_dim": self.obs_dim,
                "act_dims": self.act_dims,
                "hidden_sizes": cfg.hidden_sizes,
                "embed_dim": int(cfg.critic_embed_dim),
                "attn_dim": int(cfg.critic_attn_dim),
                "num_heads": int(cfg.critic_attn_heads),
                "num_total_sectors": int(getattr(cfg, "num_sectors", self.num_agents)),
            }
            self.critic = FinAttentionCritic(**critic_kwargs).to(self.device)
            self.critic_targ = FinAttentionCritic(**critic_kwargs).to(self.device)
        elif critic_type in {"mlp", "basic_mlp"}:
            self.critic_type = "mlp"
            critic_kwargs = {
                "obs_dim": self.obs_dim,
                "act_dims": self.act_dims,
                "hidden_sizes": _cfg_get(cfg, ("low_level_critic_hidden_sizes", "hidden_sizes"), cfg.hidden_sizes),
            }
            self.critic = BasicMLPCritic(**critic_kwargs).to(self.device)
            self.critic_targ = BasicMLPCritic(**critic_kwargs).to(self.device)
        else:
            raise ValueError(f"unsupported low_level_critic_type: {critic_type}")
        self.critic_targ.load_state_dict(self.critic.state_dict())
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=float(cfg.critic_lr))
        self.update_step = 0
        self.actor_groups = self._build_actor_groups()

    def _build_actor_groups(self) -> List[_ActorParamGroup]:
        groups: Dict[int, _ActorParamGroup] = {}
        for i, agent in enumerate(self.agents):
            key = int(agent.policy_group_key)
            if key not in groups:
                groups[key] = _ActorParamGroup(
                    key=key,
                    actor=agent.actor,
                    actor_targ=agent.actor_targ,
                    actor_opt=agent.actor_opt,
                    agent_indices=[],
                )
            groups[key].agent_indices.append(i)
        return list(groups.values())

    def update(
        self,
        replay: GuidedMultiAgentReplayBuffer,
        cfg: Any,
        scheduler: GuidanceScheduler,
        *,
        epoch: int,
        updates: int = 1,
    ) -> Dict[str, float]:
        schedule_epoch = max(int(epoch), 1)
        if len(self.agents) == 0 or len(replay) < int(cfg.batch_size):
            weights = scheduler.weights(schedule_epoch)
            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "guide_loss": 0.0,
                "gate_rate": 0.0,
                "num_updates": 0.0,
                "stage": weights["stage"],
            }

        actor_losses: List[float] = []
        critic_losses: List[float] = []
        guide_losses: List[float] = []
        gate_rates: List[float] = []
        actor_update_freq = max(int(cfg.actor_update_freq), 1)

        for _ in range(max(int(updates), 1)):
            batch = replay.sample(int(cfg.batch_size))
            obs_list = batch["obs"]
            act_list = batch["act"]
            rew = batch["rew"]
            next_obs_list = batch["next_obs"]
            done = batch["done"]
            teacher_list = batch["teacher"]
            stock_returns_list = batch["stock_returns"]
            sector_budget = batch["sector_budget"]
            teacher_sector_budget = batch["teacher_sector_budget"]

            with torch.no_grad():
                next_actions = [
                    softmax_torch(agent.policy_logits(next_obs_list[i], target=True), axis=-1)
                    for i, agent in enumerate(self.agents)
                ]
                q_next = self.critic_targ(next_obs_list, next_actions)
                y = rew + (1.0 - done) * float(cfg.gamma) * q_next

            q = self.critic(obs_list, act_list)
            loss_q = ((q - y) ** 2).mean()
            self.critic_opt.zero_grad()
            loss_q.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), float(cfg.max_grad_norm))
            self.critic_opt.step()
            critic_losses.append(float(loss_q.item()))

            weights = scheduler.weights(schedule_epoch)
            if (self.update_step % actor_update_freq) == 0:
                for p in self.critic.parameters():
                    p.requires_grad_(False)

                for group in self.actor_groups:
                    group_indices = set(group.agent_indices)
                    joint_pi_actions = []
                    for j, agent_j in enumerate(self.agents):
                        a_j = softmax_torch(agent_j.policy_logits(obs_list[j], target=False), axis=-1)
                        if j not in group_indices:
                            a_j = a_j.detach()
                        joint_pi_actions.append(a_j)

                    q_pi_all = self.critic(obs_list, joint_pi_actions)
                    rl_loss = -q_pi_all[:, group.agent_indices].mean()

                    guide_terms: List[torch.Tensor] = []
                    gate_terms: List[torch.Tensor] = []
                    for j in group.agent_indices:
                        pi_j = joint_pi_actions[j]
                        teacher_j = teacher_list[j]
                        kl_j = _kl_teacher_to_policy(teacher_j, pi_j)
                        if bool(weights["use_gate"]):
                            adv_j = torch.sum((teacher_j - pi_j.detach()) * stock_returns_list[j], dim=-1)
                            gate_j = (adv_j >= -float(scheduler.cfg.low_adv_epsilon)).float()
                        else:
                            gate_j = torch.ones_like(kl_j)
                        budget_weight = (
                            teacher_sector_budget[:, j]
                            if weights["low_budget_source"] == "teacher"
                            else sector_budget[:, j]
                        )
                        guide_terms.append(budget_weight * gate_j * kl_j)
                        gate_terms.append(gate_j)

                    if guide_terms:
                        guide_loss = torch.stack(guide_terms, dim=0).mean()
                        gate_rate = torch.stack(gate_terms, dim=0).mean()
                    else:
                        guide_loss = rl_loss.new_tensor(0.0)
                        gate_rate = rl_loss.new_tensor(0.0)

                    loss_pi = float(weights["rl_coef"]) * rl_loss + float(weights["low_alpha"]) * guide_loss
                    group.actor_opt.zero_grad()
                    loss_pi.backward()
                    nn.utils.clip_grad_norm_(group.actor.parameters(), float(cfg.max_grad_norm))
                    group.actor_opt.step()
                    actor_losses.append(float(loss_pi.item()))
                    guide_losses.append(float(guide_loss.item()))
                    gate_rates.append(float(gate_rate.item()))

                for p in self.critic.parameters():
                    p.requires_grad_(True)

            for group in self.actor_groups:
                _polyak_update(group.actor_targ, group.actor, float(cfg.tau))
            _polyak_update(self.critic_targ, self.critic, float(cfg.tau))
            self.update_step += 1

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "guide_loss": float(np.mean(guide_losses)) if guide_losses else 0.0,
            "gate_rate": float(np.mean(gate_rates)) if gate_rates else 0.0,
            "num_updates": float(max(int(updates), 1)),
            "stage": scheduler.weights(schedule_epoch)["stage"],
        }


@dataclass
class ASGActionInfo:
    high_state: np.ndarray
    high_budget: np.ndarray
    high_teacher_budget: np.ndarray
    high_teacher_scores: np.ndarray
    high_trailing_returns: np.ndarray
    low_states: List[Optional[np.ndarray]]
    low_logits: List[Optional[np.ndarray]]
    low_action_probs: List[Optional[np.ndarray]]
    low_teacher_priors: List[Optional[np.ndarray]]
    low_trailing_returns: List[Optional[np.ndarray]]
    sector_budgets: np.ndarray


class ASGHMARLAgent:
    def __init__(
        self,
        *,
        low_level_agents: Sequence[Optional[MADDPGSectorAgent]],
        high_controller: GuidedBudgetDDPG,
        teacher: AllocationScoreTeacher,
        sector_to_indices: Sequence[np.ndarray],
        num_stocks: int,
        device: str = "cpu",
        high_level_interval: int = 1,
        indicator_cfg: SectorIndicatorConfig = SectorIndicatorConfig(),
        inference_momentum_weight: float = 0.0,
        inference_equity_exposure: float = 1.0,
        momentum_lookback: int = 5,
        momentum_topk: int = 30,
        momentum_skip: int = 0,
        momentum_rebalance_interval: int = 1,
    ):
        self.low_level_agents = list(low_level_agents)
        self.maddpg_list = self.low_level_agents
        self.high_controller = high_controller
        self.teacher = teacher
        self.sector_to_indices = [np.asarray(idx, dtype=np.int64).reshape(-1) for idx in sector_to_indices]
        self.num_sectors = len(self.sector_to_indices)
        self.num_stocks = int(num_stocks)
        self.device = str(device)
        self.high_level_interval = max(int(high_level_interval), 1)
        self.indicator_cfg = indicator_cfg
        self.inference_momentum_weight = float(np.clip(inference_momentum_weight, 0.0, 1.0))
        self.inference_equity_exposure = float(np.clip(inference_equity_exposure, 0.0, 1.0))
        self.momentum_lookback = max(int(momentum_lookback), 1)
        self.momentum_topk = max(min(int(momentum_topk), self.num_stocks), 1)
        self.momentum_skip = max(int(momentum_skip), 0)
        self.momentum_rebalance_interval = max(int(momentum_rebalance_interval), 1)

    def _momentum_residual(self, env: Any, local_day: int) -> np.ndarray:
        prices = np.asarray(getattr(env, "full_close_ary", env.close_ary), dtype=np.float64)
        absolute_day = int(getattr(env, "beg_idx", 0)) + int(local_day)
        absolute_day = int(np.clip(absolute_day, 0, prices.shape[0] - 1))
        if int(local_day) % self.momentum_rebalance_interval != 0:
            current = np.asarray(env.close_ary[int(local_day), : self.num_stocks], dtype=np.float64)
            stock_values = current * np.asarray(env.shares[: self.num_stocks], dtype=np.float64)
            total = float(stock_values.sum() + float(env.amount))
            residual = np.zeros(self.num_stocks + 1, dtype=np.float32)
            if total <= 1e-12:
                residual[0] = 1.0
            else:
                residual[0] = float(env.amount) / total
                residual[1:] = (stock_values / total).astype(np.float32)
            return residual

        signal_day = max(0, absolute_day - self.momentum_skip)
        start_day = max(0, absolute_day - self.momentum_lookback)
        current = prices[signal_day, : self.num_stocks]
        previous = prices[start_day, : self.num_stocks]
        momentum = current / (previous + 1e-12) - 1.0
        momentum = np.nan_to_num(momentum, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
        selected = np.argsort(momentum, kind="stable")[-self.momentum_topk :]
        residual = np.zeros(self.num_stocks + 1, dtype=np.float32)
        residual[0] = 1.0 - self.inference_equity_exposure
        residual[1 + selected] = self.inference_equity_exposure / float(self.momentum_topk)
        return residual

    def _query_day(self, day: int) -> int:
        day = int(day)
        if self.high_level_interval <= 1:
            return day
        return day - (day % self.high_level_interval)

    def build_low_state(self, maddpg_state: Any, sector_budget: np.ndarray, sector_id: int) -> np.ndarray:
        sector_env_state = _to_sector_env_state(maddpg_state, int(sector_id), self.num_sectors)
        one_hot = np.zeros(self.num_sectors, dtype=np.float32)
        one_hot[int(sector_id)] = 1.0
        return np.concatenate([sector_env_state, sector_budget, one_hot], axis=0).astype(np.float32)

    def act(
        self,
        env: Any,
        maddpg_state: Any,
        *,
        deterministic: bool = False,
        high_expl_noise: Optional[float] = None,
        low_expl_noise: Optional[float] = None,
        query_teacher: bool = True,
    ) -> Tuple[np.ndarray, ASGActionInfo]:
        day = int(env.day)
        query_day = self._query_day(day)
        high_state = build_high_level_state(env, query_day, self.sector_to_indices, self.indicator_cfg)
        if query_teacher:
            teacher_budget = self.teacher.sector_prior(env, query_day)
            teacher_scores = self.teacher.sector_scores(env, query_day)
        else:
            teacher_budget = np.full(
                self.num_sectors + 1, 1.0 / float(self.num_sectors + 1), dtype=np.float32
            )
            teacher_scores = np.zeros(self.num_sectors + 1, dtype=np.int64)
        high_budget = self.high_controller.act(
            high_state,
            deterministic=deterministic,
            expl_noise=high_expl_noise,
        )
        high_budget = sanitize_prob_vector(high_budget, self.num_sectors + 1, fallback_index=0)
        inference_residual = None
        residual_weight = 0.0
        if deterministic and not query_teacher and self.inference_momentum_weight > 0.0:
            residual_weight = self.inference_momentum_weight
            inference_residual = self._momentum_residual(env, day)
            residual_high = np.zeros(self.num_sectors + 1, dtype=np.float32)
            residual_high[0] = float(inference_residual[0])
            for sector_id, idx in enumerate(self.sector_to_indices):
                residual_high[sector_id + 1] = float(np.sum(inference_residual[1 + idx]))
            high_budget = sanitize_prob_vector(
                (1.0 - residual_weight) * high_budget + residual_weight * residual_high,
                self.num_sectors + 1,
                fallback_index=0,
            )
        high_trailing_returns = (
            trailing_sector_return_vector(
                env,
                query_day,
                self.sector_to_indices,
                window=self.indicator_cfg.short_window,
            )
            if query_teacher
            else np.zeros(self.num_sectors + 1, dtype=np.float32)
        )

        weights_stock = np.zeros(self.num_stocks, dtype=np.float32)
        low_states: List[Optional[np.ndarray]] = [None] * self.num_sectors
        low_logits: List[Optional[np.ndarray]] = [None] * self.num_sectors
        low_action_probs: List[Optional[np.ndarray]] = [None] * self.num_sectors
        low_teacher_priors: List[Optional[np.ndarray]] = [None] * self.num_sectors
        low_trailing_returns: List[Optional[np.ndarray]] = [None] * self.num_sectors

        for sector_id, idx in enumerate(self.sector_to_indices):
            agent = self.low_level_agents[sector_id]
            if idx.size == 0 or agent is None:
                continue
            low_state = self.build_low_state(maddpg_state, high_budget, sector_id)
            logits = agent.act_det(low_state) if deterministic else agent.act(low_state, expl_noise=low_expl_noise)
            action_probs = softmax_np(np.asarray(logits, dtype=np.float32)).astype(np.float32)
            if inference_residual is not None:
                learned_sector_budget = max(
                    (float(high_budget[sector_id + 1]) - residual_weight * float(np.sum(inference_residual[1 + idx])))
                    / max(1.0 - residual_weight, 1e-12),
                    0.0,
                )
                blended_stock_weights = (
                    (1.0 - residual_weight) * learned_sector_budget * action_probs
                    + residual_weight * inference_residual[1 + idx]
                )
                action_probs = sanitize_prob_vector(
                    blended_stock_weights,
                    idx.size,
                    fallback_index=0,
                )
            if query_teacher:
                teacher_prior = self.teacher.stock_prior(
                    env,
                    query_day,
                    sector_id,
                    sector_budget=float(teacher_budget[sector_id + 1]),
                )
                trailing_returns = trailing_stock_return_vector(
                    env,
                    query_day,
                    idx,
                    window=self.indicator_cfg.short_window,
                )
            else:
                teacher_prior = np.full(idx.size, 1.0 / float(idx.size), dtype=np.float32)
                trailing_returns = np.zeros(idx.size, dtype=np.float32)

            weights_stock[idx] = float(high_budget[sector_id + 1]) * action_probs
            low_states[sector_id] = low_state
            low_logits[sector_id] = np.asarray(logits, dtype=np.float32).reshape(-1)
            low_action_probs[sector_id] = action_probs
            low_teacher_priors[sector_id] = teacher_prior.astype(np.float32)
            low_trailing_returns[sector_id] = trailing_returns.astype(np.float32)

        weights_full = np.zeros(self.num_stocks + 1, dtype=np.float32)
        weights_full[0] = float(high_budget[0])
        weights_full[1:] = weights_stock
        weights_full = sanitize_prob_vector(weights_full, self.num_stocks + 1, fallback_index=0)
        info = ASGActionInfo(
            high_state=high_state.astype(np.float32),
            high_budget=high_budget.astype(np.float32),
            high_teacher_budget=teacher_budget.astype(np.float32),
            high_teacher_scores=teacher_scores.astype(np.int64),
            high_trailing_returns=high_trailing_returns.astype(np.float32),
            low_states=low_states,
            low_logits=low_logits,
            low_action_probs=low_action_probs,
            low_teacher_priors=low_teacher_priors,
            low_trailing_returns=low_trailing_returns,
            sector_budgets=high_budget.astype(np.float32),
        )
        return weights_full.astype(np.float32), info

    def state_dict(
        self,
        low_level_system: Optional[GuidedMADDPGSystem] = None,
    ) -> Dict[str, Any]:
        return {
            "high_level": self.high_controller.state_dict(),
            "low_level": _snapshot_multi_agent_state_dicts(
                self.low_level_agents,
                self.num_sectors,
                maddpg_system=low_level_system,
            ),
        }

    def load_state_dict(
        self,
        state: Dict[str, Any],
        low_level_system: Optional[GuidedMADDPGSystem] = None,
    ) -> None:
        if not state:
            return
        if "high_level" in state:
            self.high_controller.load_state_dict(state["high_level"])
        if "low_level" in state:
            _load_multi_agent_state_dicts(
                self.low_level_agents,
                state["low_level"],
                self.num_sectors,
                maddpg_system=low_level_system,
            )


def build_low_level_agents(
    *,
    obs_dim: int,
    active_sector_ids: Sequence[int],
    active_act_dims: Sequence[int],
    num_sectors: int,
    cfg: Any,
) -> Tuple[List[Optional[MADDPGSectorAgent]], List[MADDPGSectorAgent], Optional[SharedLowLevelPolicyBundle]]:
    maddpg_list: List[Optional[MADDPGSectorAgent]] = [None] * int(num_sectors)
    active_agents: List[MADDPGSectorAgent] = []
    shared_bundle: Optional[SharedLowLevelPolicyBundle] = None
    if bool(getattr(cfg, "share_low_level", True)) and active_act_dims:
        shared_bundle = SharedLowLevelPolicyBundle(
            obs_dim=int(obs_dim),
            output_dim=max(int(x) for x in active_act_dims),
            cfg=cfg,
        )
    for sector_id, act_dim in zip(active_sector_ids, active_act_dims):
        agent = MADDPGSectorAgent(
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            cfg=cfg,
            shared_policy=shared_bundle,
        )
        maddpg_list[int(sector_id)] = agent
        active_agents.append(agent)
    return maddpg_list, active_agents, shared_bundle


__all__ = [
    "ASGActionInfo",
    "ASGHMARLAgent",
    "BudgetDDPGConfig",
    "GuidanceScheduleConfig",
    "GuidanceScheduler",
    "GuidedBudgetDDPG",
    "GuidedBudgetReplayBuffer",
    "GuidedMADDPGSystem",
    "GuidedMultiAgentReplayBuffer",
    "build_low_level_agents",
]
