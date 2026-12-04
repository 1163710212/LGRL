from __future__ import annotations

import argparse
import copy
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

from agent.asg_hmarl_agent import (
    ASGHMARLAgent,
    BudgetDDPGConfig,
    GuidanceScheduleConfig,
    GuidanceScheduler,
    GuidedBudgetDDPG,
    GuidedBudgetReplayBuffer,
    GuidedMADDPGSystem,
    GuidedMultiAgentReplayBuffer,
    build_low_level_agents,
)
from agent.asg_hmarl_teacher import AllocationScoreTeacher, LLMTeacherConfig
from agent.asg_hmarl_tools import (
    SectorIndicatorConfig,
    TitleNewsIndex,
    build_high_level_state,
    realized_stock_returns,
    sanitize_prob_vector,
)
from agent.com_utils import build_sector_mapping, softmax_torch
from env.stock_env import StockTradingEnv
from run.common.envs import make_stock_env, split_622
from run.common.io import save_amount_curve_csv, save_monthly_sector_metrics_csv, write_csv_rows
from run.common.seeding import set_seed


LOGGER = logging.getLogger("run_asg_hmarl")


class _SafeStreamHandler(logging.StreamHandler):
    def handleError(self, record: logging.LogRecord) -> None:
        exc_type, exc_value, _ = sys.exc_info()
        is_closed_stream = (
            exc_type is not None
            and issubclass(exc_type, ValueError)
            and "closed" in str(exc_value).lower()
        )
        is_broken_pipe = (
            exc_type is not None
            and issubclass(exc_type, OSError)
            and (issubclass(exc_type, BrokenPipeError) or getattr(exc_value, "errno", None) == 32)
        )
        if is_closed_stream or is_broken_pipe:
            logger = logging.getLogger(record.name)
            logger.removeHandler(self)
            return
        super().handleError(record)


def _int_counter(value: object) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _setup_logger(market: str, method_name: str = "run_asg_hmarl") -> tuple[logging.Logger, str]:
    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    log_dir = os.path.join(SCRIPT_DIR, "logs", str(market).strip() or "unknown_market")
    os.makedirs(log_dir, exist_ok=True)
    cfg.timestamp = timestamp
    log_path = os.path.join(log_dir, f"{method_name}_{timestamp}.log")

    logger = logging.getLogger(method_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter(fmt="%(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = _SafeStreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, log_path


def _log_run_config(logger: logging.Logger, cfg: argparse.Namespace) -> None:
    logger.info("[Config] ===== Run Parameters =====")
    for key in sorted(vars(cfg).keys()):
        logger.info("[Config] %-24s: %s", key, getattr(cfg, key))
    logger.info("[Config] ==========================")


def _resolve_device(device: str) -> str:
    device = str(device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        LOGGER.warning("[Device] Requested %s but CUDA is unavailable; using cpu.", device)
        return "cpu"
    return device


def make_env(beg: int, end: int, name: str, cfg: argparse.Namespace) -> StockTradingEnv:
    return make_stock_env(
        beg,
        end,
        cfg.market,
        sector_num=cfg.num_sectors,
        num_stocks=cfg.num_stocks,
        project_root=PROJECT_DIR,
        env_name=name,
        gamma=cfg.gamma,
        risk_window=cfg.risk_window,
        vol_penalty_coef=cfg.vol_penalty_coef,
        drawdown_penalty_coef=cfg.drawdown_penalty_coef,
    )


def _get_results_dir_name() -> str:
    custom = str(getattr(cfg, "results_dir_name", "")).strip()
    return custom if custom else "results/results_asg_hmarl"


def _get_results_out_dir(market: str) -> str:
    return os.path.join(PROJECT_DIR, _get_results_dir_name(), market)


def _extract_maddpg_state(env: StockTradingEnv, info: Optional[dict] = None):
    if info is not None and info.get("maddpg_state") is not None:
        return info["maddpg_state"]
    if hasattr(env, "get_maddpg_state"):
        return env.get_maddpg_state()
    raise KeyError("StockTradingEnv does not provide maddpg_state")


def _compute_discounted_return(rewards: Sequence[float], gamma: float) -> float:
    total = 0.0
    for reward in reversed(list(rewards)):
        total = float(reward) + float(gamma) * total
    return float(total)


def _portfolio_metrics(amount: Sequence[float]) -> Dict[str, float]:
    values = np.asarray(amount, dtype=np.float64).reshape(-1)
    if values.size < 2 or not np.all(np.isfinite(values)) or values[0] <= 0.0:
        return {"arr": float("nan"), "sharpe": float("nan"), "sortino": float("nan"), "calmar": float("nan")}
    returns = values[1:] / values[:-1] - 1.0
    periods = max(int(returns.size), 1)
    arr = float((values[-1] / values[0] - 1.0) * 252.0 / periods)
    std = float(np.std(returns, ddof=1)) if returns.size >= 2 else 0.0
    downside = float(np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2))) if returns.size else 0.0
    peaks = np.maximum.accumulate(values)
    max_drawdown = float(np.max((peaks - values) / peaks))
    mean_return = float(np.mean(returns)) if returns.size else 0.0
    sharpe = float(mean_return / std * np.sqrt(252.0)) if std > 0.0 else float("nan")
    sortino = float(mean_return / downside * np.sqrt(252.0)) if downside > 0.0 else float("nan")
    calmar = float(arr / max_drawdown) if max_drawdown > 0.0 else float("nan")
    return {"arr": arr, "sharpe": sharpe, "sortino": sortino, "calmar": calmar}


def _checkpoint_score(metric: str, cumret: float, stats: Dict[str, Any]) -> float:
    metric = str(metric).strip().lower()
    value = float(cumret) if metric == "cumret" else float(stats.get(metric, float("nan")))
    return value if np.isfinite(value) else -float("inf")


def _save_train_curve(values: Sequence[float], market: str, seed: int, num_sectors: int, interval: int) -> str:
    out_dir = _get_results_out_dir(market)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"asg_hmarl_train_cumred_{seed}_{num_sectors}_{interval}_{cfg.timestamp}.csv")
    rows = [{"epoch": i, "train_cumred": float(v)} for i, v in enumerate(values, start=1)]
    return write_csv_rows(path, fieldnames=["epoch", "train_cumred"], rows=rows)


def _save_eval_outputs(
    amount: np.ndarray,
    monthly_sector_metrics: Optional[List[dict]],
    market: str,
    seed: int,
    num_sectors: int,
    interval: int,
    timestamp: str,
) -> tuple[str, str]:
    out_dir = _get_results_out_dir(market)
    os.makedirs(out_dir, exist_ok=True)
    amount_path = os.path.join(out_dir, f"asg_hmarl_{seed}_{num_sectors}_{interval}_{timestamp}.csv")
    monthly_path = os.path.join(out_dir, f"asg_hmarl_monthly_sector_{seed}_{num_sectors}_{interval}_{timestamp}.csv")
    save_amount_curve_csv(amount_path, amount, normalize=True)
    save_monthly_sector_metrics_csv(monthly_sector_metrics, monthly_path)
    return amount_path, monthly_path


def _active_sectors(sector_to_indices: Sequence[np.ndarray]) -> tuple[List[int], List[int]]:
    active_ids: List[int] = []
    act_dims: List[int] = []
    for sector_id, idx in enumerate(sector_to_indices):
        if np.asarray(idx).size <= 0:
            continue
        active_ids.append(int(sector_id))
        act_dims.append(int(np.asarray(idx).size))
    if not active_ids:
        raise ValueError("No active sectors available")
    return active_ids, act_dims


def _sector_realized_returns(
    env: StockTradingEnv,
    day: int,
    sector_to_indices: Sequence[np.ndarray],
    low_action_probs: Sequence[Optional[np.ndarray]],
) -> np.ndarray:
    returns = np.zeros(len(sector_to_indices) + 1, dtype=np.float32)
    for sector_id, idx in enumerate(sector_to_indices):
        idx = np.asarray(idx, dtype=np.int64)
        probs = low_action_probs[sector_id]
        if idx.size == 0 or probs is None:
            continue
        stock_rets = realized_stock_returns(env, day, idx)
        returns[sector_id + 1] = float(np.dot(np.asarray(probs, dtype=np.float64), stock_rets.astype(np.float64)))
    return returns


def _trading_cost_pcts(env: StockTradingEnv) -> tuple[float, float]:
    buy_cost_pct = max(float(getattr(env, "buy_cost_rate", 1.0)) - 1.0, 0.0)
    sell_cost_pct = max(1.0 - float(getattr(env, "sell_cost_rate", 1.0)), 0.0)
    return buy_cost_pct, sell_cost_pct


def _transaction_cost_from_delta(delta_weights: np.ndarray, buy_cost_pct: float, sell_cost_pct: float) -> float:
    delta = np.asarray(delta_weights, dtype=np.float64).reshape(-1)
    buy_turnover = float(np.clip(delta, 0.0, None).sum())
    sell_turnover = float(np.clip(-delta, 0.0, None).sum())
    return float(buy_cost_pct * buy_turnover + sell_cost_pct * sell_turnover)


def _portfolio_weights_full(env: StockTradingEnv, day: int) -> np.ndarray:
    prices = np.asarray(env.close_ary[int(day)], dtype=np.float64)
    if hasattr(env, "_portfolio_weights_full"):
        return np.asarray(env._portfolio_weights_full(prices), dtype=np.float64)
    stock_values = prices * np.asarray(env.shares, dtype=np.float64)
    total = float(stock_values.sum() + float(env.amount))
    if total <= 1e-12:
        return np.concatenate([[1.0], np.zeros(stock_values.size, dtype=np.float64)], axis=0)
    return np.concatenate([[float(env.amount) / total], stock_values / total], axis=0)


def _sector_budget_from_portfolio_weights(
    weights_full: np.ndarray,
    sector_to_indices: Sequence[np.ndarray],
) -> np.ndarray:
    weights = np.asarray(weights_full, dtype=np.float64).reshape(-1)
    stock_weights = weights[1:]
    sector_budget = np.zeros(len(sector_to_indices) + 1, dtype=np.float64)
    sector_budget[0] = float(weights[0]) if weights.size else 1.0
    for sector_id, idx in enumerate(sector_to_indices):
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        if idx.size > 0:
            sector_budget[sector_id + 1] = float(stock_weights[idx].sum())
    return sector_budget


def _normalize_rl_algo(value: str) -> str:
    algo = str(value).strip().lower()
    aliases = {"maddpg": "ddpg", "guided_ddpg": "ddpg", "mappo": "ppo", "guided_ppo": "ppo"}
    algo = aliases.get(algo, algo)
    if algo not in {"ddpg", "ppo"}:
        raise ValueError(f"unsupported rl_algo={value!r}; choose 'ddpg' or 'ppo'")
    return algo


def _cfg_float(cfg: argparse.Namespace, names: Sequence[str], default: float) -> float:
    for name in names:
        if hasattr(cfg, name):
            value = getattr(cfg, name)
            if value is not None:
                return float(value)
    return float(default)


def _cfg_int(cfg: argparse.Namespace, names: Sequence[str], default: int) -> int:
    for name in names:
        if hasattr(cfg, name):
            value = getattr(cfg, name)
            if value is not None:
                return int(value)
    return int(default)


def _high_hidden_sizes(cfg: argparse.Namespace) -> Tuple[int, ...]:
    hidden = getattr(cfg, "high_level_hidden", None)
    if hidden is None:
        hidden = getattr(cfg, "hidden_sizes", (128, 64))
    return tuple(int(x) for x in hidden)


def _set_optimizer_lr(optimizer: Optional[optim.Optimizer], lr: float) -> None:
    if optimizer is None:
        return
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def _cosine_mult(progress: float, final_mult: float) -> float:
    progress = float(np.clip(progress, 0.0, 1.0))
    final_mult = max(float(final_mult), 0.0)
    return float(final_mult + 0.5 * (1.0 - final_mult) * (1.0 + math.cos(math.pi * progress)))


def _finetune_progress(cfg: argparse.Namespace, epoch: int) -> float:
    epoch_index = max(int(epoch), 1) - 1
    finetune_start = max(int(cfg.warmup_epochs), 0) + max(int(cfg.guided_epochs), 0)
    finetune_epochs = max(int(cfg.epochs) - finetune_start, 1)
    finetune_index = max(epoch_index - finetune_start, 0)
    return float(np.clip(finetune_index / float(max(finetune_epochs - 1, 1)), 0.0, 1.0))


def _apply_ddpg_finetune_lr_schedule(
    *,
    high_controller: Any,
    low_system: Any,
    cfg: argparse.Namespace,
    epoch: int,
    stage: str,
) -> Dict[str, float]:
    high_actor_base = _cfg_float(cfg, ("high_level_actor_lr", "actor_lr"), 2e-4)
    high_critic_base = _cfg_float(cfg, ("high_level_critic_lr", "critic_lr"), 1e-3)
    low_actor_base = _cfg_float(cfg, ("actor_lr",), 2e-4)
    low_critic_base = _cfg_float(cfg, ("critic_lr",), 1e-3)

    progress = 0.0
    high_actor_mult = 1.0
    low_actor_mult = 1.0
    high_critic_mult = 1.0
    low_critic_mult = 1.0
    if bool(getattr(cfg, "finetune_lr_decay", True)) and str(stage) == "finetune":
        progress = _finetune_progress(cfg, epoch)
        high_actor_mult = _cosine_mult(progress, cfg.finetune_high_actor_lr_final_mult)
        low_actor_mult = _cosine_mult(progress, cfg.finetune_low_actor_lr_final_mult)
        high_critic_mult = _cosine_mult(progress, cfg.finetune_high_critic_lr_final_mult)
        low_critic_mult = _cosine_mult(progress, cfg.finetune_low_critic_lr_final_mult)

    high_actor_lr = high_actor_base * high_actor_mult
    high_critic_lr = high_critic_base * high_critic_mult
    low_actor_lr = low_actor_base * low_actor_mult
    low_critic_lr = low_critic_base * low_critic_mult

    _set_optimizer_lr(getattr(high_controller, "actor_opt", None), high_actor_lr)
    _set_optimizer_lr(getattr(high_controller, "critic_opt", None), high_critic_lr)
    _set_optimizer_lr(getattr(low_system, "critic_opt", None), low_critic_lr)

    seen_actor_opts = set()
    for group in getattr(low_system, "actor_groups", []):
        actor_opt = getattr(group, "actor_opt", None)
        if actor_opt is None or id(actor_opt) in seen_actor_opts:
            continue
        seen_actor_opts.add(id(actor_opt))
        _set_optimizer_lr(actor_opt, low_actor_lr)

    return {
        "progress": float(progress),
        "high_actor_lr": float(high_actor_lr),
        "high_critic_lr": float(high_critic_lr),
        "low_actor_lr": float(low_actor_lr),
        "low_critic_lr": float(low_critic_lr),
    }


def _kl_teacher_to_policy_torch(teacher: torch.Tensor, policy: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    teacher = torch.clamp(teacher, min=eps)
    teacher = teacher / (teacher.sum(dim=-1, keepdim=True) + eps)
    policy = torch.clamp(policy, min=eps)
    policy = policy / (policy.sum(dim=-1, keepdim=True) + eps)
    return torch.sum(teacher * (torch.log(teacher) - torch.log(policy)), dim=-1)


class _PPOBuffer:
    def __init__(self) -> None:
        self.reset()

    def __len__(self) -> int:
        return len(self.obs)

    def reset(self) -> None:
        self.obs: List[np.ndarray] = []
        self.action: List[np.ndarray] = []
        self.reward: List[float] = []
        self.value: List[float] = []
        self.logp: List[float] = []
        self.extra: Dict[str, List[np.ndarray]] = {}
        self.adv: Optional[np.ndarray] = None
        self.ret: Optional[np.ndarray] = None

    def store(
        self,
        *,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        value: float,
        logp: float,
        **extra: Any,
    ) -> None:
        self.obs.append(np.asarray(obs, dtype=np.float32).reshape(-1))
        self.action.append(np.asarray(action, dtype=np.float32).reshape(-1))
        self.reward.append(float(reward))
        self.value.append(float(value))
        self.logp.append(float(logp))
        for key, value_extra in extra.items():
            self.extra.setdefault(str(key), []).append(np.asarray(value_extra, dtype=np.float32))

    def finish_path(self, last_value: float, gamma: float, lam: float) -> None:
        if len(self) <= 0:
            self.adv = np.zeros((0,), dtype=np.float32)
            self.ret = np.zeros((0,), dtype=np.float32)
            return
        rewards = np.asarray(self.reward, dtype=np.float32)
        values = np.asarray([*self.value, float(last_value)], dtype=np.float32)
        deltas = rewards + float(gamma) * values[1:] - values[:-1]
        adv = np.zeros_like(deltas, dtype=np.float32)
        gae = 0.0
        for idx in reversed(range(len(deltas))):
            gae = float(deltas[idx]) + float(gamma) * float(lam) * gae
            adv[idx] = gae
        self.adv = adv
        self.ret = adv + np.asarray(self.value, dtype=np.float32)

    def get(self, device: str, normalize_adv: bool = True) -> Dict[str, torch.Tensor]:
        if self.adv is None or self.ret is None:
            raise RuntimeError("PPO rollout must be finalized with finish_path before update")
        adv = torch.as_tensor(self.adv, dtype=torch.float32, device=device)
        if normalize_adv and adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        data: Dict[str, torch.Tensor] = {
            "obs": torch.as_tensor(np.asarray(self.obs, dtype=np.float32), dtype=torch.float32, device=device),
            "action": torch.as_tensor(np.asarray(self.action, dtype=np.float32), dtype=torch.float32, device=device),
            "ret": torch.as_tensor(self.ret, dtype=torch.float32, device=device),
            "adv": adv,
            "value": torch.as_tensor(np.asarray(self.value, dtype=np.float32), dtype=torch.float32, device=device),
            "logp": torch.as_tensor(np.asarray(self.logp, dtype=np.float32), dtype=torch.float32, device=device),
        }
        for key, values in self.extra.items():
            data[key] = torch.as_tensor(np.asarray(values, dtype=np.float32), dtype=torch.float32, device=device)
        return data


class _PPOPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Sequence[int], log_std_init: float):
        super().__init__()
        layers: List[nn.Module] = []
        last_dim = int(obs_dim)
        for hidden in hidden_sizes:
            hidden = int(hidden)
            layers.extend([nn.Linear(last_dim, hidden), nn.LayerNorm(hidden), nn.Tanh()])
            last_dim = hidden
        layers.append(nn.Linear(last_dim, int(act_dim)))
        self.mu_net = nn.Sequential(*layers)
        self.log_std = nn.Parameter(torch.ones(int(act_dim), dtype=torch.float32) * float(log_std_init))

    def mean_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mu_net(obs)

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Independent:
        mu = self.mean_logits(obs)
        std = torch.exp(self.log_std).expand_as(mu)
        return torch.distributions.Independent(torch.distributions.Normal(mu, std), 1)


class _PPOValue(nn.Module):
    def __init__(self, obs_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        layers: List[nn.Module] = []
        last_dim = int(obs_dim)
        for hidden in hidden_sizes:
            hidden = int(hidden)
            layers.extend([nn.Linear(last_dim, hidden), nn.LayerNorm(hidden), nn.Tanh()])
            last_dim = hidden
        layers.append(nn.Linear(last_dim, 1))
        self.v_net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v_net(obs).squeeze(-1)


@dataclass
class _PPOActRecord:
    action: np.ndarray
    value: float
    logp: float


class GuidedBudgetPPO:
    def __init__(self, state_dim: int, action_dim: int, cfg: argparse.Namespace):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.device = str(cfg.device)
        self.hidden_sizes = _high_hidden_sizes(cfg)
        self.gamma = _cfg_float(cfg, ("high_level_gamma", "gamma"), 0.99)
        self.clip_ratio = float(cfg.ppo_clip_ratio)
        self.target_kl = float(cfg.ppo_target_kl)
        self.ent_coef = float(cfg.ppo_ent_coef)
        self.max_grad_norm = _cfg_float(cfg, ("high_level_grad_clip", "max_grad_norm"), 0.5)
        self.normalize_adv = bool(cfg.ppo_normalize_adv)
        self.ppo_epochs = int(cfg.ppo_epochs)
        self.minibatch_size = int(cfg.ppo_minibatch_size)
        self.policy = _PPOPolicy(
            self.state_dim,
            self.action_dim,
            self.hidden_sizes,
            log_std_init=float(cfg.ppo_log_std_init),
        ).to(self.device)
        self.value_fn = _PPOValue(self.state_dim, self.hidden_sizes).to(self.device)
        self.policy_opt = optim.Adam(self.policy.parameters(), lr=_cfg_float(cfg, ("high_level_actor_lr", "actor_lr"), 2e-4))
        self.value_opt = optim.Adam(self.value_fn.parameters(), lr=_cfg_float(cfg, ("high_level_critic_lr", "critic_lr"), 1e-3))
        self.update_step = 0
        self.last_rollout: Optional[_PPOActRecord] = None

    @torch.no_grad()
    def act(
        self,
        state: np.ndarray,
        *,
        deterministic: bool = False,
        expl_noise: Optional[float] = None,
    ) -> np.ndarray:
        del expl_noise
        s = torch.as_tensor(np.asarray(state, dtype=np.float32), dtype=torch.float32, device=self.device)
        dist = self.policy.distribution(s)
        logits = self.policy.mean_logits(s) if deterministic else dist.sample()
        value = self.value_fn(s)
        logp = dist.log_prob(logits)
        if not deterministic:
            self.last_rollout = _PPOActRecord(
                action=logits.detach().cpu().numpy().astype(np.float32),
                value=float(value.detach().cpu().item()),
                logp=float(logp.detach().cpu().item()),
            )
        action = softmax_torch(logits, axis=-1)
        return action.detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def value(self, state: np.ndarray) -> float:
        s = torch.as_tensor(np.asarray(state, dtype=np.float32), dtype=torch.float32, device=self.device)
        return float(self.value_fn(s).detach().cpu().item())

    def update(
        self,
        replay: _PPOBuffer,
        scheduler: GuidanceScheduler,
        *,
        epoch: int,
        updates: int = 1,
    ) -> Dict[str, float]:
        del updates
        weights = scheduler.weights(max(int(epoch), 1))
        if len(replay) <= 0:
            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "guide_loss": 0.0,
                "gate_rate": 0.0,
                "num_updates": 0.0,
                "num_actor_updates": 0.0,
                "stage": weights["stage"],
            }
        data = replay.get(self.device, normalize_adv=self.normalize_adv)
        n = int(data["obs"].shape[0])
        batch_size = self.minibatch_size if self.minibatch_size > 0 else min(n, int(n))
        batch_size = max(1, min(int(batch_size), n))
        actor_losses: List[float] = []
        critic_losses: List[float] = []
        guide_losses: List[float] = []
        gate_rates: List[float] = []
        kl_values: List[float] = []

        for _ in range(max(int(self.ppo_epochs), 1)):
            perm = torch.randperm(n, device=self.device)
            stop_early = False
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                obs = data["obs"][idx]
                action = data["action"][idx]
                old_logp = data["logp"][idx]
                adv = data["adv"][idx]
                ret = data["ret"][idx]
                teacher = data["teacher"][idx]
                sector_returns = data["sector_returns"][idx]

                dist = self.policy.distribution(obs)
                logp = dist.log_prob(action)
                ratio = torch.exp(logp - old_logp)
                clipped = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * adv
                ppo_loss = -torch.min(ratio * adv, clipped).mean()
                pi_probs = softmax_torch(self.policy.mean_logits(obs), axis=-1)
                kl_teacher = _kl_teacher_to_policy_torch(teacher, pi_probs)
                if bool(weights["use_gate"]):
                    advantage = torch.sum((teacher - pi_probs.detach()) * sector_returns, dim=-1)
                    gate = (advantage >= -float(scheduler.cfg.high_adv_epsilon)).float()
                else:
                    gate = torch.ones_like(kl_teacher)
                guide_loss = torch.mean(gate * kl_teacher)
                entropy = dist.entropy().mean()
                loss_pi = (
                    float(weights["rl_coef"]) * ppo_loss
                    + float(weights["high_alpha"]) * guide_loss
                    - self.ent_coef * entropy
                )

                self.policy_opt.zero_grad()
                loss_pi.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy_opt.step()

                value_pred = self.value_fn(obs)
                loss_v = ((value_pred - ret) ** 2).mean()
                self.value_opt.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(self.value_fn.parameters(), self.max_grad_norm)
                self.value_opt.step()

                with torch.no_grad():
                    approx_kl = float((old_logp - logp).mean().detach().cpu().item())
                actor_losses.append(float(loss_pi.item()))
                critic_losses.append(float(loss_v.item()))
                guide_losses.append(float(guide_loss.item()))
                gate_rates.append(float(gate.mean().item()))
                kl_values.append(approx_kl)
                self.update_step += 1
                if float(weights["rl_coef"]) > 0.0 and self.target_kl > 0 and approx_kl > 1.5 * self.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "guide_loss": float(np.mean(guide_losses)) if guide_losses else 0.0,
            "gate_rate": float(np.mean(gate_rates)) if gate_rates else 0.0,
            "kl": float(np.mean(kl_values)) if kl_values else 0.0,
            "num_updates": float(len(actor_losses)),
            "num_actor_updates": float(len(actor_losses)),
            "stage": weights["stage"],
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "algo": "ppo",
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "policy": copy.deepcopy(self.policy.state_dict()),
            "value_fn": copy.deepcopy(self.value_fn.state_dict()),
            "policy_opt": copy.deepcopy(self.policy_opt.state_dict()),
            "value_opt": copy.deepcopy(self.value_opt.state_dict()),
            "update_step": int(self.update_step),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        self.policy.load_state_dict(state["policy"])
        self.value_fn.load_state_dict(state["value_fn"])
        if "policy_opt" in state:
            self.policy_opt.load_state_dict(state["policy_opt"])
        if "value_opt" in state:
            self.value_opt.load_state_dict(state["value_opt"])
        self.update_step = int(state.get("update_step", 0))


class GuidedPPOSectorAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: argparse.Namespace, sector_id: int):
        self.device = str(cfg.device)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.sector_id = int(sector_id)
        self.hidden_sizes = tuple(int(x) for x in cfg.hidden_sizes)
        self.clip_ratio = float(cfg.ppo_clip_ratio)
        self.target_kl = float(cfg.ppo_target_kl)
        self.ent_coef = float(cfg.ppo_ent_coef)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.normalize_adv = bool(cfg.ppo_normalize_adv)
        self.ppo_epochs = int(cfg.ppo_epochs)
        self.minibatch_size = int(cfg.ppo_minibatch_size)
        self.policy = _PPOPolicy(
            self.obs_dim,
            self.act_dim,
            self.hidden_sizes,
            log_std_init=float(cfg.ppo_log_std_init),
        ).to(self.device)
        self.value_fn = _PPOValue(self.obs_dim, self.hidden_sizes).to(self.device)
        self.policy_opt = optim.Adam(self.policy.parameters(), lr=float(cfg.actor_lr))
        self.value_opt = optim.Adam(self.value_fn.parameters(), lr=float(cfg.critic_lr))
        self.update_step = 0
        self.last_rollout: Optional[_PPOActRecord] = None

    @property
    def policy_group_key(self) -> int:
        return id(self)

    @property
    def policy_output_dim(self) -> int:
        return self.act_dim

    def policy_logits(self, obs: torch.Tensor, target: bool = False) -> torch.Tensor:
        del target
        return self.policy.mean_logits(obs)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, expl_noise: Optional[float] = None) -> np.ndarray:
        del expl_noise
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        dist = self.policy.distribution(obs)
        logits = dist.sample()
        value = self.value_fn(obs)
        logp = dist.log_prob(logits)
        self.last_rollout = _PPOActRecord(
            action=logits.detach().cpu().numpy().astype(np.float32),
            value=float(value.detach().cpu().item()),
            logp=float(logp.detach().cpu().item()),
        )
        return logits.detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def act_det(self, obs_np: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        logits = self.policy.mean_logits(obs)
        return logits.detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def value(self, obs_np: np.ndarray) -> float:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        return float(self.value_fn(obs).detach().cpu().item())

    def update(self, data: Dict[str, torch.Tensor], cfg: argparse.Namespace, scheduler: GuidanceScheduler, epoch: int) -> Dict[str, float]:
        weights = scheduler.weights(max(int(epoch), 1))
        n = int(data["obs"].shape[0])
        if n <= 0:
            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "guide_loss": 0.0,
                "gate_rate": 0.0,
                "kl": 0.0,
                "num_updates": 0.0,
                "stage": weights["stage"],
            }
        batch_size = self.minibatch_size if self.minibatch_size > 0 else min(n, int(cfg.batch_size))
        batch_size = max(1, min(int(batch_size), n))
        actor_losses: List[float] = []
        critic_losses: List[float] = []
        guide_losses: List[float] = []
        gate_rates: List[float] = []
        kl_values: List[float] = []

        for _ in range(max(int(self.ppo_epochs), 1)):
            perm = torch.randperm(n, device=self.device)
            stop_early = False
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                obs = data["obs"][idx]
                action = data["action"][idx]
                old_logp = data["logp"][idx]
                adv = data["adv"][idx]
                ret = data["ret"][idx]
                teacher = data["teacher"][idx]
                stock_returns = data["stock_returns"][idx]
                sector_budget = data["sector_budget"][idx]
                teacher_sector_budget = data["teacher_sector_budget"][idx]

                dist = self.policy.distribution(obs)
                logp = dist.log_prob(action)
                ratio = torch.exp(logp - old_logp)
                clipped = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * adv
                ppo_loss = -torch.min(ratio * adv, clipped).mean()
                pi_probs = softmax_torch(self.policy.mean_logits(obs), axis=-1)
                kl_teacher = _kl_teacher_to_policy_torch(teacher, pi_probs)
                if bool(weights["use_gate"]):
                    advantage = torch.sum((teacher - pi_probs.detach()) * stock_returns, dim=-1)
                    gate = (advantage >= -float(scheduler.cfg.low_adv_epsilon)).float()
                else:
                    gate = torch.ones_like(kl_teacher)
                budget_weight = teacher_sector_budget if weights["low_budget_source"] == "teacher" else sector_budget
                guide_loss = torch.mean(budget_weight * gate * kl_teacher)
                entropy = dist.entropy().mean()
                loss_pi = (
                    float(weights["rl_coef"]) * ppo_loss
                    + float(weights["low_alpha"]) * guide_loss
                    - self.ent_coef * entropy
                )

                self.policy_opt.zero_grad()
                loss_pi.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy_opt.step()

                value_pred = self.value_fn(obs)
                loss_v = ((value_pred - ret) ** 2).mean()
                self.value_opt.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(self.value_fn.parameters(), self.max_grad_norm)
                self.value_opt.step()

                with torch.no_grad():
                    approx_kl = float((old_logp - logp).mean().detach().cpu().item())
                actor_losses.append(float(loss_pi.item()))
                critic_losses.append(float(loss_v.item()))
                guide_losses.append(float(guide_loss.item()))
                gate_rates.append(float(gate.mean().item()))
                kl_values.append(approx_kl)
                self.update_step += 1
                if float(weights["rl_coef"]) > 0.0 and self.target_kl > 0 and approx_kl > 1.5 * self.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "guide_loss": float(np.mean(guide_losses)) if guide_losses else 0.0,
            "gate_rate": float(np.mean(gate_rates)) if gate_rates else 0.0,
            "kl": float(np.mean(kl_values)) if kl_values else 0.0,
            "num_updates": float(len(actor_losses)),
            "stage": weights["stage"],
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "sector_id": int(self.sector_id),
            "act_dim": int(self.act_dim),
            "policy": copy.deepcopy(self.policy.state_dict()),
            "value_fn": copy.deepcopy(self.value_fn.state_dict()),
            "policy_opt": copy.deepcopy(self.policy_opt.state_dict()),
            "value_opt": copy.deepcopy(self.value_opt.state_dict()),
            "update_step": int(self.update_step),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        self.policy.load_state_dict(state["policy"])
        self.value_fn.load_state_dict(state["value_fn"])
        if "policy_opt" in state:
            self.policy_opt.load_state_dict(state["policy_opt"])
        if "value_opt" in state:
            self.value_opt.load_state_dict(state["value_opt"])
        self.update_step = int(state.get("update_step", 0))


class GuidedMultiAgentPPORolloutBuffer:
    def __init__(self, num_agents: int):
        self.buffers = [_PPOBuffer() for _ in range(int(num_agents))]

    def __len__(self) -> int:
        return len(self.buffers[0]) if self.buffers else 0

    def reset(self) -> None:
        for buffer in self.buffers:
            buffer.reset()

    def store(
        self,
        *,
        obs_list: Sequence[np.ndarray],
        act_list: Sequence[np.ndarray],
        rew_list: Sequence[float],
        value_list: Sequence[float],
        logp_list: Sequence[float],
        teacher_list: Sequence[np.ndarray],
        stock_returns_list: Sequence[np.ndarray],
        sector_budget_list: Sequence[float],
        teacher_sector_budget_list: Sequence[float],
    ) -> None:
        expected = len(self.buffers)
        if not (
            len(obs_list)
            == len(act_list)
            == len(rew_list)
            == len(value_list)
            == len(logp_list)
            == len(teacher_list)
            == len(stock_returns_list)
            == len(sector_budget_list)
            == len(teacher_sector_budget_list)
            == expected
        ):
            raise ValueError("GuidedMultiAgentPPORolloutBuffer.store length mismatch")
        for i, buffer in enumerate(self.buffers):
            buffer.store(
                obs=obs_list[i],
                action=act_list[i],
                reward=float(rew_list[i]),
                value=float(value_list[i]),
                logp=float(logp_list[i]),
                teacher=teacher_list[i],
                stock_returns=stock_returns_list[i],
                sector_budget=float(sector_budget_list[i]),
                teacher_sector_budget=float(teacher_sector_budget_list[i]),
            )

    def finish_paths(self, last_values: Sequence[float], gamma: float, lam: float) -> None:
        if len(last_values) != len(self.buffers):
            raise ValueError("GuidedMultiAgentPPORolloutBuffer.finish_paths length mismatch")
        for buffer, last_value in zip(self.buffers, last_values):
            buffer.finish_path(float(last_value), gamma=float(gamma), lam=float(lam))

    def get_agent_data(self, agent_idx: int, device: str, normalize_adv: bool) -> Dict[str, torch.Tensor]:
        return self.buffers[int(agent_idx)].get(device, normalize_adv=normalize_adv)


class GuidedMAPPOSystem:
    def __init__(self, agents: Sequence[GuidedPPOSectorAgent], active_sector_ids: Sequence[int]):
        self.agents = list(agents)
        self.active_sector_ids = [int(x) for x in active_sector_ids]
        self.num_agents = len(self.agents)

    def update(
        self,
        replay: GuidedMultiAgentPPORolloutBuffer,
        cfg: argparse.Namespace,
        scheduler: GuidanceScheduler,
        *,
        epoch: int,
        updates: int = 1,
    ) -> Dict[str, float]:
        del updates
        weights = scheduler.weights(max(int(epoch), 1))
        if len(self.agents) == 0 or len(replay) <= 0:
            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "guide_loss": 0.0,
                "gate_rate": 0.0,
                "kl": 0.0,
                "num_updates": 0.0,
                "stage": weights["stage"],
            }
        actor_losses: List[float] = []
        critic_losses: List[float] = []
        guide_losses: List[float] = []
        gate_rates: List[float] = []
        kl_values: List[float] = []
        num_updates = 0.0
        for i, agent in enumerate(self.agents):
            data = replay.get_agent_data(i, agent.device, normalize_adv=agent.normalize_adv)
            metrics = agent.update(data, cfg, scheduler, epoch)
            if metrics["num_updates"] > 0:
                actor_losses.append(float(metrics["actor_loss"]))
                critic_losses.append(float(metrics["critic_loss"]))
                guide_losses.append(float(metrics["guide_loss"]))
                gate_rates.append(float(metrics["gate_rate"]))
                kl_values.append(float(metrics.get("kl", 0.0)))
                num_updates += float(metrics["num_updates"])
        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "guide_loss": float(np.mean(guide_losses)) if guide_losses else 0.0,
            "gate_rate": float(np.mean(gate_rates)) if gate_rates else 0.0,
            "kl": float(np.mean(kl_values)) if kl_values else 0.0,
            "num_updates": float(num_updates),
            "stage": weights["stage"],
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "algo": "ppo",
            "active_sector_ids": list(self.active_sector_ids),
            "agents": [agent.state_dict() for agent in self.agents],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        packed_agents = list(state.get("agents", []))
        for agent, packed in zip(self.agents, packed_agents):
            agent.load_state_dict(packed)


def build_ppo_low_level_agents(
    *,
    obs_dim: int,
    active_sector_ids: Sequence[int],
    active_act_dims: Sequence[int],
    num_sectors: int,
    cfg: argparse.Namespace,
) -> Tuple[List[Optional[GuidedPPOSectorAgent]], List[GuidedPPOSectorAgent], None]:
    if bool(getattr(cfg, "share_low_level", False)):
        LOGGER.warning("[PPO] --share-low-level is not supported for independent PPO value heads; using per-sector PPO policies.")
    ppo_list: List[Optional[GuidedPPOSectorAgent]] = [None] * int(num_sectors)
    active_agents: List[GuidedPPOSectorAgent] = []
    for sector_id, act_dim in zip(active_sector_ids, active_act_dims):
        agent = GuidedPPOSectorAgent(
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            cfg=cfg,
            sector_id=int(sector_id),
        )
        ppo_list[int(sector_id)] = agent
        active_agents.append(agent)
    return ppo_list, active_agents, None


def _snapshot_run_state(agent: ASGHMARLAgent, low_system: Any, rl_algo: str) -> Dict[str, Any]:
    if rl_algo == "ppo":
        return {
            "format": "asg_hmarl_guided_ppo_v1",
            "rl_algo": "ppo",
            "high_level": agent.high_controller.state_dict(),
            "low_level": low_system.state_dict() if low_system is not None else {},
        }
    return agent.state_dict(low_system)


def _load_run_state(agent: ASGHMARLAgent, low_system: Any, state: Dict[str, Any], rl_algo: str) -> None:
    if not state:
        return
    if rl_algo == "ppo":
        if "high_level" in state:
            agent.high_controller.load_state_dict(state["high_level"])
        if low_system is not None and "low_level" in state:
            low_system.load_state_dict(state["low_level"])
        return
    agent.load_state_dict(state, low_system)


@torch.no_grad()
def evaluate_asg_hmarl(agent: ASGHMARLAgent, env: StockTradingEnv) -> tuple[float, float, np.ndarray, dict]:
    old_random_reset = bool(getattr(env, "if_random_reset", False))
    env.if_random_reset = False
    try:
        env.reset()
        maddpg_state = _extract_maddpg_state(env)
        done = False
        amount = [float(env.total_asset)]
        rewards: List[float] = []
        raw_returns: List[float] = []
        info = {}
        while not done:
            # Method.tex requires autonomous inference after fine-tuning: evaluation
            # must depend only on the learned policies and observable states.
            weights, _ = agent.act(
                env, maddpg_state, deterministic=True, query_teacher=False
            )
            _, reward, done, info = env.step(weights)
            maddpg_state = _extract_maddpg_state(env, info)
            amount.append(float(env.total_asset))
            rewards.append(float(reward))
            raw_returns.append(float(info.get("raw_return", reward)))

        amount_arr = np.asarray(amount, dtype=np.float64)
        peaks = np.maximum.accumulate(amount_arr)
        drawdowns = 1.0 - amount_arr / (peaks + 1e-12)
        stats = {
            "raw_ret_sum": float(np.sum(raw_returns)),
            "vol": float(np.std(raw_returns)) if len(raw_returns) >= 2 else 0.0,
            "max_drawdown": float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0,
            "monthly_sector_metrics": info.get("monthly_sector_metrics"),
        }
        stats.update(_portfolio_metrics(amount_arr))
        return float(np.sum(rewards)), float(info.get("cumret", float("nan"))), amount_arr, stats
    finally:
        env.if_random_reset = old_random_reset


def _build_teacher(
    env: StockTradingEnv,
    sector_to_indices: Sequence[np.ndarray],
    indicator_cfg: SectorIndicatorConfig,
    cfg: argparse.Namespace,
) -> AllocationScoreTeacher:
    try:
        news_index: Optional[TitleNewsIndex] = TitleNewsIndex.from_market(
            env.market, data_dir=os.path.join(PROJECT_DIR, "data"), num_stocks=cfg.num_stocks
        )
        LOGGER.info("[Teacher] title news loaded: %s", news_index.csv_path)
    except Exception as exc:
        LOGGER.warning("[Teacher] title news unavailable; continue without news titles: %s", exc)
        news_index = None

    endpoint = str(cfg.teacher_endpoint).strip()
    if not endpoint and str(cfg.teacher_mode).strip().lower() == "llm":
        endpoint = f"http://127.0.0.1:{int(cfg.port)}/api/generate"
    elif not endpoint:
        endpoint = None

    teacher_cfg = LLMTeacherConfig(
        model=cfg.llm_model,
        endpoint=endpoint,
        mode=cfg.teacher_mode,
        request_timeout=cfg.llm_timeout,
        max_retries=cfg.llm_max_retries,
        high_tau=cfg.high_teacher_tau,
        low_tau=cfg.low_teacher_tau,
        news_lookback_days=cfg.news_lookback_days,
        max_sector_titles=cfg.max_sector_titles,
        max_stock_titles=cfg.max_stock_titles,
        indicator_cfg=indicator_cfg,
        cache_path=cfg.teacher_cache_path,
        cache_enabled=cfg.teacher_cache_enabled,
    )
    if cfg.teacher_cache_enabled:
        LOGGER.info("[Teacher Cache] path=%s", cfg.teacher_cache_path)
    return AllocationScoreTeacher(
        num_sectors=cfg.num_sectors,
        sector_names=env.sector_names,
        sector_to_indices=sector_to_indices,
        news_index=news_index,
        cfg=teacher_cfg,
    )


def train_asg_hmarl(cfg: argparse.Namespace) -> None:
    cfg.device = _resolve_device(cfg.device)
    set_seed(cfg.seed, deterministic=cfg.deterministic)

    full_env = make_env(0, 10**9, "full", cfg)
    full_env.reset()
    train_beg, train_end, val_beg, val_end, test_beg, test_end = split_622(int(full_env.max_step))
    LOGGER.info(
        "[Split] Total=%d | Train:[%d,%d) Val:[%d,%d) Test:[%d,%d)",
        int(full_env.max_step),
        train_beg,
        train_end,
        val_beg,
        val_end,
        test_beg,
        test_end,
    )

    env = make_env(train_beg, train_end, "train", cfg)
    val_env = make_env(val_beg, val_end, "val", cfg)
    test_env = make_env(test_beg, test_end, "test", cfg)
    num_stocks = int(env.shares_num)
    cfg.num_sectors = int(getattr(env, "sector_num", cfg.num_sectors))
    sector_mapping = build_sector_mapping(
        num_stocks=num_stocks,
        num_sectors=cfg.num_sectors,
        stock_to_sector=getattr(env, "stock_to_sector", None),
    )
    active_sector_ids, active_act_dims = _active_sectors(sector_mapping.sector_to_indices)

    indicator_cfg = SectorIndicatorConfig(
        short_window=cfg.return_short_window,
        volatility_window=cfg.risk_vol_window,
        drawdown_window=cfg.risk_drawdown_window,
    )
    teacher = _build_teacher(env, sector_mapping.sector_to_indices, indicator_cfg, cfg)

    env.reset()
    maddpg_state0 = _extract_maddpg_state(env)
    obs_dim_env = int(np.asarray(maddpg_state0[active_sector_ids[0]], dtype=np.float32).reshape(-1).shape[0])
    obs_dim_low = obs_dim_env + (cfg.num_sectors + 1) + cfg.num_sectors
    high_state0 = build_high_level_state(env, 0, sector_mapping.sector_to_indices, indicator_cfg)

    rl_algo = _normalize_rl_algo(cfg.rl_algo)
    if rl_algo == "ppo":
        high_controller = GuidedBudgetPPO(
            state_dim=int(high_state0.shape[0]),
            action_dim=cfg.num_sectors + 1,
            cfg=cfg,
        )
        low_agents, active_agents, shared_bundle = build_ppo_low_level_agents(
            obs_dim=obs_dim_low,
            active_sector_ids=active_sector_ids,
            active_act_dims=active_act_dims,
            num_sectors=cfg.num_sectors,
            cfg=cfg,
        )
        LOGGER.info(
            "[Policy] high=PPO state_dim=%d action_dim=%d | low=independent-PPO obs_dim=%d active=%d shared=%s",
            int(high_state0.shape[0]),
            cfg.num_sectors + 1,
            obs_dim_low,
            len(active_agents),
            bool(shared_bundle is not None),
        )
    else:
        budget_cfg = BudgetDDPGConfig.from_namespace(cfg)
        high_controller = GuidedBudgetDDPG(
            state_dim=int(high_state0.shape[0]),
            action_dim=cfg.num_sectors + 1,
            cfg=budget_cfg,
        )
        low_agents, active_agents, shared_bundle = build_low_level_agents(
            obs_dim=obs_dim_low,
            active_sector_ids=active_sector_ids,
            active_act_dims=active_act_dims,
            num_sectors=cfg.num_sectors,
            cfg=cfg,
        )
        LOGGER.info(
            "[Policy] high=DDPG state_dim=%d action_dim=%d | low=MADDPG obs_dim=%d active=%d shared=%s",
            int(high_state0.shape[0]),
            cfg.num_sectors + 1,
            obs_dim_low,
            len(active_agents),
            bool(shared_bundle is not None),
        )
    LOGGER.info(
        "[Sector Indicators] returns=(return_%dd) risks=(volatility_%dd,max_drawdown_%dd) "
        "from aggregated sector price indices",
        cfg.return_short_window,
        cfg.risk_vol_window,
        cfg.risk_drawdown_window,
    )

    scheduler = GuidanceScheduler(
        GuidanceScheduleConfig(
            warmup_epochs=cfg.warmup_epochs,
            guided_epochs=cfg.guided_epochs,
            total_epochs=cfg.epochs,
            high_alpha_init=cfg.high_alpha_init,
            high_alpha_final=cfg.high_alpha_final,
            low_alpha_init=cfg.low_alpha_init,
            low_alpha_final=cfg.low_alpha_final,
            high_adv_epsilon=cfg.high_adv_epsilon,
            low_adv_epsilon=cfg.low_adv_epsilon,
            high_expl_warmup=cfg.high_level_expl_noise,
            low_expl_warmup=cfg.expl_noise,
            high_expl_guided_final=cfg.high_expl_guided_final,
            low_expl_guided_final=cfg.low_expl_guided_final,
            high_expl_finetune_final=cfg.high_expl_finetune_final,
            low_expl_finetune_final=cfg.low_expl_finetune_final,
            exploration_decay=cfg.exploration_decay,
        )
    )
    if rl_algo == "ppo":
        high_replay = _PPOBuffer()
        low_replay = GuidedMultiAgentPPORolloutBuffer(num_agents=len(active_agents))
        low_system = GuidedMAPPOSystem(
            agents=active_agents,
            active_sector_ids=active_sector_ids,
        )
    else:
        high_replay = GuidedBudgetReplayBuffer(
            state_dim=int(high_state0.shape[0]),
            action_dim=cfg.num_sectors + 1,
            size=cfg.high_level_buffer_size,
            device=cfg.device,
        )
        low_replay = GuidedMultiAgentReplayBuffer(
            obs_dim=obs_dim_low,
            act_dims=active_act_dims,
            size=cfg.buffer_size,
            device=cfg.device,
        )
        low_system = GuidedMADDPGSystem(
            agents=active_agents,
            obs_dim=obs_dim_low,
            act_dims=active_act_dims,
            cfg=cfg,
        )
    agent = ASGHMARLAgent(
        low_level_agents=low_agents,
        high_controller=high_controller,
        teacher=teacher,
        sector_to_indices=sector_mapping.sector_to_indices,
        num_stocks=num_stocks,
        device=cfg.device,
        high_level_interval=cfg.high_level_interval,
        indicator_cfg=indicator_cfg,
        inference_momentum_weight=cfg.inference_momentum_weight,
        inference_equity_exposure=cfg.inference_equity_exposure,
        momentum_lookback=cfg.momentum_lookback,
        momentum_topk=cfg.momentum_topk,
        momentum_skip=cfg.momentum_skip,
        momentum_rebalance_interval=cfg.momentum_rebalance_interval,
    )

    full_len_train = max(env.max_step - 1, 1)
    steps_per_epoch = cfg.steps_per_epoch if cfg.steps_per_epoch > 0 else full_len_train
    buy_cost_pct, sell_cost_pct = _trading_cost_pcts(env)
    best_val = -float("inf")
    best_val_cumret = float("nan")
    best_epoch = 0
    best_state: Optional[dict] = None
    train_curve: List[float] = []
    train_curve_path = ""
    global_step = 0
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        if rl_algo == "ppo":
            high_replay.reset()
            low_replay.reset()
        env.reset()
        maddpg_state = _extract_maddpg_state(env)
        epoch_rewards: List[float] = []
        high_actor_losses: List[float] = []
        high_critic_losses: List[float] = []
        high_guide_losses: List[float] = []
        low_actor_losses: List[float] = []
        low_critic_losses: List[float] = []
        low_guide_losses: List[float] = []
        low_gate_rates: List[float] = []
        epoch_schedule = scheduler.weights(epoch)
        epoch_stage = str(epoch_schedule["stage"])
        high_stage = epoch_stage
        low_stage = epoch_stage
        lr_info = {
            "progress": 0.0,
            "high_actor_lr": _cfg_float(cfg, ("high_level_actor_lr", "actor_lr"), 2e-4),
            "high_critic_lr": _cfg_float(cfg, ("high_level_critic_lr", "critic_lr"), 1e-3),
            "low_actor_lr": _cfg_float(cfg, ("actor_lr",), 2e-4),
            "low_critic_lr": _cfg_float(cfg, ("critic_lr",), 1e-3),
        }
        if rl_algo == "ddpg":
            lr_info = _apply_ddpg_finetune_lr_schedule(
                high_controller=high_controller,
                low_system=low_system,
                cfg=cfg,
                epoch=epoch,
                stage=epoch_stage,
            )
        high_expl_noise = float(epoch_schedule["high_expl_noise"])
        low_expl_noise = float(epoch_schedule["low_expl_noise"])
        if rl_algo == "ppo":
            high_expl_noise = 0.0
            low_expl_noise = 0.0
        prev_low_action_probs: List[Optional[np.ndarray]] = [None] * cfg.num_sectors
        info = {}
        last_done = True
        last_next_high_state = high_state0
        last_next_obs_active: List[np.ndarray] = []

        for t in range(steps_per_epoch):
            global_step += 1
            day_t = int(env.day)
            weights, action_info = agent.act(
                env,
                maddpg_state,
                deterministic=False,
                high_expl_noise=high_expl_noise,
                low_expl_noise=low_expl_noise,
            )
            prev_weights_full = _portfolio_weights_full(env, day_t)
            prev_sector_budget = _sector_budget_from_portfolio_weights(
                prev_weights_full,
                sector_mapping.sector_to_indices,
            )
            _, reward_env, done, info = env.step(weights)
            maddpg_next = _extract_maddpg_state(env, info)
            epoch_rewards.append(float(reward_env))

            terminal = bool(done or (t == steps_per_epoch - 1))
            realized_sector_returns = _sector_realized_returns(
                env,
                day_t,
                sector_mapping.sector_to_indices,
                action_info.low_action_probs,
            )
            high_trade_cost = _transaction_cost_from_delta(
                np.asarray(action_info.high_budget[1:], dtype=np.float64) - prev_sector_budget[1:],
                buy_cost_pct,
                sell_cost_pct,
            )
            high_return = float(np.dot(action_info.high_budget, realized_sector_returns)) - high_trade_cost
            high_reward = math.log(max(1.0 + high_return, 1e-8))
            next_high_state = build_high_level_state(
                env,
                agent._query_day(int(env.day)),
                sector_mapping.sector_to_indices,
                indicator_cfg,
            )
            if rl_algo == "ppo":
                high_rollout = getattr(high_controller, "last_rollout", None)
                if high_rollout is None:
                    raise RuntimeError("Missing high-level PPO rollout record")
                high_replay.store(
                    obs=action_info.high_state,
                    action=high_rollout.action,
                    reward=high_reward,
                    value=high_rollout.value,
                    logp=high_rollout.logp,
                    teacher=action_info.high_teacher_budget,
                    sector_returns=action_info.high_trailing_returns,
                )
            else:
                high_replay.store(
                    state=action_info.high_state,
                    action=action_info.high_budget,
                    reward=high_reward,
                    next_state=next_high_state,
                    done=terminal,
                    teacher=action_info.high_teacher_budget,
                    sector_returns=action_info.high_trailing_returns,
                )
            last_next_high_state = next_high_state

            next_high_budget = sanitize_prob_vector(
                high_controller.act(next_high_state, deterministic=True),
                cfg.num_sectors + 1,
                fallback_index=0,
            )
            obs_active: List[np.ndarray] = []
            act_active: List[np.ndarray] = []
            rew_active: List[float] = []
            next_obs_active: List[np.ndarray] = []
            teacher_active: List[np.ndarray] = []
            stock_returns_active: List[np.ndarray] = []
            sector_budget_active: List[float] = []
            teacher_sector_budget_active: List[float] = []
            value_active: List[float] = []
            logp_active: List[float] = []
            for sector_id in active_sector_ids:
                idx = sector_mapping.sector_to_indices[sector_id]
                local_probs = action_info.low_action_probs[sector_id]
                if (
                    action_info.low_states[sector_id] is None
                    or local_probs is None
                    or action_info.low_teacher_priors[sector_id] is None
                    or action_info.low_trailing_returns[sector_id] is None
                ):
                    raise RuntimeError(f"Missing low-level transition for sector {sector_id}")

                sector_ret = float(realized_sector_returns[sector_id + 1])
                prev_local_probs = prev_low_action_probs[sector_id]
                if prev_local_probs is None or np.asarray(prev_local_probs).shape != np.asarray(local_probs).shape:
                    prev_local_probs = np.zeros_like(np.asarray(local_probs, dtype=np.float32))
                low_trade_cost = _transaction_cost_from_delta(
                    np.asarray(local_probs, dtype=np.float64) - np.asarray(prev_local_probs, dtype=np.float64),
                    buy_cost_pct,
                    sell_cost_pct,
                )
                reward_k = math.log(max(1.0 + sector_ret - low_trade_cost, 1e-8))
                obs_active.append(action_info.low_states[sector_id])
                rew_active.append(float(reward_k))
                next_obs_active.append(agent.build_low_state(maddpg_next, next_high_budget, sector_id))
                teacher_active.append(action_info.low_teacher_priors[sector_id])
                stock_returns_active.append(action_info.low_trailing_returns[sector_id])
                sector_budget_active.append(float(action_info.high_budget[sector_id + 1]))
                teacher_sector_budget_active.append(float(action_info.high_teacher_budget[sector_id + 1]))
                if rl_algo == "ppo":
                    sector_agent = low_agents[sector_id]
                    low_rollout = getattr(sector_agent, "last_rollout", None)
                    if low_rollout is None:
                        raise RuntimeError(f"Missing low-level PPO rollout record for sector {sector_id}")
                    act_active.append(np.asarray(low_rollout.action, dtype=np.float32))
                    value_active.append(float(low_rollout.value))
                    logp_active.append(float(low_rollout.logp))
                else:
                    act_active.append(np.asarray(local_probs, dtype=np.float32))
                _ = idx

            if rl_algo == "ppo":
                low_replay.store(
                    obs_list=obs_active,
                    act_list=act_active,
                    rew_list=rew_active,
                    value_list=value_active,
                    logp_list=logp_active,
                    teacher_list=teacher_active,
                    stock_returns_list=stock_returns_active,
                    sector_budget_list=sector_budget_active,
                    teacher_sector_budget_list=teacher_sector_budget_active,
                )
            else:
                low_replay.store(
                    obs_list=obs_active,
                    act_list=act_active,
                    rew_list=rew_active,
                    next_obs_list=next_obs_active,
                    done=1.0 if terminal else 0.0,
                    teacher_list=teacher_active,
                    stock_returns_list=stock_returns_active,
                    sector_budget_list=sector_budget_active,
                    teacher_sector_budget_list=teacher_sector_budget_active,
                )
            last_next_obs_active = next_obs_active
            for sector_id in active_sector_ids:
                local_probs = action_info.low_action_probs[sector_id]
                if local_probs is not None:
                    prev_low_action_probs[sector_id] = np.asarray(local_probs, dtype=np.float32).copy()

            if rl_algo == "ddpg" and global_step % max(int(cfg.high_level_update_every), 1) == 0:
                high_metrics = high_controller.update(
                    high_replay,
                    scheduler,
                    epoch=epoch,
                    updates=cfg.high_level_updates_per_step,
                )
                high_stage = str(high_metrics["stage"])
                if high_metrics["num_updates"] > 0:
                    high_actor_losses.append(float(high_metrics["actor_loss"]))
                    high_critic_losses.append(float(high_metrics["critic_loss"]))
                    high_guide_losses.append(float(high_metrics["guide_loss"]))

            if (
                rl_algo == "ddpg"
                and len(low_replay) >= max(int(cfg.batch_size), int(cfg.update_after))
                and global_step % max(int(cfg.update_every), 1) == 0
            ):
                low_metrics = low_system.update(
                    low_replay,
                    cfg,
                    scheduler,
                    epoch=epoch,
                    updates=cfg.updates_per_step,
                )
                low_stage = str(low_metrics["stage"])
                if low_metrics["num_updates"] > 0:
                    low_actor_losses.append(float(low_metrics["actor_loss"]))
                    low_critic_losses.append(float(low_metrics["critic_loss"]))
                    low_guide_losses.append(float(low_metrics["guide_loss"]))
                    low_gate_rates.append(float(low_metrics["gate_rate"]))

            maddpg_state = maddpg_next
            last_done = bool(done)
            if done and not terminal:
                env.reset()
                maddpg_state = _extract_maddpg_state(env)
            if done:
                break

        if rl_algo == "ppo":
            if last_done:
                last_high_value = 0.0
                last_low_values = [0.0 for _ in active_agents]
            else:
                last_high_value = high_controller.value(last_next_high_state)
                last_low_values = [
                    float(active_agents[i].value(last_next_obs_active[i]))
                    for i in range(len(active_agents))
                ]
            high_replay.finish_path(
                last_high_value,
                gamma=float(getattr(high_controller, "gamma", cfg.gamma)),
                lam=float(cfg.ppo_lam),
            )
            low_replay.finish_paths(
                last_low_values,
                gamma=float(cfg.gamma),
                lam=float(cfg.ppo_lam),
            )
            high_metrics = high_controller.update(
                high_replay,
                scheduler,
                epoch=epoch,
                updates=cfg.high_level_updates_per_step,
            )
            high_stage = str(high_metrics["stage"])
            if high_metrics["num_updates"] > 0:
                high_actor_losses.append(float(high_metrics["actor_loss"]))
                high_critic_losses.append(float(high_metrics["critic_loss"]))
                high_guide_losses.append(float(high_metrics["guide_loss"]))

            low_metrics = low_system.update(
                low_replay,
                cfg,
                scheduler,
                epoch=epoch,
                updates=cfg.updates_per_step,
            )
            low_stage = str(low_metrics["stage"])
            if low_metrics["num_updates"] > 0:
                low_actor_losses.append(float(low_metrics["actor_loss"]))
                low_critic_losses.append(float(low_metrics["critic_loss"]))
                low_guide_losses.append(float(low_metrics["guide_loss"]))
                low_gate_rates.append(float(low_metrics["gate_rate"]))

        epoch_score = _compute_discounted_return(epoch_rewards, cfg.gamma)
        train_curve.append(epoch_score)
        train_curve_path = _save_train_curve(
            train_curve,
            env.market,
            cfg.seed,
            cfg.num_sectors,
            cfg.high_level_interval,
        )

        eval_interval = max(int(cfg.eval_every), 1)
        if epoch_stage == "finetune" and epoch % eval_interval == 0 and epoch >=50:
        # if epoch % eval_interval == 0:
            val_score, cumret_val, _, val_stats = evaluate_asg_hmarl(agent, val_env)
            selection_score = _checkpoint_score(cfg.checkpoint_metric, cumret_val, val_stats)
            if selection_score > best_val:
                best_val = float(selection_score)
                best_val_cumret = float(cumret_val)
                best_epoch = int(epoch)
                best_state = copy.deepcopy(_snapshot_run_state(agent, low_system, rl_algo))
                if cfg.ckpt:
                    ckpt_path = os.path.join(PROJECT_DIR, cfg.ckpt) if not os.path.isabs(cfg.ckpt) else cfg.ckpt
                    ckpt_parent = os.path.dirname(ckpt_path)
                    if ckpt_parent:
                        os.makedirs(ckpt_parent, exist_ok=True)
                    torch.save(best_state, ckpt_path)
                LOGGER.info(
                    "[Eval] New best epoch=%d | metric=%s score=%.4f | "
                    "Val Cumx=%.4f ARR=%.4f SR=%.4f SOR=%.4f CR=%.4f | checkpoint=%s",
                    epoch,
                    cfg.checkpoint_metric,
                    selection_score,
                    cumret_val,
                    val_stats["arr"],
                    val_stats["sharpe"],
                    val_stats["sortino"],
                    val_stats["calmar"],
                    cfg.ckpt or "disabled",
                )
            test_score = float("nan")
            cumret_test = float("nan")
        else:
            val_score = float("nan")
            test_score = float("nan")
            cumret_val = float("nan")
            cumret_test = float("nan")

        elapsed = (time.time() - start_time) / 60.0
        LOGGER.info(
            "Epoch %04d | stage H/L=%s/%s | "
            "Expl H/L %.4f/%.4f | "
            "LR H[a %.2e c %.2e] L[a %.2e c %.2e] | "
            "H loss[a %.4f c %.4f kl %.4f] | L loss[a %.4f c %.4f kl %.4f gate %.3f] | "
            "Train Obj %.4f | Val Cumx %.4f | Test Cumx %.4f | %.1f min | Replay H/L %d/%d",
            epoch,
            high_stage,
            low_stage,
            high_expl_noise,
            low_expl_noise,
            float(lr_info["high_actor_lr"]),
            float(lr_info["high_critic_lr"]),
            float(lr_info["low_actor_lr"]),
            float(lr_info["low_critic_lr"]),
            float(np.mean(high_actor_losses)) if high_actor_losses else 0.0,
            float(np.mean(high_critic_losses)) if high_critic_losses else 0.0,
            float(np.mean(high_guide_losses)) if high_guide_losses else 0.0,
            float(np.mean(low_actor_losses)) if low_actor_losses else 0.0,
            float(np.mean(low_critic_losses)) if low_critic_losses else 0.0,
            float(np.mean(low_guide_losses)) if low_guide_losses else 0.0,
            float(np.mean(low_gate_rates)) if low_gate_rates else 0.0,
            epoch_score,
            cumret_val,
            cumret_test,
            elapsed,
            len(high_replay),
            len(low_replay),
        )
        if str(cfg.teacher_mode).strip().lower() != "heuristic" and cfg.teacher_cache_enabled:
            hits = _int_counter(getattr(teacher, "cache_hits", 0))
            misses = _int_counter(getattr(teacher, "cache_misses", 0))
            writes = _int_counter(getattr(teacher, "cache_writes", 0))
            LOGGER.info(f"[Teacher Cache] hits={hits} misses={misses} writes={writes}")

    if best_state is not None:
        _load_run_state(agent, low_system, best_state, rl_algo)
    else:
        best_epoch = cfg.epochs
        best_val = float("nan")
        best_val_cumret = float("nan")

    final_val_score, final_cumret_val, _, _ = evaluate_asg_hmarl(agent, val_env)
    test_score, cumret_test, amount_test, test_stats = evaluate_asg_hmarl(agent, test_env)
    final_amount_path, final_monthly_path = _save_eval_outputs(
        amount_test,
        test_stats.get("monthly_sector_metrics"),
        test_env.market,
        cfg.seed,
        cfg.num_sectors,
        cfg.high_level_interval,
        cfg.timestamp,
    )
    if cfg.ckpt:
        ckpt_path = os.path.join(PROJECT_DIR, cfg.ckpt) if not os.path.isabs(cfg.ckpt) else cfg.ckpt
        ckpt_parent = os.path.dirname(ckpt_path)
        if ckpt_parent:
            os.makedirs(ckpt_parent, exist_ok=True)
        torch.save(_snapshot_run_state(agent, low_system, rl_algo), ckpt_path)
        LOGGER.info("[Checkpoint] saved %s", ckpt_path)

    LOGGER.info(
        "[Final Eval] Best epoch=%d | checkpoint_metric=%s score=%.4f | Best Val Cumx=%.4f | Final Val Score=%.4f | "
        "Final Val Cumx=%.4f | Test Score=%.4f | Test Cumx=%.4f | "
        "Test Vol=%.4f | Test MDD=%.4f | curve=%s | monthly=%s",
        best_epoch,
        cfg.checkpoint_metric,
        best_val,
        best_val_cumret,
        final_val_score,
        final_cumret_val,
        test_score,
        cumret_test,
        test_stats["vol"],
        test_stats["max_drawdown"],
        final_amount_path,
        final_monthly_path,
    )
    LOGGER.info("[Output] train cumulative reward curve: %s", train_curve_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--market", type=str, default="LSE")
    p.add_argument("--port", type=int, default=6019)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--num-stocks", type=int, default=0, help="Dataset stock count; 0 keeps the sector_num * 5 default")
    p.add_argument("--num-sectors", type=int, default=3)
    p.add_argument("--rl-algo", "--rl", type=str, default="ddpg", choices=["ddpg", "ppo"])

    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--warmup-epochs", type=int, default=20)
    p.add_argument("--guided-epochs", type=int, default=80)
    p.add_argument("--steps-per-epoch", type=int, default=0)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--risk-window", type=int, default=20)
    p.add_argument("--vol-penalty-coef", type=float, default=0.0)
    p.add_argument("--drawdown-penalty-coef", type=float, default=0.0)
    p.add_argument("--tau", type=float, default=5e-3)
    p.add_argument("--pi-lr", "--actor-lr", dest="actor_lr", type=float, default=2e-4)
    p.add_argument("--vf-lr", "--critic-lr", dest="critic_lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--buffer-size", type=int, default=15_000)
    p.add_argument("--update-after", type=int, default=2000)
    p.add_argument("--update-every", type=int, default=10)
    p.add_argument("--train-iters", "--updates-per-step", dest="updates_per_step", type=int, default=2)
    p.add_argument("--expl-noise", type=float, default=0.2)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden-sizes", type=int, nargs="+", default=None)
    p.add_argument("--critic-embed-dim", type=int, default=64)
    p.add_argument("--critic-attn-dim", type=int, default=64)
    p.add_argument("--critic-attn-heads", type=int, default=1)
    p.add_argument("--low-level-critic-type", type=str, default="mlp", choices=["attention", "mlp"])
    p.add_argument("--low-level-critic-hidden-sizes", type=int, nargs="+", default=None)
    p.add_argument("--ppo-lam", type=float, default=0.95)
    p.add_argument("--ppo-clip-ratio", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=10)
    p.add_argument("--ppo-minibatch-size", type=int, default=0)
    p.add_argument("--ppo-target-kl", type=float, default=0.02)
    p.add_argument("--ppo-ent-coef", type=float, default=0.01)
    p.add_argument("--ppo-log-std-init", type=float, default=-0.5)
    p.add_argument("--ppo-normalize-adv", dest="ppo_normalize_adv", action="store_true")
    p.add_argument("--no-ppo-normalize-adv", dest="ppo_normalize_adv", action="store_false")
    p.set_defaults(ppo_normalize_adv=True)

    p.add_argument("--deterministic", action="store_true")
    p.set_defaults(deterministic=True) 
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument(
        "--checkpoint-metric",
        type=str,
        default="sharpe",
        choices=["cumret", "arr", "sharpe", "sortino", "calmar"],
        help="Validation-only metric used to select the final checkpoint.",
    )
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--results_dir_name", type=str, default="results_asg_hmarl/")

    p.add_argument("--high-level-interval", type=int, default=1)
    p.add_argument("--inference-momentum-weight", type=float, default=0.0)
    p.add_argument("--inference-equity-exposure", type=float, default=1.0)
    p.add_argument("--momentum-lookback", type=int, default=5)
    p.add_argument("--momentum-topk", type=int, default=30)
    p.add_argument("--momentum-skip", type=int, default=0)
    p.add_argument("--momentum-rebalance-interval", type=int, default=1)
    p.add_argument("--actor-update-freq", type=int, default=2)
    p.add_argument("--high-level-actor-update-freq", type=int, default=None)
    p.add_argument("--high-level-update-every", type=int, default=10) # org:20
    p.add_argument("--high-level-hidden", type=int, nargs="+", default=None)
    p.add_argument("--high-level-actor-lr", type=float, default=2e-4)
    p.add_argument("--high-level-critic-lr", type=float, default=1e-3)
    p.add_argument("--high-level-gamma", type=float, default=None)
    p.add_argument("--high-level-tau", type=float, default=5e-3)
    p.add_argument("--high-level-grad-clip", type=float, default=None)
    p.add_argument("--high-level-batch-size", type=int, default=512)
    p.add_argument("--high-level-buffer-size", type=int, default=10_000)
    p.add_argument("--high-level-update-after", type=int, default=2000)
    p.add_argument("--high-level-updates-per-step", type=int, default=1)
    p.add_argument("--high-level-expl-noise", type=float, default=0.1)
    p.add_argument("--exploration-decay", type=str, default="linear", choices=["cosine", "linear"])
    p.add_argument("--high-expl-guided-final", type=float, default=0.05)
    p.add_argument("--low-expl-guided-final", type=float, default=0.1)
    p.add_argument("--high-expl-finetune-final", type=float, default=0.005)
    p.add_argument("--low-expl-finetune-final", type=float, default=0.01)

    p.add_argument("--share-low-level", dest="share_low_level", action="store_true")
    p.add_argument("--no-share-low-level", dest="share_low_level", action="store_false")
    p.set_defaults(share_low_level=False) # org:False

    p.add_argument("--teacher-mode", type=str, default="llm", choices=["heuristic", "auto", "llm"])
    p.add_argument("--teacher-endpoint", type=str, default="")
    p.add_argument(
        "--teacher-cache-path",
        type=str,
        default=None,
    )
    p.add_argument("--no-teacher-cache", dest="teacher_cache_enabled", action="store_false")
    p.set_defaults(teacher_cache_enabled=True)
    p.add_argument("--llm-model", type=str, default="llama3.1") # llama3.1", mistral, gemma4:e2b, glm4,gemma4:e4b,qwen3:8b 
    p.add_argument("--llm-timeout", type=float, default=40.0)
    p.add_argument("--llm-max-retries", type=int, default=20)
    p.add_argument("--high-teacher-tau", type=float, default=2.0)
    p.add_argument("--low-teacher-tau", type=float, default=2.0)
    p.add_argument("--news-lookback-days", type=int, default=1)
    p.add_argument("--max-sector-titles", type=int, default=8)
    p.add_argument("--max-stock-titles", type=int, default=4)

    p.add_argument("--return-short-window", type=int, default=21)
    p.add_argument("--risk-vol-window", type=int, default=21)
    p.add_argument("--risk-drawdown-window", type=int, default=21)

    p.add_argument("--high-alpha-init", type=float, default=0.1)
    p.add_argument("--high-alpha-final", type=float, default=0.1)# org:0
    p.add_argument("--low-alpha-init", type=float, default=0.1)
    p.add_argument("--low-alpha-final", type=float, default=0.1) # org:0
    p.add_argument("--high-adv-epsilon", type=float, default=0.0)
    p.add_argument("--low-adv-epsilon", type=float, default=0.0)
    p.add_argument("--finetune-lr-decay", dest="finetune_lr_decay", action="store_true")
    p.add_argument("--no-finetune-lr-decay", dest="finetune_lr_decay", action="store_false")
    p.set_defaults(finetune_lr_decay=True)
    p.add_argument("--finetune-high-actor-lr-final-mult", type=float, default=0.10)
    p.add_argument("--finetune-low-actor-lr-final-mult", type=float, default=0.05)
    p.add_argument("--finetune-high-critic-lr-final-mult", type=float, default=0.20)
    p.add_argument("--finetune-low-critic-lr-final-mult", type=float, default=0.20)
    p.add_argument("--div", type=float, default=1)
    cfg = p.parse_args()
    cfg.rl_algo = _normalize_rl_algo(cfg.rl_algo)
    if cfg.num_stocks < 0:
        p.error("--num-stocks must be non-negative")
    if not 0.0 <= cfg.inference_momentum_weight <= 1.0:
        p.error("--inference-momentum-weight must be in [0, 1]")
    if not 0.0 <= cfg.inference_equity_exposure <= 1.0:
        p.error("--inference-equity-exposure must be in [0, 1]")
    if cfg.momentum_lookback <= 0 or cfg.momentum_topk <= 0:
        p.error("--momentum-lookback and --momentum-topk must be positive")
    if cfg.momentum_skip < 0 or cfg.momentum_skip >= cfg.momentum_lookback:
        p.error("--momentum-skip must be in [0, momentum-lookback)")
    if cfg.momentum_rebalance_interval <= 0:
        p.error("--momentum-rebalance-interval must be positive")
    if cfg.teacher_cache_path is None:
        dataset_suffix = f"_n{cfg.num_stocks}_s{cfg.num_sectors}" if cfg.num_stocks > 0 else ""
        cfg.teacher_cache_path = os.path.join(
            PROJECT_DIR, "run", "cache", f"asg_hmarl_teacher_cache_{cfg.llm_model}{dataset_suffix}.json"
        )

    if cfg.hidden_sizes is None:
        cfg.hidden_sizes =[64, 32, 32]
    if cfg.low_level_critic_hidden_sizes is None:
        cfg.low_level_critic_hidden_sizes = (
            [256, 128, 64] if cfg.low_level_critic_type == "mlp" else list(cfg.hidden_sizes)
        )
    if cfg.warmup_epochs < 0 or cfg.guided_epochs < 0:
        p.error("--warmup-epochs and --guided-epochs must be non-negative")
    if cfg.warmup_epochs + cfg.guided_epochs >= cfg.epochs:
        p.error("warmup_epochs + guided_epochs must be smaller than --epochs to leave a fine-tuning stage")
    cfg.high_level_buffer_size = int(cfg.buffer_size / 1)
    cfg.low_teacher_tau = cfg.high_teacher_tau
    cfg.high_level_update_every = cfg.update_every * 1
    cfg.high_level_batch_size = cfg.batch_size
    cfg.low_alpha_init = cfg.high_alpha_init
    algo_prefix = "" if cfg.rl_algo == "ddpg" else f"{cfg.rl_algo}"
    cfg.results_dir_name = (
        cfg.results_dir_name
        + f"{algo_prefix}{cfg.low_level_critic_type}_gamma{cfg.gamma}_epo{cfg.epochs}_sha"
        + str(cfg.share_low_level)
        + f"bs_{cfg.buffer_size}_tau{cfg.high_teacher_tau}_{cfg.update_every}_{cfg.batch_size}_mg{cfg.max_grad_norm}_hu{cfg.high_level_update_every}_inter{cfg.high_level_interval}_ga{cfg.high_alpha_init}_{cfg.llm_model}x1"
    )
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    LOGGER, log_path = _setup_logger(cfg.market)
    LOGGER.info("[Logging] Log file: %s", log_path)
    _log_run_config(LOGGER, cfg)
    train_asg_hmarl(cfg)
