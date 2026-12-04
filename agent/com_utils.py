from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable NumPy softmax."""
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)


def softmax_torch(x: torch.Tensor, axis: int = -1) -> torch.Tensor:
    """Numerically stable torch softmax that preserves the autograd graph."""
    x = x - torch.amax(x, dim=axis, keepdim=True)
    e = torch.exp(x)
    return e / (torch.sum(e, dim=axis, keepdim=True) + 1e-12)


def _sanitize_prob_vector(vec: np.ndarray, size: int, cash_index: int = 0) -> np.ndarray:
    """Convert a vector into a valid probability distribution: nonnegative, finite, and summing to 1."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size != size:
        out = np.zeros(size, dtype=np.float32)
        out[cash_index] = 1.0
        return out
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, None)
    s = float(arr.sum())
    if s <= 1e-8:
        arr[:] = 0.0
        arr[cash_index] = 1.0
    else:
        arr /= s
    return arr.astype(np.float32)


def _parse_sector_names(sector_names: Optional[Any]) -> List[str]:
    """Best-effort parsing of raw sector names from different input formats."""
    parsed: List[str] = []
    if sector_names is None:
        return parsed

    if hasattr(sector_names, "files"):
        try:
            files = getattr(sector_names, "files", [])
            if files:
                raw = np.asarray(sector_names[files[0]], dtype=object).reshape(-1)
                parsed = [str(x) for x in raw.tolist()]
        except Exception:
            parsed = []
    else:
        try:
            raw = np.asarray(sector_names, dtype=object).reshape(-1)
            parsed = [str(x) for x in raw.tolist()]
        except Exception:
            parsed = []

    return [name.strip() for name in parsed if str(name).strip()]


def _normalize_sector_names(sector_names: Optional[Any], num_sectors: int) -> List[str]:
    """
    Normalize sector names from different sources into a string list of length num_sectors.
    Supports list/tuple/ndarray inputs and NpzFile objects returned by np.load.
    """
    parsed = _parse_sector_names(sector_names)
    if sector_names is None:
        return [f"Sector-{k}" for k in range(num_sectors)]
    if len(parsed) < num_sectors:
        parsed.extend([f"Sector-{k}" for k in range(len(parsed), num_sectors)])
    return parsed[:num_sectors]


def _safe_float(x: Any, default: float = 0.0) -> float:
    """Best-effort scalar-to-float conversion; return default on failure."""
    if x is None:
        return float(default)
    if isinstance(x, torch.Tensor):
        try:
            return float(x.detach().cpu().reshape(-1)[0].item())
        except Exception:
            return float(default)
    try:
        return float(x)
    except Exception:
        return float(default)


def _to_action_numpy(action_like: Any) -> np.ndarray:
    """Normalize action outputs from torch, NumPy, or list inputs."""
    if isinstance(action_like, torch.Tensor):
        action_like = action_like.detach().cpu().numpy()
    return np.asarray(action_like, dtype=np.float32).reshape(-1)


def _to_sector_env_state(env_state: Any, sector_id: int, num_sectors: int) -> np.ndarray:
    """
    Extract a sector-local state from a global env_state or per-sector state container.
    Supports:
    - a single 1D ndarray, treated as a legacy global state;
    - a length-K list/tuple, treated as one state per sector;
    - a 2D array with shape (K, D), treated as one state per sector;
    - dict keys `maddpg_state`, `sector_state`, or `sector_states`.
    """
    state_like = env_state
    if isinstance(state_like, dict):
        for key in ("maddpg_state", "sector_state", "sector_states"):
            if key in state_like:
                state_like = state_like[key]
                break

    if isinstance(state_like, (list, tuple)):
        if len(state_like) != num_sectors:
            raise ValueError(
                f"Expected {num_sectors} sector states, got {len(state_like)}"
            )
        state_like = state_like[sector_id]
        return np.asarray(state_like, dtype=np.float32).reshape(-1)

    arr = np.asarray(state_like, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == num_sectors:
        return np.asarray(arr[sector_id], dtype=np.float32).reshape(-1)
    return arr.reshape(-1)


def _unpack_low_level_action_output(raw_output: Any) -> tuple[np.ndarray, float, float]:
    """
    Support common low-level actor output formats:
    - PPO-style: (action, value, logp)
    - partial implementations: (action, value)
    - common DDPG/MADDPG style: action
    """
    action: Any = raw_output
    value = 0.0
    logp = 0.0

    if isinstance(raw_output, (tuple, list)):
        if len(raw_output) >= 1:
            action = raw_output[0]
        if len(raw_output) >= 2:
            value = _safe_float(raw_output[1], 0.0)
        if len(raw_output) >= 3:
            logp = _safe_float(raw_output[2], 0.0)

    return _to_action_numpy(action), float(value), float(logp)


def _call_low_level_agent(agent: Any, obs: np.ndarray, deterministic: bool) -> tuple[np.ndarray, float, float]:
    """Call a low-level agent through a unified PPO/DDPG/MADDPG-compatible interface."""
    if deterministic:
        if hasattr(agent, "act_det"):
            raw = agent.act_det(obs)  # type: ignore[attr-defined]
        elif hasattr(agent, "act"):
            raw = agent.act(obs)  # type: ignore[attr-defined]
        else:
            raise AttributeError(f"low-level agent {type(agent).__name__} has no act/act_det method")
    else:
        if hasattr(agent, "act"):
            raw = agent.act(obs)  # type: ignore[attr-defined]
        else:
            raise AttributeError(f"low-level agent {type(agent).__name__} has no act method")
    return _unpack_low_level_action_output(raw)


def _normalize_sector_key(name: Any) -> str:
    return " ".join(str(name).strip().lower().split())


def _normalize_context_result(result: Any, missing_result_placeholder: str) -> str:
    text = " ".join(str(result).strip().split())
    return text if text else str(missing_result_placeholder)


@dataclass(frozen=True)
class MarketContextTable:
    """Cache a market-level sector news context table."""

    market: str
    csv_path: str
    dates: Tuple[str, ...]
    by_date: Dict[str, Dict[str, str]]


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data"


@lru_cache(maxsize=16)
def load_market_context_table(
    market: str,
    model: str,
    data_dir: Optional[str] = None,
) -> MarketContextTable:
    market = str(market).strip()
    if not market:
        raise ValueError("market must be a non-empty string")

    base_dir = Path(data_dir).expanduser().resolve() if data_dir else _default_data_dir()
    csv_path = base_dir / f"{market}_context_{model}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"market context file not found: {csv_path}")

    dates: List[str] = []
    by_date: Dict[str, Dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        required_columns = {"date", "sector", "result"}
        missing_columns = sorted(required_columns.difference(fieldnames))
        if missing_columns:
            raise ValueError(
                f"context csv {csv_path} is missing required columns: {missing_columns}"
            )

        for row in reader:
            date = str(row.get("date", "")).strip()
            sector = str(row.get("sector", "")).strip()
            result = str(row.get("result", ""))
            if not date:
                continue
            if date not in by_date:
                dates.append(date)
                by_date[date] = {}
            if sector:
                by_date[date][_normalize_sector_key(sector)] = _normalize_context_result(
                    result,
                    missing_result_placeholder="",
                )

    if not dates:
        raise ValueError(f"context csv {csv_path} does not contain any usable rows")

    return MarketContextTable(
        market=market,
        csv_path=str(csv_path),
        dates=tuple(dates),
        by_date=by_date,
    )


def resolve_env_absolute_day(env: Any, day: int) -> int:
    """Map a local day in a sliced environment back to the full-data index."""
    local_day = max(int(day), 0)
    beg_idx = max(int(getattr(env, "beg_idx", 0)), 0)
    full_len = int(getattr(env, "full_data_len", 0))
    absolute_day = beg_idx + local_day
    if full_len > 0:
        absolute_day = min(absolute_day, full_len - 1)
    return max(absolute_day, 0)


def build_sector_text_context(
    market: str,
    model: str,
    sector_names: Optional[Any],
    absolute_day: int,
    expected_total_days: Optional[int] = None,
    data_dir: Optional[str] = None,
    missing_result_placeholder: str = "",
) -> Dict[str, Any]:
    """
    Return aligned text context for market, absolute_day, and sector_names.
    The returned format can be injected directly into an LLM prompt.
    """
    table = load_market_context_table(market=market, model=model, data_dir=data_dir)
    if expected_total_days is not None:
        expected_total_days = int(expected_total_days)
        if expected_total_days > 0 and len(table.dates) != expected_total_days:
            raise ValueError(
                f"context date count mismatch for {market}: "
                f"csv_dates={len(table.dates)} vs expected_total_days={expected_total_days}"
            )

    ordered_sector_names = _parse_sector_names(sector_names)
    if not ordered_sector_names:
        raise ValueError("sector_names must provide at least one sector for context alignment")

    day_index = int(np.clip(int(absolute_day), 0, len(table.dates) - 1))
    context_date = table.dates[day_index]
    date_sector_map = table.by_date.get(context_date, {})
    summaries: List[str] = []
    for sector_name in ordered_sector_names:
        sector_key = _normalize_sector_key(sector_name)
        summaries.append(
            _normalize_context_result(
                date_sector_map.get(sector_key, ""),
                missing_result_placeholder=missing_result_placeholder,
            )
        )

    return {
        "sector_news_summary": summaries,
    }

@dataclass
class SectorMapping:
    """Container for stock-to-sector mapping relationships."""

    stock_to_sector: np.ndarray  # shape (N,), int in [0, K-1]
    sector_to_indices: List[np.ndarray]  # length K; each entry contains stock indices for that sector


def build_sector_mapping(
    num_stocks: int,
    num_sectors: int,
    stock_to_sector: Optional[np.ndarray] = None,
) -> SectorMapping:
    """
    Build a SectorMapping:
    - use stock_to_sector directly if provided;
    - otherwise split stocks evenly across num_sectors sectors for debugging only.
    """
    if num_stocks <= 0:
        raise ValueError(f"num_stocks must be positive, got {num_stocks}")
    if num_sectors <= 0:
        raise ValueError(f"num_sectors must be positive, got {num_sectors}")

    if stock_to_sector is None:
        l = []
        for i in range(num_stocks):
            l.append((int(i / (num_stocks / num_sectors))))
        stock_to_sector = np.array(l)
    else:
        stock_to_sector = np.asarray(stock_to_sector, dtype=np.int64).reshape(-1)
        if stock_to_sector.shape[0] != num_stocks:
            raise ValueError(
                f"stock_to_sector length mismatch: {stock_to_sector.shape[0]} vs {num_stocks}"
            )
        if np.any((stock_to_sector < 0) | (stock_to_sector >= num_sectors)):
            raise ValueError(
                f"stock_to_sector values must be in [0, {num_sectors - 1}]"
            )

    sector_to_indices: List[np.ndarray] = []
    for k in range(num_sectors):
        idx = np.where(stock_to_sector == k)[0]
        if idx.size == 0:
            print(f"[build_sector_mapping] Warning: sector {k} has no stocks.")
        sector_to_indices.append(idx)

    return SectorMapping(stock_to_sector=stock_to_sector, sector_to_indices=sector_to_indices)


__all__ = [
    "MarketContextTable",
    "SectorMapping",
    "_call_low_level_agent",
    "_normalize_sector_names",
    "_safe_float",
    "_sanitize_prob_vector",
    "_to_action_numpy",
    "_to_sector_env_state",
    "_unpack_low_level_action_output",
    "build_sector_text_context",
    "build_sector_mapping",
    "load_market_context_table",
    "resolve_env_absolute_day",
    "softmax_np",
    "softmax_torch",
]
