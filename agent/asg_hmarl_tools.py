from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .com_utils import resolve_env_absolute_day


SCORE_VALUES = np.asarray([-2, -1, 0, 1, 2], dtype=np.int64)


def normalize_name(value: Any) -> str:
    return " ".join(str(value).strip().lower().split())


def softmax_scores(scores: np.ndarray, tau: float, size: int) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.size != int(size):
        arr = np.zeros(int(size), dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    logits = float(tau) * arr
    logits = logits - float(np.max(logits))
    exp = np.exp(logits)
    out = exp / (float(np.sum(exp)) + 1e-12)
    return out.astype(np.float32)


def coerce_discrete_scores(values: Any, size: int) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    except Exception:
        return None
    if arr.size != int(size):
        return None
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.rint(arr).astype(np.int64)
    arr = np.clip(arr, int(SCORE_VALUES.min()), int(SCORE_VALUES.max()))
    return arr.astype(np.int64)


def sanitize_prob_vector(values: Any, size: int, fallback_index: int = 0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != int(size):
        out = np.zeros(int(size), dtype=np.float32)
        out[int(fallback_index)] = 1.0
        return out
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, None)
    total = float(np.sum(arr))
    if total <= 1e-12:
        arr[:] = 0.0
        arr[int(fallback_index)] = 1.0
    else:
        arr /= total
    return arr.astype(np.float32)


def _clean_title(value: Any) -> str:
    text = " ".join(str(value).strip().split())
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    return text[:50]


def _append_unique(dst: List[str], values: Iterable[str], max_items: int) -> None:
    seen = set(dst)
    for value in values:
        text = _clean_title(value)
        if not text or text in seen:
            continue
        dst.append(text)
        seen.add(text)
        if len(dst) >= int(max_items):
            return


@dataclass(frozen=True)
class TitleNewsIndex:
    """Title-only news lookup backed by *_stock_with_news.csv.

    The `description` column is intentionally ignored.  This keeps the LLM
    evidence aligned with the method requirement that news uses titles only.
    """

    market: str
    csv_path: str
    dates: Tuple[str, ...]
    tickers: Tuple[str, ...]
    ticker_to_industry: Dict[str, str]
    titles_by_date_sector: Dict[Tuple[str, str], Tuple[str, ...]]
    titles_by_date_ticker: Dict[Tuple[str, str], Tuple[str, ...]]

    @classmethod
    def from_market(
        cls, market: str, data_dir: Optional[str] = None, *, num_stocks: int = 0
    ) -> "TitleNewsIndex":
        market = str(market).strip()
        if not market:
            raise ValueError("market must be a non-empty string")
        base_dir = Path(data_dir).expanduser().resolve() if data_dir else Path(__file__).resolve().parents[1] / "data"
        suffix = f"_{num_stocks}" if num_stocks > 0 else ""
        csv_path = base_dir / f"{market}_stock_with_news{suffix}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"title news csv not found: {csv_path}")

        dates: List[str] = []
        seen_dates = set()
        tickers: List[str] = []
        seen_tickers = set()
        ticker_to_industry: Dict[str, str] = {}
        by_sector_tmp: Dict[Tuple[str, str], List[str]] = {}
        by_ticker_tmp: Dict[Tuple[str, str], List[str]] = {}

        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            required = {"Date", "Ticker", "Industry", "title"}
            missing = sorted(required.difference(fieldnames))
            if missing:
                raise ValueError(f"{csv_path} is missing required columns: {missing}")

            for row in reader:
                date = str(row.get("Date", "")).strip()
                ticker = str(row.get("Ticker", "")).strip()
                industry = str(row.get("Industry", "")).strip()
                title = _clean_title(row.get("title", ""))
                if not date or not ticker:
                    continue
                if date not in seen_dates:
                    dates.append(date)
                    seen_dates.add(date)
                if ticker not in seen_tickers:
                    tickers.append(ticker)
                    seen_tickers.add(ticker)
                if ticker and industry:
                    ticker_to_industry.setdefault(ticker, industry)
                if not title:
                    continue

                sector_key = (date, normalize_name(industry))
                ticker_key = (date, ticker)
                by_sector_tmp.setdefault(sector_key, [])
                by_ticker_tmp.setdefault(ticker_key, [])
                _append_unique(by_sector_tmp[sector_key], [title], max_items=10_000)
                _append_unique(by_ticker_tmp[ticker_key], [title], max_items=10_000)

        return cls(
            market=market,
            csv_path=str(csv_path),
            dates=tuple(dates),
            tickers=tuple(tickers),
            ticker_to_industry=ticker_to_industry,
            titles_by_date_sector={key: tuple(values) for key, values in by_sector_tmp.items()},
            titles_by_date_ticker={key: tuple(values) for key, values in by_ticker_tmp.items()},
        )

    def _date_window(self, absolute_day: int, lookback_days: int) -> List[str]:
        if not self.dates:
            return []
        day = int(np.clip(int(absolute_day), 0, len(self.dates) - 1))
        start = max(0, day - max(int(lookback_days), 1) + 1)
        return list(self.dates[start : day + 1])

    def sector_titles(
        self,
        absolute_day: int,
        sector_name: Any,
        *,
        lookback_days: int = 1,
        max_titles: int = 8,
    ) -> List[str]:
        titles: List[str] = []
        sector_key = normalize_name(sector_name)
        for date in self._date_window(absolute_day, lookback_days):
            _append_unique(
                titles,
                self.titles_by_date_sector.get((date, sector_key), ()),
                max_items=max_titles,
            )
        return titles[: int(max_titles)]

    def stock_titles(
        self,
        absolute_day: int,
        ticker: Any,
        *,
        lookback_days: int = 1,
        max_titles: int = 4,
    ) -> List[str]:
        titles: List[str] = []
        ticker = str(ticker).strip()
        for date in self._date_window(absolute_day, lookback_days):
            _append_unique(
                titles,
                self.titles_by_date_ticker.get((date, ticker), ()),
                max_items=max_titles,
            )
        return titles[: int(max_titles)]

    def ticker_for_index(self, stock_index: int) -> str:
        i = int(stock_index)
        if 0 <= i < len(self.tickers):
            return self.tickers[i]
        return f"Stock-{i}"

    def sector_title_payload(
        self,
        absolute_day: int,
        sector_names: Sequence[Any],
        *,
        lookback_days: int = 1,
        max_titles_per_sector: int = 8,
    ) -> Dict[str, List[str]]:
        return {
            str(name): self.sector_titles(
                absolute_day,
                name,
                lookback_days=lookback_days,
                max_titles=max_titles_per_sector,
            )
            for name in sector_names
        }

    def stock_title_payload(
        self,
        absolute_day: int,
        stock_indices: Sequence[int],
        *,
        lookback_days: int = 1,
        max_titles_per_stock: int = 4,
    ) -> List[Dict[str, Any]]:
        payload: List[Dict[str, Any]] = []
        for global_index in stock_indices:
            ticker = self.ticker_for_index(int(global_index))
            payload.append(
                {
                    "stock_index": int(global_index),
                    "ticker": ticker,
                    "titles": self.stock_titles(
                        absolute_day,
                        ticker,
                        lookback_days=lookback_days,
                        max_titles=max_titles_per_stock,
                    ),
                }
            )
        return payload


@dataclass(frozen=True)
class SectorIndicatorConfig:
    short_window: int = 21
    volatility_window: int = 21
    drawdown_window: int = 21
    round_digits: int = 6


def _recent(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr
    window = max(int(window), 1)
    return arr[-min(window, arr.size) :]


def aggregate_sector_price_index(price_history: np.ndarray) -> np.ndarray:
    """Equal-weight sector index built from normalized constituent prices."""

    prices = np.asarray(price_history, dtype=np.float64)
    if prices.ndim == 1:
        prices = prices.reshape(-1, 1)
    if prices.size == 0 or prices.shape[0] == 0 or prices.shape[1] == 0:
        return np.ones(1, dtype=np.float64)

    prices = np.nan_to_num(prices, nan=np.nan, posinf=np.nan, neginf=np.nan)
    base = prices[0].copy()
    valid_base = np.isfinite(base) & (np.abs(base) > 1e-12)
    if not np.any(valid_base):
        return np.ones(prices.shape[0], dtype=np.float64)

    rel = np.full_like(prices, np.nan, dtype=np.float64)
    rel[:, valid_base] = prices[:, valid_base] / (base[valid_base] + 1e-12)
    index = np.nanmean(rel, axis=1)
    index = np.nan_to_num(index, nan=1.0, posinf=1.0, neginf=1.0)
    return np.maximum(index, 1e-12)


def _period_return(index: np.ndarray, window: int) -> float:
    idx = np.asarray(index, dtype=np.float64).reshape(-1)
    if idx.size <= 1:
        return 0.0
    start = max(0, idx.size - max(int(window), 1))
    return float(idx[-1] / (idx[start] + 1e-12) - 1.0)


def _daily_returns(index: np.ndarray) -> np.ndarray:
    idx = np.asarray(index, dtype=np.float64).reshape(-1)
    if idx.size <= 1:
        return np.zeros(1, dtype=np.float64)
    return idx[1:] / (idx[:-1] + 1e-12) - 1.0


def _volatility(index: np.ndarray, window: int) -> float:
    rets = _recent(_daily_returns(index), window)
    if rets.size <= 1:
        return 0.0
    return float(np.std(rets, ddof=1))


def _max_drawdown(index: np.ndarray, window: int) -> float:
    idx = _recent(index, window)
    if idx.size <= 1:
        return 0.0
    running_max = np.maximum.accumulate(idx)
    drawdown = 1.0 - idx / (running_max + 1e-12)
    return float(max(0.0, np.max(drawdown)))


def compute_sector_price_indicators(
    close_ary: np.ndarray,
    day: int,
    sector_to_indices: Sequence[np.ndarray],
    cfg: SectorIndicatorConfig = SectorIndicatorConfig(),
) -> Dict[str, Any]:
    prices = np.asarray(close_ary, dtype=np.float64)
    if prices.ndim != 2:
        raise ValueError("close_ary must be a 2D array [time, stock]")
    day = int(np.clip(int(day), 0, prices.shape[0] - 1))
    history = prices[: day + 1]

    ret_short: List[float] = []
    vol_short: List[float] = []
    mdd_short: List[float] = []
    sector_indices: List[np.ndarray] = []

    for idx in sector_to_indices:
        stock_idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        if stock_idx.size == 0:
            sector_index = np.ones(history.shape[0], dtype=np.float64)
        else:
            sector_index = aggregate_sector_price_index(history[:, stock_idx])
        sector_indices.append(sector_index)
        ret_short.append(_period_return(sector_index, cfg.short_window))
        vol_short.append(_volatility(sector_index, cfg.volatility_window))
        mdd_short.append(_max_drawdown(sector_index, cfg.drawdown_window))

    def rounded(values: Sequence[float]) -> List[float]:
        return [round(float(v), int(cfg.round_digits)) for v in values]

    return {
        "returns": {
            f"return_{int(cfg.short_window)}d": rounded(ret_short),
        },
        "risks": {
            f"volatility_{int(cfg.volatility_window)}d": rounded(vol_short),
            f"max_drawdown_{int(cfg.drawdown_window)}d": rounded(mdd_short),
        },
        "sector_price_indices": sector_indices,
    }


def portfolio_sector_weights(env: Any, sector_to_indices: Sequence[np.ndarray], day: int) -> Tuple[float, np.ndarray]:
    prices = np.asarray(env.close_ary[int(np.clip(day, 0, len(env.close_ary) - 1))], dtype=np.float64)
    if hasattr(env, "_portfolio_weights_full"):
        w_full = np.asarray(env._portfolio_weights_full(prices), dtype=np.float64).reshape(-1)
        stock_weights = w_full[1:]
        cash_weight = float(w_full[0])
    else:
        shares = np.asarray(getattr(env, "shares", np.zeros(prices.shape[0])), dtype=np.float64).reshape(-1)
        amount = float(getattr(env, "amount", 0.0))
        values = shares * prices
        total = float(values.sum() + amount)
        cash_weight = float(amount / total) if total > 1e-12 else 1.0
        stock_weights = values / (total + 1e-12) if total > 1e-12 else np.zeros(prices.shape[0])

    sector_weights = np.asarray(
        [float(np.sum(stock_weights[np.asarray(idx, dtype=np.int64)])) for idx in sector_to_indices],
        dtype=np.float32,
    )
    return float(cash_weight), sector_weights


def _indicator_prices_and_day(env: Any, local_day: int) -> Tuple[np.ndarray, int]:
    """Return causal price history coordinates, including pre-split context."""

    local_prices = np.asarray(env.close_ary, dtype=np.float64)
    day = int(np.clip(int(local_day), 0, local_prices.shape[0] - 1))
    full_prices = getattr(env, "full_close_ary", None)
    if full_prices is None:
        return local_prices, day
    full_prices = np.asarray(full_prices, dtype=np.float64)
    absolute_day = int(getattr(env, "beg_idx", 0)) + day
    absolute_day = int(np.clip(absolute_day, 0, full_prices.shape[0] - 1))
    return full_prices, absolute_day


class BaseHighLevelPolicy:
    """
    高层 sector 分配策略接口。
    输出 budgets b_t ∈ Δ^{K+1}，顺序约定为:
      [cash, sector_0, sector_1, ..., sector_{K-1}]
    """

    def __init__(self, num_sectors: int):
        self.num_sectors = int(num_sectors)

    def __call__(self, env, day: int) -> np.ndarray:
        raise NotImplementedError


def build_high_level_state(
    env: Any,
    day: int,
    sector_to_indices: Sequence[np.ndarray],
    indicator_cfg: SectorIndicatorConfig = SectorIndicatorConfig(),
) -> np.ndarray:
    day = int(np.clip(int(day), 0, int(getattr(env, "max_step", len(env.close_ary))) - 1))
    cash_weight, sector_weights = portfolio_sector_weights(env, sector_to_indices, day)
    indicator_prices, indicator_day = _indicator_prices_and_day(env, day)
    indicators = compute_sector_price_indicators(
        indicator_prices, indicator_day, sector_to_indices, indicator_cfg
    )
    max_step = max(int(getattr(env, "max_step", day + 1)), 1)

    parts = [
        np.asarray([float(day) / float(max(max_step - 1, 1)), cash_weight], dtype=np.float32),
        np.asarray(sector_weights, dtype=np.float32),
    ]
    for values in indicators["returns"].values():
        parts.append(np.asarray(values, dtype=np.float32))
    for values in indicators["risks"].values():
        parts.append(np.asarray(values, dtype=np.float32))
    state = np.concatenate(parts, axis=0)
    return np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def trailing_sector_return_vector(
    env: Any,
    day: int,
    sector_to_indices: Sequence[np.ndarray],
    *,
    window: int = 21,
) -> np.ndarray:
    indicator_prices, indicator_day = _indicator_prices_and_day(env, day)
    indicators = compute_sector_price_indicators(
        indicator_prices,
        indicator_day,
        sector_to_indices,
        SectorIndicatorConfig(short_window=window),
    )
    returns = []
    for sector_index in indicators["sector_price_indices"]:
        rets = _recent(_daily_returns(sector_index), window)
        returns.append(float(np.mean(rets)) if rets.size > 0 else 0.0)
    return np.asarray([0.0, *returns], dtype=np.float32)


def trailing_stock_return_vector(
    env: Any,
    day: int,
    stock_indices: Sequence[int],
    *,
    window: int = 21,
) -> np.ndarray:
    idx = np.asarray(stock_indices, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        return np.zeros(0, dtype=np.float32)
    prices, day = _indicator_prices_and_day(env, day)
    history = prices[: day + 1, idx]
    if history.shape[0] <= 1:
        return np.zeros(idx.size, dtype=np.float32)
    rets = history[1:] / (history[:-1] + 1e-12) - 1.0
    recent = rets[-min(max(int(window), 1), rets.shape[0]) :]
    out = np.mean(recent, axis=0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def realized_stock_returns(env: Any, day: int, stock_indices: Sequence[int]) -> np.ndarray:
    idx = np.asarray(stock_indices, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        return np.zeros(0, dtype=np.float32)
    prices = np.asarray(env.close_ary, dtype=np.float64)
    day0 = int(np.clip(int(day), 0, prices.shape[0] - 1))
    day1 = int(np.clip(day0 + 1, 0, prices.shape[0] - 1))
    returns = prices[day1, idx] / (prices[day0, idx] + 1e-12) - 1.0
    return np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def env_absolute_day(env: Any, local_day: int) -> int:
    return resolve_env_absolute_day(env, int(local_day))


def news_sentiment_score(titles: Sequence[str]) -> float:
    """Tiny deterministic fallback signal for when no LLM server is available."""

    if not titles:
        return 0.0
    positive = {
        "beat",
        "beats",
        "growth",
        "gain",
        "gains",
        "profit",
        "profits",
        "raises",
        "upgrade",
        "surge",
        "record",
        "strong",
        "wins",
    }
    negative = {
        "miss",
        "falls",
        "fall",
        "loss",
        "losses",
        "downgrade",
        "cuts",
        "cut",
        "risk",
        "probe",
        "weak",
        "slump",
        "lawsuit",
    }
    score = 0
    total = 0
    for title in titles:
        words = [w.strip(".,:;!?()[]{}'\"").lower() for w in str(title).split()]
        for word in words:
            if not word:
                continue
            total += 1
            if word in positive:
                score += 1
            elif word in negative:
                score -= 1
    if total <= 0:
        return 0.0
    return float(np.clip(score / math.sqrt(total), -2.0, 2.0))


__all__ = [
    "BaseHighLevelPolicy",
    "SCORE_VALUES",
    "SectorIndicatorConfig",
    "TitleNewsIndex",
    "aggregate_sector_price_index",
    "build_high_level_state",
    "coerce_discrete_scores",
    "compute_sector_price_indicators",
    "env_absolute_day",
    "news_sentiment_score",
    "normalize_name",
    "portfolio_sector_weights",
    "realized_stock_returns",
    "sanitize_prob_vector",
    "softmax_scores",
    "trailing_sector_return_vector",
    "trailing_stock_return_vector",
]
